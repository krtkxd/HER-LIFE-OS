"""LiteLLM gateway providing response caching, ordered key failover, and test fault injection."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any, Literal

import litellm
from litellm.caching.caching import Cache, LiteLLMCacheType

from app.config import KeySlot, Settings

logger = logging.getLogger("lyftr.gateway")

# Keep LiteLLM logs quiet so provider internals or key materials are never printed.
litellm.suppress_debug_info = True

SIMULATABLE_STATUSES = frozenset({429, 500, 502, 503})
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504, 529})
QUOTA_OR_TRANSIENT_KEYWORDS = (
    "rate limit",
    "rate_limit",
    "ratelimit",
    "too many requests",
    "quota",
    "insufficient_quota",
    "resource_exhausted",
    "exceeded",
    "overloaded",
    "service unavailable",
    "bad gateway",
    "temporarily unavailable",
    "timeout",
    "timed out",
)


class AllProvidersUnavailableError(Exception):
    """Raised when every configured key slot fails during a chat request."""


class SimulatedProviderError(Exception):
    """Raised internally when X-Simulate-Failure injects a failure for a key slot."""

    def __init__(self, key_id: str, status_code: int) -> None:
        self.key_id = key_id
        self.status_code = status_code
        super().__init__(f"Simulated HTTP {status_code} failure for {key_id}")


@dataclass(frozen=True)
class GatewayResult:
    """Normalized result returned by the LiteLLM gateway."""

    reply: str
    resolution_source: Literal["LIVE_INFERENCE", "LLM_CACHE"]
    model: str
    latency_ms: int
    input_tokens: int
    output_tokens: int
    key_id: str | None
    fallback_attempts: int


def parse_simulated_failures(header_value: str | None) -> dict[str, int]:
    """Parse X-Simulate-Failure header pairs such as 'key_1=429,key_2=500' or '*=429'."""
    if not header_value:
        return {}
    parsed: dict[str, int] = {}
    for raw_pair in header_value.split(","):
        pair = raw_pair.strip()
        if "=" not in pair:
            continue
        raw_key, raw_status = pair.split("=", 1)
        key_id = raw_key.strip()
        try:
            status_code = int(raw_status.strip())
        except ValueError:
            continue
        if key_id and status_code in SIMULATABLE_STATUSES:
            parsed[key_id] = status_code
    return parsed


def _sanitize_error_message(exc: Exception, secret_keys: list[str]) -> str:
    text = f"{type(exc).__name__}: {exc}"
    for key in secret_keys:
        if key and key in text:
            text = text.replace(key, "[REDACTED]")
    return text


def _extract_usage_int(usage: Any, field: str) -> int | None:
    if usage is None:
        return None
    val = usage.get(field) if isinstance(usage, dict) else getattr(usage, field, None)
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return max(0, int(val))
    return None


def _is_cache_hit(response: Any) -> bool:
    hidden = getattr(response, "_hidden_params", None)
    if isinstance(hidden, dict) and hidden.get("cache_hit") is True:
        return True
    hidden_alt = getattr(response, "hidden_params", None)
    if isinstance(hidden_alt, dict) and hidden_alt.get("cache_hit") is True:
        return True
    return False


def _is_retryable_error(exc: Exception) -> bool:
    """Identify rate limit, quota, 5xx, timeout, and provider connectivity failures."""
    if isinstance(
        exc,
        (
            SimulatedProviderError,
            litellm.RateLimitError,
            litellm.InternalServerError,
            litellm.ServiceUnavailableError,
            litellm.APIConnectionError,
            litellm.Timeout,
        ),
    ):
        return True

    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and (status_code in RETRYABLE_STATUS_CODES or 500 <= status_code < 600):
        return True

    msg = str(exc).lower()
    if any(keyword in msg for keyword in QUOTA_OR_TRANSIENT_KEYWORDS):
        return True

    # Fail over on other LiteLLM provider errors (e.g. bad/expired key) so the user
    # never hits an unhandled crash as long as another working key remains in the pool.
    if isinstance(exc, litellm.APIError):
        return True

    return True


async def _flush_pending_cache_writes() -> None:
    """Wait briefly for LiteLLM's background cache write task so back-to-back calls hit cache."""
    try:
        from litellm.caching.caching_handler import _PENDING_CACHE_WRITES

        pending = [task for task in list(_PENDING_CACHE_WRITES) if not task.done()]
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
    except Exception:
        await asyncio.sleep(0)


class LLMGateway:
    """Manages LiteLLM caching and sequential failover across configured API keys."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.key_slots: list[KeySlot] = settings.key_slots
        self.cache_enabled = True
        self.configure_cache()

    def configure_cache(self) -> None:
        """Enable LiteLLM's built-in in-memory cache with no 4-message cutoff."""
        litellm.cache = Cache(
            type=LiteLLMCacheType.LOCAL,
            max_messages=None,
        )
        self.cache_enabled = True

    def _estimate_tokens(self, model: str, messages: list[dict[str, str]], reply: str) -> tuple[int, int]:
        try:
            in_tok = int(litellm.token_counter(model=model, messages=messages))
        except Exception:
            in_tok = max(1, sum(len(m.get("content", "")) for m in messages) // 4)
        try:
            out_tok = int(litellm.token_counter(model=model, text=reply))
        except Exception:
            out_tok = max(1, len(reply) // 4)
        return max(0, in_tok), max(0, out_tok)

    async def complete(
        self,
        *,
        messages: list[dict[str, str]],
        simulate_failure_header: str | None = None,
    ) -> GatewayResult:
        """Execute a chat completion with LiteLLM caching and automatic key failover."""
        if not self.key_slots:
            raise AllProvidersUnavailableError("No LLM API keys configured")

        simulated_failures: dict[str, int] = {}
        if self.settings.enable_failure_simulation:
            simulated_failures = parse_simulated_failures(simulate_failure_header)

        simulation_active = bool(simulated_failures)
        secret_keys = [slot.api_key for slot in self.key_slots]

        started = time.perf_counter()
        fallback_attempts = 0

        for slot in self.key_slots:
            simulated_status = simulated_failures.get(slot.key_id) or simulated_failures.get("*")
            if simulated_status is not None:
                logger.warning(
                    "Simulating HTTP %s failure on %s (%s)",
                    simulated_status,
                    slot.key_id,
                    slot.model,
                )
                fallback_attempts += 1
                continue

            call_kwargs: dict[str, Any] = {
                "model": slot.model,
                "messages": messages,
                "api_key": slot.api_key,
                "timeout": self.settings.llm_timeout_seconds,
                "num_retries": 0,
            }
            if simulation_active:
                # Bypass cache read during failure simulation so failover behavior is genuinely exercised.
                call_kwargs["cache"] = {"no-cache": True}
            else:
                call_kwargs["caching"] = True

            try:
                response = await litellm.acompletion(**call_kwargs)
                choices = getattr(response, "choices", None) or []
                content = choices[0].message.content if choices else None
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("Provider returned an empty completion")

                cache_hit = (not simulation_active) and _is_cache_hit(response)
                elapsed_ms = (time.perf_counter() - started) * 1000.0

                usage = getattr(response, "usage", None)
                input_tokens = _extract_usage_int(usage, "prompt_tokens")
                output_tokens = _extract_usage_int(usage, "completion_tokens")
                if input_tokens is None or output_tokens is None:
                    est_in, est_out = self._estimate_tokens(slot.model, messages, content)
                    if input_tokens is None:
                        input_tokens = est_in
                    if output_tokens is None:
                        output_tokens = est_out

                if cache_hit:
                    return GatewayResult(
                        reply=content,
                        resolution_source="LLM_CACHE",
                        model=slot.model,
                        latency_ms=max(0, int(elapsed_ms)),
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        key_id=None,
                        fallback_attempts=0,
                    )

                await _flush_pending_cache_writes()
                return GatewayResult(
                    reply=content,
                    resolution_source="LIVE_INFERENCE",
                    model=slot.model,
                    latency_ms=max(1, int(round(elapsed_ms))),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    key_id=slot.key_id,
                    fallback_attempts=fallback_attempts,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                safe_msg = _sanitize_error_message(exc, secret_keys)
                if _is_retryable_error(exc):
                    logger.warning(
                        "Provider attempt failed on %s (%s): %s",
                        slot.key_id,
                        slot.model,
                        safe_msg,
                    )
                else:
                    logger.error(
                        "Provider error on %s (%s): %s",
                        slot.key_id,
                        slot.model,
                        safe_msg,
                    )
                fallback_attempts += 1
                continue

        raise AllProvidersUnavailableError("all providers unavailable")
