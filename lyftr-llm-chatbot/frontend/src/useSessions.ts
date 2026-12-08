import { useState, useCallback, useRef } from "react";
import { v4 as uuidv4 } from "./vendor/uuid";
import { sendChat, fetchSessionMessages } from "./api";
import type { ChatMetadata, StoredMessage } from "./api";

export interface LocalMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  metadata?: ChatMetadata;
  error?: boolean;
}

export interface Session {
  id: string;
  label: string;
  messages: LocalMessage[];
}

export function useSessions() {
  const [sessions, setSessions] = useState<Session[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const latestActiveRef = useRef<string | null>(null);
  latestActiveRef.current = activeId;

  const newSession = useCallback(() => {
    const id = uuidv4();
    const session: Session = { id, label: `Session ${id.slice(0, 6)}`, messages: [] };
    setSessions((prev) => [...prev, session]);
    setActiveId(id);
    return id;
  }, []);

  const switchSession = useCallback(
    async (id: string) => {
      setActiveId(id);
      const existing = sessions.find((s) => s.id === id);
      if (existing && existing.messages.length > 0) return;

      try {
        const remote = await fetchSessionMessages(id);
        setSessions((prev) =>
          prev.map((s) => {
            if (s.id !== id) return s;
            const msgs: LocalMessage[] = remote.messages.map((m: StoredMessage) => ({
              id: uuidv4(),
              role: m.role,
              content: m.content,
              metadata: m.metadata,
            }));
            return { ...s, messages: msgs };
          })
        );
      } catch {
        // 404 means fresh session, leave messages empty
      }
    },
    [sessions]
  );

  const sendMessage = useCallback(
    async (
      text: string,
      opts: { simulateFailure?: string; systemPrompt?: string } = {}
    ) => {
      let sid = latestActiveRef.current;
      if (!sid) {
        sid = uuidv4();
        const session: Session = { id: sid, label: `Session ${sid.slice(0, 6)}`, messages: [] };
        setSessions((prev) => [...prev, session]);
        setActiveId(sid);
        latestActiveRef.current = sid;
      }

      const userMsg: LocalMessage = { id: uuidv4(), role: "user", content: text };
      setSessions((prev) =>
        prev.map((s) => (s.id === sid ? { ...s, messages: [...s.messages, userMsg] } : s))
      );

      setLoading(true);
      try {
        const res = await sendChat(sid!, text, opts.systemPrompt, opts.simulateFailure);
        const assistantMsg: LocalMessage = {
          id: uuidv4(),
          role: "assistant",
          content: res.reply,
          metadata: res.metadata,
        };
        setSessions((prev) =>
          prev.map((s) => {
            if (s.id !== sid) return s;
            const label = s.messages.length === 0 ? text.slice(0, 30) : s.label;
            return { ...s, label, messages: [...s.messages, assistantMsg] };
          })
        );
      } catch (err: unknown) {
        const errMsg: LocalMessage = {
          id: uuidv4(),
          role: "assistant",
          content: err instanceof Error ? err.message : "An error occurred",
          error: true,
        };
        setSessions((prev) =>
          prev.map((s) => (s.id === sid ? { ...s, messages: [...s.messages, errMsg] } : s))
        );
      } finally {
        setLoading(false);
      }
    },
    []
  );

  const activeSession = sessions.find((s) => s.id === activeId) ?? null;

  return { sessions, activeSession, loading, newSession, switchSession, sendMessage };
}
