import { useEffect, useRef, useState, type FormEvent } from "react";
import { api } from "../api";
import type { Health, Message, Turn } from "../types";
import { AnswerBody } from "./AnswerBody";
import { SourceCard } from "./SourceCard";

const EXAMPLES = [
  "How many days of annual leave do I get, and how many can I carry over?",
  "What does error ERR-5021 mean and how should I retry?",
  "What are the password requirements in POL-4471?",
  "Who approves an expense over 500 USD?",
];

const HISTORY_TURNS = 6;

export function ChatPanel({ health }: { health: Health }) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [highlight, setHighlight] = useState<{ message: number; source: number } | null>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const nextId = useRef(1);

  // Show a new answer from its first line; keep the pending state pinned to the bottom.
  useEffect(() => {
    const last = messages[messages.length - 1];
    if (!last) return;
    if (last.role === "assistant") {
      document.getElementById(`msg-${last.id}`)?.scrollIntoView({ behavior: "smooth", block: "start" });
    } else {
      bottom.current?.scrollIntoView({ behavior: "smooth", block: "end" });
    }
  }, [messages, busy]);

  const ask = async (text: string) => {
    const trimmed = text.trim();
    if (trimmed.length < 3 || busy) return;

    const history: Turn[] = messages
      .filter((m) => !m.error)
      .slice(-HISTORY_TURNS)
      .map((m) => ({ role: m.role, content: m.content }));

    setMessages((prev) => [...prev, { id: nextId.current++, role: "user", content: trimmed }]);
    setQuestion("");
    setBusy(true);
    try {
      const response = await api.chat(trimmed, history);
      setMessages((prev) => [
        ...prev,
        { id: nextId.current++, role: "assistant", content: response.answer, response },
      ]);
    } catch (e) {
      const error = e instanceof Error ? e.message : "Something went wrong";
      setMessages((prev) => [...prev, { id: nextId.current++, role: "assistant", content: "", error }]);
    } finally {
      setBusy(false);
    }
  };

  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    void ask(question);
  };

  const jumpTo = (message: number, source: number) => {
    setHighlight({ message, source });
    document.getElementById(`source-${source}-m${message}`)?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  };

  return (
    <section className="chat" aria-label="Chat">
      <div className="thread">
        {messages.length === 0 && (
          <div className="empty">
            <h2>Ask something the documents can answer</h2>
            <p>Answers cite their sources, and every cited claim is checked against the passage it points to.</p>
            <div className="examples">
              {EXAMPLES.map((example) => (
                <button key={example} onClick={() => void ask(example)} disabled={!health.llm_ready}>
                  {example}
                </button>
              ))}
            </div>
            {!health.llm_ready && (
              <p className="error">No language model is configured on this server (missing API key).</p>
            )}
          </div>
        )}

        {messages.map((m) =>
          m.role === "user" ? (
            <div key={m.id} className="msg msg-user">
              {m.content}
            </div>
          ) : (
            <div key={m.id} id={`msg-${m.id}`} className="msg msg-ai">
              {m.error ? (
                <p className="error" role="alert">{m.error}</p>
              ) : m.response ? (
                <>
                  <StatusLine response={m.response} />
                  {m.response.status === "answered" ? (
                    <AnswerBody
                      text={m.content}
                      citations={m.response.citations}
                      onCite={(id) => jumpTo(m.id, id)}
                    />
                  ) : (
                    <p className="not-found">{m.content}</p>
                  )}
                  {m.response.warnings.length > 0 && (
                    <ul className="warnings">
                      {m.response.warnings.map((w) => (
                        <li key={w}>{w}</li>
                      ))}
                    </ul>
                  )}
                  {m.response.citations.length > 0 && (
                    <details open={m.response.status === "answered"} className="sources">
                      <summary>
                        Sources ({m.response.citations.filter((c) => c.cited).length} cited of{" "}
                        {m.response.citations.length} retrieved)
                      </summary>
                      {[...m.response.citations]
                        .sort((a, b) => Number(b.cited) - Number(a.cited) || a.id - b.id)
                        .map((c) => (
                          <div key={c.id} id={`source-${c.id}-m${m.id}`}>
                            <SourceCard
                              citation={c}
                              highlighted={highlight?.message === m.id && highlight.source === c.id}
                            />
                          </div>
                        ))}
                    </details>
                  )}
                </>
              ) : null}
            </div>
          ),
        )}

        {busy && (
          <div className="msg msg-ai" role="status">
            <span className="spinner" aria-hidden /> Searching and checking sources…
          </div>
        )}
        <div ref={bottom} />
      </div>

      <form className="composer" onSubmit={onSubmit}>
        <input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask about leave, security policy, on-call…"
          maxLength={1000}
          aria-label="Your question"
        />
        <button type="submit" disabled={busy || question.trim().length < 3 || !health.llm_ready}>
          Ask
        </button>
      </form>
    </section>
  );
}

function StatusLine({ response }: { response: Message["response"] & object }) {
  const seconds = (response.latency_ms / 1000).toFixed(1);
  if (response.status === "not_found") {
    return <div className="status status-muted">Not in the documents · {seconds}s</div>;
  }
  const clean = response.grounded && response.warnings.length === 0;
  return (
    <div className={`status ${clean ? "status-ok" : "status-warn"}`}>
      {clean ? "✓ Citations verified" : "⚠ Check the sources"} · {seconds}s
      {response.standalone_question && <span className="rewrite"> · searched for: “{response.standalone_question}”</span>}
    </div>
  );
}
