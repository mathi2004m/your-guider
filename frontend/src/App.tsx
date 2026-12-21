import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import { ChatPanel } from "./components/ChatPanel";
import { DocumentPanel } from "./components/DocumentPanel";
import type { DocumentInfo, Health } from "./types";

const RETRY_MS = 3000;

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [docs, setDocs] = useState<DocumentInfo[]>([]);

  const refresh = useCallback(async () => {
    const [h, d] = await Promise.all([api.health(), api.listDocuments()]);
    setHealth(h);
    setDocs(d);
  }, []);

  // Free hosts put idle apps to sleep, so the first request can take a minute: keep retrying.
  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    const attempt = async () => {
      try {
        await refresh();
      } catch {
        if (!cancelled) timer = window.setTimeout(attempt, RETRY_MS);
      }
    };
    void attempt();
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [refresh]);

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden />
          <div>
            <h1>Ask your documents</h1>
            <p>Hybrid search · reranking · verified citations</p>
          </div>
        </div>
        {health && <span className="pill" title="Language model">{health.llm}</span>}
      </header>

      {!health ? (
        <div className="connecting" role="status">
          <span className="spinner" aria-hidden />
          <p>
            Waking the server up…
            <small>Free hosting sleeps when idle; this can take up to a minute.</small>
          </p>
        </div>
      ) : (
        <main className="layout">
          <DocumentPanel docs={docs} uploadsEnabled={health.uploads_enabled} onChange={refresh} />
          <ChatPanel health={health} />
        </main>
      )}
    </div>
  );
}
