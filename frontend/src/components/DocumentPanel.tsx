import { useRef, useState } from "react";
import { api } from "../api";
import type { DocumentInfo } from "../types";

interface Props {
  docs: DocumentInfo[];
  uploadsEnabled: boolean;
  onChange: () => Promise<void>;
}

export function DocumentPanel({ docs, uploadsEnabled, onChange }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const upload = async (files: FileList | null) => {
    if (!files?.length) return;
    setBusy(true);
    setError(null);
    try {
      for (const file of Array.from(files)) await api.uploadDocument(file);
      await onChange();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Upload failed");
    } finally {
      setBusy(false);
      if (input.current) input.current.value = "";
    }
  };

  const remove = async (doc: DocumentInfo) => {
    setError(null);
    try {
      await api.deleteDocument(doc.id);
      await onChange();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Delete failed");
    }
  };

  return (
    <aside className="docs" aria-label="Documents">
      <h2>Knowledge base</h2>
      <ul className="doc-list">
        {docs.map((doc) => (
          <li key={doc.id}>
            <div>
              <span className="doc-name">{doc.name}</span>
              <span className="doc-meta">
                {doc.chunks} chunks{doc.seeded ? " · sample" : ""}
              </span>
            </div>
            {!doc.seeded && uploadsEnabled && (
              <button className="icon-btn" onClick={() => remove(doc)} aria-label={`Delete ${doc.name}`}>
                ×
              </button>
            )}
          </li>
        ))}
      </ul>

      {uploadsEnabled && (
        <div
          className={`dropzone${dragging ? " is-over" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            void upload(e.dataTransfer.files);
          }}
        >
          <input
            ref={input}
            type="file"
            id="file"
            accept=".pdf,.md,.txt"
            multiple
            hidden
            onChange={(e) => void upload(e.target.files)}
          />
          <label htmlFor="file">{busy ? "Indexing…" : "Drop files or click to upload"}</label>
          <small>PDF, Markdown or text · up to 5 MB</small>
        </div>
      )}
      {error && <p className="error" role="alert">{error}</p>}
      <p className="note">Uploads are visible to everyone using this demo. Don't upload anything private.</p>
    </aside>
  );
}
