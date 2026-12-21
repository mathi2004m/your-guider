import type { Citation } from "../types";

interface Props {
  citation: Citation;
  highlighted: boolean;
}

function rankLabel(label: string, rank: number | null) {
  return rank === null ? `${label} –` : `${label} #${rank}`;
}

export function SourceCard({ citation: c, highlighted }: Props) {
  const location = [c.section, c.page ? `p.${c.page}` : null].filter(Boolean).join(" · ");
  return (
    <article id={`source-${c.id}`} className={`source${highlighted ? " is-highlighted" : ""}${c.cited ? "" : " is-unused"}`}>
      <header>
        <span className="chip static">{c.id}</span>
        <div className="source-title">
          <strong>{c.doc_name}</strong>
          {location && <span>{location}</span>}
        </div>
        {c.cited && (
          <span className={`badge ${c.verified ? "badge-ok" : "badge-warn"}`}>
            {c.verified ? "✓ verified" : "unverified"}
          </span>
        )}
      </header>
      <p>{c.snippet}</p>
      <footer title="How this passage was found: dense vector rank, keyword (BM25) rank, cross-encoder score">
        {rankLabel("vector", c.dense_rank)} · {rankLabel("keyword", c.sparse_rank)} · rerank {c.rerank_score.toFixed(2)}
        {c.cited && ` · support ${c.support.toFixed(2)}`}
      </footer>
    </article>
  );
}
