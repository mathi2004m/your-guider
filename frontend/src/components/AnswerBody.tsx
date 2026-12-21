import type { Citation } from "../types";

interface Props {
  text: string;
  citations: Citation[];
  onCite: (id: number) => void;
}

const TOKEN = /(\[\d{1,2}\]|\*\*[^*]+\*\*)/g;

function Inline({ text, citations, onCite }: Props) {
  return (
    <>
      {text.split(TOKEN).map((part, i) => {
        const cite = /^\[(\d{1,2})\]$/.exec(part);
        if (cite) {
          const id = Number(cite[1]);
          const info = citations.find((c) => c.id === id);
          return (
            <button
              key={i}
              className={`chip${info && !info.verified ? " chip-unverified" : ""}`}
              onClick={() => onCite(id)}
              title={info ? `${info.doc_name}${info.verified ? " · verified" : " · not verified"}` : undefined}
            >
              {id}
            </button>
          );
        }
        if (part.startsWith("**") && part.endsWith("**")) return <strong key={i}>{part.slice(2, -2)}</strong>;
        return <span key={i}>{part}</span>;
      })}
    </>
  );
}

/** Renders the model's light markdown (paragraphs, bullets, bold) with clickable citation chips. */
export function AnswerBody({ text, citations, onCite }: Props) {
  const blocks: { bullets: boolean; lines: string[] }[] = [];
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (!line) continue;
    const bullet = /^(?:[-*•]|\d+[.)])\s+(.*)$/.exec(line);
    const last = blocks[blocks.length - 1];
    if (bullet) {
      if (last?.bullets) last.lines.push(bullet[1]);
      else blocks.push({ bullets: true, lines: [bullet[1]] });
    } else {
      blocks.push({ bullets: false, lines: [line] });
    }
  }

  return (
    <div className="answer">
      {blocks.map((block, i) =>
        block.bullets ? (
          <ul key={i}>
            {block.lines.map((line, j) => (
              <li key={j}>
                <Inline text={line} citations={citations} onCite={onCite} />
              </li>
            ))}
          </ul>
        ) : (
          <p key={i}>
            <Inline text={block.lines[0]} citations={citations} onCite={onCite} />
          </p>
        ),
      )}
    </div>
  );
}
