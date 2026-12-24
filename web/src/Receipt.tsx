import type { Doc } from "./api";
import { FIELDS } from "./labels";

interface Props {
  doc: Doc;
  active: string | null;
  onActive: (field: string | null) => void;
}

const NAMES = Object.fromEntries(FIELDS);

export function Receipt({ doc, active, onActive }: Props) {
  const pad = doc.width * 0.006;
  return (
    <figure className="receipt">
      <svg viewBox={`0 0 ${doc.width} ${doc.height}`} role="img" aria-label="Receipt with extracted amounts outlined">
        <image href={`/api/documents/${doc.id}/image`} width={doc.width} height={doc.height} />
        {doc.word_boxes.map(([x0, y0, x1, y1], i) => (
          <rect key={i} className="word" x={x0} y={y0} width={x1 - x0} height={y1 - y0} />
        ))}
        {doc.fields.map((f, i) => {
          const x0 = Math.min(...f.boxes.map((b) => b[0])) - pad;
          const y0 = Math.min(...f.boxes.map((b) => b[1])) - pad;
          const x1 = Math.max(...f.boxes.map((b) => b[2])) + pad;
          const y1 = Math.max(...f.boxes.map((b) => b[3])) + pad;
          const size = Math.max((y1 - y0) * 0.55, doc.width * 0.022);
          return (
            <g
              key={i}
              className={`field ${active === f.name ? "active" : ""}`}
              onMouseEnter={() => onActive(f.name)}
              onMouseLeave={() => onActive(null)}
            >
              <rect x={x0} y={y0} width={x1 - x0} height={y1 - y0} rx={pad} />
              {active === f.name && (
                <text x={x0} y={y0 - pad} fontSize={size}>
                  {NAMES[f.name]}
                </text>
              )}
            </g>
          );
        })}
      </svg>
    </figure>
  );
}
