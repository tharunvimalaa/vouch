import { useState } from "react";
import { api, type Doc, type Policy, type RecordValues } from "./api";
import { changes, FIELDS, mistakes, money, pct, SIGNALS, STATUS } from "./labels";

interface Props {
  doc: Doc;
  policy: Policy | null;
  active: string | null;
  onActive: (field: string | null) => void;
  onNext: (() => void) | undefined;
  onSaved: (doc: Doc) => void;
}

const join = (values: number[] | undefined) => (values ?? []).join(" ; ");

function parse(text: string): number[] | null {
  const parts = text.split(";").map((p) => p.trim().replaceAll(",", "")).filter(Boolean);
  const numbers = parts.map(Number);
  return numbers.every(Number.isFinite) ? numbers : null;
}

export function Decision({ doc, policy, active, onActive, onNext, onSaved }: Props) {
  const [draft, setDraft] = useState<Record<string, string>>(() =>
    Object.fromEntries(FIELDS.map(([key]) => [key, join(doc.record[key])])),
  );
  const [message, setMessage] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const editing = doc.status === "review";
  const shown = doc.corrected ?? doc.record;

  async function save() {
    const record: RecordValues = {};
    for (const [key, label] of FIELDS) {
      const values = parse(draft[key] ?? "");
      if (values === null) {
        setMessage(`${label} is not a number.`);
        return;
      }
      record[key] = values;
    }
    setSaving(true);
    setMessage(null);
    try {
      onSaved(await api.review(doc.id, record));
    } catch (e) {
      setMessage((e as Error).message);
    } finally {
      setSaving(false);
    }
  }

  const effects = Object.entries(doc.contributions).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  const strong = effects.filter(([, v]) => Math.abs(v) >= 0.1);
  const weak = effects.filter(([, v]) => Math.abs(v) < 0.1);
  const against = effects.filter(([, v]) => v <= -0.1).slice(0, 3);
  const edits = changes(doc);
  const largest = Math.max(...effects.map(([, v]) => Math.abs(v)), 0.001);

  return (
    <section className="decision">
      <div className={`verdict ${doc.status}`}>
        <span className={`dot ${doc.status}`} aria-hidden="true">{STATUS[doc.status].icon}</span>
        <div>
          <h1>{STATUS[doc.status].text}</h1>
          {doc.reasons.map((r) => <p key={r}>{r}</p>)}
          {doc.status !== "posted" && against.length > 0 && (
            <ul className="why">
              {against.map(([key]) => (
                <li key={key}>
                  {SIGNALS[key]?.label ?? key}: <b>{SIGNALS[key]?.show(doc.signals[key] ?? 0)}</b>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      <div className="score" aria-label="Score against threshold">
        <div className="track">
          <div className="fill" style={{ width: pct(doc.score, 2) }} />
          {doc.threshold !== null && <div className="mark" style={{ left: pct(doc.threshold, 2) }} />}
        </div>
        <p>
          <span>Score <b>{doc.score.toFixed(3)}</b></span>
          <span>
            {doc.threshold === null
              ? "No certified threshold"
              : <>Needed for {pct(doc.alpha)} risk <b>{doc.threshold.toFixed(3)}</b></>}
          </span>
        </p>
        {policy && <Similar score={doc.score} policy={policy} />}
      </div>

      <h2>Amounts</h2>
      <table className="record">
        <tbody>
          {FIELDS.map(([key, label]) => {
            const found = doc.fields.filter((f) => f.name === key);
            return (
              <tr
                key={key}
                className={active === key ? "active" : ""}
                onMouseEnter={() => onActive(key)}
                onMouseLeave={() => onActive(null)}
              >
                <th scope="row">{label}</th>
                <td className="amount">
                  {editing ? (
                    <input
                      aria-label={label}
                      inputMode="decimal"
                      placeholder="none"
                      value={draft[key]}
                      onFocus={() => onActive(key)}
                      onBlur={() => onActive(null)}
                      onChange={(e) => setDraft({ ...draft, [key]: e.target.value })}
                    />
                  ) : (
                    (shown[key] ?? []).map(money).join(" ; ") || <span className="muted">none</span>
                  )}
                </td>
                <td className="muted certainty">
                  {found.length > 0 && <Certainty value={Math.min(...found.map((f) => f.prob))} />}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {editing && (
        <button className="primary" disabled={saving} onClick={() => void save()}>
          {saving ? "Saving…" : "Confirm amounts"}
        </button>
      )}
      {doc.status === "reviewed" && (
        <div className="outcome">
          {edits.length === 0 ? (
            <p>Reviewer confirmed every amount.</p>
          ) : (
            edits.map((c) => (
              <p key={c.label}>
                {c.label} corrected from <s>{c.before}</s> to <b>{c.after}</b>
              </p>
            ))
          )}
          {onNext && <button className="secondary" onClick={onNext}>Next to review</button>}
        </div>
      )}
      {message && <p className="notice bad" role="alert">{message}</p>}

      {doc.annotated && <KnownAnswer doc={doc} />}

      <h2>What moved the score</h2>
      <p className="muted key">
        <i className="swatch down" /> toward review <i className="swatch up" /> toward posting
      </p>
      <Effects doc={doc} rows={strong} largest={largest} />
      {weak.length > 0 && (
        <details>
          <summary>{weak.length} checks with little effect</summary>
          <Effects doc={doc} rows={weak} largest={largest} />
        </details>
      )}
      <p className="muted timing">
        Text recognition {Math.round(doc.timing_ms.ocr)} ms, extraction{" "}
        {Math.round(doc.timing_ms.extract)} ms
      </p>
    </section>
  );
}

/** Samples come with the dataset's annotation, so the demo can admit its own mistakes. */
function KnownAnswer({ doc }: { doc: Doc }) {
  const wrong = mistakes(doc);
  const posted = doc.status === "posted";
  return (
    <div className="known">
      <h2>Known answer for this sample</h2>
      {wrong === null ? (
        <p>The dataset has no amounts annotated for this receipt, so it counts as an error.</p>
      ) : wrong.length === 0 ? (
        <p>Every amount was read correctly.</p>
      ) : (
        <>
          <p>
            {posted
              ? "This was posted with a mistake. The error limit allows some of these."
              : "This was read wrongly, and review is the right outcome."}
          </p>
          <ul>
            {wrong.map((m) => (
              <li key={m.label}>
                {m.label}: read <b>{m.read}</b>, annotated <b>{m.actual}</b>
              </li>
            ))}
          </ul>
        </>
      )}
    </div>
  );
}

const NEIGHBOURS = 40;

/** What happened to calibration receipts that scored about the same. */
function Similar({ score, policy }: { score: number; policy: Policy }) {
  const near = [...policy.curve]
    .sort((a, b) => Math.abs(a.threshold - score) - Math.abs(b.threshold - score))
    .slice(0, NEIGHBOURS)
    .sort((a, b) => Number(a.wrong) - Number(b.wrong));
  const right = near.filter((p) => !p.wrong).length;
  return (
    <div className="similar">
      <p>
        Of the {near.length} calibration receipts scoring closest to this one, <b>{right} were right</b>.
      </p>
      <div className="cells" aria-hidden="true">
        {near.map((p, i) => <i key={i} className={p.wrong ? "wrong" : "right"} />)}
      </div>
    </div>
  );
}

function Certainty({ value }: { value: number }) {
  return (
    <span title="Model certainty">
      {pct(value, 1)}
      <span className="meter"><i style={{ width: pct(value, 1) }} /></span>
    </span>
  );
}

function Effects({ doc, rows, largest }: { doc: Doc; rows: [string, number][]; largest: number }) {
  return (
    <ul className="effects">
      {rows.map(([key, value]) => (
        <li key={key}>
          <span>{SIGNALS[key]?.label ?? key}</span>
          <span className="muted">{SIGNALS[key]?.show(doc.signals[key] ?? 0)}</span>
          <span className="bar" title={`${value >= 0 ? "+" : ""}${value.toFixed(2)} log-odds`}>
            <i
              className={value >= 0 ? "up" : "down"}
              style={{ width: `${(Math.abs(value) / largest) * 50}%` }}
            />
          </span>
        </li>
      ))}
    </ul>
  );
}
