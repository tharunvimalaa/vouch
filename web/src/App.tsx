import { useCallback, useEffect, useState } from "react";
import { api, type Doc, type Drift, type Policy } from "./api";
import { Decision } from "./Decision";
import { changes, STATUS } from "./labels";
import { Receipt } from "./Receipt";
import { RiskPolicy } from "./RiskPolicy";

type View = "receipts" | "policy";

export function App() {
  const [view, setView] = useState<View>("receipts");
  const [docs, setDocs] = useState<Doc[]>([]);
  const [samples, setSamples] = useState<string[]>([]);
  const [drift, setDrift] = useState<Drift | null>(null);
  const [policy, setPolicy] = useState<Policy | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [active, setActive] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([api.documents(), api.samples(), api.drift(), api.policy()])
      .then(([d, s, f, p]) => {
        setDocs(d);
        setSamples(s);
        setDrift(f);
        setPolicy(p);
        setSelected(d[0]?.id ?? null);
      })
      .catch((e: Error) => setError(e.message));
  }, []);

  const read = useCallback(async (job: () => Promise<Doc>) => {
    setBusy(true);
    setError(null);
    try {
      const doc = await job();
      setDocs((all) => [doc, ...all]);
      setSelected(doc.id);
      setView("receipts");
      setDrift(await api.drift());
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }, []);

  const doc = docs.find((d) => d.id === selected) ?? null;
  const queue = docs.filter((d) => d.status === "review");
  const next = queue.find((d) => d.id !== selected);
  const posted = docs.filter((d) => d.status === "posted").length;
  const reviewed = docs.filter((d) => d.corrected);
  const changed = reviewed.filter((d) => changes(d).length > 0).length;

  return (
    <div className="app">
      <header>
        <img src="/icon.svg" alt="" width="24" height="24" />
        <strong>Vouch</strong>
        <nav>
          <button aria-current={view === "receipts"} onClick={() => setView("receipts")}>
            Receipts
          </button>
          <button aria-current={view === "policy"} onClick={() => setView("policy")}>
            Risk policy
          </button>
        </nav>
      </header>

      {error && (
        <p className="notice bad" role="alert">
          {error}
          <button onClick={() => setError(null)}>Dismiss</button>
        </p>
      )}
      {drift?.alarm && (
        <p className="notice warn" role="status">
          Automatic posting is paused: the last {drift.window} receipts do not look like the ones
          the threshold was set on.
        </p>
      )}

      {view === "policy" ? (
        <RiskPolicy drift={drift} />
      ) : (
        <main className="workspace">
          <aside>
            <label className={`upload ${busy ? "busy" : ""}`}>
              <input
                type="file"
                accept="image/jpeg,image/png,image/webp"
                disabled={busy}
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  e.target.value = "";
                  if (file) void read(() => api.upload(file));
                }}
              />
              {busy ? "Reading receipt…" : "Upload a receipt"}
            </label>

            {samples.length > 0 && (
              <section>
                <h2>Sample receipts</h2>
                <div className="samples">
                  {samples.map((name) => (
                    <button
                      key={name}
                      disabled={busy}
                      title={name}
                      aria-label={`Read sample ${name}`}
                      onClick={() => void read(() => api.runSample(name))}
                    >
                      <img src={`/api/samples/${name}/image`} alt="" loading="lazy" />
                    </button>
                  ))}
                </div>
              </section>
            )}

            <section className="history">
              <h2>Receipts</h2>
              {docs.length > 0 && (
                <>
                  <div className="split" aria-hidden="true">
                    <i className="posted" style={{ flexGrow: posted }} />
                    <i className="review" style={{ flexGrow: queue.length }} />
                    <i className="reviewed" style={{ flexGrow: reviewed.length }} />
                  </div>
                  <p className="tally">
                    {posted} posted, {queue.length} to review, {reviewed.length} reviewed
                    {changed > 0 && ` (${changed} corrected)`}
                  </p>
                </>
              )}
              {docs.length === 0 && <p className="muted">Nothing read yet.</p>}
              <ul>
                {docs.map((d) => (
                  <li key={d.id}>
                    <button aria-current={d.id === selected} onClick={() => setSelected(d.id)}>
                      <span className={`dot ${d.status}`} aria-hidden="true">
                        {STATUS[d.status].icon}
                      </span>
                      <span className="name">{d.name}</span>
                      <span className="muted">{STATUS[d.status].text}</span>
                    </button>
                  </li>
                ))}
              </ul>
            </section>
          </aside>

          {doc ? (
            <>
              <Receipt doc={doc} active={active} onActive={setActive} />
              <Decision
                key={doc.id}
                doc={doc}
                policy={policy}
                active={active}
                onActive={setActive}
                onNext={next && (() => setSelected(next.id))}
                onSaved={(next) => setDocs((all) => all.map((d) => (d.id === next.id ? next : d)))}
              />
            </>
          ) : (
            <div className="empty">
              <h1>Read a receipt</h1>
              <p>
                Pick a sample or upload a photo. Vouch reads the amounts, then posts them only if
                receipts that looked this safe were almost always right. Otherwise it asks you.
              </p>
              <p className="muted">
                Sample 5 is a good start: its total was misread, and Vouch holds it back. Sample 4 is the
                opposite: a mistake that gets posted.
              </p>
            </div>
          )}
        </main>
      )}
    </div>
  );
}
