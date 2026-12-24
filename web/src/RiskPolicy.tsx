import { useEffect, useRef, useState } from "react";
import { api, type CurvePoint, type Drift, type Policy } from "./api";
import { DRIFT, pct } from "./labels";

const W = 640, H = 300, L = 48, R = 16, T = 16, B = 40;

export function RiskPolicy({ drift }: { drift: Drift | null }) {
  const [alpha, setAlpha] = useState<number | null>(null);
  const [policy, setPolicy] = useState<Policy | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let stale = false;
    api
      .policy(alpha ?? undefined)
      .then((p) => !stale && setPolicy(p))
      .catch((e: Error) => !stale && setError(e.message));
    return () => {
      stale = true;
    };
  }, [alpha]);

  if (error) return <p className="notice bad" role="alert">{error}</p>;
  if (!policy) return <main className="policy"><p className="muted">Loading…</p></main>;
  const certified = policy.threshold !== null;

  return (
    <main className="policy">
      <section>
        <h1>How much error is acceptable?</h1>
        <p>
          Pick the largest share of automatically posted receipts that may contain a wrong amount.
          Vouch finds the lowest score it can certify at that level, with{" "}
          {pct(1 - policy.delta)} confidence, from {policy.calibration_documents} receipts with
          known answers.
        </p>
        <label className="slider">
          <span>Acceptable error</span>
          <input
            type="range" min="0.01" max="0.2" step="0.01"
            value={alpha ?? policy.alpha}
            onChange={(e) => setAlpha(Number(e.target.value))}
          />
          <output>{pct(alpha ?? policy.alpha)}</output>
        </label>
        <dl className="tiles">
          <div>
            <dt>Posted without review, on calibration receipts</dt>
            <dd>{pct(policy.coverage)}</dd>
          </div>
          <div>
            <dt>Errors among those, on calibration receipts</dt>
            <dd>{certified ? pct(policy.calibration_risk, 1) : "–"}</dd>
          </div>
          <div>
            <dt>Score needed</dt>
            <dd>{policy.threshold?.toFixed(3) ?? "–"}</dd>
          </div>
        </dl>
        {!certified && (
          <p className="notice warn">
            Too few calibration receipts support this level, so everything would go to review.
          </p>
        )}
        {certified && policy.alpha < 0.095 && (
          <p className="notice warn">
            Experimental: with this many calibration receipts, limits under 10% were unreliable in
            testing. The threshold often could not be reproduced on other receipts.
          </p>
        )}
        <p className="muted">
          This page explores the trade-off. The running service uses {pct(policy.deployed_alpha)}.
        </p>
      </section>

      <section>
        <h2>What happens to each calibration receipt</h2>
        <Receipts policy={policy} />
      </section>

      <section>
        <h2>Error rate as more receipts are posted</h2>
        <Curve policy={policy} />
      </section>

      <section>
        <h2>Drift monitor</h2>
        {!drift ? (
          <p className="muted">Unavailable.</p>
        ) : !drift.ready ? (
          <p>
            Waiting for {drift.needed} receipts before comparing them with the calibration set.{" "}
            {drift.window} so far.
          </p>
        ) : (
          <>
            <p>
              {drift.alarm
                ? "! Recent receipts differ from the calibration set. Recalibrate before posting."
                : "✓ Recent receipts look like the calibration set."}
            </p>
            <ul className="distances">
              {Object.entries(drift.distances).map(([k, v]) => (
                <li key={k}>
                  <span>{DRIFT[k] ?? k}</span>
                  <span className="track">
                    <i className={v > drift.alarm_level ? "over" : ""} style={{ width: pct(v, 1) }} />
                    <i className="mark" style={{ left: pct(drift.alarm_level, 1) }} />
                  </span>
                  <span>{v.toFixed(2)}</span>
                </li>
              ))}
            </ul>
            <p className="muted">
              Difference between the last {drift.window} receipts and the calibration set, from 0
              (identical) to 1. Posting pauses past the mark at {drift.alarm_level.toFixed(2)}.
            </p>
          </>
        )}
      </section>
    </main>
  );
}

/** One square per receipt, safest first, so the slider's effect can be counted. */
function Receipts({ policy }: { policy: Policy }) {
  const posted = policy.threshold === null ? 0 : Math.round(policy.coverage * policy.curve.length);
  const count = (from: number, to: number, wrong: boolean) =>
    policy.curve.slice(from, to).filter((p) => p.wrong === wrong).length;
  const n = policy.curve.length;
  const slipped = count(0, posted, true), caught = count(posted, n, true);
  return (
    <div className="chart">
      <div className="squares" role="img" aria-label={`${posted} posted, of which ${slipped} wrong; ${n - posted} sent to review, of which ${caught} wrong`}>
        {policy.curve.map((p, i) => (
          <i
            key={i}
            className={`${i < posted ? "posted" : "held"} ${p.wrong ? "wrong" : ""}`}
            title={`Score ${p.threshold.toFixed(3)}, ${p.wrong ? "read wrongly" : "read correctly"}`}
          />
        ))}
      </div>
      <ul className="legend">
        <li><i className="posted" />{posted - slipped} posted, correct</li>
        <li><i className="posted wrong" />{slipped} posted, wrong</li>
        <li><i className="held wrong" />{caught} errors sent to review</li>
        <li><i className="held" />{n - posted - caught} correct, reviewed anyway</li>
      </ul>
    </div>
  );
}

function Curve({ policy }: { policy: Policy }) {
  const ref = useRef<SVGSVGElement>(null);
  const [hover, setHover] = useState<CurvePoint | null>(null);
  const top = Math.max(0.1, Math.ceil(Math.max(...policy.curve.map((p) => p.risk), policy.alpha) * 10) / 10);
  const x = (c: number) => L + c * (W - L - R);
  const y = (r: number) => H - B - (r / top) * (H - T - B);
  const line = policy.curve.map((p, i) => `${i ? "L" : "M"}${x(p.coverage)},${y(p.risk)}`).join("");
  const ticks = [0, 0.25, 0.5, 0.75, 1];

  function move(clientX: number) {
    const box = ref.current!.getBoundingClientRect();
    const c = (((clientX - box.left) / box.width) * W - L) / (W - L - R);
    const i = Math.min(policy.curve.length - 1, Math.max(0, Math.round(c * policy.curve.length) - 1));
    setHover(policy.curve[i] ?? null);
  }

  return (
    <div className="chart">
      <svg
        ref={ref} viewBox={`0 0 ${W} ${H}`} role="img"
        aria-label="Observed error rate against share of receipts posted, on calibration receipts"
        onPointerMove={(e) => move(e.clientX)} onPointerLeave={() => setHover(null)}
      >
        <rect x={L} y={T} width={W - L - R} height={H - T - B} fill="transparent" />
        {ticks.map((t) => (
          <g key={t}>
            <line className="grid" x1={L} x2={W - R} y1={y(t * top)} y2={y(t * top)} />
            <text x={L - 8} y={y(t * top) + 4} textAnchor="end">{pct(t * top, 1)}</text>
            <text x={x(t)} y={H - B + 18} textAnchor="middle">{pct(t)}</text>
          </g>
        ))}
        <text x={(L + W - R) / 2} y={H - 4} textAnchor="middle">Share of receipts posted</text>
        <line className="limit" x1={L} x2={W - R} y1={y(policy.alpha)} y2={y(policy.alpha)} />
        <text x={L + 6} y={y(policy.alpha) - 6}>Acceptable error {pct(policy.alpha)}</text>
        <path className="line" d={line} />
        <text x={x(1) - 10} y={y(policy.curve.at(-1)?.risk ?? 0) - 8} textAnchor="end">
          Post everything: {pct(policy.curve.at(-1)?.risk ?? 0)} wrong
        </text>
        {policy.threshold !== null && (
          <circle className="point" cx={x(policy.coverage)} cy={y(policy.calibration_risk)} r="6" />
        )}
        {hover && (
          <>
            <line className="cross" x1={x(hover.coverage)} x2={x(hover.coverage)} y1={T} y2={H - B} />
            <circle className="point" cx={x(hover.coverage)} cy={y(hover.risk)} r="4" />
          </>
        )}
      </svg>
      <p className="readout">
        {hover
          ? `Posting ${pct(hover.coverage)}: ${pct(hover.risk, 1)} wrong, score ${hover.threshold.toFixed(3)}`
          : policy.threshold !== null
            ? `Certified point: ${pct(policy.coverage)} posted, ${pct(policy.calibration_risk, 1)} wrong`
            : "No certified point at this level"}
      </p>
    </div>
  );
}
