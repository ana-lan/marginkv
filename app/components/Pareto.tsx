// app/components/Pareto.tsx
"use client";

import { useState } from "react";
import {
  CartesianGrid,
  ErrorBar,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import pareto from "@/data/pareto.json";
import { DS, type Ds, ci, fx, pct, signed, times } from "@/lib/format";
import { useCssVars } from "@/lib/useCssVars";

const ONE_POINT = 0.01; // plan definition: "within 1 point" = within 0.01 nDCG@10
const VIEW_BOTTOM = -0.035; // default y view, same as the README figure
const DODGE = 0.625; // MiB: pruning methods at one retention are spread ±DODGE so their CIs don't stack
const VARS = ["ink", "muted", "rule", "accent", "warn", "bad", "surface"] as const;
const LABEL: Record<Ds, string> = { scifact: "SciFact", nfcorpus: "NFCorpus" };
const VERDICT_VAR = {
  baseline: "ink",
  no_measurable_loss: "accent",
  within_1_point: "warn",
  loss: "bad",
} as const;
type Verdict = keyof typeof VERDICT_VAR;
type Kind = "quant" | "prune" | "combined";
type View = "default" | "one" | "all";

const VLABEL = pareto.verdict_labels as Record<Verdict, string>;
const KINDS = pareto.kinds as { id: Kind; label: string }[];
const METHOD_IDX: Record<string, number> = Object.fromEntries(pareto.prune_methods.map((m, i) => [m.id, i]));
const N_METHODS = pareto.prune_methods.length;
const FRONTIER = pareto.frontier as Record<string, { label: string; n_smaller: number; vacuous: boolean }>;
type Named = { a: string; b: string; d_ndcg10: number; ndcg10_ci: number[] };
const NAMED = pareto.named as unknown as Record<Ds, Record<string, Named>>;
const VIEWS: { id: View; label: string }[] = [
  { id: "default", label: "Default view" },
  { id: "one", label: "±1 point" },
  { id: "all", label: "All points" },
];

type Base = {
  id: string;
  kind: Kind;
  label: string;
  note: string;
  diagnostic: boolean;
  headline: boolean;
  retention: number | null;
  verdict: Verdict;
  frontier: boolean;
  mib: number; // real packed size
  x: number; // plotted x (pruning dodged)
  d: number;
  lo: number;
  hi: number;
  ndcg10: number;
  mrr10: number;
  d_mrr10: number;
  ratio: number;
};
type Row = Base & { y: number; err: [number, number]; off: boolean };

function baseRows(ds: Ds): Base[] {
  const base = pareto.baseline[ds];
  return pareto.points.map((p) => {
    const r = p.by_ds[ds];
    const [lo, hi] = r.ndcg10_ci;
    const kind = p.kind as Kind;
    const dodge =
      kind === "prune" ? DODGE * ((2 * METHOD_IDX[p.method ?? ""]) / (N_METHODS - 1) - 1) : 0;
    return {
      id: p.id,
      kind,
      label: p.label,
      note: p.note,
      diagnostic: p.diagnostic,
      headline: p.headline,
      retention: p.retention ?? null,
      verdict: r.verdict as Verdict,
      frontier: r.point_frontier,
      mib: r.mib_per_doc,
      x: r.mib_per_doc + dodge,
      d: r.d_ndcg10,
      lo,
      hi,
      // Exact: the mean of paired differences equals the difference of means.
      ndcg10: base.ndcg10 + r.d_ndcg10,
      mrr10: base.mrr10 + r.d_mrr10,
      d_mrr10: r.d_mrr10,
      ratio: r.ratio_vs_bf16,
    };
  });
}

// Points below the view are drawn as edge triangles (never dropped).
function applyView(rows: Base[], bottom: number): Row[] {
  return rows.map((r) => {
    const off = r.d < bottom;
    return { ...r, off, y: off ? bottom : r.d, err: off ? [0, 0] : [r.d - r.lo, r.hi - r.d] };
  });
}

// Round axis: smallest step giving at most maxTicks ticks. The epsilon stops float error
// (e.g. floor(-0.035 / 0.005) = -8) from widening the view by one step.
function niceAxis(lo: number, hi: number, maxTicks = 7) {
  const steps = [0.001, 0.002, 0.0025, 0.005, 0.01, 0.02, 0.025, 0.05, 0.1];
  for (const s of steps) {
    const a = Math.floor(lo / s + 1e-9) * s;
    const b = Math.ceil(hi / s - 1e-9) * s;
    const n = Math.round((b - a) / s) + 1;
    if (n <= maxTicks) {
      const ticks = Array.from({ length: n }, (_, i) => +(a + i * s).toFixed(6));
      const decimals = String(s).split(".")[1]?.length ?? 0;
      return { domain: [ticks[0], ticks[n - 1]] as [number, number], ticks, decimals };
    }
  }
  return { domain: [lo, hi] as [number, number], ticks: undefined, decimals: 3 };
}

function Mark({ kind, x, y, s, fill, stroke }: { kind: Kind; x: number; y: number; s: number; fill: string; stroke: string }) {
  if (kind === "prune") {
    return <rect x={x - s * 0.9} y={y - s * 0.9} width={s * 1.8} height={s * 1.8} fill={fill} stroke={stroke} strokeWidth={1.3} />;
  }
  if (kind === "combined") {
    const t = s * 1.4;
    return <polygon points={`${x},${y - t} ${x + t},${y} ${x},${y + t} ${x - t},${y}`} fill={fill} stroke={stroke} strokeWidth={1.3} />;
  }
  return <circle cx={x} cy={y} r={s} fill={fill} stroke={stroke} strokeWidth={1.3} />;
}

function Key({ kind, fill, stroke }: { kind: Kind; fill: string; stroke: string }) {
  return (
    <svg width="14" height="14" aria-hidden="true" style={{ verticalAlign: "-2px" }}>
      <Mark kind={kind} x={7} y={7} s={4} fill={fill} stroke={stroke} />
    </svg>
  );
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
function Tip({ active, payload }: any) {
  if (!active || !payload?.length) return null;
  const r: Row = payload[0].payload;
  const base = r.verdict === "baseline";
  return (
    <div className="tip">
      <div className="tip-h">{r.label}</div>
      <div className="dim">{r.note}</div>
      <table>
        <tbody>
          <tr><td>nDCG@10</td><td className="num">{fx(r.ndcg10)}</td></tr>
          {!base && (
            <tr><td>Δ vs BF16</td><td className="num">{signed(r.d)} {ci([r.lo, r.hi])}</td></tr>
          )}
          <tr>
            <td>MRR@10</td>
            <td className="num">
              {fx(r.mrr10)}
              {!base && ` (${signed(r.d_mrr10)})`}
            </td>
          </tr>
          <tr><td>Packed size</td><td className="num">{r.mib.toFixed(2)} MiB/doc</td></tr>
          {!base && (
            <tr><td>vs BF16</td><td className="num">{times(r.ratio)} smaller</td></tr>
          )}
          <tr><td>Verdict</td><td><span className={`pill v-${r.verdict}`}>{VLABEL[r.verdict]}</span></td></tr>
        </tbody>
      </table>
      {r.off && <div className="dim small">Below this view, drawn at the bottom edge.</div>}
      {r.frontier && <div className="dim small">On the point-estimate frontier (descriptive).</div>}
    </div>
  );
}

export default function Pareto() {
  const [ds, setDs] = useState<Ds>("scifact");
  const [view, setView] = useState<View>("default");
  const [kinds, setKinds] = useState<Kind[]>(KINDS.map((k) => k.id));
  const c = useCssVars(VARS);
  const margin = pareto.margin[ds];

  const all = baseRows(ds);
  const by: Record<string, Base> = Object.fromEntries(all.map((r) => [r.id, r]));
  const shown = all.filter((r) => kinds.includes(r.kind));
  const rawTop = Math.max(margin, ...shown.map((r) => r.hi)) + 0.001;
  const axis =
    view === "all"
      ? niceAxis(Math.min(...shown.map((r) => r.lo)) - 0.002, rawTop)
      : view === "one"
        ? niceAxis(-ONE_POINT - 0.002, rawTop)
        : niceAxis(VIEW_BOTTOM, rawTop, 10);
  const rows = applyView(shown, axis.domain[0]);
  const below = rows.filter((r) => r.off);
  const lowest = below.length ? below.reduce((a, b) => (b.d < a.d ? b : a)) : null;
  const xMax = Math.ceil((Math.max(...all.map((r) => r.mib)) + DODGE) / 5) * 5;

  const toggle = (k: Kind) =>
    setKinds((ks) => (ks.includes(k) ? (ks.length > 1 ? ks.filter((x) => x !== k) : ks) : [...ks, k]));

  // Margin-note facts, all computed from the data.
  const kivi = by["q:int4_kivi"];
  const u75 = by["p:uniform_r75"];
  const head = all.find((r) => r.headline)!;
  const r25 = (rs: Base[]) => rs.filter((r) => r.kind === "prune" && !r.diagnostic && r.retention === 0.25);
  const bitsWin = DS.every((d) => {
    const rs = baseRows(d);
    const k = rs.find((r) => r.id === "q:int4_kivi")!;
    return r25(rs).every((r) => k.d > r.d);
  });
  const best25 = r25(all).reduce((a, b) => (b.d > a.d ? b : a));
  const nm = NAMED[ds]["r75_int4_vs_uniform_r25"];
  const fr = FRONTIER[head.id];

  return (
    <section id="pareto">
      <h2>Storage vs. quality</h2>
      <div className="row">
        <div>
          <p>
            Each document&apos;s KV cache is stored once and reused for every query, so its size on disk is the cost.
            Each point is one way to store it: quantized, pruned to a share of its tokens, or both. Packed size per
            document (real files: codes, scales, headers) against the change in nDCG@10 relative to the uncompressed
            BF16 cache, with a 95% paired bootstrap CI.
          </p>

          <div className="controls">
            <div className="seg" role="group" aria-label="Dataset">
              {DS.map((d) => (
                <button key={d} type="button" aria-pressed={d === ds} onClick={() => setDs(d)}>
                  {LABEL[d]}
                </button>
              ))}
            </div>
            <div className="seg" role="group" aria-label="Show">
              {KINDS.map((k) => (
                <button key={k.id} type="button" aria-pressed={kinds.includes(k.id)} onClick={() => toggle(k.id)}>
                  {k.label}
                </button>
              ))}
            </div>
            <div className="seg" role="group" aria-label="View">
              {VIEWS.map((v) => (
                <button key={v.id} type="button" aria-pressed={v.id === view} onClick={() => setView(v.id)}>
                  {v.label}
                </button>
              ))}
            </div>
          </div>

          <div className="chart" role="img" aria-label={`nDCG@10 change vs packed size, ${LABEL[ds]}`}>
            {c ? (
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 12, right: 16, bottom: 28, left: 8 }}>
                  <CartesianGrid stroke={c.rule} strokeDasharray="2 4" />
                  <XAxis
                    type="number"
                    dataKey="x"
                    domain={[0, xMax]}
                    tick={{ fill: c.muted, fontSize: 12 }}
                    stroke={c.rule}
                    label={{ value: "Packed MiB per document", position: "insideBottom", offset: -16, fill: c.muted, fontSize: 12 }}
                  />
                  <YAxis
                    type="number"
                    dataKey="y"
                    domain={axis.domain}
                    ticks={axis.ticks}
                    allowDataOverflow
                    tickFormatter={(v: number) => (Math.abs(v) < 1e-9 ? "0" : signed(v, axis.decimals))}
                    tick={{ fill: c.muted, fontSize: 12 }}
                    stroke={c.rule}
                    width={64}
                  />
                  <ReferenceArea y1={-margin} y2={margin} fill={c.accent} fillOpacity={0.14} stroke="none" />
                  <ReferenceLine y={0} stroke={c.muted} />
                  <ReferenceLine
                    y={-ONE_POINT}
                    stroke={c.warn}
                    strokeDasharray="5 4"
                    label={{ value: "−1 point", position: "insideBottomRight", fill: c.warn, fontSize: 12 }}
                  />
                  <Tooltip content={<Tip />} cursor={{ stroke: c.rule }} />
                  <Scatter
                    data={rows}
                    isAnimationActive={false}
                    // eslint-disable-next-line @typescript-eslint/no-explicit-any
                    shape={(p: any) => {
                      const r: Row = p.payload;
                      const col = c[VERDICT_VAR[r.verdict]];
                      if (r.off) {
                        return (
                          <polygon
                            points={`${p.cx - 6},${p.cy - 10} ${p.cx + 6},${p.cy - 10} ${p.cx},${p.cy}`}
                            fill={col}
                            stroke={c.surface}
                            strokeWidth={1}
                          />
                        );
                      }
                      return (
                        <g>
                          {r.frontier && <circle cx={p.cx} cy={p.cy} r={10} fill="none" stroke={col} strokeWidth={1.2} />}
                          <Mark
                            kind={r.kind}
                            x={p.cx}
                            y={p.cy}
                            s={r.headline ? 6 : 5}
                            fill={r.diagnostic ? c.surface : col}
                            stroke={r.diagnostic ? col : c.surface}
                          />
                        </g>
                      );
                    }}
                  >
                    <ErrorBar dataKey="err" direction="y" width={4} stroke={c.muted} strokeWidth={1} />
                  </Scatter>
                </ScatterChart>
              </ResponsiveContainer>
            ) : null}
          </div>

          <div className="legend">
            {(Object.keys(VERDICT_VAR) as Verdict[]).map((v) => (
              <span key={v}>
                <i className={`dot v-${v}`} /> {VLABEL[v]}
              </span>
            ))}
            <span>
              <i className="band" /> ±{margin} margin
            </span>
          </div>
          {c && (
            <div className="legend">
              {KINDS.map((k) => (
                <span key={k.id}>
                  <Key kind={k.id} fill={c.muted} stroke={c.muted} /> {k.label}
                </span>
              ))}
              <span>
                <Key kind="prune" fill={c.surface} stroke={c.muted} /> diagnostic (H2O-style)
              </span>
              <span className="dim">ringed: on the point-estimate frontier</span>
            </div>
          )}
          {lowest && (
            <p className="dim small">
              {below.length} point{below.length > 1 ? "s" : ""} below this view, drawn as triangles at the edge
              (lowest: {lowest.label}, {signed(lowest.d)}). Use &quot;All points&quot; to see them.
            </p>
          )}
        </div>

        <aside className="note">
          <b>Verdicts</b> (pre-registered): <i>no measurable loss</i> if the CI sits inside ±{margin};{" "}
          <i>within 1 point</i> if Δ ≥ −{ONE_POINT}; otherwise <i>loss</i>.
          <br />
          <br />
          {bitsWin && (
            <>
              <b>Bits before tokens.</b> On both datasets INT4 KIVI ({kivi.mib.toFixed(2)} MiB) loses less than
              every 25% pruning setting (about {best25.mib.toFixed(2)} MiB); the best of those on {LABEL[ds]} is{" "}
              {best25.label}, {signed(best25.d)}.{" "}
            </>
          )}
          {kivi.verdict !== "loss" && u75.verdict !== "loss" && (
            <>
              Neither INT4 KIVI ({signed(kivi.d)}) nor {u75.label.toLowerCase()} pruning ({signed(u75.d)}) is a loss
              on {LABEL[ds]}, and INT4 is {pct(kivi.mib / u75.mib, 0)} of its size.
            </>
          )}
          <br />
          <br />
          <b>Both together.</b> {head.label} stores {head.mib.toFixed(2)} MiB/doc ({times(head.ratio)} smaller),{" "}
          {signed(head.d)} {ci([head.lo, head.hi])}, {VLABEL[head.verdict].toLowerCase()}.
          {nm && (
            <>
              {" "}
              {by[nm.b].label} minus {by[nm.a].label} ({by[nm.a].mib.toFixed(2)} MiB): {signed(nm.d_ndcg10)}{" "}
              {ci(nm.ndcg10_ci)}.
            </>
          )}
          {fr?.vacuous && (
            <> No single method reaches this size, so &quot;smallest within one point&quot; holds only among the settings measured.</>
          )}
        </aside>
      </div>

      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Setting</th>
              <th className="r">MiB/doc</th>
              <th className="r">vs BF16</th>
              {DS.map((d) => (
                <th key={d} className="r">
                  {LABEL[d]} Δ nDCG@10 [95% CI]
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {KINDS.filter((k) => kinds.includes(k.id)).flatMap((k) => [
              <tr key={`h-${k.id}`}>
                <td colSpan={3 + DS.length} className="sub">
                  <b>{k.label}</b>
                </td>
              </tr>,
              ...pareto.points
                .filter((p) => p.kind === k.id)
                .map((p) => (
                  <tr key={p.id} className={p.headline ? "hl" : undefined}>
                    <td>
                      {p.label}
                      <div className="sub">{p.note}</div>
                    </td>
                    <td className="r num">{p.by_ds.scifact.mib_per_doc.toFixed(2)}</td>
                    <td className="r num">{times(p.by_ds.scifact.ratio_vs_bf16)}</td>
                    {DS.map((d) => {
                      const r = p.by_ds[d];
                      return (
                        <td key={d} className="r">
                          {r.verdict === "baseline" ? (
                            <span className="num">{fx(pareto.baseline[d].ndcg10)}</span>
                          ) : (
                            <>
                              <span className="num">
                                {signed(r.d_ndcg10)} <span className="dim">{ci(r.ndcg10_ci)}</span>
                              </span>
                              <div>
                                <span className={`pill v-${r.verdict}`}>{VLABEL[r.verdict as Verdict]}</span>
                              </div>
                            </>
                          )}
                        </td>
                      );
                    })}
                  </tr>
                )),
            ])}
          </tbody>
        </table>
      </div>
      <p className="dim small">
        MiB/doc and ratios are SciFact means (NFCorpus agrees closely). BF16 row shows absolute nDCG@10. Pruning points
        on the chart are spread ±{DODGE} MiB around their real size so the methods at one retention don&apos;t overlap;
        the tooltip and table show the real size. Pruned tokens are removed from the stored cache; the shared system and
        instruction prefix is stored once per corpus and never pruned.
      </p>
    </section>
  );
}