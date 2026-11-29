// app/components/Ablation.tsx
import ablation from "@/data/ablation.json";
import { DS, ci, fx, signed } from "@/lib/format";

const LABEL = { scifact: "SciFact", nfcorpus: "NFCorpus" } as const;
const GAP_LABEL: Record<string, string> = {
  not_shown: "not shown",
  supported: "supported",
  not_supported: "not supported",
};
const LONG = new Set(["qf_long", "df_long"]);
type Cmp = { d_ndcg10: number; ndcg10_ci: number[] };

export default function Ablation() {
  const D = ablation.datasets;
  const sci = D.scifact;
  // "both dropped" only if both long arms' CIs vs their own Phase 4 versions sit below 0 on SciFact
  const bothDrop = sci.df_long_vs_p4.ndcg10_ci[1] < 0 && sci.qf_long_vs_p4.ndcg10_ci[1] < 0;
  const qfFlag = sci.qf_long_vs_orig.drop_flag;
  const gapLabel = (l: string | null) => (l ? (GAP_LABEL[l] ?? l) : "");

  const rows: { k: string; label: string; get: (ds: keyof typeof D) => Cmp; primary?: boolean }[] = [
    { k: "p4", label: "Doc-first − query-first, Phase 4 (order gate)", get: (ds) => D[ds].gate_p4 },
    { k: "long", label: "Doc-first − query-first, long docs", get: (ds) => D[ds].gate_long },
    { k: "gap", label: "Gap change (pre-registered primary)", get: (ds) => D[ds].gap_change, primary: true },
    { k: "df", label: "Doc-first: long docs − Phase 4", get: (ds) => D[ds].df_long_vs_p4 },
    { k: "qf", label: "Query-first: long docs − Phase 4", get: (ds) => D[ds].qf_long_vs_p4 },
  ];

  return (
    <>
      <h3 id="retrain">Length-matched retrain (ablation)</h3>
      <div className="row">
        <div>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>System</th>
                  {DS.map((ds) => (
                    <th key={ds} className="r">
                      {LABEL[ds]} nDCG@10 / MRR@10
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {ablation.systems.map((s) => (
                  <tr key={s.id} className={LONG.has(s.id) ? "hl" : undefined}>
                    <td>
                      {s.label}
                      <div className="sub">{s.note}</div>
                    </td>
                    {DS.map((ds) => {
                      const m = D[ds].systems[s.id as keyof (typeof D)[typeof ds]["systems"]];
                      return (
                        <td key={ds} className="r num">
                          {fx(m.ndcg10)} / {fx(m.mrr10)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Paired difference, nDCG@10</th>
                  {DS.map((ds) => (
                    <th key={ds} className="r">
                      {LABEL[ds]} Δ [95% CI]
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.k} className={r.primary ? "hl" : undefined}>
                    <td>{r.label}</td>
                    {DS.map((ds) => {
                      const c = r.get(ds);
                      return (
                        <td key={ds} className="r">
                          <span className="num">
                            {signed(c.d_ndcg10)} <span className="dim">{ci(c.ndcg10_ci)}</span>
                          </span>
                          {r.primary && <div className="sub">{gapLabel(D[ds].gap_change.label)}</div>}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="dim small">
            The Phase 4 row is recomputed with the same 10,000-resample bootstrap as the long-doc rows, so its CI
            differs slightly from Table 1&apos;s, which comes from the original evaluation run (1,000 resamples).
          </p>
          </div>
        </div>
        <aside className="note">
          <b>Why.</b> The training passages are short; BEIR documents fill the 256-token window. If that mismatch costs
          doc-first more than query-first, it could explain the SciFact miss. Both arms were retrained identically on MS
          MARCO documents (first 256 tokens), one attempt each, with the rules committed first.
          <br />
          <br />
          <b>Result.</b> Gap change on SciFact: {signed(sci.gap_change.d_ndcg10)} {ci(sci.gap_change.ndcg10_ci)},{" "}
          {gapLabel(sci.gap_change.label)}. The doc-first gap went from {signed(sci.gate_p4.d_ndcg10)} to{" "}
          {signed(sci.gate_long.d_ndcg10)}
          {bothDrop ? (
            <>
              , but only because both arms got worse (doc-first {signed(sci.df_long_vs_p4.d_ndcg10)}, query-first{" "}
              {signed(sci.qf_long_vs_p4.d_ndcg10)} against their Phase 4 versions).
            </>
          ) : (
            "."
          )}
          {qfFlag && <> The long-doc query-first arm also trips the pre-registered drop flag against the original model.</>}{" "}
          The new data changed more than length (harder negatives, web pages instead of passages, a label filter), so
          the cause stays open. The Phase 4 LoRA remains the model for every other result.
        </aside>
      </div>
    </>
  );
}