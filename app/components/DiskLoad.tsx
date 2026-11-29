// app/components/DiskLoad.tsx
import disk from "@/data/disk.json";
import { pct, times } from "@/lib/format";

type Arm = (typeof disk.arms)[number];
type Stage = "read" | "parse" | "h2d" | "decode";
const STAGES = disk.stages as Stage[];
const STAGE_LABEL: Record<Stage, string> = {
  read: "read file",
  parse: "parse",
  h2d: "copy to GPU",
  decode: "decode",
};
const ms = (x: number) => x.toFixed(1);
const stackTotal = (a: Arm) => STAGES.reduce((s, k) => s + a.stage_mean[k], 0);

export default function DiskLoad() {
  const rec = disk.recompute.p50;
  const arms = disk.arms;
  const max = Math.ceil(Math.max(rec, ...arms.map((a) => Math.max(a.cold_p50, stackTotal(a)))) / 10) * 10;
  const at = (x: number) => `${((100 * x) / max).toFixed(2)}%`;
  const ticks = Array.from({ length: max / 10 + 1 }, (_, i) => i * 10);

  // Margin-note facts, all computed from the data.
  const byId = (id: string) => arms.find((a) => a.id === id)!;
  const bf16 = byId("bf16");
  const fp8 = byId("fp8_tensor");
  const kivi = byId("int4_kivi");
  const comp = arms.filter((a) => a.id !== "bf16");
  const allFaster = comp.every((a) => a.cold_over_recompute_p50 < 1);
  const rmin = Math.min(...comp.map((a) => a.cold_over_recompute_p50));
  const rmax = Math.max(...comp.map((a) => a.cold_over_recompute_p50));
  const smallest = arms.reduce((a, b) => (b.mib_per_doc < a.mib_per_doc ? b : a));
  const fastest = arms.reduce((a, b) => (b.cold_p50 < a.cold_p50 ? b : a));
  const allExact = arms.every(
    (a) =>
      a.checks.cpu_checked === a.n &&
      a.checks.cpu_exact === a.checks.cpu_checked &&
      a.checks.device_checked === a.n &&
      a.checks.device_exact === a.checks.device_checked,
  );
  const maxRes = Math.max(...arms.map((a) => a.resident_before_max ?? 1));

  return (
    <section id="disk">
      <h2>Disk: loading a stored cache vs recomputing it</h2>
      <div className="row">
        <div>
          <p>
            A KV store only pays off if reading a document&apos;s cache back is cheaper than computing it again. Each bar
            is a cold load from disk (page cache evicted first) on {disk.gpu}, over {disk.n_docs?.toLocaleString("en-US")}{" "}
            documents, split into its stages. The dashed line is recomputing the same document&apos;s KV with a forward
            pass.
          </p>

          <div className="dk">
            {arms.map((a) => (
              <div key={a.id} className={`dk-row${a.id === fastest.id || a.id === smallest.id ? " dk-hl" : ""}`}>
                <div className="dk-l">
                  {a.label}
                  <div className="sub">{a.mib_per_doc.toFixed(2)} MiB/doc</div>
                </div>
                <div className="dk-track">
                  <div className="dk-stack" style={{ width: at(stackTotal(a)) }}>
                    {STAGES.map((s) => (
                      <div
                        key={s}
                        className={`dk-seg dk-s-${s}`}
                        style={{ width: `${((100 * a.stage_mean[s]) / stackTotal(a)).toFixed(2)}%` }}
                        title={`${STAGE_LABEL[s]}: ${ms(a.stage_mean[s])} ms (mean)`}
                      />
                    ))}
                  </div>
                  <div className="dk-tick" style={{ left: at(a.cold_p50) }} title={`p50 ${ms(a.cold_p50)} ms`} />
                  <div className="dk-rec" style={{ left: at(rec) }} />
                </div>
                <div className="dk-v num">
                  p50 {ms(a.cold_p50)} ms · <b>{times(a.cold_over_recompute_p50)}</b>
                </div>
              </div>
            ))}
            <div className="dk-row dk-axis-row">
              <div />
              <div className="dk-axis">
                {ticks.map((t) => (
                  <span key={t} style={{ left: at(t) }}>
                    {t}
                  </span>
                ))}
              </div>
              <div className="dk-v dim small">ms; ratio vs recompute</div>
            </div>
          </div>

          <div className="dk-key">
            {STAGES.map((s) => (
              <span key={s}>
                <i className={`dk-s-${s}`} /> {STAGE_LABEL[s]} (mean)
              </span>
            ))}
            <span>
              <i className="dk-key-tick" /> p50 total
            </span>
            <span>
              <i className="dk-key-rec" /> recompute p50 ({ms(rec)} ms)
            </span>
          </div>
        </div>

        <aside className="note">
          <b>Recompute</b> is one forward pass over the document (batch 1, same GPU): p50 {ms(rec)} ms, mean{" "}
          {ms(disk.recompute.mean)} ms.{" "}
          {bf16.cold_over_recompute_p50 > 1 && (
            <>Uncompressed BF16 loads slower than that ({times(bf16.cold_over_recompute_p50)}). </>
          )}
          {allFaster && (
            <>
              Every compressed format loads faster ({times(rmin)} to {times(rmax)} of recompute).
            </>
          )}
          <br />
          <br />
          <b>Copy-bound loader.</b> BF16&apos;s cold load is mostly CPU copies: read {ms(bf16.stage_mean.read)} + parse{" "}
          {ms(bf16.stage_mean.parse)} ms (means) against {ms(bf16.stage_mean.h2d)} ms to the GPU. Halving the bytes (FP8)
          cuts the p50 {times(bf16.cold_p50 / fp8.cold_p50, 1)}.
          {kivi.cold_p50 > fp8.cold_p50 && (
            <>
              {" "}
              INT4 KIVI reads less than FP8 ({ms(kivi.stage_mean.read)} vs {ms(fp8.stage_mean.read)} ms, means) but its
              unfused dequant costs {ms(kivi.stage_mean.decode)} ms, so it loads slower (p50 {ms(kivi.cold_p50)} vs{" "}
              {ms(fp8.cold_p50)} ms).
            </>
          )}
          {smallest.id !== fastest.id && (
            <>
              <br />
              <br />
              <b>Best to store ≠ best to load</b> (highlighted). Smallest: {smallest.label} ({smallest.mib_per_doc.toFixed(2)} MiB).
              Fastest: {fastest.label} ({ms(fastest.cold_p50)} ms).
            </>
          )}
          {allExact && maxRes <= 0.01 && (
            <>
              <br />
              <br />
              Cold reads were evicted with fadvise and confirmed uncached with mincore (max residency {pct(maxRes, 1)});
              every file decoded bit-exact on CPU and GPU.
            </>
          )}
        </aside>
      </div>

      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Format</th>
              <th className="r">MiB/doc</th>
              <th className="r">Cold p50 (p95) ms</th>
              <th className="r">Warm p50 ms</th>
              <th className="r">Read / decode ms (p50)</th>
              <th className="r">Cold MB/s p50</th>
              <th className="r">Cold / recompute</th>
            </tr>
          </thead>
          <tbody>
            {arms.map((a) => (
              <tr key={a.id}>
                <td>
                  {a.label}
                  <div className="sub">{a.note}</div>
                </td>
                <td className="r num">{a.mib_per_doc.toFixed(2)}</td>
                <td className="r num">
                  {ms(a.cold_p50)} ({ms(a.cold_p95)})
                </td>
                <td className="r num">{ms(a.warm_p50)}</td>
                <td className="r num">
                  {ms(a.stage_p50.read)} / {ms(a.stage_p50.decode)}
                </td>
                <td className="r num">{a.cold_mb_per_s_p50.toFixed(0)}</td>
                <td className="r num">{times(a.cold_over_recompute_p50)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="dim small">
        Sizes are the means of the benchmarked documents. One rented GPU&apos;s container disk and our own Python loader
        (two CPU copies per file, unfused INT4 dequant); a zero-copy or GPU-direct loader would change the absolute
        numbers and possibly the INT4 vs FP8 order. Recompute was measured for this 0.6B model at about 300 tokens.
      </p>
    </section>
  );
}