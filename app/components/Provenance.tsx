// app/components/Provenance.tsx
import ablation from "@/data/ablation.json";
import disk from "@/data/disk.json";
import overview from "@/data/overview.json";
import pareto from "@/data/pareto.json";
import quant from "@/data/quant.json";
import storage from "@/data/storage.json";
import trace3 from "@/data/trace3.json";
import { REPO, short } from "@/lib/format";

export default function Provenance() {
  const all = [overview, quant, pareto, storage, disk, trace3, ablation];
  const p = overview.provenance;
  const commits = new Set(all.map((d) => d.provenance.export_git_commit));
  const dirty = all.some((d) => d.provenance.export_git_dirty);
  const seen = new Map<string, { path: string; sha256: string }>();
  for (const d of all) for (const s of d.provenance.sources) seen.set(s.path, s);
  const commit = p.export_git_commit;

  return (
    <footer className="foot">
      <p>
        Every number on this page is read from committed results files by{" "}
        <a href={`${REPO}/blob/${commit}/scripts/14_export_app_data.py`}>scripts/14_export_app_data.py</a>{" "}
        (exported at commit <span className="num">{short(commit)}</span>
        {commits.size > 1 ? ", plus other exports" : ""}
        {dirty ? ", with uncommitted changes" : ""}). No numbers are typed by hand.
      </p>
      <ul>
        {[...seen.values()].map((s) => (
          <li key={s.path}>
            <a href={`${REPO}/blob/${commit}/${s.path}`}>{s.path}</a>{" "}
            <span className="num dim">sha256 {s.sha256.slice(0, 12)}</span>
          </li>
        ))}
      </ul>
      <p>
        The query explorer&apos;s per-query data comes from{" "}
        <a href={`${REPO}/blob/${commit}/scripts/14b_export_explorer.py`}>scripts/14b_export_explorer.py</a>, which
        reranks from the saved score files (the pruned and combined ones unpacked from the committed tarballs) and
        checks every format&apos;s mean nDCG@10 and MRR@10 against these metrics.
      </p>
    </footer>
  );
}