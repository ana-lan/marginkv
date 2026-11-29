// app/app/page.tsx
import Limitations from "@/components/Limitations";
import Overview from "@/components/Overview";
import Pareto from "@/components/Pareto";
import Provenance from "@/components/Provenance";
import ThemeToggle from "@/components/ThemeToggle";
import StorageCalc from "@/components/StorageCalc";
import Trace3 from "@/components/Trace3";
import DiskLoad from "@/components/DiskLoad";
import QueryExplorer from "@/components/QueryExplorer";
import { REPO } from "@/lib/format";

const NAV = [
  { id: "overview", label: "Overview" },
  { id: "pareto", label: "Storage vs. quality" },
  { id: "explorer", label: "Queries" },
  { id: "storage", label: "Storage" },
  { id: "disk", label: "Disk" },
  { id: "serving", label: "Serving" },
  { id: "limitations", label: "Limitations" },
];

export default function Home() {
  return (
    <main className="wrap">
      <header className="top">
        <div className="brand">
          <h1>MarginKV</h1>
          <p className="tag">Storage-efficient KV cache reuse for decoder-only reranking</p>
        </div>
        <nav>
          {NAV.map((n) => (
            <a key={n.id} href={`#${n.id}`}>
              {n.label}
            </a>
          ))}
          <a href={REPO}>GitHub</a>
          <ThemeToggle />
        </nav>
      </header>
      <Overview />
      <Pareto />
      <QueryExplorer />
      <StorageCalc />
      <DiskLoad />
      <Trace3 />
      <Limitations />
      <Provenance />
    </main>
  );
}