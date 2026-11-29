// app/components/QueryExplorer.tsx
"use client";

import { useEffect, useState } from "react";
import { DS, type Ds, fx, signed } from "@/lib/format";

type Arm = { id: string; label: string; point: string; diagnostic: boolean };
type Q = {
  qid: string;
  text: string;
  docs: number[];
  rel: number[];
  n_rel: number;
  order: Record<string, number[]>;
  score: Record<string, number[]>;
  ndcg: Record<string, number>;
};
type Data = {
  dataset: string;
  label: string;
  depth: number;
  snippet_chars: number;
  arms: Arm[];
  docs: [string, string, string][];
  queries: Q[];
};
type Filter = "changed" | "all";

const LABEL: Record<Ds, string> = { scifact: "SciFact", nfcorpus: "NFCorpus" };
const CUT = 10; // nDCG@10 counts ranks 1 to 10
const BM25 = "bm25";

const top10Same = (q: Q, a: string) => q.order[a].slice(0, CUT).every((x, i) => x === q.order.bf16[i]);
const ndcgSame = (q: Q, a: string) => Math.abs(q.ndcg[a] - q.ndcg.bf16) < 1e-9;
// filter on what nDCG@10 sees, over the main formats (the diagnostic arm changes nearly everything)
const changed = (q: Q, arms: Arm[]) => arms.some((a) => !a.diagnostic && !ndcgSame(q, a.id));

export default function QueryExplorer() {
  const [ds, setDs] = useState<Ds>("scifact");
  const [cache, setCache] = useState<Partial<Record<Ds, Data>>>({});
  const [err, setErr] = useState<string | null>(null);
  const [filter, setFilter] = useState<Filter>("changed");
  const [search, setSearch] = useState("");
  const [qid, setQid] = useState<string | null>(null);
  const [sortBy, setSortBy] = useState<string>("bf16");

  useEffect(() => {
    if (cache[ds]) return;
    let live = true;
    fetch(`/explorer/${ds}.json`)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((d: Data) => {
        if (live) setCache((c) => ({ ...c, [ds]: d }));
      })
      .catch((e) => live && setErr(String(e)));
    return () => {
      live = false;
    };
  }, [ds, cache]);

  const data = cache[ds];

  return (
    <section id="explorer">
      <h2>Query explorer: what each cache does to one ranking</h2>
      <div className="row">
        <div>
          <p>
            Every number above is an average over hundreds of queries. Here is one query at a time: its 20 BM25
            candidates, and the rank each stored-cache format gives them. Arrows are the move against BF16; ranks 1 to{" "}
            {CUT} (bold) are the ones nDCG@10 counts. Click a column header to order the rows by that format.
          </p>

          <div className="controls">
            <div className="seg" role="group" aria-label="Dataset">
              {DS.map((d) => (
                <button
                  key={d}
                  type="button"
                  aria-pressed={d === ds}
                  onClick={() => {
                    setDs(d);
                    setQid(null);
                    setSearch("");
                  }}
                >
                  {LABEL[d]}
                </button>
              ))}
            </div>
            <div className="seg" role="group" aria-label="Which queries">
              <button type="button" aria-pressed={filter === "changed"} onClick={() => setFilter("changed")}>
                nDCG@10 changed
              </button>
              <button type="button" aria-pressed={filter === "all"} onClick={() => setFilter("all")}>
                All queries
              </button>
            </div>
          </div>

          {err && <p className="dim">Could not load the query data ({err}).</p>}
          {!data && !err && <p className="dim">Loading {LABEL[ds]} queries…</p>}
          {data && <Body data={data} filter={filter} search={search} setSearch={setSearch} qid={qid} setQid={setQid} sortBy={sortBy} setSortBy={setSortBy} />}
        </div>

        <aside className="note">
          {data ? <Summary data={data} /> : null}
          <br />
          Same model, same documents, same candidates; only the stored document KV differs. Scores (hover a rank) can
          move by several log-odds while the order holds. Document text is the BEIR title and the first{" "}
          {data?.snippet_chars ?? "few hundred"} characters.
        </aside>
      </div>
    </section>
  );
}

function Summary({ data }: { data: Data }) {
    const n = data.queries.length;
    return (
      <>
        <b>Against BF16</b> ({data.label}, {n} queries): same top-10 order / same nDCG@10.
        <table className="qx-sum">
        <thead>
          <tr>
            <td />
            <td className="r dim small">order</td>
            <td className="r dim small">nDCG</td>
          </tr>
        </thead>
        <tbody>
            {data.arms
              .filter((a) => a.id !== "bf16")
              .map((a) => (
                <tr key={a.id}>
                  <td>
                    {a.label}
                    {a.diagnostic && <span className="dim"> (diagnostic)</span>}
                  </td>
                  <td className="r num">{data.queries.filter((q) => top10Same(q, a.id)).length}</td>
                  <td className="r num">{data.queries.filter((q) => ndcgSame(q, a.id)).length}</td>
                </tr>
              ))}
          </tbody>
        </table>
        Exact order is a strict test: swapping two non-relevant documents changes the order but not nDCG@10.
        <br />
      </>
    );
  }

type BodyProps = {
  data: Data;
  filter: Filter;
  search: string;
  setSearch: (s: string) => void;
  qid: string | null;
  setQid: (s: string) => void;
  sortBy: string;
  setSortBy: (s: string) => void;
};

function Body({ data, filter, search, setSearch, qid, setQid, sortBy, setSortBy }: BodyProps) {
  const s = search.trim().toLowerCase();
  const list = data.queries.filter(
    (q) => (filter === "all" || changed(q, data.arms)) && (!s || q.text.toLowerCase().includes(s) || q.qid === s),
  );
  const nChanged = data.queries.filter((q) => changed(q, data.arms)).length;
  const idx = Math.max(0, list.findIndex((q) => q.qid === qid));
  const q = list[idx];

  const rowsOrder = !q ? [] : sortBy === BM25 ? q.docs.map((_, i) => i) : q.order[sortBy];
  const rank = (a: string, i: number) => q.order[a].indexOf(i) + 1;
  const highly = Math.max(...data.queries.flatMap((x) => x.rel)) > 1;

  return (
    <>
      <div className="qx-pick">
        <select value={q?.qid ?? ""} onChange={(e) => setQid(e.target.value)} aria-label="Query">
          {list.map((x) => (
            <option key={x.qid} value={x.qid}>
              {x.qid}: {x.text.length > 90 ? x.text.slice(0, 90) + "…" : x.text}
            </option>
          ))}
        </select>
        <input
          type="search"
          placeholder="Search query text"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          aria-label="Search queries"
        />
        <button type="button" className="plain-btn" disabled={idx <= 0} onClick={() => setQid(list[idx - 1].qid)}>
          ← Prev
        </button>
        <button
          type="button"
          className="plain-btn"
          disabled={idx >= list.length - 1}
          onClick={() => setQid(list[idx + 1].qid)}
        >
          Next →
        </button>
      </div>
      <p className="dim small">
        {list.length} of {data.queries.length} queries shown; nDCG@10 differs from BF16 under at least one main format on{" "}
        {nChanged}.
      </p>

      {!q ? (
        <p className="dim">No queries match.</p>
      ) : (
        <>
          <p className="qx-q">
            <b>{q.text}</b>{" "}
            <span className="dim small">
              (query {q.qid}; {q.rel.filter((r) => r > 0).length} of {q.n_rel} relevant docs are in the top{" "}
              {data.depth})
            </span>
          </p>
          <div className="scroll">
            <table className="qx-table">
              <thead>
                <tr>
                  <th>Document</th>
                  <th
                    className={`qx-r qx-sortable${sortBy === BM25 ? " qx-sorted" : ""}`}
                    onClick={() => setSortBy(BM25)}
                    aria-sort={sortBy === BM25 ? "ascending" : "none"}
                  >
                    BM25
                  </th>
                  {data.arms.map((a) => (
                    <th
                      key={a.id}
                      className={`qx-r qx-sortable${sortBy === a.id ? " qx-sorted" : ""}`}
                      onClick={() => setSortBy(a.id)}
                      aria-sort={sortBy === a.id ? "ascending" : "none"}
                    >
                      {a.label}
                      {a.diagnostic && <span className="dim">*</span>}
                      <div className="sub num">
                        {fx(q.ndcg[a.id])}
                        {a.id !== "bf16" && Math.abs(q.ndcg[a.id] - q.ndcg.bf16) > 1e-9 && (
                          <>
                          <br />
                          {signed(q.ndcg[a.id] - q.ndcg.bf16)}
                        </>
                        )}
                      </div>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rowsOrder.map((i, k) => {
                  const [docId, title, snip] = data.docs[q.docs[i]];
                  const rel = q.rel[i];
                  return (
                    <tr key={docId} className={k === CUT ? "qx-cut" : undefined}>
                      <td className="qx-doc">
                        {rel > 0 && (
                          <span className="qx-rel" title={rel > 1 ? "highly relevant" : "relevant"}>
                            {rel > 1 ? "●●" : "●"}
                          </span>
                        )}
                        {title || <span className="dim">(no title)</span>}
                        <div className="sub" title={snip}>
                          {snip}
                        </div>
                      </td>
                      <td className="qx-r num dim">{i + 1}</td>
                      {data.arms.map((a) => {
                        const r = rank(a.id, i);
                        const move = a.id === "bf16" ? 0 : rank("bf16", i) - r;
                        return (
                          <td
                            key={a.id}
                            className={`qx-r num${r <= CUT ? " qx-top" : ""}`}
                            title={`log-odds ${q.score[a.id][i].toFixed(2)}`}
                          >
                            {r}
                            {move > 0 && <span className="qx-up">↑{move}</span>}
                            {move < 0 && <span className="qx-down">↓{-move}</span>}
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="dim small">
            ● relevant{highly && ", ●● highly relevant"}. The line below row {CUT} marks the nDCG@10 cutoff in the
            current order. Header numbers are this query&apos;s nDCG@10 (Δ vs BF16).
            {data.arms.some((a) => a.diagnostic) && " * diagnostic arm (per-token INT4 keys), shown for contrast."}
          </p>
        </>
      )}
    </>
  );
}