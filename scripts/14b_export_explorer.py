# scripts/14b_export_explorer.py
"""Phase 9b-final: per-query data for the results explorer's query view.

Reads the saved BM25 candidates, BEIR queries / qrels / doc text (data/, via load_beir without download)
and the cached doc-first LoRA score files for six arms, reranks with the repo's own rerank_merge, and
writes app/public/explorer/{ds}.json (fetched by the browser on demand).

The raw p6 / p7 score files are gitignored: from the repo root run
    tar xzf results/scores/p6_scores.tar.gz && tar xzf results/scores/p7_scores.tar.gz
first. Every arm's mean nDCG@10 recomputed here must equal the committed metrics
(BF16 baseline in quant.json + the point's delta in combined_summary.json) to 1e-9.
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import hashlib
import json
from pathlib import Path

from marginkv.config import REPO_ROOT, load_config
from marginkv.data.beir_loader import load_beir
from marginkv.eval.rerank import evaluate_rerank, rerank_merge
from marginkv.utils.io import ensure_dir, load_json, run_info

ARMS = [  # (id, column label, score file stem, point id in combined_summary, diagnostic)
    ("bf16", "BF16", "qwen3_lora_dfB_cached_p5_b8", "q:bf16", False),
    ("fp8_tensor", "FP8", "qwen3_lora_dfB_cached_q_fp8_tensor", "q:fp8_tensor", False),
    ("int4_kivi", "INT4 KIVI", "qwen3_lora_dfB_cached_q_int4_kivi", "q:int4_kivi", False),
    ("uniform_r75", "Prune 75%", "qwen3_lora_dfB_cached_p6_uniform_r75", "p:uniform_r75", False),
    ("uniform_r75_int4_kivi", "75% + INT4", "qwen3_lora_dfB_cached_p7_uniform_r75_int4_kivi",
     "c:uniform_r75_int4_kivi", False),
    ("int4_tok", "INT4 per-token", "qwen3_lora_dfB_cached_q_int4_tok", "q:int4_tok", True),
]
DS_LABEL = {"scifact": "SciFact", "nfcorpus": "NFCorpus"}
SNIPPET = 220  # characters of doc text shown under the title


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snippet(doc):
    title = " ".join((doc.get("title") or "").split())
    text = " ".join((doc.get("text") or "").split())
    if len(text) > SNIPPET:
        text = text[:SNIPPET].rsplit(" ", 1)[0] + "\u2026"
    return title, text


def export_dataset(cfg, ds, cs, quant, ri):
    depth = cfg.rerank.depth
    res = cfg.paths.results_dir
    data = load_beir(ds, cfg.split, data_dir=str(cfg.paths.data_dir), download=False)
    cand_path = res / "candidates" / f"{ds}.json"
    cand_file = load_json(cand_path)
    cands, order = cand_file["candidates"], cand_file["query_order"]
    qrels = data.qrels

    sources = [{"path": str(cand_path.relative_to(REPO_ROOT)), "sha256": sha256(cand_path)}]
    scores, files = {}, {}
    for aid, _, stem, _, _ in ARMS:
        path = res / "scores" / f"{stem}_{ds}.json"
        if not path.exists():
            raise SystemExit(f"missing {path}\nunpack first (repo root): "
                             "tar xzf results/scores/p6_scores.tar.gz && tar xzf results/scores/p7_scores.tar.gz")
        f = load_json(path)
        assert set(f["scores"]) == set(order), (aid, ds)
        scores[aid], files[aid] = f["scores"], path
        sources.append({"path": str(path.relative_to(REPO_ROOT)), "sha256": sha256(path),
                        "git_commit": f.get("run_info", {}).get("git_commit")})

    evals = {aid: evaluate_rerank(cands, scores[aid], qrels, depth) for aid, *_ in ARMS}
    merged = {aid: rerank_merge(cands, scores[aid], depth) for aid, *_ in ARMS}

    # Exactness: each arm's mean must equal the committed metrics.
    base = quant["datasets"][ds]["baseline"]["mean"]
    pts = cs["datasets"][ds]["points"]
    arm_means = {}
    for aid, _, _, pid, _ in ARMS:
        d_ndcg = pts[pid].get("d_ndcg10") or 0.0
        d_mrr = pts[pid].get("d_mrr10") or 0.0
        got = evals[aid]["mean"]
        assert abs(got["ndcg@10"] - (base["ndcg@10"] + d_ndcg)) < 1e-9, (ds, aid, got["ndcg@10"], base["ndcg@10"] + d_ndcg)
        assert abs(got["mrr@10"] - (base["mrr@10"] + d_mrr)) < 1e-9, (ds, aid, got["mrr@10"], base["mrr@10"] + d_mrr)
        arm_means[aid] = {"ndcg10": got["ndcg@10"], "mrr10": got["mrr@10"]}

    doc_index, docs = {}, []

    def di(d):
        if d not in doc_index:
            doc_index[d] = len(docs)
            t, s = snippet(data.corpus[d])
            docs.append([d, t, s])
        return doc_index[d]

    queries = []
    for qid in order:
        top = [d for d, _ in cands[qid][:depth]]
        pos = {d: i for i, d in enumerate(top)}
        q_order, q_score, q_ndcg = {}, {}, {}
        for aid, *_ in ARMS:
            ranked = merged[aid][qid][:depth]
            assert set(ranked) == set(top), (ds, qid, aid)
            q_order[aid] = [pos[d] for d in ranked]  # BM25 positions, in this arm's rank order
            q_score[aid] = [round(float(scores[aid][qid][d]), 2) for d in top]
            q_ndcg[aid] = round(float(evals[aid]["per_query"][qid]["ndcg@10"]), 4)
        qr = qrels.get(qid, {})
        queries.append({
            "qid": qid,
            "text": " ".join(data.queries[qid].split()),
            "docs": [di(d) for d in top],
            "rel": [int(qr.get(d, 0)) for d in top],
            "n_rel": sum(1 for v in qr.values() if v > 0),
            "order": q_order,
            "score": q_score,
            "ndcg": q_ndcg,
        })

    return {
        "provenance": {"exported_utc": ri["timestamp_utc"], "export_git_commit": ri["git_commit"],
                       "export_git_dirty": ri["git_dirty"], "sources": sources},
        "dataset": ds,
        "label": DS_LABEL[ds],
        "depth": depth,
        "snippet_chars": SNIPPET,
        "arms": [{"id": a, "label": lab, "point": pid, "diagnostic": diag} for a, lab, _, pid, diag in ARMS],
        "arm_means": arm_means,
        "docs": docs,
        "queries": queries,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "app" / "public" / "explorer"))
    args = ap.parse_args()
    cfg = load_config()
    metrics = cfg.paths.results_dir / "metrics"
    cs = load_json(metrics / "combined_summary.json")
    quant = load_json(metrics / "quant.json")
    ri = run_info()
    out = ensure_dir(Path(args.out))
    for ds in cfg.datasets:
        body = export_dataset(cfg, ds, cs, quant, ri)
        path = out / f"{ds}.json"
        tmp = path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(body, f, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        os.replace(tmp, path)
        qs = body["queries"]
        same = {a["id"]: sum(q["order"][a["id"]][:10] == q["order"]["bf16"][:10] for q in qs) for a in body["arms"]}
        print(f"[explorer] {ds}: {len(qs)} queries, {len(body['docs'])} docs, {path.stat().st_size:,} bytes")
        for a in body["arms"]:
            m = body["arm_means"][a["id"]]
            print(f"[explorer] {ds}: {a['id']:<22} nDCG@10 {m['ndcg10']:.4f} MRR@10 {m['mrr10']:.4f}  "
                  f"top-10 order identical to BF16 on {same[a['id']]}/{len(qs)} queries")


if __name__ == "__main__":
    main()