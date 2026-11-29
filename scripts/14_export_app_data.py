# scripts/14_export_app_data.py
"""Phase 9b: export small, view-shaped JSON for the results explorer app.

Reads committed results only (results/metrics/{lora, quant, storage, trace_stats, vllm,
combined_summary, combined}.json) and writes app/data/{overview, quant, pareto, storage,
trace3}.json. Every number on the site comes from these files. Each output carries
provenance (source paths, sha256, source git commits).
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from marginkv.config import REPO_ROOT, load_config
from marginkv.kv import prune as PR
from marginkv.kv.pack import predicted_file_bytes
from marginkv.kv.quant import FORMATS, GROUP
from marginkv.utils.io import ensure_dir, load_json, run_info

SOURCES = ("lora", "quant", "storage", "trace_stats", "vllm", "combined_summary", "combined", "disk", "lora_long")
DS_LABEL = {"scifact": "SciFact", "nfcorpus": "NFCorpus"}

SYSTEMS = [  # (key in lora.json, label, note)
    ("bm25", "BM25", "first stage, top 100"),
    ("qwen3_qf", "Original query-first", "Qwen3-Reranker-0.6B as released"),
    ("lora_qf", "Query-first LoRA (control)", "same MS MARCO training, original order"),
    ("qwen3_dfB_zs", "Doc-first zero-shot", "document first, no training"),
    ("lora_dfB", "Doc-first LoRA", "document first, KV reusable across queries"),
]

FORMAT_INFO = {  # id -> (label, family, note)
    "bf16": ("BF16", "bf16", "uncompressed baseline, shared prefix stored once"),
    "fp8_tensor": ("FP8 per-tensor", "fp8", "e4m3, one scale per tensor"),
    "fp8_head": ("FP8 per-head", "fp8", "e4m3, one scale per KV head"),
    "int8_tok": ("INT8 per-token", "int8", "symmetric, one scale per head and token"),
    "int4_kivi": ("INT4 KIVI", "int4", "keys per channel, values per token, groups of 32"),
    "int4_tok": ("INT4 per-token", "int4", "keys and values per token, groups of 32 (diagnostic)"),
}
HEADLINE_FORMAT = "int4_kivi"
VERDICT_LABEL = {
    "baseline": "Baseline",
    "no_measurable_loss": "No measurable loss",
    "within_1_point": "Within 1 point",
    "loss": "Loss",
}

# Pareto view (9b-final). Order = display order and dodge order on the chart.
PRUNE_METHODS = [  # (id, label, note, diagnostic)
    ("uniform", "Uniform", "evenly spaced doc tokens", False),
    ("boundary", "Boundary", "first 4 + most recent tokens (StreamingLLM-style)", False),
    ("attn_a", "Attention (a)", "attention the token receives from later doc tokens, length-normalized", False),
    ("attn_b", "Attention (b)", "(a) weighted by absolute position", False),
    ("random", "Random", "one seed per document", False),
    ("attn_h2o", "H2O-style", "accumulated attention; diagnostic, never selected", True),
]
KIND_LABEL = {"quant": "Quantization", "prune": "Pruning", "combined": "Pruning + quantization"}
KIND_COUNTS = {"quant": 6, "prune": 18, "combined": 2}
HEADLINE_POINT = "c:uniform_r75_int4_kivi"
# Storage calculator (9b-final): the Phase 7 arms. Size depends only on how many tokens are kept,
# so one 75% row covers every pruning method.
PRUNED_ARMS = [  # (point id in combined_summary, base format, label, note, headline)
    ("p:uniform_r75", "bf16", "75% pruning, BF16", "keep 75% of doc tokens (any method), stored in BF16", False),
    ("c:uniform_r75_fp8_tensor", "fp8_tensor", "75% pruning + FP8 per-tensor", "prune, then quantize the kept tokens", False),
    ("c:uniform_r75_int4_kivi", "int4_kivi", "75% pruning + INT4 KIVI", "prune, then quantize the kept tokens", True),
]
SPOT_VIEW_BOTTOM = -0.035

# Disk view (9b-final): Table 6 order. Arm ids are the keys of disk.json["arms"].
DISK_ARMS = [(f, FORMAT_INFO[f][0], FORMAT_INFO[f][2]) for f in FORMATS] + [
    ("uniform_r75_fp8_tensor", "75% pruning + FP8 per-tensor", "prune, then quantize the kept tokens"),
    ("uniform_r75_int4_kivi", "75% pruning + INT4 KIVI", "prune, then quantize the kept tokens"),
]
DISK_STAGES = ("read", "parse", "h2d", "decode")

# Ablation B (8b): length-matched retrain. Keys of lora_long.json["datasets"][ds]["systems"].
ABL_SYSTEMS = [  # (key, label, note)
    ("orig_qf", "Original query-first", "Qwen3-Reranker-0.6B as released"),
    ("qf_p4", "Query-first LoRA", "trained on MS MARCO passages (Phase 4)"),
    ("df_p4", "Doc-first LoRA", "MS MARCO passages (Phase 4); the model used everywhere else"),
    ("qf_long", "Query-first LoRA, long docs", "MS MARCO documents, first 256 tokens"),
    ("df_long", "Doc-first LoRA, long docs", "MS MARCO documents, first 256 tokens"),
]  # spot check only: the README figure's y view (component has its own constant)

SETTINGS = [  # vLLM settings in display order
    ("qf", "Query-first (original model)"),
    ("df", "Doc-first, BF16 KV"),
    ("df_fp8", "Doc-first, FP8 KV"),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(obj, path):
    # Own writer: allow_nan=False makes a NaN fail here instead of breaking the browser import.
    path = Path(path)
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)
    return path.stat().st_size


def provenance(names, paths, data, ri):
    return {
        "exported_utc": ri["timestamp_utc"],
        "export_git_commit": ri["git_commit"],
        "export_git_dirty": ri["git_dirty"],
        "sources": [
            {
                "path": str(paths[n].relative_to(REPO_ROOT)),
                "sha256": sha256(paths[n]),
                "git_commit": data[n].get("run_info", {}).get("git_commit"),
                "timestamp_utc": data[n].get("run_info", {}).get("timestamp_utc"),
            }
            for n in names
        ],
    }


def metrics(mean):
    return {"ndcg10": mean["ndcg@10"], "mrr10": mean["mrr@10"]}


def comparison(c):
    out = {
        "d_ndcg10": c["delta_ndcg@10"],
        "ndcg10_ci": c["ndcg@10_ci95"],
        "d_mrr10": c["delta_mrr@10"],
        "wlt_ndcg10": c["wlt_ndcg@10"],
    }
    if "mrr@10_ci95" in c:
        out["mrr10_ci"] = c["mrr@10_ci95"]
    return out


def export_overview(lora, datasets):
    systems = []
    for key, label, note in SYSTEMS:
        systems.append({"id": key, "label": label, "note": note,
                        "by_ds": {ds: metrics(lora["datasets"][ds][key]["mean"]) for ds in datasets}})
    gate, vs_orig = {}, {}
    for ds in datasets:
        g = lora["datasets"][ds]["gate"]
        gate[ds] = {**comparison(g), "threshold": g["threshold"], "pass": bool(g["pass"])}
        vs_orig[ds] = comparison(lora["datasets"][ds]["dfB_vs_orig_qf"])
    return {
        "datasets": [{"id": ds, "label": DS_LABEL[ds],
                      "num_queries": lora["datasets"][ds]["bm25"]["num_queries"]} for ds in datasets],
        "systems": systems,
        "order_gate": gate,  # doc-first LoRA minus query-first LoRA control
        "dfB_vs_orig_qf": vs_orig,
    }


def export_quant(quant, storage, datasets):
    formats = []
    for fmt in FORMATS:
        label, family, note = FORMAT_INFO[fmt]
        by_ds = {}
        for ds in datasets:
            qd, sd = quant["datasets"][ds], storage["datasets"][ds]["formats"][fmt]
            row = {
                "mib_per_doc": sd["file_mib_per_doc_mean"],
                "bytes_per_doc": sd["file_bytes_per_doc_mean"],
                "ratio_vs_bf16": sd["ratio_vs_bf16_file"],
                "ratio_vs_naive_bf16": sd["ratio_vs_naive_bf16"],
                "corpus_gib": sd["corpus_total_gib"],
            }
            if fmt == "bf16":
                row.update(metrics(qd["baseline"]["mean"]))
                row.update({"d_ndcg10": 0.0, "ndcg10_ci": [0.0, 0.0], "d_mrr10": 0.0, "verdict": "baseline"})
            else:
                f = qd["formats"][fmt]
                assert f["verdict"] in VERDICT_LABEL, f["verdict"]
                row.update(metrics(f["mean"]))
                row.update(comparison(f["vs_bf16"]))
                row["verdict"] = f["verdict"]
                rec = f.get("recon")
                if rec:
                    row["k_rel"], row["v_rel"] = rec["k_rel"], rec["v_rel"]
            by_ds[ds] = row
        formats.append({"id": fmt, "label": label, "family": family, "note": note,
                        "headline": fmt == HEADLINE_FORMAT, "by_ds": by_ds})
    return {
        "margin": {ds: quant["datasets"][ds]["margin"] for ds in datasets},
        "num_queries": {ds: quant["datasets"][ds]["num_queries"] for ds in datasets},
        "verdict_labels": VERDICT_LABEL,
        "formats": formats,
    }


def arm_point_id(arm, pts):
    # Named comparisons in combined.json refer to arms by name, possibly tagged with their
    # source phase (e.g. "p6:uniform_r25"); map them to point ids (q:/p:/c:).
    if arm in pts:
        return arm
    name = arm.split(":", 1)[1] if ":" in arm else arm
    hits = [pre + name for pre in ("c:", "p:", "q:") if pre + name in pts]
    if len(hits) != 1:
        raise KeyError(f"{arm} -> {hits}")
    return hits[0]


def point_text(pid, p, pm):
    kind = p["kind"]
    if kind == "quant":
        fmt = pid.split(":", 1)[1]
        label, _, note = FORMAT_INFO[fmt]
        return label, note, fmt
    pct = round(p["retention"] * 100)
    m = pm[p["method"]]
    if kind == "prune":
        return f"{m[1]} {pct}%", f"{m[2]}; kept tokens stored in BF16", "bf16"
    fmt = p["format"]
    return f"{m[1]} {pct}% + {FORMAT_INFO[fmt][0]}", "prune first, then quantize the kept tokens", fmt


def export_pareto(cs, comb, quant, datasets):
    pm = {m[0]: m for m in PRUNE_METHODS}
    assert set(pm) == set(PR.METHODS) | set(PR.DIAGNOSTIC_METHODS), sorted(pm)
    d0 = datasets[0]
    order = list(cs["datasets"][d0]["points"])
    for ds in datasets:
        assert list(cs["datasets"][ds]["points"]) == order, ds  # same points, same order
        assert cs["datasets"][ds]["margin"] == quant["datasets"][ds]["margin"], ds
    counts = Counter(cs["datasets"][d0]["points"][pid]["kind"] for pid in order)
    assert dict(counts) == KIND_COUNTS, counts
    assert HEADLINE_POINT in order

    points = []
    for pid in order:
        p0 = cs["datasets"][d0]["points"][pid]
        kind = p0["kind"]
        label, note, fmt = point_text(pid, p0, pm)
        by_ds = {}
        for ds in datasets:
            p = cs["datasets"][ds]["points"][pid]
            if pid == "q:bf16":
                assert abs(p.get("d_ndcg10") or 0.0) < 1e-12, p
                row = {"d_ndcg10": 0.0, "ndcg10_ci": [0.0, 0.0], "d_mrr10": 0.0, "verdict": "baseline"}
            else:
                assert p["verdict"] in VERDICT_LABEL and p["verdict"] != "baseline", (pid, p["verdict"])
                row = {"d_ndcg10": p["d_ndcg10"], "ndcg10_ci": list(p["ndcg10_ci"]),
                       "d_mrr10": p["d_mrr10"], "verdict": p["verdict"]}
            row.update({
                "mib_per_doc": p["mib_per_doc"],
                "ratio_vs_bf16": p["ratio_vs_bf16"],
                "corpus_gib": p["corpus_gib"],
                "point_frontier": bool(p["point_frontier"]),
            })
            if kind == "quant" and pid != "q:bf16":  # cross-check against the Phase 5 metrics file
                f = quant["datasets"][ds]["formats"][fmt]
                assert abs(f["vs_bf16"]["delta_ndcg@10"] - row["d_ndcg10"]) < 1e-12, (ds, pid)
                assert f["verdict"] == row["verdict"], (ds, pid)
            by_ds[ds] = row
        points.append({
            "id": pid,
            "kind": kind,
            "label": label,
            "note": note,
            "method": None if kind == "quant" else p0["method"],
            "retention": None if kind == "quant" else float(p0["retention"]),
            "format": fmt,
            "diagnostic": bool(p0.get("diagnostic", False)),
            "headline": pid == HEADLINE_POINT,
            "by_ds": by_ds,
        })

    named = {}
    for ds in datasets:
        pts = cs["datasets"][ds]["points"]
        named[ds] = {}
        for name, c in comb["datasets"][ds]["named"].items():
            a, b = arm_point_id(c["a"], pts), arm_point_id(c["b"], pts)
            row = {"a": a, "b": b, **comparison(c)}
            # paired mean of (b - a) equals the difference of the two points' deltas vs BF16
            derived = (pts[b].get("d_ndcg10") or 0.0) - (pts[a].get("d_ndcg10") or 0.0)
            assert abs(derived - row["d_ndcg10"]) < 1e-9, (ds, name, derived, row["d_ndcg10"])
            named[ds][name] = row

    frontier = {}
    for arm, f in cs["frontier"].items():
        pid = arm_point_id(arm, cs["datasets"][d0]["points"])
        frontier[pid] = {"label": f["label"], "n_smaller": int(f["n_smaller"]), "vacuous": bool(f["vacuous"])}

    return {
        "margin": {ds: cs["datasets"][ds]["margin"] for ds in datasets},
        "num_queries": {ds: cs["datasets"][ds]["num_queries"] for ds in datasets},
        "baseline": {ds: metrics(quant["datasets"][ds]["baseline"]["mean"]) for ds in datasets},
        "verdict_labels": VERDICT_LABEL,
        "kinds": [{"id": k, "label": v} for k, v in KIND_LABEL.items()],
        "prune_methods": [{"id": m[0], "label": m[1], "diagnostic": m[3]} for m in PRUNE_METHODS],
        "points": points,
        "named": named,
        "frontier": frontier,
    }


def kept_tokens(T, r):
    # Phase 6 budget rule, straight from marginkv.kv.prune
    n_mand = len(PR.mandatory_idx(T, PR.FIRST_KEEP, PR.RESERVE))
    return int(PR.budget(T, r, n_mand)[1])


def export_storage(storage, cs, datasets, layers=28, heads=8, head_dim=128):
    sd = {ds: storage["datasets"][ds] for ds in datasets}
    shared_len = sd[datasets[0]]["shared_len"]
    shared_bytes = sd[datasets[0]]["shared_file_bytes"]
    for ds in datasets:  # one model, so the shared prefix file is the same for every corpus
        assert sd[ds]["shared_len"] == shared_len and sd[ds]["shared_file_bytes"] == shared_bytes, ds
        assert cs["datasets"][ds]["shared_file_bytes"] == shared_bytes, ds

    # Exact packed size model: bytes(n) = a + b * n + c * ceil(n / GROUP).
    # The ceil term captures INT4 KIVI's per-32-token key scale groups; c is ~0 for other formats.
    ns = sorted(set(range(8, 513, 8)) | {1, 73, 241, 257, 300, 511})
    x = np.asarray(ns, dtype=np.float64)
    g = np.ceil(x / GROUP)
    A = np.stack([np.ones_like(x), x, g], axis=1)
    fits = []
    for fmt in FORMATS:
        y = np.asarray([predicted_file_bytes(fmt, n, shared_len) for n in ns], dtype=np.float64)
        (a, b, c), *_ = np.linalg.lstsq(A, y, rcond=None)
        rel = np.abs(A @ np.array([a, b, c]) - y) / y
        fits.append({"id": fmt, "label": FORMAT_INFO[fmt][0], "a_bytes": float(a),
                     "b_bytes_per_token": float(b), "c_bytes_per_group": float(c),
                     "fit_max_rel_err": float(rel.max()),
                     "fit_max_rel_err_n_ge_64": float(rel[x >= 64].max())})

    def size(f, t):
        return f["a_bytes"] + f["b_bytes_per_token"] * t + f["c_bytes_per_group"] * np.ceil(t / GROUP)

    fit = {f["id"]: f for f in fits}

    # Pruned arms: same file format with `kept` doc tokens; only the header's next_pos differs.
    min_kept = PR.FIRST_KEEP + PR.RESERVE
    pruned = []
    for pid, base, label, note, head in PRUNED_ARMS:
        p0 = cs["datasets"][datasets[0]]["points"][pid]
        assert p0["kind"] in ("prune", "combined") and p0["method"] == "uniform", (pid, p0)
        if p0["kind"] == "combined":
            assert p0["format"] == base, (pid, p0["format"], base)
        r = float(p0["retention"])
        errs = []
        for T in range(1, 513):
            k = kept_tokens(T, r)
            assert k == min(T, max(math.floor(r * T + 0.5), min_kept)), (T, k)  # same rule as the component
            y = predicted_file_bytes(base, k, shared_len, next_pos=shared_len + T)
            errs.append(abs(size(fit[base], k) - y) / y)
        pruned.append({"id": pid, "base": base, "label": label, "note": note, "headline": head,
                       "retention": r, "min_kept": min_kept,
                       "fit_max_rel_err": float(max(errs)),
                       "fit_max_rel_err_T_ge_64": float(max(errs[63:]))})

    def kept_mean(r, t):
        return min(t, max(math.floor(r * t + 0.5), min_kept))

    presets = []
    for ds in datasets:
        n, t = sd[ds]["num_docs"], sd[ds]["doc_tokens"]["mean"]
        pts = cs["datasets"][ds]["points"]
        actual = {fmt: sd[ds]["formats"][fmt]["corpus_total_bytes"] for fmt in FORMATS}
        # corpus_gib in combined_summary includes the shared file; check the conversion on BF16
        assert abs(round(pts["q:bf16"]["corpus_gib"] * 2**30) - actual["bf16"]) <= 1, ds
        est = {fmt: float(shared_bytes + n * size(fit[fmt], t)) for fmt in FORMATS}
        for p in pruned:
            actual[p["id"]] = int(round(pts[p["id"]]["corpus_gib"] * 2**30))
            est[p["id"]] = float(shared_bytes + n * size(fit[p["base"]], kept_mean(p["retention"], t)))
        presets.append({
            "id": ds, "label": DS_LABEL[ds], "num_docs": n, "mean_doc_tokens": t,
            "doc_tokens_min": sd[ds]["doc_tokens"]["min"], "doc_tokens_max": sd[ds]["doc_tokens"]["max"],
            "corpus_total_bytes": actual, "fit_estimate_bytes": est,
            "fit_rel_err": {k: est[k] / actual[k] - 1 for k in est},
            "naive_bf16_bytes_per_doc": sd[ds]["naive_bf16_bytes_per_doc"],
        })
    return {
        "shared_len": shared_len,
        "shared_file_bytes": shared_bytes,
        "group": GROUP,
        "size_model": "bytes_per_doc = a + b * tokens + c * ceil(tokens / group)",
        "kept_rule": "kept = min(tokens, max(floor(retention * tokens + 0.5), min_kept))",
        "bf16_bytes_per_token_theory": layers * heads * head_dim * 2 * 2,  # K and V, 2 bytes each
        "fit_grid": {"min": ns[0], "max": ns[-1], "points": len(ns)},
        "formats": fits,
        "pruned": pruned,
        "presets": presets,
    }


def export_disk(disk):
    rec = disk["recompute_ms"]
    assert set(disk["arms"]) == {a[0] for a in DISK_ARMS}, sorted(disk["arms"])
    arms = []
    for aid, label, note in DISK_ARMS:
        a = disk["arms"][aid]
        cold, warm = a["cold"], a["warm"]
        ratio = cold["total"]["p50"] / rec["p50"]
        assert abs(ratio - a["cold_over_recompute_p50"]) < 1e-9, (aid, ratio, a["cold_over_recompute_p50"])
        arms.append({
            "id": aid,
            "label": label,
            "note": note,
            "n": a["n"],
            "mib_per_doc": a["mib_per_doc_mean"],
            "stage_mean": {st: cold[st]["mean"] for st in DISK_STAGES},
            "stage_p50": {st: cold[st]["p50"] for st in DISK_STAGES},
            "cold_p50": cold["total"]["p50"],
            "cold_p95": cold["total"]["p95"],
            "cold_mean": cold["total"]["mean"],
            "warm_p50": warm["total"]["p50"],
            "cold_over_recompute_p50": a["cold_over_recompute_p50"],
            "warm_over_recompute_p50": a["warm_over_recompute_p50"],
            "cold_mb_per_s_p50": a["cold_mb_per_s_p50"],
            "resident_before_max": a["resident_before_max"],
            "checks": a["checks"],
        })
    st = disk["settings"]
    return {
        "gpu": st.get("gpu"),
        "n_docs": st.get("n_docs"),
        "per_ds": st.get("per_ds"),
        "eviction": st.get("eviction"),
        "recompute": {k: rec[k] for k in ("n", "mean", "p50", "p95")},
        "stages": list(DISK_STAGES),
        "arms": arms,
        "flags": disk.get("flags"),
    }


def export_ablation(ll, datasets):
    out = {}
    for ds in datasets:
        d = ll["datasets"][ds]
        m = {k: metrics(d["systems"][k]["mean"]) for k, _, _ in ABL_SYSTEMS}
        gc = d["gap_change"]
        gap = gc["interaction_ndcg@10"]
        derived = (m["df_long"]["ndcg10"] - m["qf_long"]["ndcg10"]) - (m["df_p4"]["ndcg10"] - m["qf_p4"]["ndcg10"])
        assert abs(gap - derived) < 1e-9, (ds, gap, derived)
        gl = d["gate_long"]
        assert abs(gl["delta_ndcg@10"] - (m["df_long"]["ndcg10"] - m["qf_long"]["ndcg10"])) < 1e-9, ds
        gp = d["gate_p4"]
        assert abs(gp["delta_ndcg@10"] - (m["df_p4"]["ndcg10"] - m["qf_p4"]["ndcg10"])) < 1e-9, ds
        out[ds] = {
            "num_queries": d["num_queries"],
            "systems": m,
            "gate_p4": comparison(gp),
            "gate_long": {**comparison(gl), "threshold": gl["threshold"], "pass": bool(gl["pass"])},
            "df_long_vs_p4": comparison(d["df_long_vs_p4"]),
            "qf_long_vs_p4": comparison(d["qf_long_vs_p4"]),
            "df_long_vs_orig": comparison(d["df_long_vs_orig"]),
            "qf_long_vs_orig": {**comparison(d["qf_long_vs_orig"]),
                                "drop_flag": bool(d["qf_long_vs_orig"].get("drop_flag", False))},
            "gap_change": {"d_ndcg10": gap, "ndcg10_ci": gc["ndcg@10_ci95"],
                           "label": gc.get("label_ndcg@10")},
        }
    return {
        "systems": [{"id": k, "label": lab, "note": note} for k, lab, note in ABL_SYSTEMS],
        "primary_label_scifact": ll.get("primary_label_scifact"),
        "datasets": out,
    }


def export_trace3(vllm, trace_stats, datasets):
    cap = vllm["capacity"]
    blocks = {cap[s]["block_size"] for s, _ in SETTINGS}
    assert len(blocks) == 1, blocks
    rows = {(r["setting"], r["dataset"], r["trace"]): r for r in vllm["simulation_vs_measured"]}
    out = {}
    for ds in datasets:
        rep = vllm["trace3_repeats"][ds]
        by_setting = {}
        for s, _ in SETTINGS:
            h = vllm["trace3_headline"][ds][s]
            r = rows[(s, ds, "t3")]
            unb = r["sim_unbounded"]["hit_frac"]
            by_setting[s] = {
                "hit_frac": h["hit_frac"],  # measured, cold, c=16
                "doc_tokens_reused_frac": h["doc_tokens_reused_frac"],
                "sim_cold_hit_frac": r["sim_cold"]["hit_frac"],
                "sim_abs_err_c1_cold": r["abs_err_c1"]["cold"],
                "sim_unbounded_hit_frac": unb,
                "sim_unbounded_doc_frac": r["sim_unbounded"]["doc_tokens_reused_frac"],
                "realized_vs_unbounded": h["hit_frac"] / unb if unb > 0 else None,
                "ndcg10": h["ndcg@10"],
                "c1_p50_ms": h["c1_p50_ms"],
                "c16_req_per_s": h["c16_req_per_s"],
                "c16_p50_ms": h["c16_p50_ms"],
                "c16_p95_ms": h["c16_p95_ms"],
            }
        t3full = trace_stats["datasets"][ds]["traces"]["t3"]
        t3 = t3full["repeats"]
        out[ds] = {
            "label": DS_LABEL[ds],
            "n_requests": t3["n_requests"],
            "n_queries": t3["n_queries"],
            "unique_docs": t3["unique_docs_id"],
            "repeat_frac_id": rep["repeat_frac_id"],
            "repeat_frac_content": rep["repeat_frac_content"],
            "reuse_distance_p50": rep["reuse_distance_requests"]["p50"],
            "reuse_distance_p90": rep["reuse_distance_requests"]["p90"],
            "prompt_len_df_mean": t3full["prompt_len"]["df"]["mean"],
            "df_cache_len_mean": t3full["df_cache_len"]["mean"],
            "occurrences_per_doc": t3["occurrences_per_doc_id"],
            "by_setting": by_setting,
        }
    return {
        "vllm_version": vllm.get("vllm", {}).get("version") if isinstance(vllm.get("vllm"), dict) else vllm.get("vllm"),
        "block_size": blocks.pop(),
        "settings": [{"id": s, "label": lab, "kv_cache_tokens": int(cap[s]["kv_cache_tokens"]),
                      "num_gpu_blocks": int(cap[s]["num_gpu_blocks"])} for s, lab in SETTINGS],
        "datasets": out,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "app" / "data"))
    args = ap.parse_args()

    cfg = load_config()
    datasets = list(cfg.datasets)
    assert set(datasets) <= set(DS_LABEL), datasets
    paths = {n: cfg.paths.results_dir / "metrics" / f"{n}.json" for n in SOURCES}
    data = {n: load_json(paths[n]) for n in SOURCES}
    ri = run_info()
    out = Path(args.out)

    views = {
        "overview": (["lora"], export_overview(data["lora"], datasets)),
        "quant": (["quant", "storage"], export_quant(data["quant"], data["storage"], datasets)),
        "pareto": (["combined_summary", "combined", "quant"],
                   export_pareto(data["combined_summary"], data["combined"], data["quant"], datasets)),
        "storage": (["storage", "combined_summary"],
                    export_storage(data["storage"], data["combined_summary"], datasets)),
        "trace3": (["vllm", "trace_stats"], export_trace3(data["vllm"], data["trace_stats"], datasets)),
        "disk": (["disk"], export_disk(data["disk"])),
        "ablation": (["lora_long"], export_ablation(data["lora_long"], datasets)),
    }
    for name, (src, body) in views.items():
        size = write({"provenance": provenance(src, paths, data, ri), **body}, out / f"{name}.json")
        print(f"wrote {out / name}.json ({size:,} bytes)")

    # Spot checks against the README tables.
    q = {f["id"]: f for f in views["quant"][1]["formats"]}
    for ds in datasets:
        k = q[HEADLINE_FORMAT]["by_ds"][ds]
        print(f"[quant] {ds}: int4_kivi nDCG {k['ndcg10']:.4f} d {k['d_ndcg10']:+.4f} "
              f"{k['mib_per_doc']:.2f} MiB/doc {k['ratio_vs_bf16']:.2f}x verdict {k['verdict']}")
    pv = views["pareto"][1]
    pts = {p["id"]: p for p in pv["points"]}
    for ds in datasets:
        rows = [(pid, p["by_ds"][ds]) for pid, p in pts.items()]
        below = [pid for pid, r in rows if r["d_ndcg10"] < SPOT_VIEW_BOTTOM]
        low = min(rows, key=lambda t: t[1]["d_ndcg10"])
        front = [pid for pid, r in rows if r["point_frontier"]]
        print(f"[pareto] {ds}: {len(rows)} points, {len(below)} below {SPOT_VIEW_BOTTOM} "
              f"(lowest {low[0]} {low[1]['d_ndcg10']:+.4f}); point frontier {front}")
        for pid in ("q:int4_kivi", "p:uniform_r75", "p:attn_b_r25", HEADLINE_POINT, "c:uniform_r75_fp8_tensor"):
            r = pts[pid]["by_ds"][ds]
            print(f"[pareto] {ds}: {pid:<26} {r['mib_per_doc']:6.2f} MiB {r['ratio_vs_bf16']:.2f}x "
                  f"d {r['d_ndcg10']:+.4f} [{r['ndcg10_ci'][0]:+.4f}, {r['ndcg10_ci'][1]:+.4f}] {r['verdict']}")
        for name, n in pv["named"][ds].items():
            print(f"[pareto] {ds}: named {name}: {n['b']} - {n['a']} = {n['d_ndcg10']:+.4f} "
                  f"[{n['ndcg10_ci'][0]:+.4f}, {n['ndcg10_ci'][1]:+.4f}]")
    print(f"[pareto] frontier rule labels: {pv['frontier']}")
    st = views["storage"][1]
    for f in st["formats"]:
        print(f"[storage] {f['id']:<10} a {f['a_bytes']:>8.0f} B  b {f['b_bytes_per_token']:>8.1f} B/tok  "
              f"c {f['c_bytes_per_group']:>9.1f} B/group  fit err max {f['fit_max_rel_err']:.2e}")
    fitd = {f["id"]: f for f in st["formats"]}
    for a in st["pruned"]:
        f = fitd[a["base"]]
        k = min(300, max(math.floor(a["retention"] * 300 + 0.5), a["min_kept"]))
        per_doc = f["a_bytes"] + f["b_bytes_per_token"] * k + f["c_bytes_per_group"] * math.ceil(k / st["group"])
        tb = (st["shared_file_bytes"] + 1_000_000 * per_doc) / 1e12
        print(f"[storage] {a['id']:<26} on {a['base']} fit, max rel err vs real next_pos {a['fit_max_rel_err']:.2e}; "
              f"1M x 300 tokens: kept {k}, {per_doc / 2**20:.2f} MiB/doc, {tb:.1f} TB")
    for p in st["presets"]:
        worst = max(abs(v) for v in p["fit_rel_err"].values())
        rel = "  ".join(f"{k.split(':')[-1]} {v:+.2e}" for k, v in p["fit_rel_err"].items() if ":" in k)
        print(f"[storage] {p['id']}: corpus total from fit vs actual, worst rel err {worst:.2e}; pruned arms {rel}")
        assert worst < 1e-2, p["fit_rel_err"]
    dk = views["disk"][1]
    r = dk["recompute"]
    print(f"[disk] {dk['gpu']}, {dk['n_docs']} docs; recompute p50 {r['p50']:.2f} ms, mean {r['mean']:.2f}; flags {dk['flags']}")
    for a in dk["arms"]:
        sm = a["stage_mean"]
        print(f"[disk] {a['id']:<24} {a['mib_per_doc']:6.2f} MiB  cold p50 {a['cold_p50']:5.1f} (p95 {a['cold_p95']:5.1f})  "
              f"warm {a['warm_p50']:5.1f}  {a['cold_over_recompute_p50']:.2f}x  stage means "
              + " ".join(f"{k} {sm[k]:.1f}" for k in DISK_STAGES)
              + f" = {sum(sm.values()):.1f}  resident max {a['resident_before_max']}  checks {a['checks']}")
    ab = views["ablation"][1]
    print(f"[ablation] primary label (SciFact): {ab['primary_label_scifact']}")
    for ds in datasets:
        d = ab["datasets"][ds]
        s_ = d["systems"]
        g, gl = d["gap_change"], d["gate_long"]
        print(f"[ablation] {ds}: " + " ".join(f"{k} {v['ndcg10']:.4f}" for k, v in s_.items()))
        print(f"[ablation] {ds}: gate long {gl['d_ndcg10']:+.4f} pass {gl['pass']}; gap change {g['d_ndcg10']:+.4f} "
              f"[{g['ndcg10_ci'][0]:+.4f}, {g['ndcg10_ci'][1]:+.4f}] {g['label']}; df long-P4 "
              f"{d['df_long_vs_p4']['d_ndcg10']:+.4f} {d['df_long_vs_p4']['ndcg10_ci']}; qf long-P4 "
              f"{d['qf_long_vs_p4']['d_ndcg10']:+.4f} {d['qf_long_vs_p4']['ndcg10_ci']}; qf drop flag {d['qf_long_vs_orig']['drop_flag']}")
    t3 = views["trace3"][1]
    for ds in datasets:
        d = t3["datasets"][ds]
        s = d["by_setting"]
        print(f"[trace3] {ds}: repeat {d['repeat_frac_id']:.3f}  hit qf {s['qf']['hit_frac']:.3f} "
              f"df {s['df']['hit_frac']:.3f} fp8 {s['df_fp8']['hit_frac']:.3f}  "
              f"df unbounded {s['df']['sim_unbounded_hit_frac']:.3f}")


if __name__ == "__main__":
    main()