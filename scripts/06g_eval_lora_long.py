# scripts/06g_eval_lora_long.py
"""Phase 8b.5: evaluate the ablation B LoRAs (06f) on BEIR, full prompt, exactly as 06c scored Phase 4.

Scoring reuses 06c's build_inputs / score_run (loaded from the script file), so inputs, batching and numerics
match Phase 4; inputs are asserted equal to the frozen Phase 4 LoRA score files. Comparisons follow 06f RULES:
primary = gap change I = (df_long - qf_long) - (df_p4 - qf_p4) via paired.interaction, labeled on SciFact;
secondary = order gate on the long arms, each long arm vs its Phase 4 arm and vs the original query-first model.
Outputs: results/scores/qwen3_lora_long_{qf,dfB}_{ds}.json, results/metrics/lora_long.json.
--smoke N (+ --model-root) writes under artifacts/smoke/ only.
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import gc
import importlib.util
from pathlib import Path

import numpy as np
import torch

from marginkv.config import load_config
from marginkv.data.beir_loader import load_beir
from marginkv.eval import paired
from marginkv.eval.rerank import evaluate_rerank
from marginkv.models import qwen3_reranker as qr
from marginkv.train import data as td
from marginkv.utils.device import get_device, get_dtype
from marginkv.utils.io import ensure_dir, load_json, load_pt, run_info, save_json
from marginkv.utils.seed import set_seed
from marginkv.utils.timing import summarize_ms

HERE = Path(__file__).resolve().parent


def load_script(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S06C = load_script("s06c", "06c_eval_lora.py")
S06F = load_script("s06f", "06f_train_lora_long.py")

PHASE = "8b.5"
GATE = 0.01
MERGE_TOL = 1e-3
ARMS = {  # arm -> (lora_long subdir, frozen Phase 4 score file with the same inputs, prompt order)
    "qf": ("qf", "qwen3_lora_qf_{ds}.json", "query_first"),
    "dfB": ("df", "qwen3_lora_dfB_{ds}.json", "doc_first"),
}


def label(ci):
    lo, hi = ci
    return "supported" if lo > 0 else ("not_supported" if hi < 0 else "not_shown")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["dfB", "qf"], choices=list(ARMS))
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--model-root", default=None, help="default artifacts/lora_long")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    set_seed(cfg.seed)
    depth, bs = cfg.rerank.depth, cfg.rerank.batch_size
    smoke = args.smoke > 0
    R, A = cfg.paths.results_dir, cfg.paths.artifacts_dir
    root = Path(args.model_root) if args.model_root else A / "lora_long"
    score_dir = ensure_dir(A / "smoke" / "scores" if smoke else R / "scores")
    partial_dir = ensure_dir(A / ("smoke_partial" if smoke else "scores_partial"))
    metrics_path = ensure_dir(A / "smoke" / "metrics" if smoke else R / "metrics") / "lora_long.json"
    device, dtype = get_device(cfg.runtime.device), get_dtype(cfg.runtime.dtype)
    info = run_info()

    data = {}
    for name in cfg.datasets:
        art = load_pt(A / "tokenized" / f"{name}_qwen3.pt")
        dfart = load_pt(A / "tokenized" / f"{name}_qwen3_df.pt")
        if dfart["base_content_sha256"] != art["content_sha256"]:
            raise SystemExit(f"[{name}] seam artifact does not match the Phase 2 artifact")
        qids = art["query_order"][:args.smoke] if smoke else art["query_order"]
        data[name] = (art, dfart, qids)

    long_scores, model_info = {name: {} for name in cfg.datasets}, {}
    for arm in args.arms:
        ldir, ref_tpl, porder = ARMS[arm]
        mdir = root / ldir / "merged"
        merge_info = load_json(mdir / "marginkv_merge.json")
        files = {p: td.sha256_file(mdir / p) for p in merge_info["files_sha256"]}
        if files != merge_info["files_sha256"]:
            raise SystemExit(f"[{arm}] merged weights do not match marginkv_merge.json")
        mdiff = merge_info["max_abs_diff_merged_fp32_vs_unmerged"]
        if mdiff > MERGE_TOL:
            raise SystemExit(f"[{arm}] fp32 merged vs unmerged {mdiff:.3g} > {MERGE_TOL}: merge looks broken")
        model_info[arm] = {"model_dir": str(mdir), "model_files_sha256": files,
                           "merge_fp32_vs_unmerged": mdiff,
                           "merge_bf16_vs_fp32": merge_info.get("max_abs_diff_bf16_vs_fp32")}
        model = None
        for name in cfg.datasets:
            art, dfart, qids = data[name]
            tag = f"[{name} lora_long_{arm}]"
            pairs, seqs = S06C.build_inputs(art, dfart, arm, qids)
            in_sha = S06C._sha(seqs)
            if not smoke:
                ref = load_json(R / "scores" / ref_tpl.format(ds=name))
                if ref["inputs_sha256"] != in_sha or ref["batch_size"] != bs:
                    raise SystemExit(f"{tag} inputs or batch size differ from {ref_tpl.format(ds=name)}")
            path = score_dir / f"qwen3_lora_long_{arm}_{name}.json"
            if path.exists() and not args.force:
                old = load_json(path)
                if old["inputs_sha256"] == in_sha and old["model_files_sha256"] == files:
                    print(f"{tag} reusing {path}")
                    long_scores[name][arm] = old["scores"]
                    continue
                raise SystemExit(f"{tag} {path} was scored on other inputs or weights. Rerun with --force.")
            if model is None:
                print(f"[lora_long_{arm}] loading {mdir}", flush=True)
                model = qr.load_model(str(mdir), None, device, dtype)
            meta = {"dataset": name, "arm": f"long_{arm}", "inputs_sha256": in_sha, "num_pairs": len(seqs),
                    "batch_size": bs, "chunk_batches": S06C.CHUNK_BATCHES, "device": str(device),
                    "dtype": cfg.runtime.dtype, "model_files_sha256": files}
            ppath = partial_dir / f"qwen3_lora_long_{arm}_{name}.json"
            if args.force and ppath.exists():
                ppath.unlink()
            out, ms = S06C.score_run(model, seqs, bs, device, ppath, meta, tag)
            if not np.all(np.isfinite(out["log_odds"])):
                raise SystemExit(f"{tag} non-finite scores. Paste the log.")
            nest = {k: {} for k in S06C.KEYS}
            for (q, d), *vals in zip(pairs, *(out[k] for k in S06C.KEYS)):
                for k, x in zip(S06C.KEYS, vals):
                    nest[k].setdefault(q, {})[d] = round(float(x), 6)
            total_s = sum(ms) / 1000
            save_json({
                "run_info": info, "phase": PHASE, "model": f"qwen3_lora_long_{arm}", "arm": arm,
                "prompt_order": porder, "base": {"name": cfg.models.qwen3.name, "revision": cfg.models.qwen3.revision},
                "model_dir": str(mdir), "model_files_sha256": files,
                "train_artifact_sha256": S06F.ARTIFACT_SHA, "training_rules_sha256": S06F.RULES_SHA,
                "dataset": name, "num_pairs": len(seqs), "batch_size": bs, "chunk_batches": S06C.CHUNK_BATCHES,
                "device": str(device), "dtype": cfg.runtime.dtype, "inputs_sha256": in_sha, "depth": depth,
                "smoke_queries": args.smoke or None, "score_key": "log_odds", "aux_key": "p_yes",
                "timing": {"total_s": round(total_s, 2), "pairs_per_s": round(len(seqs) / total_s, 3),
                           "batch_ms": summarize_ms(ms)},
                "query_order": qids, "scores": nest["log_odds"], "aux": nest["p_yes"],
                "logit_yes": nest["logit_yes"], "logit_no": nest["logit_no"],
            }, path)
            ppath.unlink(missing_ok=True)
            print(f"{tag} saved {path}  ({len(seqs) / total_s:.2f} pairs/s)", flush=True)
            long_scores[name][arm] = nest["log_odds"]
        if model is not None:
            del model
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()

    per_ds = {}
    for name in cfg.datasets:
        art, dfart, qids = data[name]
        ds = load_beir(name, split=cfg.split, data_dir=str(cfg.paths.data_dir), download=False)
        cand = load_json(R / "candidates" / f"{name}.json")
        cs = {q: cand["candidates"][q] for q in qids}
        qrels = {q: ds.qrels[q] for q in qids}
        systems = {"orig_qf": load_json(R / "scores" / f"qwen3_{name}.json")["scores"],
                   "qf_p4": load_json(R / "scores" / f"qwen3_lora_qf_{name}.json")["scores"],
                   "df_p4": load_json(R / "scores" / f"qwen3_lora_dfB_{name}.json")["scores"]}
        if "qf" in long_scores[name]:
            systems["qf_long"] = long_scores[name]["qf"]
        if "dfB" in long_scores[name]:
            systems["df_long"] = long_scores[name]["dfB"]
        ev = {k: evaluate_rerank(cs, {q: s[q] for q in qids}, qrels, depth) for k, s in systems.items()}
        P = {k: e["per_query"] for k, e in ev.items()}
        m = {"num_queries": len(qids),
             "systems": {k: {"mean": e["mean"], "diagnostics": e["diagnostics"]} for k, e in ev.items()},
             "per_query_long": {k: P[k] for k in ("qf_long", "df_long") if k in P}}
        cmp = lambda a, b: paired.compare(P[a], P[b], qids, cfg.seed)  # mean(b - a)
        m["gate_p4"] = {**cmp("qf_p4", "df_p4"), "threshold": GATE}
        if "qf_long" in P:
            m["qf_long_vs_p4"] = cmp("qf_p4", "qf_long")
            m["qf_long_vs_orig"] = {**cmp("orig_qf", "qf_long")}
            m["qf_long_vs_orig"]["drop_flag"] = bool(m["qf_long_vs_orig"]["delta_ndcg@10"] < -GATE)
        if "df_long" in P:
            m["df_long_vs_p4"] = cmp("df_p4", "df_long")
            m["df_long_vs_orig"] = cmp("orig_qf", "df_long")
        if "qf_long" in P and "df_long" in P:
            g = cmp("qf_long", "df_long")
            m["gate_long"] = {**g, "threshold": GATE, "pass": None if smoke else bool(g["delta_ndcg@10"] >= -GATE)}
            inter = paired.interaction(P["qf_p4"], P["qf_long"], P["df_p4"], P["df_long"], qids, cfg.seed,
                                       paired.N_BOOT)
            m["gap_change"] = {**inter, "label_ndcg@10": label(inter["ndcg@10_ci95"])}
        per_ds[name] = m

    training = {}
    for o in ("qf", "df"):
        p = R / "lora_long" / f"train_{o}.json"
        if p.exists() and not smoke:
            t = load_json(p)
            training[o] = {"best": t["state"]["best"], "timing": t.get("timing"), "peak_mem_gb": t.get("peak_mem_gb"),
                           "merge": t.get("merge"), "rules_sha256": t.get("rules_sha256")}

    primary = per_ds.get("scifact", {}).get("gap_change", {}).get("label_ndcg@10")
    gates = [m["gate_long"]["pass"] for m in per_ds.values() if "gate_long" in m]
    report = {"run_info": info, "phase": PHASE, "rules": S06F.RULES, "rules_sha256": S06F.RULES_SHA,
              "train_artifact_sha256": S06F.ARTIFACT_SHA, "smoke_queries": args.smoke or None, "depth": depth,
              "models": model_info, "training": training, "primary_label_scifact": primary,
              "order_gate_long_pass_all": None if smoke or len(gates) != len(cfg.datasets) else all(gates),
              "datasets": per_ds}
    if report["rules_sha256"] != td.content_sha256(S06F.RULES):
        raise SystemExit("06f RULES changed since import?")
    save_json(report, metrics_path)

    print(f"\nmetrics -> {metrics_path}" + ("   (SMOKE: pipeline check only)" if smoke else ""))
    for name, m in per_ds.items():
        print(f"\n{name}")
        for k, v in m["systems"].items():
            print(f"  {k:8s} nDCG@10 {v['mean']['ndcg@10']:.4f}  MRR@10 {v['mean']['mrr@10']:.4f}")
        for key, lab in (("gate_p4", "df_p4 - qf_p4"), ("gate_long", "df_long - qf_long"),
                         ("df_long_vs_p4", "df_long - df_p4"), ("qf_long_vs_p4", "qf_long - qf_p4"),
                         ("df_long_vs_orig", "df_long - orig"), ("qf_long_vs_orig", "qf_long - orig")):
            if key in m:
                p = m[key]
                ci = p["ndcg@10_ci95"]
                extra = ""
                if key == "gate_long":
                    extra = "  " + {None: "-", True: "PASS", False: "FAIL"}[p["pass"]]
                if key == "qf_long_vs_orig" and p["drop_flag"]:
                    extra = "  FLAG: qf_long > 0.01 below original"
                print(f"  {lab:18s} dNDCG {p['delta_ndcg@10']:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}]  "
                      f"W/L/T {'/'.join(map(str, p['wlt_ndcg@10']))}{extra}")
        if "gap_change" in m:
            gc_ = m["gap_change"]
            ci = gc_["ndcg@10_ci95"]
            print(f"  gap change (nDCG)  I {gc_['interaction_ndcg@10']:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}]  "
                  f"{gc_['label_ndcg@10']}")
    print(f"\nprimary (SciFact gap change): {primary}   order gate long, all datasets: "
          f"{report['order_gate_long_pass_all']}")


if __name__ == "__main__":
    main()