# scripts/15_hf_release.py
"""Phase 9.2: release the doc-first LoRA (adapter + merged weights) on the Hugging Face Hub.

Stages, run in order:
  check   offline. Stage files under artifacts/hf_release/{key}/ (hardlinks), write the model cards
          (numbers read from results files), then run each card's scoring snippet exactly as written
          (local path in place of the repo id) and compare it with marginkv's scorer on SciFact pairs:
          token ids must be identical, CPU fp32 log-odds within 1e-4 (adapter).
  upload  create the public repos and upload the staged folders (HF_HUB_OFFLINE=0, write token).
  verify  re-download every repo into a fresh cache, compare each file's sha256 with the staged file,
          and rerun the snippets on the downloaded files.
Writes release/cards/{key}.md and release/hf_release.json.
"""
from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

import peft  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402

from marginkv.config import REPO_ROOT, load_config  # noqa: E402
from marginkv.data.beir_loader import load_beir  # noqa: E402
from marginkv.models import qwen3_reranker as qr  # noqa: E402
from marginkv.retrieval.bm25 import doc_text  # noqa: E402
from marginkv.utils.io import ensure_dir, load_json, load_pt, run_info, save_json  # noqa: E402

STAGE_ROOT = REPO_ROOT / "artifacts" / "hf_release"
REL = REPO_ROOT / "release"
RECORD = REL / "hf_release.json"
DS = ("scifact", "nfcorpus")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                   "special_tokens_map.json", "added_tokens.json", "chat_template.jinja")
REPO_URL = "https://github.com/ana-lan/marginkv"
APP_URL = "https://marginkv.vercel.app"
LORA_TOL = 1e-4
MINUS = "−"
FENCE = "`" * 3  # markdown code fence, built so this file never contains a literal one


def signed(v: float, nd: int = 4) -> str:
    return f"{v:+.{nd}f}".replace("-", MINUS)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def specs(user: str, with_qf: bool) -> dict:
    s = {
        "lora": {"repo": f"{user}/marginkv-qwen3-reranker-0.6b-docfirst-lora", "src": "artifacts/lora/df/best",
                 "files": ["adapter_config.json", "adapter_model.safetensors"], "snippet": "lora"},
        "merged": {"repo": f"{user}/marginkv-qwen3-reranker-0.6b-docfirst", "src": "artifacts/lora/df/merged",
                   "files": ["config.json", "generation_config.json", "model.safetensors", "marginkv_merge.json"],
                   "snippet": "merged", "tokenizer": True},
    }
    if with_qf:
        s["qf"] = {"repo": f"{user}/marginkv-qwen3-reranker-0.6b-queryfirst-control-lora",
                   "src": "artifacts/lora/qf/best", "files": ["adapter_config.json", "adapter_model.safetensors"],
                   "snippet": None}
    return s


# ---------------------------------------------------------------- the snippet shown on the cards
BODY = '''
INSTRUCTION = {instruction!r}
PREFIX = {prefix!r}
SUFFIX = {suffix!r}
YES, NO = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")


def ids(text):
    return tok(text, add_special_tokens=False)["input_ids"]


def doc_ids(doc):
    """Query-independent part: compute its KV once per document and reuse it. doc = title + " " + text."""
    return ids(PREFIX) + ids(f"<Instruct>: {{INSTRUCTION}}\\n<Document>:") + ids(" " + doc + "\\n")


def query_ids(query):
    return ids("<Query>:") + ids(" " + query) + ids(SUFFIX)


@torch.no_grad()
def score(query, doc):
    """Log-odds of "yes" (higher = more relevant)."""
    x = torch.tensor([doc_ids(doc) + query_ids(query)])
    h = model.model(input_ids=x).last_hidden_state[:, -1].float()
    logits = h @ model.lm_head.weight[[NO, YES]].float().T
    return (logits[0, 1] - logits[0, 0]).item()
'''


def make_snippet(kind: str, model_ref: str, cfg, texts: dict) -> str:
    base, rev = cfg.models.qwen3.name, cfg.models.qwen3.revision
    if kind == "lora":
        head = ("import torch\nfrom peft import PeftModel\nfrom transformers import AutoModelForCausalLM, AutoTokenizer\n\n"
                f'BASE, BASE_REVISION = "{base}", "{rev}"\nADAPTER = "{model_ref}"\n\n'
                "tok = AutoTokenizer.from_pretrained(BASE, revision=BASE_REVISION)\n"
                "model = AutoModelForCausalLM.from_pretrained(BASE, revision=BASE_REVISION, dtype=torch.float32)\n"
                "model = PeftModel.from_pretrained(model, ADAPTER).merge_and_unload().eval()\n")
    elif kind == "merged":
        head = ("import torch\nfrom transformers import AutoModelForCausalLM, AutoTokenizer\n\n"
                f'MODEL = "{model_ref}"\n\n'
                "tok = AutoTokenizer.from_pretrained(MODEL)\n"
                "model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).eval()\n")
    else:
        raise ValueError(kind)
    return head + BODY.format(instruction=texts["instruction"], prefix=texts["prefix"], suffix=texts["suffix"])


# ---------------------------------------------------------------- inputs for the check
def load_inputs(cfg, n: int):
    tdir = cfg.paths.artifacts_dir / "tokenized"
    art = load_pt(tdir / "scifact_qwen3.pt")
    dfart = load_pt(tdir / "scifact_qwen3_df.pt")
    assert dfart["base_content_sha256"] == art["content_sha256"], "seam artifact does not match the Phase 2 artifact"
    pt, inst = art["piece_texts"], art["instruction"]
    texts = {"instruction": inst, "prefix": pt["prefix"], "suffix": pt["suffix"]}
    # The snippet spells out the head and the query tag; make sure they are the artifact's pieces.
    assert pt["df_head"] == f"<Instruct>: {inst}\n<Document>:", repr(pt["df_head"])
    assert dfart["seam_piece_texts"]["df_mid_seam"] == "<Query>:", repr(dfart["seam_piece_texts"])
    beir = load_beir("scifact", cfg.split, data_dir=str(cfg.paths.data_dir), download=False)
    pieces = {**art["pieces"], **dfart["seam_pieces"]}
    pairs = []
    for qid in art["query_order"]:  # first untruncated candidate of each query (exact token parity holds there)
        doc = next((d for d in art["rerank_candidates"][qid] if art["doc_full_len"][d] <= art["max_doc_tokens"]), None)
        if doc is not None:
            pairs.append((qid, doc))
        if len(pairs) >= n:
            break
    rows = [{"qid": q, "doc": d, "query": beir.queries[q], "doc_text": doc_text(beir.corpus[d]),
             "seq": qr.doc_first_seam_ids(pieces, dfart["doc_seam"][d], art["query_df"][q])} for q, d in pairs]
    frozen = load_json(cfg.paths.results_dir / "scores" / "qwen3_lora_dfB_scifact.json")["scores"]
    return texts, rows, frozen


def test_snippet(code: str, rows: list, frozen: dict, strict: bool) -> dict:
    ns: dict = {}
    exec(compile(code, "<model card snippet>", "exec"), ns)  # our own generated code
    assert (ns["YES"], ns["NO"]) == (qr.YES_ID, qr.NO_ID), (ns["YES"], ns["NO"])
    mism = [r["doc"] for r in rows if ns["doc_ids"](r["doc_text"]) + ns["query_ids"](r["query"]) != r["seq"]]
    snip = [ns["score"](r["query"], r["doc_text"]) for r in rows]
    ours = qr.score_sequences(ns["model"], [r["seq"] for r in rows], 8, torch.device("cpu"))["log_odds"]
    fz = [float(frozen[r["qid"]][r["doc"]]) for r in rows]
    out = {"n_pairs": len(rows), "ids_exact": len(rows) - len(mism), "ids_mismatch_docs": mism,
           "dtype": str(next(ns["model"].parameters()).dtype),
           "max_abs_vs_marginkv": float(max(abs(a - b) for a, b in zip(snip, ours))),
           "max_abs_vs_frozen_mps_bf16": float(max(abs(a - b) for a, b in zip(snip, fz))),
           "example": {"qid": rows[0]["qid"], "doc": rows[0]["doc"], "snippet": float(snip[0]),
                       "marginkv": float(ours[0])}}
    out["pass"] = bool(not mism and (out["max_abs_vs_marginkv"] <= LORA_TOL or not strict))
    del ns
    gc.collect()
    return out


# ---------------------------------------------------------------- model cards
def numbers(cfg) -> dict:
    r = cfg.paths.results_dir / "metrics"
    L, Q = load_json(r / "lora.json"), load_json(r / "quant.json")
    S, C = load_json(r / "storage.json"), load_json(r / "combined_summary.json")
    systems = [("bm25", "BM25"), ("qwen3_qf", "Qwen3-Reranker-0.6B, original (query first)"),
               ("lora_qf", "Query-first LoRA (control, same recipe)"), ("qwen3_dfB_zs", "Document first, zero-shot"),
               ("lora_dfB", "**Document first, this adapter**")]
    rows = []
    for key, label in systems:
        cells = [f"{L['datasets'][ds][key]['mean']['ndcg@10']:.4f} / {L['datasets'][ds][key]['mean']['mrr@10']:.4f}"
                 for ds in DS]
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    gate = {}
    for ds in DS:
        g = L["datasets"][ds]["gate"]
        lo, hi = g["ndcg@10_ci95"]
        gate[ds] = f"{signed(g['delta_ndcg@10'])} [{signed(lo)}, {signed(hi)}], {'pass' if g['pass'] else 'fail'}"
        if not g["pass"]:
            miss = -float(g["threshold"]) - float(g["delta_ndcg@10"])
            gate[ds + "_note"] = (f" {'SciFact' if ds == 'scifact' else 'NFCorpus'} misses by {miss:.4f}"
                                  + (" with a CI that includes 0" if lo <= 0 <= hi else "")
                                  + "; reported as a fail, not rounded away.")
    sf = S["datasets"]["scifact"]["formats"]
    pts = {ds: C["datasets"][ds]["points"]["c:uniform_r75_int4_kivi"] for ds in DS}
    int4 = [Q["datasets"][ds]["formats"]["int4_kivi"]["vs_bf16"]["delta_ndcg@10"] for ds in DS]
    return {
        "table": "\n".join(rows), "gate_sci": gate["scifact"], "gate_nfc": gate["nfcorpus"],
        "gate_note": "".join(gate.get(ds + "_note", "") for ds in DS),
        "zs_sci": f"{L['datasets']['scifact']['qwen3_dfB_zs']['mean']['ndcg@10']:.4f}",
        "bf16_mib": f"{sf['bf16']['file_mib_per_doc_mean']:.2f}",
        "int4_mib": f"{sf['int4_kivi']['file_mib_per_doc_mean']:.2f}",
        "int4_ratio": f"{sf['int4_kivi']['ratio_vs_bf16_file']:.2f}",
        "int4_d": f"{signed(int4[0])} / {signed(int4[1])}",
        "c_mib": f"{pts['scifact']['mib_per_doc']:.2f}", "c_ratio": f"{pts['scifact']['ratio_vs_bf16']:.2f}",
        "c_d": f"{signed(pts['scifact']['d_ndcg10'])} / {signed(pts['nfcorpus']['d_ndcg10'])}",
    }


FRONT = """---
license: apache-2.0
base_model: {base}
library_name: {library}
pipeline_tag: text-ranking
datasets:
- Tevatron/msmarco-passage
language:
- en
tags:
- reranker
- lora
- kv-cache
- information-retrieval
- qwen3
- marginkv
---
"""

RESULTS = """## Results

BEIR test sets, BM25 top 100, top 20 reranked, documents truncated to 256 tokens. nDCG@10 / MRR@10:

| System | SciFact | NFCorpus |
|---|---|---|
{table}

Order gate (document first minus the query-first control, needs > {minus}0.01; 95% paired bootstrap CI): SciFact {gate_sci}; NFCorpus {gate_nfc}.{gate_note}

The stored document KV compresses well with this model: INT4 (KIVI-style) {int4_mib} MiB/doc vs {bf16_mib} MiB BF16 ({int4_ratio}x) at {int4_d} nDCG@10 (SciFact / NFCorpus, vs the BF16 cache); with 75% token pruning, {c_mib} MiB ({c_ratio}x) at {c_d}. Details, serving and disk results: [repo]({repo}), [results explorer]({app}).
"""

LAYOUT = """## Prompt layout (this is what the adapter was trained on)

{fence}
cached, query-independent:  <system prefix><Instruct>: {{instruction}}\\n<Document>: {{doc}}\\n
per query:                  <Query>: {{query}}<assistant suffix>
{fence}

Each piece is tokenized separately and the ids are concatenated (see `doc_ids` / `query_ids` below). The newline after the document belongs to the document piece, so text ending in `.` tokenizes as it would naturally. Score = logit("yes") minus logit("no") at the last position. In the evaluation each document was cut to 256 tokens before the newline was added; the snippet does not truncate, and longer documents were not tested. Any other layout gives poor rankings: the base model read document first scores {zs_sci} nDCG@10 on SciFact.

To reuse the document KV, run `doc_ids(doc)` once with `use_cache=True`, keep `past_key_values`, and feed `query_ids(query)` with position ids continuing from `len(doc_ids(doc))`. The repo's `marginkv/kv/cache_ops.py` does this in batches and is checked against full prompts (at most 3e-5 log-odds in fp32).
"""

LIMITS = """## Limitations

- Trained on MS MARCO passages (median 77 tokens), evaluated on BEIR documents truncated to 256 tokens; one model size, two datasets, one seed. A length-matched retrain did not explain the SciFact gap (see the repo).
- Only the default instruction was tested.
- MS MARCO is released for non-commercial research; check its terms before commercial use. The adapter itself follows the base model's Apache-2.0 license.

## Credits

[Qwen3-Reranker](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B); HyperRAG (An et al., 2025, arXiv 2504.02921), which introduced document-side KV reuse for decoder-only rerankers; MS MARCO and the Tevatron copy used for training.
"""

EXAMPLE = ('title, text = "Scurvy", "Scurvy is a disease caused by a lack of vitamin C."\n'
           'print(score("What causes scurvy?", title + " " + text))')


def card(key: str, sp: dict, cfg, texts: dict, nums: dict, all_specs: dict) -> str:
    base, rev = cfg.models.qwen3.name, cfg.models.qwen3.revision
    lc = cfg.lora
    vers = f"transformers {transformers.__version__}, peft {peft.__version__}, torch {torch.__version__}"
    res = RESULTS.format(minus=MINUS, repo=REPO_URL, app=APP_URL, **nums)
    layout = LAYOUT.format(fence=FENCE, zs_sci=nums["zs_sci"])

    if key == "lora":
        snippet = make_snippet("lora", sp["repo"], cfg, texts)
        merged = all_specs["merged"]["repo"]
        body = (
            "\n# MarginKV: document-first LoRA for Qwen3-Reranker-0.6B\n\n"
            "Qwen3-Reranker reads the query before the document, so a document's KV cache cannot be reused across "
            "queries. This adapter retrains it to read the **document first**. Everything before the query is then "
            "query-independent: its KV can be computed once per document, stored (compressed) and reused for every "
            "query.\n\n"
            f"Base model: `{base}` at revision `{rev}`. Merged weights (load directly or serve with vLLM): "
            f"[{merged}](https://huggingface.co/{merged}). Part of [MarginKV]({REPO_URL}).\n\n"
            f"{res}\n{layout}\n"
            "## Usage\n\n"
            f"{FENCE}python\n{snippet}\n{EXAMPLE}\n{FENCE}\n\n"
            f"Tested with {vers} (on transformers 4.x use `torch_dtype=` instead of `dtype=`). The release script "
            f"checks that this exact snippet reproduces the repo's scorer (identical token ids, CPU fp32 log-odds "
            f"within {LORA_TOL:g}).\n\n"
            "## Training\n\n"
            f"Listwise softmax cross-entropy over groups of {lc.group_size} (1 positive, {lc.group_size - 1} hard "
            f"negatives) from `Tevatron/msmarco-passage`, 12,000 training queries; LoRA r {lc.r}, alpha {lc.alpha}, "
            f"dropout {lc.dropout}, on {', '.join(lc.target_modules)}; lr {lc.lr}, {lc.epochs} epoch, "
            f"{lc.groups_per_step} groups per step. Checkpoint chosen by MRR on 1,000 held-out MS MARCO training "
            "queries (never on BEIR). Trained on one RTX 4090; the query-first control used the same recipe and data.\n\n"
            f"{LIMITS}"
        )
        return FRONT.format(base=base, library="peft") + body

    if key == "merged":
        snippet = make_snippet("merged", sp["repo"], cfg, texts)
        lora = all_specs["lora"]["repo"]
        msha = load_json(REPO_ROOT / sp["src"] / "marginkv_merge.json")["files_sha256"]["model.safetensors"]
        serve = (f"vllm serve {sp['repo']} --max-model-len 512 --enable-prefix-caching "
                 "--generation-config vllm --logprobs-mode processed_logprobs")
        body = (
            "\n# MarginKV: document-first Qwen3-Reranker-0.6B (merged)\n\n"
            f"The [document-first LoRA](https://huggingface.co/{lora}) merged into `{base}` (revision `{rev}`): "
            "merged in fp32 on CPU, saved in bf16. This is the exact file behind every compression, serving and disk "
            f"result in [MarginKV]({REPO_URL}) (`model.safetensors` sha256 `{msha}`). Tokenizer files are copied "
            "unchanged from the base model.\n\n"
            f"{res}\n{layout}\n"
            "## Usage (transformers)\n\n"
            f"{FENCE}python\n{snippet}\n{EXAMPLE}\n{FENCE}\n\n"
            "## Serving with vLLM\n\n"
            f"{FENCE}bash\n{serve}\n{FENCE}\n\n"
            "Score with `/v1/completions`: token-id prompts built as above, `max_tokens 1`, `temperature 1.0`, "
            f"`allowed_token_ids [{qr.NO_ID}, {qr.YES_ID}]`, `logprobs 2`; log-odds = logprob(yes) minus "
            "logprob(no). `--generation-config vllm` matters: without it the bundled `generation_config.json` "
            "(top_p 0.95, top_k 20) is applied and the losing token's logprob becomes -inf. The repo's "
            "`marginkv/serving/client.py` does all of this; measured with vLLM 0.34.0 on an RTX 4090.\n\n"
            f"{LIMITS}"
        )
        return FRONT.format(base=base, library="transformers") + body

    body = (
        "\n# MarginKV: query-first control LoRA for Qwen3-Reranker-0.6B\n\n"
        f"Control arm for [the document-first adapter](https://huggingface.co/{all_specs['lora']['repo']}): same "
        "data, recipe and checkpoint rule, original query-first prompt layout. Released only so the order gate can "
        f"be reproduced. Base `{base}` at revision `{rev}`.\n\n"
        f"{res}\n{LIMITS}"
    )
    return FRONT.format(base=base, library="peft") + body


# ---------------------------------------------------------------- stages
def link(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def stage(sp_all: dict, cfg, texts: dict, nums: dict) -> dict:
    if STAGE_ROOT.exists():
        shutil.rmtree(STAGE_ROOT)
    from huggingface_hub import try_to_load_from_cache
    rec = {}
    for key, sp in sp_all.items():
        d, src = ensure_dir(STAGE_ROOT / key), REPO_ROOT / sp["src"]
        for f in sp["files"]:
            link(src / f, d / f)
        if sp.get("tokenizer"):
            for f in TOKENIZER_FILES:  # per-file cache lookup: works offline on a partial (filtered) snapshot
                p = try_to_load_from_cache(cfg.models.qwen3.name, f, revision=cfg.models.qwen3.revision)
                if isinstance(p, str) and Path(p).exists():
                    shutil.copyfile(p, d / f)  # follows the cache symlink
            assert (d / "tokenizer_config.json").exists(), "tokenizer_config.json not in the local HF cache"
        if "adapter_config.json" in sp["files"]:
            ac = load_json(d / "adapter_config.json")
            assert ac["base_model_name_or_path"] == cfg.models.qwen3.name, ac["base_model_name_or_path"]
        if key == "merged":
            for name, h in load_json(d / "marginkv_merge.json")["files_sha256"].items():
                assert sha256(d / name) == h, f"merged {name} sha256 differs from marginkv_merge.json"
        text = card(key, sp, cfg, texts, nums, sp_all)
        (d / "README.md").write_text(text, encoding="utf-8")
        ensure_dir(REL / "cards")
        (REL / "cards" / f"{key}.md").write_text(text, encoding="utf-8")
        for p in d.iterdir():  # no local paths in anything we ship
            if p.suffix in (".json", ".md", ".txt", ".jinja"):
                assert "/Users/" not in p.read_text(encoding="utf-8", errors="ignore"), f"local path in {p.name}"
        rec[key] = {"repo": sp["repo"], "url": f"https://huggingface.co/{sp['repo']}",
                    "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)}
                              for p in sorted(d.iterdir()) if p.is_file()}}
        print(f"staged {key}: {', '.join(sorted(rec[key]['files']))}")
    return rec


def require_online() -> None:
    from huggingface_hub import constants
    if constants.HF_HUB_OFFLINE:
        sys.exit("this stage needs the network: prefix the command with HF_HUB_OFFLINE=0")


def upload(sp_all: dict) -> dict:
    require_online()
    from huggingface_hub import HfApi
    api, out = HfApi(), {}
    commit = (run_info().get("git_commit") or "")[:7]
    for key, sp in sp_all.items():
        d = STAGE_ROOT / key
        assert (d / "README.md").exists(), f"run --stage check first ({d} missing)"
        api.create_repo(sp["repo"], repo_type="model", exist_ok=True, private=False)
        print(f"uploading {key} -> {sp['repo']} ...", flush=True)
        api.upload_folder(folder_path=str(d), repo_id=sp["repo"], repo_type="model",
                          commit_message=f"MarginKV release (marginkv {commit})")
        out[key] = {"repo": sp["repo"], "uploaded_from_commit": commit}
        print(f"  done: https://huggingface.co/{sp['repo']}")
    return out


def verify(sp_all: dict, cfg, texts: dict, rows: list, frozen: dict, staged: dict) -> dict:
    require_online()
    from huggingface_hub import HfApi, snapshot_download
    api, out = HfApi(), {}
    with tempfile.TemporaryDirectory() as tmp:
        for key, sp in sp_all.items():
            path = Path(snapshot_download(sp["repo"], repo_type="model", cache_dir=tmp))
            remote = {p.name: sha256(p) for p in path.iterdir() if p.is_file()}
            want = {n: v["sha256"] for n, v in staged[key]["files"].items()}
            mism = sorted(n for n in want if remote.get(n) != want[n])
            out[key] = {"repo_commit": api.model_info(sp["repo"]).sha, "files_match": not mism,
                        "mismatched_or_missing": mism, "extra_files": sorted(set(remote) - set(want))}
            if sp["snippet"]:
                out[key]["snippet"] = test_snippet(make_snippet(sp["snippet"], str(path), cfg, texts), rows, frozen,
                                                   strict=sp["snippet"] == "lora")
            print(f"verify {key}: files_match={not mism}")
    return out


def report(name: str, s: dict) -> None:
    print(f"{name}: ids {s['ids_exact']}/{s['n_pairs']} exact, vs marginkv {s['max_abs_vs_marginkv']:.2e}, "
          f"vs frozen MPS bf16 {s['max_abs_vs_frozen_mps_bf16']:.3f}, dtype {s['dtype']}, pass {s['pass']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["check", "upload", "verify"])
    ap.add_argument("--user", default="ana-lan")
    ap.add_argument("--with-qf", action="store_true")
    ap.add_argument("--n-pairs", type=int, default=16)
    args = ap.parse_args()

    cfg = load_config()
    torch.manual_seed(cfg.seed)
    sp_all = specs(args.user, args.with_qf)
    rec = load_json(RECORD) if RECORD.exists() else {}
    rec["run_info_" + args.stage] = run_info()
    rec["settings"] = {"user": args.user, "with_qf": args.with_qf, "n_pairs": args.n_pairs, "lora_tol": LORA_TOL,
                       "base": cfg.models.qwen3.name, "base_revision": cfg.models.qwen3.revision}
    bad = []

    if args.stage == "upload":
        rec["upload"] = upload(sp_all)
    elif args.stage == "check":
        texts, rows, frozen = load_inputs(cfg, args.n_pairs)
        nums = numbers(cfg)
        rec["card_numbers"] = nums
        rec["staged"] = stage(sp_all, cfg, texts, nums)
        rec["check"] = {}
        for key, sp in sp_all.items():
            if sp["snippet"]:
                print(f"testing the {key} card snippet on {len(rows)} SciFact pairs (CPU) ...", flush=True)
                s = test_snippet(make_snippet(sp["snippet"], str(STAGE_ROOT / key), cfg, texts), rows, frozen,
                                 strict=sp["snippet"] == "lora")
                rec["check"][key] = s
                report(key, s)
                if not s["pass"]:
                    bad.append(key)
    else:
        assert "staged" in rec, "run --stage check first"
        texts, rows, frozen = load_inputs(cfg, args.n_pairs)
        rec["verify"] = verify(sp_all, cfg, texts, rows, frozen, rec["staged"])
        for key, v in rec["verify"].items():
            if "snippet" in v:
                report(key, v["snippet"])
            if not v["files_match"] or not v.get("snippet", {"pass": True})["pass"]:
                bad.append(key)

    ensure_dir(REL)
    save_json(rec, RECORD)
    if bad:
        sys.exit(f"FAILED: {bad}")
    print(f"ok, wrote {RECORD.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()