# scripts/13_make_plots.py
"""Phase 9.1: static figures for the README and the post.

Reads committed summaries only (no hand-typed numbers):
  results/metrics/combined_summary.json  -> pareto:  stored KV size vs delta nDCG@10, all Phase 5/6/7 points
  results/metrics/vllm.json              -> serving: trace 3 ladder (repeats -> unlimited sim -> FP8 -> BF16 -> query-first)
  results/metrics/disk.json              -> disk:    cold load (stage means, stacked) vs recompute
Writes results/plots/{name}_{theme}.{png,svg} and results/plots/plots.json (provenance + spot checks).
Reruns on the same inputs are byte-identical (Agg, fixed svg hashsalt, no dates in metadata).
"""
from __future__ import annotations

import argparse
import hashlib
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

from marginkv.config import REPO_ROOT  # noqa: E402
from marginkv.eval.paired import ONE_POINT  # noqa: E402
from marginkv.utils.io import ensure_dir, load_json, run_info, save_json  # noqa: E402

SRC = {
    "pareto": "results/metrics/combined_summary.json",
    "serving": "results/metrics/vllm.json",
    "disk": "results/metrics/disk.json",
}

# Reference palette (dataviz skill): first three categorical slots validate all-pairs in both modes.
THEMES = {
    "light": dict(surface="#ffffff", text="#191919", muted="#666666", grid="#e6e6e6", axis="#b3b3b3",
                  band="#ececec", context="#b8b8b8", diag="#9c9c9c",
                  s1="#257de0", s2="#f47230", s3="#00b894", s4="#f2a600"),
    "dark": dict(surface="#0d1117", text="#efefef", muted="#9c9c9c", grid="#262c35", axis="#4a515c",
                 band="#1c222b", context="#5a616b", diag="#7d838c",
                 s1="#338ced", s2="#e76624", s3="#00a888", s4="#d28e05"),
}

DS_LABEL = {"scifact": "SciFact", "nfcorpus": "NFCorpus"}
FMT = {"bf16": "BF16", "fp8_tensor": "FP8 per-tensor", "fp8_head": "FP8 per-head", "int8_tok": "INT8",
       "int4_kivi": "INT4 KIVI", "int4_tok": "INT4 per-token"}
METH = {"uniform": "uniform", "boundary": "boundary", "attn_a": "attn (a)", "attn_b": "attn (b)",
        "random": "random", "attn_h2o": "H2O"}
KIND_LABEL = {"quant": "Quantization", "prune": "Token pruning", "combined": "Pruning + quantization"}
KIND_COLOR = {"quant": "s1", "prune": "s2", "combined": "s3"}
KIND_MARKER = {"quant": "o", "prune": "s", "combined": "D"}

# Direct labels only for the points the story uses: id -> (label, dx, dy) in points.
# Direct labels for the points the story uses, per dataset: id -> (label, text x MiB, text y, ha).
# Text sits in empty corners with a leader line to the point (layout only, not data).
CALLOUTS = {
    "scifact": {
        "q:bf16": ("BF16", 26.4, 0.004, "center"),
        "q:int4_kivi": ("INT4 KIVI", 4.0, 0.0075, "center"),
        "p:uniform_r75": ("uniform 75%", 21.0, 0.0075, "left"),
        "c:uniform_r75_int4_kivi": ("75% + INT4", 0.8, -0.016, "left"),
        "c:uniform_r75_fp8_tensor": ("75% + FP8", 0.8, -0.021, "left"),
    },
    "nfcorpus": {
        "q:bf16": ("BF16", 26.4, 0.004, "center"),
        "q:int4_kivi": ("INT4 KIVI", 4.0, 0.0075, "center"),
        "p:uniform_r75": ("uniform 75%", 21.5, 0.0075, "left"),
        "c:uniform_r75_int4_kivi": ("75% + INT4", 0.8, -0.008, "left"),
        "c:uniform_r75_fp8_tensor": ("75% + FP8", 0.8, -0.013, "left"),
    },
}
# Pruning methods share one size per retention; spread them horizontally (MiB) so their CIs don't stack.
DODGE = {"uniform": -0.625, "boundary": -0.375, "attn_a": -0.125, "attn_b": 0.125, "random": 0.375, "attn_h2o": 0.625}

DISK_ORDER = ["bf16", "fp8_tensor", "fp8_head", "int8_tok", "int4_kivi", "int4_tok",
              "uniform_r75_fp8_tensor", "uniform_r75_int4_kivi"]
DISK_LABEL = {**FMT, "uniform_r75_fp8_tensor": "75% + FP8", "uniform_r75_int4_kivi": "75% + INT4"}
STAGES = [("read", "Read file", "s1"), ("parse", "Parse", "s2"), ("h2d", "Host to GPU", "s3"), ("decode", "Decode", "s4")]

MINUS = "\u2212"


def signed(v: float, nd: int = 3) -> str:
    s = f"{v:+.{nd}f}"
    return s.replace("-", MINUS)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pretty(p: dict) -> str:
    kind = p["kind"]
    if kind == "quant":
        return FMT.get(p["format"], p["format"])
    r = f"{round(float(p['retention']) * 100)}%"
    if kind == "prune":
        return f"{METH.get(p['method'], p['method'])} {r}"
    return f"{r} + {FMT.get(p['format'], p['format'])}"


def style(t: dict) -> None:
    plt.rcdefaults()
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "text.color": t["text"], "axes.labelcolor": t["text"], "axes.edgecolor": t["axis"],
        "xtick.color": t["muted"], "ytick.color": t["muted"], "xtick.labelcolor": t["muted"],
        "ytick.labelcolor": t["muted"],
        "figure.facecolor": t["surface"], "axes.facecolor": t["surface"], "savefig.facecolor": t["surface"],
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": t["grid"], "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "svg.hashsalt": "marginkv", "svg.fonttype": "path",
    })


def save(fig, out: Path, name: str, theme: str, formats: list[str], dpi: int) -> list[Path]:
    paths = []
    for f in formats:
        p = out / f"{name}_{theme}.{f}"
        md = {"Date": None} if f == "svg" else {"Software": None}
        fig.savefig(p, dpi=dpi, metadata=md, bbox_inches="tight", pad_inches=0.15)
        paths.append(p)
    plt.close(fig)
    return paths


# ---------------------------------------------------------------- Fig 1: storage vs quality
def fig_pareto(cs: dict, t: dict, zoom: float):
    dss = list(cs["datasets"])
    # Top of the y range: highest CI end of any in-view point, rounded up to 0.005.
    hi = 0.0
    for ds in dss:
        for p in cs["datasets"][ds]["points"].values():
            ci = p.get("ndcg10_ci")
            if ci and p["d_ndcg10"] is not None and float(p["d_ndcg10"]) >= zoom:
                hi = max(hi, float(ci[1]))
    top = max(0.005, math.ceil((hi + 0.001) / 0.005) * 0.005)
    xmax = max(float(p["mib_per_doc"]) for ds in dss for p in cs["datasets"][ds]["points"].values())
    xlim = (0, math.ceil(xmax) + 2)
    dodge_max = max(abs(v) for v in DODGE.values())

    fig, axes = plt.subplots(1, len(dss), figsize=(11, 5.0), sharey=True)
    axes = list(axes) if len(dss) > 1 else [axes]
    checks = {}
    for ax, ds in zip(axes, dss):
        d = cs["datasets"][ds]
        m = float(d["margin"])
        ax.set_xlim(*xlim)
        ax.set_ylim(zoom, top)
        ax.axhspan(-m, m, color=t["band"], lw=0, zorder=0)
        ax.axhline(0, color=t["axis"], lw=0.8, zorder=1)
        ax.axhline(-ONE_POINT, color=t["muted"], lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(xlim[1], -ONE_POINT, f"{MINUS}1 point ", ha="right", va="bottom", fontsize=8, color=t["muted"])
        ax.text(xlim[0] + 0.2, m, f"\u00b1{m:g} margin", ha="left", va="bottom", fontsize=8, color=t["muted"])

        below, shown = [], 0
        for pid, p in d["points"].items():
            x = float(p["mib_per_doc"])
            if p["kind"] == "prune":
                x += DODGE.get(p["method"], 0.0)
            y = float(p["d_ndcg10"]) if p["d_ndcg10"] is not None else 0.0
            ci = p.get("ndcg10_ci")
            if pid == "q:bf16" or p.get("verdict") == "baseline":
                y = 0.0
                ax.plot(x, y, marker="*", ms=12, color=t["text"], mec=t["surface"], mew=1, zorder=5)
                shown += 1
            else:
                diag = bool(p.get("diagnostic"))
                color = t["diag"] if diag else t[KIND_COLOR[p["kind"]]]
                face = "none" if diag else color
                if y < zoom:
                    below.append((pid, p, y))
                    ax.plot(x, zoom, marker="v", ms=7, mfc=face, mec=color, clip_on=False, zorder=4)
                    continue
                if ci:
                    ax.errorbar(x, y, yerr=[[y - float(ci[0])], [float(ci[1]) - y]], fmt="none", ecolor=color,
                                elinewidth=1, capsize=0, alpha=0.35 if p["kind"] == "prune" else 0.55, zorder=2)
                ax.plot(x, y, marker=KIND_MARKER[p["kind"]], ms=7, mfc=face,
                        mec=color if diag else t["surface"], mew=1.2 if diag else 0.9, zorder=3)
                shown += 1
            if pid in CALLOUTS.get(ds, {}):
                lab, tx, ty, ha = CALLOUTS[ds][pid]
                ax.annotate(lab, xy=(x, y), xytext=(tx, ty), textcoords="data", ha=ha, va="center",
                            fontsize=8.5, color=t["text"], zorder=6,
                            arrowprops=dict(arrowstyle="-", color=t["muted"], lw=0.6, shrinkA=2, shrinkB=5))
                checks[f"{ds}:{pid}"] = {"mib_per_doc": round(float(p["mib_per_doc"]), 3), "d_ndcg10": round(y, 4)}
        assert shown + len(below) == len(d["points"]), (ds, shown, len(below), len(d["points"]))
        if below:
            pid, p, y = min(below, key=lambda z: z[2])
            ax.text(0.01, 0.015, f"\u25bc {len(below)} points below {signed(zoom)} (lowest: {pretty(p)}, {signed(y)})",
                    transform=ax.transAxes, fontsize=8, color=t["muted"], va="bottom")
        ax.set_title(f"{DS_LABEL.get(ds, ds)} ({d['num_queries']} queries)")
        ax.set_xlabel("Packed KV per document (MiB, corpus mean)")
        ax.yaxis.set_major_locator(MultipleLocator(0.005))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: signed(v)))
        checks[f"{ds}:n_points"] = len(d["points"])
        checks[f"{ds}:n_below"] = len(below)
    axes[0].set_ylabel("\u0394 nDCG@10 vs BF16 cache (95% CI)")

    handles = [Line2D([], [], ls="", marker=KIND_MARKER[k], ms=7, mfc=t[KIND_COLOR[k]], mec=t[KIND_COLOR[k]],
                      label=KIND_LABEL[k]) for k in ("quant", "prune", "combined")]
    handles += [Line2D([], [], ls="", marker="s", ms=7, mfc="none", mec=t["diag"], label="H2O (diagnostic)"),
                Line2D([], [], ls="", marker="*", ms=11, color=t["text"], label="BF16 baseline")]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.035), fontsize=9)
    fig.text(0.5, 0.005, f"Pruning methods at one retention have the same size; they are spread "
                         f"\u00b1{dodge_max:g} MiB so their CIs don't overlap.",
             ha="center", va="bottom", fontsize=8, color=t["muted"])
    fig.suptitle("Stored document KV vs ranking quality", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.1, 1, 0.97))
    checks["dodge_max_mib"] = dodge_max
    return fig, checks


# ---------------------------------------------------------------- Fig 2: trace 3 serving ladder
def fig_serving(v: dict, t: dict):
    head, reps, cap = v["trace3_headline"], v["trace3_repeats"], v["capacity"]
    sim = {(r["setting"], r["dataset"]): r for r in v["simulation_vs_measured"] if r["trace"] == "t3"}
    dss = list(head)
    for ds in dss:
        a = sim[("df", ds)]["sim_unbounded"]["doc_tokens_reused_frac"]
        b = sim.get(("df_fp8", ds), {}).get("sim_unbounded", {}).get("doc_tokens_reused_frac", a)
        if abs(a - b) > 1e-9:
            print(f"WARN {ds}: unbounded sim differs between df ({a}) and df_fp8 ({b}); using df", file=sys.stderr)

    def ktok(s):
        return f"{int(float(cap[s]['kv_cache_tokens'])) / 1000:.0f}k-token cache"

    rows = [
        ("Docs that repeat\n(share of requests)", lambda ds: reps[ds]["repeat_frac_id"], "context"),
        ("Unlimited cache\n(simulated)", lambda ds: sim[("df", ds)]["sim_unbounded"]["doc_tokens_reused_frac"], "context"),
        (f"Doc-first, FP8 KV\n({ktok('df_fp8')})", lambda ds: head[ds]["df_fp8"]["doc_tokens_reused_frac"], "s1"),
        (f"Doc-first, BF16 KV\n({ktok('df')})", lambda ds: head[ds]["df"]["doc_tokens_reused_frac"], "s2"),
        (f"Query-first, original\n({ktok('qf')})", lambda ds: head[ds]["qf"]["doc_tokens_reused_frac"], "s3"),
    ]
    fig, axes = plt.subplots(1, len(dss), figsize=(11, 4.4), sharey=True)
    axes = list(axes) if len(dss) > 1 else [axes]
    checks = {}
    for ax, ds in zip(axes, dss):
        for i, (lab, fn, c) in enumerate(rows):
            val = float(fn(ds))
            ax.barh(i, val, height=0.62, color=t[c], zorder=2)
            txt = f" {val * 100:.1f}%"
            if c == "s3":
                txt += f"  (prompt-token hits {float(head[ds]['qf']['hit_frac']) * 100:.1f}%)"
            ax.text(val, i, txt, va="center", fontsize=8.5, color=t["text"])
            checks[f"{ds}:{lab.splitlines()[0]}"] = round(val, 4)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x * 100:.0f}%"))
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(DS_LABEL.get(ds, ds))
        ax.set_xlabel("Document tokens served from cache (trace 3, cold, c=16)")
    fig.suptitle("Documents repeat, but cache capacity decides how much KV is reused (vLLM, 64-token blocks)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig, checks


# ---------------------------------------------------------------- Fig 3: disk load vs recompute
def fig_disk(dk: dict, t: dict):
    arms, rec = dk["arms"], dk["recompute_ms"]
    order = [a for a in DISK_ORDER if a in arms] + [a for a in arms if a not in DISK_ORDER]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    checks, notes = {}, []
    xmax = 0.0
    for i, a in enumerate(order):
        s = arms[a]
        left = 0.0
        for key, _, c in STAGES:
            w = float(s["cold"][key]["mean"])
            ax.barh(i, w, left=left, height=0.62, color=t[c], edgecolor=t["surface"], linewidth=1.2, zorder=2)
            left += w
        p50 = float(s["cold"]["total"]["p50"])
        ratio = float(s["cold_over_recompute_p50"])
        ax.plot(p50, i, marker="|", ms=18, mew=2.2, color=t["text"], zorder=4)
        notes.append((i, f"p50 {p50:.1f} ms \u00b7 {ratio:.2f}x"))
        xmax = max(xmax, left, p50)
        checks[a] = {"cold_p50_ms": round(p50, 2), "ratio_p50": round(ratio, 3),
                     "stage_mean_sum_ms": round(left, 2), "mib": round(float(s["mib_per_doc_mean"]), 2)}
    labels = [f"{DISK_LABEL.get(a, a)} \u00b7 {float(arms[a]['mib_per_doc_mean']):.1f} MiB" for a in order]
    ax.set_yticks(range(len(order)), labels)
    ax.set_ylim(len(order) - 0.5, -1.6)
    xr = math.ceil((xmax * 1.35) / 10) * 10
    ax.set_xlim(0, xr)
    for i, txt in notes:  # right-aligned column at the edge, clear of the recompute line
        ax.text(xr, i, txt, va="center", ha="right", fontsize=8.5, color=t["text"])
    rp = float(rec["p50"])
    ax.axvline(rp, color=t["text"], lw=1.2, ls=(0, (4, 3)), zorder=3)
    ax.text(rp, -1.0, f"  recompute (prefill) p50 {rp:.1f} ms (mean {float(rec['mean']):.1f})",
            va="center", ha="left", fontsize=8.5, color=t["text"])
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Cold load per document, ms")
    st = dk.get("settings", {})
    sub = ", ".join(x for x in [st.get("gpu"), f"{st['n_docs']:,} docs" if st.get("n_docs") else None] if x)
    ax.set_title("Loading a stored KV vs recomputing it" + (f" ({sub})" if sub else ""))
    handles = [Patch(color=t[c], label=f"{lab} (mean)") for _, lab, c in STAGES]
    handles.append(Line2D([], [], ls="", marker="|", ms=14, mew=2.2, color=t["text"], label="Cold total p50"))
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0), fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    checks["recompute"] = {"mean": round(float(rec["mean"]), 2), "p50": round(rp, 2)}
    return fig, checks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "plots"))
    ap.add_argument("--themes", nargs="+", default=["light", "dark"], choices=list(THEMES))
    ap.add_argument("--formats", nargs="+", default=["png", "svg"], choices=["png", "svg"])
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--zoom", type=float, default=-0.035, help="bottom of the pareto y axis")
    args = ap.parse_args()

    out = ensure_dir(Path(args.out))
    data = {k: load_json(REPO_ROOT / p) for k, p in SRC.items()}
    sources = [{"path": p, "sha256": sha256(REPO_ROOT / p),
                "git_commit": data[k].get("run_info", {}).get("git_commit")} for k, p in SRC.items()]
    builders = {"pareto": lambda t: fig_pareto(data["pareto"], t, args.zoom),
                "serving": lambda t: fig_serving(data["serving"], t),
                "disk": lambda t: fig_disk(data["disk"], t)}

    figures, spot = [], {}
    for theme in args.themes:
        t = THEMES[theme]
        style(t)
        for name, build in builders.items():
            fig, checks = build(t)
            spot[name] = checks  # identical across themes
            for p in save(fig, out, name, theme, args.formats, args.dpi):
                figures.append({"name": name, "theme": theme, "file": str(p.relative_to(REPO_ROOT)),
                                "sha256": sha256(p), "source": SRC[name]})
                print(f"wrote {p.relative_to(REPO_ROOT)}")

    save_json({"run_info": run_info(), "phase": "9.1", "matplotlib": matplotlib.__version__,
               "settings": {"themes": args.themes, "formats": args.formats, "dpi": args.dpi, "zoom": args.zoom,
                            "one_point": ONE_POINT},
               "sources": sources, "figures": figures, "spot_checks": spot}, out / "plots.json")

    print("\nspot checks")
    for name, checks in spot.items():
        for k, v in checks.items():
            print(f"  {name:8s} {k}: {v}")


if __name__ == "__main__":
    main()