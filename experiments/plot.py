"""Render Figs. 1-3 from results/*.csv (reads results only; never simulates).

    python experiments/plot.py [fig1] [fig2] [fig3] [--traces a,b]   -> figures/fig1.pdf, ...

Capacities on axes are binary GB (2^30 B), bandwidths decimal GB/s, as in the paper.
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402

from kvcache import config, io  # noqa: E402

SURFACE, INK, INK2, GRID = "#ffffff", "#0b0b0b", "#52514e", "#e4e3df"
BARS = ["#17427a", "#eb6834", "#8ab5e8"]
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "pdf.fonttype": 42,
})


def labels():
    return {n: s["label"] for n, s in io.trace_specs().items()}


def save(fig, path):
    with io.atomic(path) as tmp:        # no CreationDate: the same CSV gives the same file
        fig.savefig(tmp, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def fig1(results, figures):
    rows = io.read_csv(results / "fig1_hit_at_budget.csv")
    rows.sort(key=lambda r: -float(r["lru"]) / float(r["ceiling"]))
    lbl, x = labels(), np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    w = 0.26
    for k, (col, name) in enumerate((("lru", "LRU"), ("best_online", "best online"), ("belady", "Belady"))):
        ax.bar(x + (k - 1) * w, [float(r[col]) for r in rows], w, color=BARS[k],
               edgecolor=SURFACE, linewidth=0.8, label=name)
    ax.hlines([float(r["ceiling"]) for r in rows], x - 1.6 * w, x + 1.6 * w, color=INK, linewidth=1.2,
              label="ceiling")
    gib = float(rows[0]["cap_gib"])
    ax.set_ylabel(f"block hit rate at {gib:.0f} GB")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x, [lbl[r["trace"]] for r in rows], rotation=35, ha="right")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=7, handlelength=1.2,
              columnspacing=0.7)
    save(fig, figures / "fig1.pdf")


def fig2(results, figures):
    rows = io.read_csv(results / "fig2_mrc.csv")
    lbl, specs = labels(), io.trace_specs()
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    markers = "osd^vP*X"
    for k, name in enumerate(specs):
        rs = [r for r in rows if r["trace"] == name]
        if not rs:
            continue
        fam = specs[name]["family"]
        style = dict(mooncake=dict(ls="--", lw=1.2), bailian=dict(ls="-", lw=1.2),
                     coding_agent=dict(ls="-", lw=2.4))[fam]
        ax.plot([float(r["cap_gib"]) for r in rs], [float(r["frac_of_ceiling"]) for r in rs],
                color=SERIES[k], marker=markers[k], markersize=3.5, markevery=3, label=lbl[name], **style)
    ax.axhline(1.0, color=INK2, lw=0.8, ls=":")
    ax.axhline(0.9, color=INK2, lw=0.8, ls=":")
    ax.text(0.8, 0.91, "90% of ceiling", color=INK2, fontsize=6.5, va="bottom")
    gib = config.kv_budget_gib(*io.model_and_hardware())
    ax.axvline(gib, color=INK2, lw=0.8, ls="-.")
    ax.text(gib * 1.1, 0.02, f"{gib:.0f} GB KV budget", color=INK2, fontsize=6.5, va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(0.7, 40960)
    ax.set_xticks([1, 10, 100, 1000, 10000], ["1 GB", "10 GB", "100 GB", "1 TB", "10 TB"])
    ax.set_ylim(0, 1.04)
    ax.set_xlabel("KV cache capacity (192 KB/token)")
    ax.set_ylabel("fraction of achievable\nreuse captured (LRU)")
    ax.legend(ncol=4, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.45, -0.25), handlelength=2.2,
              columnspacing=0.9)
    save(fig, figures / "fig2.pdf")


def fig3(results, figures):
    rows = io.read_csv(results / "fig3.csv")
    caps = sorted({float(r["tier_gib"]) for r in rows})
    bws = sorted({float(r["bw_gbs"]) for r in rows})
    m = np.array([[next(float(r["ttft_ms"]) for r in rows
                        if float(r["tier_gib"]) == c and float(r["bw_gbs"]) == b) for b in bws] for c in caps])
    cmap = LinearSegmentedColormap.from_list("ramp", RAMP)
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    ax.imshow(m, cmap=cmap, origin="lower", aspect="auto")
    lo, hi = m.min(), m.max()
    for i in range(len(caps)):
        for j in range(len(bws)):
            rgb = to_rgb(cmap((m[i, j] - lo) / (hi - lo)))
            lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
            ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if lum < 0.45 else INK, fontweight="bold")
    cap_lbl = ["HBM only" if c == 0 else (f"+{c / 1024:.0f} TB" if c >= 1024 else f"+{c:.0f} GB") for c in caps]
    ax.set_yticks(range(len(caps)), cap_lbl)
    ax.set_xticks(range(len(bws)), [f"{b:g}" for b in bws])
    ax.set_xlabel("2nd-tier bandwidth to the GPU (GB/s)")
    ax.set_ylabel("2nd-tier capacity")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    model, hw = io.model_and_hardware()
    ax.set_title(f"mean TTFT (ms per request), {labels()[rows[0]['trace']]}: "
                 f"{config.kv_budget_gib(model, hw):.0f} GB HBM + inclusive tier",
                 fontsize=7.5, color=INK2)
    save(fig, figures / "fig3.pdf")


if __name__ == "__main__":
    figs = {"fig1": fig1, "fig2": fig2, "fig3": fig3}
    chosen = [a for a in sys.argv[1:] if a in figs]
    sys.argv[1:] = [a for a in sys.argv[1:] if a not in figs]
    args = io.cli(__doc__)
    for name in chosen or figs:
        try:
            figs[name](args.results, args.figures)
        except FileNotFoundError as e:
            print(f"skip {name}: {e.filename} missing")
