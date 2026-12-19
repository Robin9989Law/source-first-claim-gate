"""Nature-style mixed-morphology figures for the cross-dataset manuscript."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch, Patch, Rectangle
from matplotlib.collections import PatchCollection

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "cross_dataset_results.json").read_text())
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

# Nature / NMI family: one cool baseline family, one hero, one strong-partial family.
OURS = "#0F4D92"
OURS_SOFT = "#D7E4F2"
STRONG = "#9A4D8E"
STRONG_SOFT = "#E8D6E4"
TEAL = "#42949E"
FIELD = "#6E7CB0"
CUE = "#5C6494"
OVERLAP = "#3D3D6B"
NEUTRAL = "#767676"
INK = "#272727"
PAPER = "#F7F7F7"
FAIL = "#B64342"
OK = "#2E9E44"
GOLD = "#E28E2C"

METHOD_COLORS = {
    "Ours": OURS,
    "Std-field": FIELD,
    "Std-cue": CUE,
    "Std-overlap": OVERLAP,
    "Strong-exact": STRONG,
    "Strong-support": TEAL,
}
METHOD_HATCH = {
    "Ours": "",
    "Std-field": "///",
    "Std-cue": "\\\\\\",
    "Std-overlap": "...",
    "Strong-exact": "xx",
    "Strong-support": "++",
}
METHOD_SHORT = {
    "Ours": "Ours",
    "Std-field": "Field",
    "Std-cue": "Cue",
    "Std-overlap": "Overlap",
    "Strong-exact": "Exact",
    "Strong-support": "Support",
}
DS_COLORS = {
    "BioRED": "#5B8FD6",
    "SciERC": "#7BAA5B",
    "HealthFC": "#E28E2C",
    "NLI4CT-P": "#C45AD6",
    "CliniFact": "#D24B40",
}
CONSTR_COLORS = {
    "faithful": "#5B8FD6",
    "omission": "#E28E2C",
    "collapse": "#9A4D8E",
    "extra_atom": "#B64342",
}
CONSTR_LABEL = {
    "faithful": "Faithful",
    "omission": "Omission",
    "collapse": "Collapse",
    "extra_atom": "Extra atom",
}
FAIL_COLORS = {
    "ACCEPT": OURS,
    "FAIL-OMISSION": "#E28E2C",
    "FAIL-AMBIGUOUS": "#C45AD6",
    "FAIL-COLLAPSE": "#9A4D8E",
    "FAIL-SPURIOUS-ATOM": "#B64342",
}
FAIL_SHORT = {
    "ACCEPT": "Accept",
    "FAIL-OMISSION": "Omission",
    "FAIL-AMBIGUOUS": "Ambiguous",
    "FAIL-COLLAPSE": "Collapse",
    "FAIL-SPURIOUS-ATOM": "Spurious",
}

METHODS = ["Ours", "Std-field", "Std-cue", "Std-overlap", "Strong-exact", "Strong-support"]
CONSTRUCTIONS = ["faithful", "omission", "collapse", "extra_atom"]
BLUES = LinearSegmentedColormap.from_list(
    "nature_blue", ["#F4F7FB", "#C5D8EE", "#6FA3D0", "#2B6CB0", "#0F4D92"]
)
DIVERGE = LinearSegmentedColormap.from_list(
    "nature_div", ["#B64342", "#F4E6E4", "#F7F7F7", "#D7E4F2", "#0F4D92"]
)


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7,
        "axes.labelsize": 7.5,
        "axes.titlesize": 8,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.2,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "lines.linewidth": 1.1,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 400,
        "axes.unicode_minus": False,
    })


def save(fig: plt.Figure, name: str) -> None:
    for ext in ("svg", "pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def label(ax, text: str, x: float = -0.04, y: float = 1.08) -> None:
    ax.text(x, y, text, transform=ax.transAxes, fontsize=9, fontweight="bold",
            va="bottom", ha="left", color=INK, clip_on=False)


def spread_slots(values, lo: float, hi: float, gap: float) -> np.ndarray:
    """Place labels near data values without letting them collide."""
    slots = np.asarray(values, dtype=float)
    n = len(slots)
    if n == 0:
        return slots
    slots[0] = min(hi, max(slots[0], lo + (n - 1) * gap))
    for i in range(1, n):
        slots[i] = min(slots[i], slots[i - 1] - gap)
    slots[-1] = max(lo, slots[-1])
    for i in range(n - 2, -1, -1):
        slots[i] = max(slots[i], slots[i + 1] + gap)
        slots[i] = min(slots[i], hi - i * gap)
    return slots


def lum(hex_color: str) -> float:
    c = hex_color.lstrip("#")
    r, g, b = int(c[0:2], 16) / 255, int(c[2:4], 16) / 255, int(c[4:6], 16) / 255
    return 0.299 * r + 0.587 * g + 0.114 * b


def text_color(hex_color: str) -> str:
    return "white" if lum(hex_color) < 0.55 else INK


def box(ax, x, y, w, h, facecolor, edgecolor, radius=0.08, lw=0.8, z=3):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.012,rounding_size={radius}",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw, zorder=z,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, p0, p1, color=NEUTRAL, lw=0.9, ms=8):
    ax.add_patch(FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=ms, linewidth=lw,
        color=color, shrinkA=0, shrinkB=0, zorder=4,
    ))


def badge(ax, x, y, n, color, r=0.11):
    ax.add_patch(Circle((x, y), r, fc=color, ec="white", lw=0.5, zorder=6))
    ax.text(x, y, str(n), ha="center", va="center", color="white",
            fontsize=6, fontweight="bold", zorder=7)


def prepare():
    datasets = list(DATA["protocol"]["datasets"])
    summary = DATA["summary"]
    overall = DATA["overall"]
    rows = DATA["rows"]

    acc = {ds: {m: summary[ds][m]["accuracy"] for m in METHODS} for ds in datasets}
    fa = {ds: {m: summary[ds][m]["faithful_accept"] for m in METHODS} for ds in datasets}
    cr = {ds: {m: summary[ds][m]["corruption_reject"] for m in METHODS} for ds in datasets}

    bounds = defaultdict(list)
    nodes = []
    match = defaultdict(lambda: defaultdict(list))
    accept = defaultdict(lambda: defaultdict(list))
    match_ds = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        if r["method"] == "Ours" and r["construction"] == "faithful":
            bounds[r["dataset"]].append(r["n_boundaries"])
        if r["method"] == "Ours":
            nodes.append((r["construction"], r["n_boundaries"], r["n_nodes"]))
        match[r["method"]][r["construction"]].append(bool(r["correct"]))
        accept[r["method"]][r["construction"]].append(r["prediction"] == "ACCEPT")
        match_ds[r["method"]][r["dataset"]][r["construction"]].append(bool(r["correct"]))

    match_rate = {
        m: {c: float(np.mean(v)) if v else 0.0 for c, v in match[m].items()}
        for m in METHODS
    }
    accept_rate = {
        m: {c: float(np.mean(v)) if v else 0.0 for c, v in accept[m].items()}
        for m in METHODS
    }
    match_by_ds = {
        m: {
            ds: {c: float(np.mean(v)) if v else 0.0 for c, v in match_ds[m][ds].items()}
            for ds in datasets
        }
        for m in METHODS
    }
    selected_mean = {ds: float(np.mean(bounds[ds])) for ds in datasets}
    eligible_mean = {ds: DATA["selection"][ds]["mean_boundaries"] for ds in datasets}
    return {
        "datasets": datasets,
        "acc": acc,
        "fa": fa,
        "cr": cr,
        "overall": overall,
        "bounds": dict(bounds),
        "nodes": nodes,
        "match_rate": match_rate,
        "match_by_ds": match_by_ds,
        "accept_rate": accept_rate,
        "selected_mean": selected_mean,
        "eligible_mean": eligible_mean,
        "runtime": DATA["mean_runtime_us"],
    }


def plot_fig1(P) -> None:
    """Schematic-led composite: architecture + nested contracts + sampling filter + inventory."""
    fig = plt.figure(figsize=(7.16, 6.35))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.55, 1.0], hspace=0.38, wspace=0.38)
    ax = fig.add_subplot(gs[0, :])
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 5.15)
    ax.axis("off")
    label(ax, "a", x=0.0, y=1.02)

    ax.add_patch(Rectangle((0.15, 2.72), 11.9, 2.18, facecolor="#F3F6FB",
                           edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((0.15, 0.18), 11.9, 2.38, facecolor="#F8F3F6",
                           edgecolor="none", zorder=0))
    ax.text(0.28, 4.72, "Source compilation  ·  candidate AST is not read",
            fontsize=6.4, color=OURS, fontweight="bold")
    ax.text(0.28, 2.32, "Candidate inspection  ·  nested mapping contract",
            fontsize=6.4, color=STRONG, fontweight="bold")

    box(ax, 0.35, 3.15, 2.15, 1.15, "#FFFFFF", OURS, radius=0.08, lw=1.0)
    ax.text(1.42, 3.95, "Source instance", ha="center", fontsize=7, fontweight="bold", color=INK)
    ax.text(1.42, 3.52, r"$x=(s,\,I)$", ha="center", fontsize=7.2, color=OURS)
    badge(ax, 0.48, 4.18, 1, OURS)

    box(ax, 3.15, 3.15, 2.55, 1.15, "#FFFFFF", OURS, radius=0.08, lw=1.0)
    ax.text(4.42, 3.95, "Independent compiler", ha="center", fontsize=7, fontweight="bold")
    ax.text(4.42, 3.52, r"$B(s,I)=\{b_i\}$", ha="center", fontsize=7.2, color=OURS)
    badge(ax, 3.28, 4.18, 2, OURS)

    chip_y = 3.38
    chips = [("Event", "#5B8FD6"), ("Argument", "#7BAA5B"), ("Fact", "#E28E2C"),
             ("Polarity", "#C45AD6"), ("Condition", "#42949E"), ("Identity", "#767676")]
    x0 = 6.45
    for i, (name, col) in enumerate(chips):
        xx = x0 + (i % 3) * 1.72
        yy = 3.78 if i < 3 else 3.18
        box(ax, xx, yy, 1.58, 0.48, col, col, radius=0.06, lw=0.0)
        ax.text(xx + 0.79, yy + 0.24, name, ha="center", va="center",
                fontsize=6.0, color="white", fontweight="bold")
    ax.text(8.95, 4.42, "Span-grounded inventory", ha="center", fontsize=6.4, color=NEUTRAL)
    arrow(ax, (2.55, 3.72), (3.15, 3.72), OURS, lw=1.05)
    arrow(ax, (5.75, 3.72), (6.40, 3.72), OURS, lw=1.05)

    # firewall
    ax.plot([0.35, 11.85], [2.62, 2.62], color="#D0D0D8", lw=0.7, ls=(0, (1.4, 1.2)))
    ax.text(11.55, 2.70, "firewall", ha="right", fontsize=5.6, color=NEUTRAL)

    box(ax, 0.35, 0.55, 2.15, 1.35, "#FFFFFF", STRONG, radius=0.08, lw=1.0)
    ax.text(1.42, 1.48, "Candidate AST", ha="center", fontsize=7, fontweight="bold")
    ax.text(1.42, 1.08, r"$p=G(x)$", ha="center", fontsize=7.2, color=STRONG)
    ax.text(1.42, 0.74, "black-box generator", ha="center", fontsize=5.8, color=NEUTRAL)
    badge(ax, 0.48, 1.72, 3, STRONG)

    gates = [
        (3.05, "Unique\nminimal support", "empty / many\n→ omission, ambiguous"),
        (5.55, "Class\nseparation", "shared support\n→ collapse"),
        (8.05, "No extra\ncertified atom", "atom outside B\n→ spurious"),
    ]
    for i, (gx, title, note) in enumerate(gates):
        box(ax, gx, 0.55, 2.22, 1.35, "#FFFFFF", STRONG, radius=0.08, lw=1.0)
        ax.text(gx + 1.11, 1.48, title, ha="center", va="center", fontsize=6.6,
                fontweight="bold", color=INK, linespacing=1.15)
        ax.text(gx + 1.11, 0.82, note, ha="center", va="center", fontsize=5.5,
                color=NEUTRAL, linespacing=1.2)
        badge(ax, gx + 0.16, 1.72, i + 4, STRONG)
    arrow(ax, (2.55, 1.22), (3.05, 1.22), STRONG, lw=1.05)
    arrow(ax, (5.27, 1.22), (5.55, 1.22), STRONG, lw=1.05)
    arrow(ax, (7.77, 1.22), (8.05, 1.22), STRONG, lw=1.05)

    box(ax, 10.45, 1.18, 1.55, 0.62, OK, OK, radius=0.08, lw=0.0)
    ax.text(11.22, 1.49, "ACCEPT", ha="center", va="center", fontsize=7,
            color="white", fontweight="bold")
    box(ax, 10.45, 0.40, 1.55, 0.62, FAIL, FAIL, radius=0.08, lw=0.0)
    ax.text(11.22, 0.71, "typed FAIL", ha="center", va="center", fontsize=7,
            color="white", fontweight="bold")
    arrow(ax, (10.27, 1.55), (10.45, 1.49), OK, lw=0.9)
    arrow(ax, (10.27, 0.90), (10.45, 0.71), FAIL, lw=0.9)

    # b: method × constraint heatmap
    axb = fig.add_subplot(gs[1, 0])
    constraints = ["Support", "Separation", "No extra atom"]
    matrix = np.array([
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 1],
        [1, 0, 0],
        [1, 1, 1],
    ], dtype=float)
    rows = ["Field", "Cue", "Overlap", "Exact", "Support", "Ours"]
    row_methods = ["Std-field", "Std-cue", "Std-overlap", "Strong-exact", "Strong-support", "Ours"]
    im = axb.imshow(matrix, cmap=LinearSegmentedColormap.from_list("bin", ["#EEEFF2", OURS]),
                    vmin=0, vmax=1, aspect="auto")
    axb.set_xticks(range(3), constraints, fontsize=6.2)
    axb.set_yticks(range(6), rows)
    for i in range(6):
        for j in range(3):
            mark = "●" if matrix[i, j] else "–"
            axb.text(j, i, mark, ha="center", va="center", fontsize=8,
                     color="white" if matrix[i, j] else NEUTRAL, fontweight="bold")
        axb.yaxis.get_ticklabels()[i].set_color(METHOD_COLORS[row_methods[i]])
        axb.yaxis.get_ticklabels()[i].set_fontweight("bold")
    axb.tick_params(length=0)
    for s in axb.spines.values():
        s.set_visible(False)
    axb.set_title("Enforced contract clauses", fontsize=7.5, pad=4, loc="left", color=INK)
    label(axb, "b", x=-0.18, y=1.12)

    # c: eligible vs selected complexity dumbbell
    axc = fig.add_subplot(gs[1, 1])
    datasets = P["datasets"]
    y = np.arange(len(datasets))[::-1]
    elig = np.array([P["eligible_mean"][d] for d in datasets])
    sel = np.array([P["selected_mean"][d] for d in datasets])
    for yi, e, s, d in zip(y, elig, sel, datasets):
        axc.plot([e, s], [yi, yi], color="#D0D4DC", lw=1.6, zorder=1)
        axc.scatter([e], [yi], s=28, facecolor="white", edgecolor=NEUTRAL, lw=0.9, zorder=3)
        axc.scatter([s], [yi], s=36, facecolor=DS_COLORS[d], edgecolor="white", lw=0.5, zorder=4)
        side = 0.28 if s >= e else -0.28
        axc.text(s + side, yi, f"{s:.2f}", va="center",
                 ha="left" if side > 0 else "right", fontsize=5.8, color=DS_COLORS[d])
    axc.set_yticks(y, datasets)
    axc.set_xlabel("Mean inventory boundaries")
    axc.axvline(8, color=FAIL, ls="--", lw=0.7, alpha=0.85)
    axc.text(8.2, 3.55, "cap = 8", fontsize=5.5, color=FAIL)
    axc.set_title("Inventory filter  ·  open eligible, filled selected", fontsize=7.2, pad=4, loc="left")
    axc.set_xlim(-0.6, 14.8)
    axc.annotate(
        f"eligible {P['eligible_mean']['CliniFact']:.1f}",
        xy=(P["eligible_mean"]["CliniFact"], 0),
        xytext=(11.0, 0.72),
        fontsize=5.4, color=NEUTRAL, ha="center",
        arrowprops=dict(arrowstyle="-", color="#B0B4BC", lw=0.5),
    )
    label(axc, "c", x=-0.22, y=1.12)

    # d: violin + strip of selected inventories
    axd = fig.add_subplot(gs[1, 2])
    data = [P["bounds"][d] for d in datasets]
    parts = axd.violinplot(data, positions=np.arange(len(datasets)), showmeans=False,
                           showextrema=False, widths=0.72)
    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(DS_COLORS[datasets[i]])
        pc.set_edgecolor(DS_COLORS[datasets[i]])
        pc.set_alpha(0.28)
        pc.set_linewidth(0.8)
    rng = np.random.default_rng(0)
    for i, d in enumerate(datasets):
        ys = np.asarray(P["bounds"][d], dtype=float)
        xs = i + rng.normal(0, 0.07, size=len(ys))
        axd.scatter(xs, ys, s=7, c=DS_COLORS[d], alpha=0.55, edgecolors="none", zorder=3)
        axd.hlines(np.mean(ys), i - 0.28, i + 0.28, colors=INK, lw=1.15, zorder=4)
    axd.set_xticks(range(len(datasets)), ["BioRED", "SciERC", "HealthFC", "NLI4CT-P", "CliniFact"],
                   rotation=28, ha="right")
    axd.set_ylabel("Boundaries / sentence")
    axd.set_ylim(0.5, 8.6)
    axd.set_title("Frozen-sample inventories", fontsize=7.5, pad=4, loc="left")
    label(axd, "d", x=-0.18, y=1.12)

    fig.subplots_adjust(left=0.07, right=0.99, top=0.96, bottom=0.10)
    save(fig, "fig1_workflow")


def _mini_nodes(ax, cx, cy, kind: str) -> None:
    """Draw a compact construction schematic at (cx, cy)."""
    atom = [("E", "#5B8FD6"), ("A", "#7BAA5B"), ("F", "#E28E2C"), ("C", "#42949E")]
    if kind == "faithful":
        for i, (lab, col) in enumerate(atom):
            x = cx - 0.72 + i * 0.48
            ax.add_patch(Circle((x, cy), 0.18, fc=col, ec="white", lw=0.4, zorder=3))
            ax.text(x, cy, lab, ha="center", va="center", fontsize=5.4, color="white",
                    fontweight="bold", zorder=4)
    elif kind == "omission":
        ax.add_patch(Circle((cx - 0.32, cy), 0.20, fc="#5B8FD6", ec="white", lw=0.4, zorder=3))
        ax.text(cx - 0.32, cy, "E", ha="center", va="center", fontsize=5.4, color="white",
                fontweight="bold", zorder=4)
        ax.add_patch(Circle((cx + 0.32, cy), 0.20, fc="#CFCECE", ec="white", lw=0.4, zorder=3))
        ax.text(cx + 0.32, cy, "FACT", ha="center", va="center", fontsize=4.4, color=INK, zorder=4)
        for i, col in enumerate(["#7BAA5B", "#E28E2C"]):
            ax.add_patch(Circle((cx - 0.22 + i * 0.44, cy - 0.42), 0.11,
                                fc="white", ec=col, lw=0.6, linestyle=(0, (1, 1)), zorder=3))
    elif kind == "collapse":
        ax.add_patch(Circle((cx, cy), 0.46, fc="#9A4D8E", ec="white", lw=0.5, zorder=3))
        ax.text(cx, cy + 0.08, "E A F C", ha="center", va="center", fontsize=5.5,
                color="white", fontweight="bold", zorder=4)
        ax.text(cx, cy - 0.16, "one node", ha="center", va="center", fontsize=4.8,
                color="#F4E6F0", zorder=4)
    else:
        for i, (lab, col) in enumerate(atom):
            x = cx - 0.80 + i * 0.40
            ax.add_patch(Circle((x, cy + 0.08), 0.15, fc=col, ec="white", lw=0.4, zorder=3))
            ax.text(x, cy + 0.08, lab, ha="center", va="center", fontsize=5, color="white",
                    fontweight="bold", zorder=4)
        ax.add_patch(Circle((cx + 0.88, cy + 0.08), 0.17, fc=FAIL, ec="white", lw=0.4, zorder=3))
        ax.text(cx + 0.88, cy + 0.08, "NEG", ha="center", va="center", fontsize=4.6,
                color="white", fontweight="bold", zorder=4)


def plot_fig2(P) -> None:
    """Protocol figure: constructions as objects, then three complementary encodings."""
    fig = plt.figure(figsize=(7.16, 6.15))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.15], hspace=0.52, wspace=0.40)

    ax = fig.add_subplot(gs[0, :])
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 3.05)
    ax.axis("off")
    label(ax, "a", x=0.0, y=1.02)
    ax.text(0.05, 2.82, "Four oracle-labelled constructions on the same 250 sources",
            fontsize=7.5, fontweight="bold", color=INK)

    specs = [
        (0.25, "faithful", "Faithful", "one node / boundary", "oracle: ACCEPT"),
        (3.25, "omission", "Omission", "event + generic FACT", "oracle: REJECT"),
        (6.25, "collapse", "Collapsed support", "all atoms on one node", "oracle: REJECT"),
        (9.25, "extra_atom", "Extra certified atom", "faithful + unsupported NEG", "oracle: REJECT"),
    ]
    for x, kind, title, note, oracle in specs:
        box(ax, x, 0.22, 2.72, 2.42, "#FFFFFF", CONSTR_COLORS[kind], radius=0.10, lw=1.05)
        ax.text(x + 1.36, 2.32, title, ha="center", fontsize=7.2, fontweight="bold",
                color=CONSTR_COLORS[kind])
        _mini_nodes(ax, x + 1.36, 1.42, kind)
        ax.text(x + 1.36, 0.72, note, ha="center", fontsize=5.8, color=NEUTRAL)
        ax.text(x + 1.36, 0.42, oracle, ha="center", fontsize=5.8, color=INK, fontweight="bold")

    # b: n_nodes vs n_boundaries scatter
    axb = fig.add_subplot(gs[1, 0])
    rng = np.random.default_rng(1)
    for kind in CONSTRUCTIONS:
        pts = [(nb, nn) for c, nb, nn in P["nodes"] if c == kind]
        if not pts:
            continue
        xs = np.array([p[0] for p in pts], dtype=float) + rng.normal(0, 0.08, len(pts))
        ys = np.array([p[1] for p in pts], dtype=float) + rng.normal(0, 0.08, len(pts))
        axb.scatter(xs, ys, s=12, c=CONSTR_COLORS[kind], alpha=0.45, edgecolors="none",
                    label=CONSTR_LABEL[kind], zorder=3)
    lims = np.array([0.4, 9.2])
    axb.plot(lims, lims, color="#D0D4DC", lw=0.8, ls="--", zorder=1)
    axb.set_xlim(lims)
    axb.set_ylim(lims)
    axb.set_xlabel("Inventory boundaries")
    axb.set_ylabel("Candidate nodes")
    axb.set_title("Construction geometry", fontsize=7.5, pad=4, loc="left")
    axb.legend(loc="upper left", fontsize=5.5, markerscale=1.4, borderaxespad=0.2)
    label(axb, "b", x=-0.18, y=1.12)

    # c: accept rate by construction — grouped bars, three nested contracts
    axc = fig.add_subplot(gs[1, 1])
    show = ["Std-field", "Strong-exact", "Ours"]
    x = np.arange(len(CONSTRUCTIONS))
    width = 0.24
    for i, m in enumerate(show):
        vals = np.array([P["accept_rate"][m].get(c, 0.0) for c in CONSTRUCTIONS])
        bars = axc.bar(x + (i - 1) * width, vals, width, color=METHOD_COLORS[m],
                       edgecolor="white", linewidth=0.4, label=METHOD_SHORT[m],
                       hatch=METHOD_HATCH[m])
        for bar in bars:
            bar.set_edgecolor(METHOD_COLORS[m])
            bar.set_linewidth(0.45)
    axc.axhline(0, color=INK, lw=0.4)
    axc.set_xticks(x, [CONSTR_LABEL[c] for c in CONSTRUCTIONS], rotation=18, ha="right")
    axc.set_ylabel("Accept rate")
    axc.set_ylim(0, 1.08)
    axc.set_title("Accept rate by candidate type", fontsize=7.5, pad=4, loc="left")
    axc.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, fontsize=5.5,
               handlelength=1.2, columnspacing=0.9, borderaxespad=0)
    label(axc, "c", x=-0.18, y=1.12)

    # d: dataset × construction correctness heatmap for Ours
    axd = fig.add_subplot(gs[1, 2])
    mat = np.array([[P["match_by_ds"]["Ours"][ds].get(c, 0.0) for c in CONSTRUCTIONS]
                    for ds in P["datasets"]])
    im = axd.imshow(mat, cmap=BLUES, vmin=0.45, vmax=1.0, aspect="auto")
    axd.set_xticks(range(4), [CONSTR_LABEL[c] for c in CONSTRUCTIONS], rotation=18, ha="right")
    axd.set_yticks(range(len(P["datasets"])), P["datasets"])
    axd.tick_params(length=0)
    for s in axd.spines.values():
        s.set_visible(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            axd.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=6,
                     color="white" if mat[i, j] > 0.72 else INK)
    axd.set_title("Ours oracle match by domain", fontsize=7.5, pad=4, loc="left")
    cbar = fig.colorbar(im, ax=axd, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=5.5, length=2)
    cbar.set_label("Match rate", fontsize=6)
    label(axd, "d", x=-0.28, y=1.12)

    fig.subplots_adjust(left=0.07, right=0.97, top=0.95, bottom=0.16)
    save(fig, "fig2_protocol")


def _radar(ax, methods, datasets, acc, colors):
    n = len(datasets)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    angles_c = np.concatenate([angles, angles[:1]])
    styles = {"Std-field": (1.15, (0, (1.4, 1.1)), "s"),
              "Strong-exact": (1.25, (0, (3.2, 1.4)), "D"),
              "Ours": (1.7, "-", "o")}
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels([".25", ".50", ".75", "1.0"], fontsize=5.4, color=NEUTRAL)
    ax.set_xticks(angles)
    ax.set_xticklabels(["BioRED", "SciERC", "HealthFC", "NLI4CT-P", "CliniFact"], fontsize=5.8)
    ax.tick_params(axis="x", pad=8)
    ax.spines["polar"].set_visible(False)
    ax.grid(color="#E2E4EA", lw=0.5)
    ax.set_facecolor("#FBFBFD")
    for m, col in zip(methods, colors):
        lw, ls, mk = styles.get(m, (1.3, "-", "o"))
        vals = np.array([acc[ds][m] for ds in datasets])
        vals_c = np.concatenate([vals, vals[:1]])
        ax.plot(angles_c, vals_c, color=col, lw=lw, ls=ls, marker=mk, ms=3.4,
                markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.4,
                label=METHOD_SHORT[m])
        ax.fill(angles_c, vals_c, color=col, alpha=0.08 if m != "Ours" else 0.12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=5.6, ncol=3,
              handlelength=1.6, columnspacing=0.9, borderaxespad=0)


def plot_fig3(P) -> None:
    """Main accuracy result: slope, heatmap, radar, and FA/CR decomposition."""
    fig = plt.figure(figsize=(7.16, 6.35))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.12, 1.05], hspace=0.58, wspace=0.42)
    datasets = P["datasets"]
    acc = P["acc"]

    # a: slopegraph Field → Exact → Ours
    axa = fig.add_subplot(gs[0, :2])
    cols = ["Std-field", "Strong-exact", "Ours"]
    x = np.array([0, 1, 2], dtype=float)
    for ds in datasets:
        ys = np.array([acc[ds][m] for m in cols])
        axa.plot(x, ys, color=DS_COLORS[ds], lw=1.35, marker="o", ms=4.6,
                 markerfacecolor=DS_COLORS[ds], markeredgecolor="white", markeredgewidth=0.5, zorder=3)
    ranked = sorted(datasets, key=lambda d: acc[d]["Ours"], reverse=True)
    vals = [acc[ds]["Ours"] for ds in ranked]
    slots = spread_slots(vals, lo=0.78, hi=1.03, gap=0.055)
    for ds, val, slot in zip(ranked, vals, slots):
        axa.plot([2.04, 2.18], [val, slot], color=DS_COLORS[ds], lw=0.55, alpha=0.8, zorder=2)
        axa.text(2.22, slot, f"{ds}  {val:.3f}", ha="left", va="center",
                 fontsize=6.2, color=DS_COLORS[ds], fontweight="bold", clip_on=False)
    axa.set_xlim(-0.18, 3.72)
    axa.set_ylim(0.16, 1.08)
    axa.set_xticks(x, ["Field\n(schema)", "Exact\n(atom set)", "Ours\n(full stop)"])
    axa.set_ylabel("Controlled mapping accuracy")
    axa.set_title("Nested contracts, same 1,000 candidates", fontsize=7.5, pad=5, loc="left")
    axa.axvspan(1.7, 2.32, color=OURS_SOFT, alpha=0.45, zorder=0)
    label(axa, "a", x=-0.08, y=1.08)

    # b: radar
    axb = fig.add_subplot(gs[0, 2], projection="polar")
    _radar(axb, ["Std-field", "Strong-exact", "Ours"], datasets, acc,
           [FIELD, STRONG, OURS])
    axb.set_title("Domain profile", fontsize=7.5, pad=12, loc="left")
    label(axb, "b", x=-0.18, y=1.14)

    # c: full heatmap
    axc = fig.add_subplot(gs[1, :2])
    mat = np.array([[acc[ds][m] for m in METHODS] for ds in datasets])
    im = axc.imshow(mat, cmap=BLUES, vmin=0.22, vmax=1.0, aspect="auto")
    axc.set_xticks(range(6), [METHOD_SHORT[m] for m in METHODS])
    axc.set_yticks(range(len(datasets)), datasets)
    axc.tick_params(length=0)
    for s in axc.spines.values():
        s.set_visible(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            axc.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=6.2,
                     color="white" if mat[i, j] > 0.68 else INK,
                     fontweight="bold" if METHODS[j] == "Ours" else "normal")
    axc.set_title("Complete accuracy matrix  (n = 200 / cell)", fontsize=7.5, pad=4, loc="left")
    cbar = fig.colorbar(im, ax=axc, fraction=0.035, pad=0.02)
    cbar.ax.tick_params(labelsize=5.5, length=2)
    cbar.set_label("Accuracy", fontsize=6)
    label(axc, "c", x=-0.10, y=1.10)

    # d: accuracy decomposition 0.25*FA + 0.75*CR
    axd = fig.add_subplot(gs[1, 2])
    show = ["Std-field", "Std-overlap", "Strong-exact", "Strong-support", "Ours"]
    y = np.arange(len(show))
    fa = np.array([P["overall"][m]["faithful_accept"] * 0.25 for m in show])
    cr = np.array([P["overall"][m]["corruption_reject"] * 0.75 for m in show])
    axd.barh(y, fa, 0.62, color="#5B8FD6", edgecolor="white", lw=0.3, label="Faithful × 0.25")
    axd.barh(y, cr, 0.62, left=fa, color=OURS, edgecolor="white", lw=0.3, label="Corruption × 0.75")
    for yi, m, a, b in zip(y, show, fa, cr):
        axd.text(a + b + 0.03, yi, f"{a + b:.3f}", va="center", fontsize=6, color=INK)
    axd.set_yticks(y, [METHOD_SHORT[m] for m in show])
    axd.set_xlim(0, 1.32)
    axd.set_xlabel("Accuracy contribution")
    axd.set_title("Accuracy decomposition", fontsize=7.5, pad=4, loc="left")
    axd.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=5.3,
               frameon=False, handlelength=1.1, columnspacing=0.8, borderaxespad=0)
    label(axd, "d", x=-0.28, y=1.10)

    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.16)
    save(fig, "fig3_accuracy_heatmap")


def plot_fig4(P) -> None:
    """Structural protection: Pareto, construction heatmap, polar recall, faithful lollipop."""
    fig = plt.figure(figsize=(7.16, 6.35))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], hspace=0.52, wspace=0.42)
    overall = P["overall"]

    # a: Pareto scatter
    axa = fig.add_subplot(gs[0, 0])
    for m in METHODS:
        axa.scatter(overall[m]["faithful_accept"], overall[m]["corruption_reject"],
                    s=78 if m == "Ours" else 52, c=METHOD_COLORS[m],
                    edgecolors="white", lw=0.6, zorder=4)
        dx, dy = 0.025, 0.025
        if m == "Std-overlap":
            dy = -0.07
        elif m == "Strong-support":
            dy = -0.06
        elif m == "Std-field":
            dx, dy = 0.02, -0.08
        elif m == "Std-cue":
            dy = 0.04
        axa.text(overall[m]["faithful_accept"] + dx,
                 overall[m]["corruption_reject"] + dy,
                 METHOD_SHORT[m], fontsize=6.2, color=METHOD_COLORS[m], fontweight="bold")
    axa.axhline(1.0, color="#E2E4EA", lw=0.6, ls="--")
    axa.axvline(1.0, color="#E2E4EA", lw=0.6, ls="--")
    axa.set_xlim(0.55, 1.08)
    axa.set_ylim(-0.10, 1.12)
    axa.set_xlabel("Faithful accept rate")
    axa.set_ylabel("Corruption reject rate")
    axa.set_title("Safety Pareto", fontsize=7.5, pad=4, loc="left")
    axa.scatter([1], [1], s=18, marker="x", c=NEUTRAL, zorder=2)
    axa.text(1.0, 1.05, "ideal", ha="center", fontsize=5.5, color=NEUTRAL)
    label(axa, "a", x=-0.18, y=1.10)

    # b: method × construction match heatmap
    axb = fig.add_subplot(gs[0, 1:])
    mat = np.array([[P["match_rate"][m].get(c, 0.0) for c in CONSTRUCTIONS] for m in METHODS])
    im = axb.imshow(mat, cmap=BLUES, vmin=0.0, vmax=1.0, aspect="auto")
    axb.set_xticks(range(4), [CONSTR_LABEL[c] for c in CONSTRUCTIONS])
    axb.set_yticks(range(6), [METHOD_SHORT[m] for m in METHODS])
    axb.tick_params(length=0)
    for s in axb.spines.values():
        s.set_visible(False)
    for i in range(6):
        axb.yaxis.get_ticklabels()[i].set_color(METHOD_COLORS[METHODS[i]])
        axb.yaxis.get_ticklabels()[i].set_fontweight("bold")
        for j in range(4):
            axb.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=6.4,
                     color="white" if mat[i, j] > 0.62 else INK)
    axb.set_title("Oracle-match rate by injected failure", fontsize=7.5, pad=4, loc="left")
    cbar = fig.colorbar(im, ax=axb, fraction=0.03, pad=0.02)
    cbar.ax.tick_params(labelsize=5.5, length=2)
    label(axb, "b", x=-0.12, y=1.10)

    # c: polar rejection recall
    axc = fig.add_subplot(gs[1, 0], projection="polar")
    spokes = ["omission_reject", "collapse_reject", "extra_atom_reject"]
    spoke_lab = ["Omission", "Collapse", "Extra atom"]
    show = ["Strong-exact", "Strong-support", "Ours"]
    cols = [METHOD_COLORS[m] for m in show]
    n = len(spokes)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    angles_c = np.concatenate([angles, angles[:1]])
    axc.set_theta_offset(np.pi / 2)
    axc.set_theta_direction(-1)
    axc.set_ylim(0, 1.05)
    axc.set_yticks([0.5, 1.0])
    axc.set_yticklabels([".5", "1"], fontsize=5.4, color=NEUTRAL)
    axc.set_xticks(angles)
    axc.set_xticklabels(spoke_lab, fontsize=6.2)
    axc.spines["polar"].set_visible(False)
    axc.grid(color="#E2E4EA", lw=0.5)
    for m, col in zip(show, cols):
        vals = np.array([overall[m][k] for k in spokes])
        vals_c = np.concatenate([vals, vals[:1]])
        lw = 1.7 if m == "Ours" else 1.15
        ls = "-" if m != "Strong-exact" else (0, (3.0, 1.3))
        mk = "o" if m == "Ours" else ("D" if m == "Strong-exact" else "s")
        axc.plot(angles_c, vals_c, color=col, lw=lw, ls=ls, marker=mk, ms=3.2,
                 markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.4,
                 label=METHOD_SHORT[m])
        axc.fill(angles_c, vals_c, color=col, alpha=0.10 if m == "Ours" else 0.05)
    axc.set_title("Rejection recall", fontsize=7.5, pad=14, loc="left")
    axc.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=5.4,
               handlelength=1.3, columnspacing=0.85, borderaxespad=0)
    label(axc, "c", x=-0.18, y=1.22)

    # d: faithful accept lollipop per dataset
    axd = fig.add_subplot(gs[1, 1:])
    y = np.arange(len(P["datasets"]))[::-1]
    series = [("Strong-exact", STRONG, 0.16), ("Strong-support", TEAL, 0.0), ("Ours", OURS, -0.16)]
    for m, col, dy in series:
        xs = [P["fa"][ds][m] for ds in P["datasets"]]
        axd.hlines(y + dy, 0, xs, color=col, lw=1.15, alpha=0.85)
        axd.scatter(xs, y + dy, s=28, c=col, edgecolors="white", lw=0.4, zorder=4,
                    label=METHOD_SHORT[m])
        if m == "Ours":
            for xi, yi, ds in zip(xs, y + dy, P["datasets"]):
                axd.text(xi + 0.02, yi, f"{xi:.2f}", va="center", fontsize=5.8, color=col)
    axd.set_yticks(y, P["datasets"])
    axd.set_xlim(0, 1.18)
    axd.set_xlabel("Faithful-construction accept rate")
    axd.set_title("Faithful-mapping accept rate", fontsize=7.5, pad=4, loc="left")
    axd.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, fontsize=5.6,
               handlelength=1.3, columnspacing=1.0, borderaxespad=0)
    axd.axvline(1.0, color="#E2E4EA", lw=0.6, ls="--")
    axd.set_xlim(0, 1.12)
    label(axd, "d", x=-0.14, y=1.12)

    fig.subplots_adjust(left=0.08, right=0.97, top=0.90, bottom=0.18)
    save(fig, "fig4_failure_recall")


def plot_fig5(P) -> None:
    """Runtime and complexity: Pareto, violin, complexity–accuracy, runtime lollipop."""
    fig = plt.figure(figsize=(7.16, 5.55))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1.05, 1.0], height_ratios=[1.12, 1.0],
                          hspace=0.48, wspace=0.42)
    datasets = P["datasets"]
    runtime = P["runtime"]
    overall = P["overall"]

    # a: accuracy vs log runtime
    axa = fig.add_subplot(gs[:, 0])
    for m in METHODS:
        axa.scatter(runtime[m], overall[m]["accuracy"], s=92 if m == "Ours" else 58,
                    c=METHOD_COLORS[m], edgecolors="white" if m != "Std-field" else INK,
                    lw=0.6, zorder=4)
        va = "bottom" if m not in {"Std-overlap", "Strong-support"} else "top"
        off = 0.018 if va == "bottom" else -0.028
        axa.text(runtime[m] * (1.12 if m != "Ours" else 0.72),
                 overall[m]["accuracy"] + off,
                 METHOD_SHORT[m], fontsize=6.4, color=METHOD_COLORS[m],
                 fontweight="bold", ha="left" if m != "Ours" else "right")
    axa.set_xscale("log")
    axa.set_xlabel(r"Mean runtime ($\mu$s / candidate)")
    axa.set_ylabel("Controlled mapping accuracy")
    axa.set_ylim(0.22, 1.02)
    axa.set_title("Accuracy–runtime Pareto", fontsize=7.5, pad=4, loc="left")
    axa.axhline(overall["Ours"]["accuracy"], color=OURS, lw=0.6, ls=":", alpha=0.7)
    label(axa, "a", x=-0.12, y=1.02)

    # b: violin
    axb = fig.add_subplot(gs[0, 1])
    data = [P["bounds"][d] for d in datasets]
    parts = axb.violinplot(data, positions=np.arange(len(datasets)), showmeans=False,
                           showextrema=False, widths=0.75)
    rng = np.random.default_rng(2)
    for i, d in enumerate(datasets):
        parts["bodies"][i].set_facecolor(DS_COLORS[d])
        parts["bodies"][i].set_edgecolor(DS_COLORS[d])
        parts["bodies"][i].set_alpha(0.30)
        ys = np.asarray(P["bounds"][d], float)
        axb.scatter(i + rng.normal(0, 0.07, len(ys)), ys, s=6, c=DS_COLORS[d],
                    alpha=0.5, edgecolors="none", zorder=3)
        axb.hlines(np.mean(ys), i - 0.26, i + 0.26, color=INK, lw=1.1, zorder=4)
    axb.set_xticks(range(5), ["BioRED", "SciERC", "HealthFC", "NLI4CT-P", "CliniFact"],
                   rotation=28, ha="right")
    axb.set_ylabel("Boundaries / sentence")
    axb.set_ylim(0.5, 8.6)
    axb.set_title("Inventory complexity", fontsize=7.5, pad=4, loc="left")
    label(axb, "b", x=-0.18, y=1.12)

    # c: mean boundaries vs Ours accuracy
    axc = fig.add_subplot(gs[0, 2])
    xs = np.array([P["selected_mean"][d] for d in datasets])
    ys = np.array([P["acc"][d]["Ours"] for d in datasets])
    axc.scatter(xs, ys, s=70, c=[DS_COLORS[d] for d in datasets], edgecolors="white", lw=0.5, zorder=4)
    coef = np.polyfit(xs, ys, 1)
    xr = np.linspace(3.55, 6.05, 50)
    axc.plot(xr, np.polyval(coef, xr), color="#D0D4DC", lw=0.9, ls="--", zorder=1)
    cluster = sorted(["NLI4CT-P", "BioRED", "SciERC"],
                     key=lambda d: P["acc"][d]["Ours"], reverse=True)
    slots = np.array([0.997, 0.978, 0.959])
    for ds, slot in zip(cluster, slots):
        axc.plot([P["selected_mean"][ds], 3.52], [P["acc"][ds]["Ours"], slot],
                 color=DS_COLORS[ds], lw=0.55, alpha=0.8, zorder=2)
        axc.text(3.18, slot, ds, ha="left", va="center", fontsize=5.8,
                 color=DS_COLORS[ds], fontweight="bold", zorder=5)
    axc.annotate("HealthFC", (P["selected_mean"]["HealthFC"], P["acc"]["HealthFC"]["Ours"]),
                 textcoords="offset points", xytext=(7, 5), fontsize=5.8,
                 color=DS_COLORS["HealthFC"])
    axc.annotate("CliniFact", (P["selected_mean"]["CliniFact"], P["acc"]["CliniFact"]["Ours"]),
                 textcoords="offset points", xytext=(-6, -11), ha="right", va="top",
                 fontsize=5.8, color=DS_COLORS["CliniFact"])
    axc.set_xlabel("Mean boundaries")
    axc.set_ylabel("Ours accuracy")
    axc.set_xlim(3.12, 6.35)
    axc.set_ylim(0.848, 1.012)
    axc.set_title("Inventory size and accuracy", fontsize=7.5, pad=4, loc="left")
    label(axc, "c", x=-0.22, y=1.12)

    # d: runtime lollipop
    axd = fig.add_subplot(gs[1, 1:])
    order = sorted(METHODS, key=lambda m: runtime[m])
    y = np.arange(len(order))
    vals = np.array([runtime[m] for m in order])
    axd.hlines(y, 0.5, vals, color=[METHOD_COLORS[m] for m in order], lw=1.4)
    axd.scatter(vals, y, s=36, c=[METHOD_COLORS[m] for m in order], edgecolors="white", lw=0.4, zorder=4)
    for yi, m, v in zip(y, order, vals):
        axd.text(v * 1.08, yi, f"{v:.1f}", va="center", fontsize=6.2, color=METHOD_COLORS[m])
    axd.set_yticks(y, [METHOD_SHORT[m] for m in order])
    axd.set_xscale("log")
    axd.set_xlabel(r"Mean microseconds / candidate")
    axd.set_xlim(0.5, 280)
    axd.set_title("Enumerative cost remains sub-millisecond", fontsize=7.5, pad=4, loc="left")
    label(axd, "d", x=-0.12, y=1.12)

    fig.subplots_adjust(left=0.08, right=0.97, top=0.93, bottom=0.11)
    save(fig, "fig5_runtime_complexity")


if __name__ == "__main__":
    apply_style()
    P = prepare()
    plot_fig1(P)
    plot_fig2(P)
    plot_fig3(P)
    plot_fig4(P)
    plot_fig5(P)
    print("wrote five Nature-style composites to", FIG)
