"""Draw the before-and-after push graph.

python -m robodog.tools.plot_push   -> media/training/push.png"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, DIM, GRID, OLD, NEW = "#191919", "#666666", "#e6e6e6", "#f47230", "#257de0"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": DIM,
        "xtick.color": DIM,
        "axes.edgecolor": GRID,
    }
)
NAMES = dict(
    walk="Walking",
    jump="Jumping",
    onebrain="One brain",
    run="Running",
    steer="Steering",
    tricks="Spinning, dancing",
    real="Ready for reality",
    carry="Carrying a load",
    crawl="Crawling",
    slopes="Ice",
    gaps="Gaps",
)
B, A = (json.load(open(f"trained/push_{x}.json")) for x in ("before", "after"))
worst = lambda D, k, s: min(D[k][s].values())
order = sorted(NAMES, key=lambda k: (worst(A, k, "2.0"), worst(A, k, "1.5")))
fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
for ax, s, t in zip(axes, ("1.5", "2.0"), ("Pushed at 1.5 m/s", "Pushed at 2.0 m/s")):
    for y, k in enumerate(order):
        b, a = worst(B, k, s), worst(A, k, s)
        ax.plot([b, a], [y, y], color=GRID, lw=3, zorder=1, solid_capstyle="round")
        ax.scatter(b, y, s=64, color=OLD, edgecolor="white", lw=1.5, zorder=2)
        ax.scatter(a, y, s=64, color=NEW, edgecolor="white", lw=1.5, zorder=3)
    ax.set_title(t, loc="left", fontsize=11, color=INK)
    ax.set_xlim(-4, 104)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for d in ("top", "right", "left"):
        ax.spines[d].set_visible(False)
    ax.tick_params(length=0)
    ax.set_yticks(range(len(order)), [NAMES[k] for k in order], color=INK)
fig.suptitle(
    "Robots still standing 3 seconds after a push from their worst side",
    x=0.02,
    y=0.975,
    ha="left",
    fontsize=13,
    fontweight="bold",
)
fig.legend(
    [plt.Line2D([], [], color=c, marker="o", lw=0, ms=8) for c in (OLD, NEW)],
    ["Before", "After push training"],
    loc="upper left",
    bbox_to_anchor=(0.012, 0.945),
    ncols=2,
    frameon=False,
)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig("media/training/push.png", dpi=130)
