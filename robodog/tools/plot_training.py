"""Draw the training graphs from the real logs in trained/logs/.

python -m robodog.tools.plot_training   -> media/training/*.png and docs/training.json"""

import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, DIM, GRID, C = "#191919", "#666666", "#e6e6e6", ["#257de0", "#f47230", "#00b894"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": DIM,
        "xtick.color": DIM,
        "ytick.color": DIM,
        "axes.edgecolor": GRID,
    }
)
# skill: (title, lines to draw, what 100% difficulty means, notes on the rounds)
D = {
    "walk": (
        "Walking over obstacles (Part 1)",
        [("hurdles", "Hurdles"), ("blocks", "Blocks"), ("stairs", "Stairs")],
        "16 cm hurdles, 14 cm blocks, 13 cm steps",
        ["from zero", "tall obstacles"],
    ),
    "jump": (
        "Jumping (Part 2)",
        [("boxes", "Boxes"), ("walls", "Walls")],
        "50 cm boxes, 40 cm walls",
        ["getting taller", "all heights mixed"],
    ),
    "steer": ("1. Steering", None, "", []),
    "gaps": ("2. Jumping gaps", [("gaps", "Gaps")], "80 cm gaps", []),
    "slopes": (
        "3. Slopes and ice",
        [("ramps", "Ramps"), ("ice", "Ice")],
        "28 degree ramps, grip 0.12",
        [],
    ),
    "run": ("4. Running", None, "", ["first round", "stricter joint limit"]),
    "getup": (
        "5. Getting up",
        [("drops", "Drops")],
        "fully upside down",
        ["first round", "extra round"],
    ),
    "onebrain": (
        "6. One brain",
        [("medley", "Mixed course"), ("hurdles", "Hurdles"), ("walls", "Walls")],
        "the tallest of each obstacle",
        ["the brain we kept", "worse, not used"],
    ),
    "tricks": ("7. Tricks", None, "", ["first round", "extra round"]),
    "carry": (
        "8. Carrying a load",
        [("flat", "Flat"), ("blocks", "Blocks"), ("hurdles", "Low hurdles")],
        "5 kg, obstacles at 60% of Part 1",
        ["time limit too short", "time limit fixed"],
    ),
    "crawl": ("9. Crawling", [("bars", "Bars")], "24 cm bars", []),
    "findway": ("10. Solving a maze", None, "", []),
    "camera": ("11. Walking by camera", [("all", "All obstacles")], "full Part 1 heights", []),
    "real": ("12. Ready for reality", None, "", []),
    "backflip": (
        "13. Backflip",
        [("flip", "Backflip")],
        "full Earth gravity",
        ["twisted", "twisted", "restarted", "final"],
    ),
}


def load(k):
    rows, base, prev, last = list(csv.DictReader(open(f"trained/logs/{k}.csv"))), 0.0, None, 0.0
    unit = "lessons" if "lessons" in rows[0] else "million_decisions"
    cuts = []
    for r in rows:  # put the rounds one after another
        if prev is not None and r["round"] != prev:
            base += last
            cuts.append(base)
        last = float(r[unit])
        prev = r["round"]
        r["x"] = base + last
    return rows, cuts, unit


def lines(ax, rows, cuts, series, suffix, ylab, top=None):
    ends = []
    for (key, name), c in zip(series, C):
        P = [
            (r["x"], float(r[key + suffix]) * (100 if suffix == "_difficulty" else 1))
            for r in rows
            if r.get(key + suffix)
        ]
        start = 0
        for cut in [*cuts, 1e9]:  # a gap between rounds: they are separate runs
            seg = [p for p in P[start:] if p[0] <= cut + 1e-9]
            start += len(seg)
            ax.plot(*zip(*seg), color=c, lw=2, solid_capstyle="round")
        ends.append([P[-1][1], name, c])
    if len(series) > 1:
        ax.legend(
            [plt.Line2D([], [], color=c, lw=2) for _, c in zip(series, C)],
            [n for _, n in series],
            facecolor="white",
            edgecolor="none",
            framealpha=1,
            loc="lower right",
            fontsize=9,
            labelcolor=INK,
        )
    ax.set_title(ylab, loc="left", fontsize=10, color=INK)
    ax.set_ylim(0, top)


def draw(axes, k, small=False):
    title, series, hardest, notes = D[k]
    rows, cuts, unit = load(k)
    pct = matplotlib.ticker.PercentFormatter(decimals=0)
    fin = "_progress" if k == "walk" else "_finished"
    if series:
        lines(
            axes[0],
            rows,
            cuts,
            series,
            "_difficulty",
            title if small else "Average difficulty in practice",
            105,
        )
        axes[0].yaxis.set_major_formatter(pct)
        if not small:
            lines(
                axes[1],
                rows,
                cuts,
                series,
                fin,
                "Average distance covered" if k == "walk" else "Practice runs finished",
                105,
            )
            axes[1].yaxis.set_major_formatter(pct)
    elif k == "findway":
        lines(
            axes[0],
            rows,
            cuts,
            [("reached_target", "")],
            "",
            title if small else "Practice runs that reached the target",
            105,
        )
        axes[0].yaxis.set_major_formatter(pct)
    else:
        lines(
            axes[0],
            rows,
            cuts,
            [("score", "")],
            "",
            title if small else "Average practice score (points per run)",
        )
        if not small:
            lines(
                axes[1],
                [{**r, "s": float(r["run_length_steps"]) * 0.02} for r in rows],
                cuts,
                [("s", "")],
                "",
                "Average run length (seconds)",
            )
    for ax in axes:
        for i, c in enumerate(cuts):
            ax.axvline(c, color="#b0b0b0", lw=1, ls=(0, (3, 3)))
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.set_xlim(0, rows[-1]["x"])
        if not small:
            ax.set_xlabel("Lessons" if unit == "lessons" else "Decisions practised (millions)")
        if not small and notes:
            for i, n in enumerate(notes):
                a, b = ([0, *cuts])[i], ([*cuts, rows[-1]["x"]])[i]
                ax.text(
                    (a + b) / 2,
                    1.0,
                    f"{i + 1}: {n}" if len(notes) < 4 else n,
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=DIM,
                )
            ax.title.set_position((0, 1.09))
            ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=10, color=INK, pad=18)
    return title, hardest


def for_browser():
    """The same curves for the browser lab: each line is a list of rounds, each round a list of [x,
    y]."""
    out = {}
    for k, (title, series, hardest, notes) in D.items():
        rows, cuts, unit = load(k)
        col = "_difficulty" if series else ""
        S = series or [
            ("reached_target", "Reached the target") if k == "findway" else ("score", "Score")
        ]
        L = []
        for key, name in S:
            R = {}
            for r in rows:
                R.setdefault(r["round"], []).append(
                    [round(r["x"], 2), round(float(r[key + col]) * (100 if series else 1), 1)]
                )
            L.append([name, list(R.values())])
        out[k] = dict(
            title=title,
            hardest=hardest,
            notes=notes,
            cuts=[round(c, 2) for c in cuts],
            lines=L,
            percent=bool(series) or k == "findway",
            x="Lessons" if unit == "lessons" else "Million decisions practised",
            y="Difficulty in practice"
            if series
            else "Runs that reached the target"
            if k == "findway"
            else "Practice score",
            minutes=round(
                sum(
                    max(int(r["seconds"]) for r in rows if r["round"] == n)
                    for n in {r["round"] for r in rows}
                )
                / 60
            ),
        )
    json.dump(out, open("docs/training.json", "w"))


if __name__ == "__main__":
    for_browser()
    import matplotlib.ticker

    os.makedirs("media/training", exist_ok=True)
    for k in D:
        two = k != "findway"
        fig, ax = plt.subplots(
            1, 2 if two else 1, figsize=(9 if two else 5, 3.4), dpi=130, squeeze=False
        )
        title, hardest = draw(ax[0], k)
        fig.suptitle(title, x=0.012, ha="left", fontsize=14, fontweight="bold", color=INK)
        if hardest:
            fig.text(0.012, 0.885, f"100% difficulty = {hardest}", fontsize=9, color=DIM)
        fig.tight_layout(rect=(0, 0, 1, 0.92 if hardest else 0.98))
        fig.savefig(f"media/training/{k}.png", facecolor="white")
        plt.close(fig)
    fig, ax = plt.subplots(5, 3, figsize=(11, 13), dpi=120)
    for a, k in zip(ax.flat, D):
        draw([a], k, small=True)
        a.set_ylabel(
            "score"
            if k in ("steer", "run", "tricks", "real")
            else "reached target"
            if k == "findway"
            else "difficulty",
            fontsize=9,
        )
    fig.supxlabel(
        "Decisions practised (millions; the camera skill counts lessons). Dashed lines separate training rounds.",
        fontsize=10,
        color=DIM,
    )
    fig.tight_layout(rect=(0, 0.01, 1, 1))
    fig.savefig("media/training/overview.png", facecolor="white")
