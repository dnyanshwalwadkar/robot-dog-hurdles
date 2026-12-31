"""Draw the figures for HOW_IT_WORKS.md.   python -m robodog.tools.plot_how   -> media/how/*.png"""

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, DIM = "#191919", "#666666"
G = [
    ("speed", "Body speed", 3, "#257de0"),
    ("balance", "Balance", 6, "#f47230"),
    ("lane", "Place in the lane", 2, "#00a383"),
    ("angles", "Joint angles", 12, "#e39a00"),
    ("jspeeds", "Joint speeds", 12, "#e8609a"),
    ("last", "Its last decision", 12, "#008a17"),
    ("clock", "Rhythm clock", 2, "#6a4ce2"),
    ("ground", "Ground height", 48, "#ec4647"),
]
plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": INK,
        "axes.edgecolor": "#cccccc",
        "xtick.color": DIM,
        "ytick.color": INK,
    }
)

# 1. the network
fig, ax = plt.subplots(figsize=(10, 5.2), dpi=130)
ax.axis("off")
ax.set_xlim(0, 10)
ax.set_ylim(0, 5.2)
y = 4.75
for _, n, k, c in G:
    h = 0.22 + 0.008 * k
    ax.add_patch(plt.Rectangle((2.05, y - h), 0.28, h, color=c))
    ax.text(1.95, y - h / 2, f"{n}  ({k})", ha="right", va="center")
    ax.plot([2.4, 4.0], [y - h / 2, 2.6], color=c, lw=1 + k / 14, alpha=0.45)
    y -= h + 0.24
for x, w, t, s in [
    (4.0, 1.15, "256", "neurons"),
    (6.0, 0.95, "128", "neurons"),
    (7.8, 0.75, "12", "motor angles"),
]:
    ax.add_patch(plt.Rectangle((x, 2.6 - w), 0.62, 2 * w, color=INK))
    ax.text(
        x + 0.31, 2.68, t, color="white", ha="center", va="center", fontsize=15, fontweight="bold"
    )
    ax.text(x + 0.31, 2.6 - w - 0.28, s, ha="center", color=DIM)
for a, b in ((4.66, 5.94), (6.66, 7.74)):
    ax.annotate("", (b, 2.6), (a, 2.6), arrowprops=dict(arrowstyle="-|>", color="#888888", lw=2))
ax.text(8.62, 2.6, "Hip, thigh and knee\nof each leg", va="center", color=DIM)
ax.text(2.19, 0.12, "97 inputs", ha="center", fontweight="bold")
ax.text(6.3, 4.75, "59,532 weights and biases, used 50 times a second", ha="center", color=DIM)
fig.savefig("media/how/network.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# 2. switching senses off
d = json.load(open("docs/senses.json"))
F = d["finished"]
R = sorted([(F[i], n, c) for i, n, _, c in G], reverse=True) + [
    (F["none"], "Nothing switched off", INK)
]
fig, ax = plt.subplots(figsize=(8, 4), dpi=130)
ax.barh([r[1] for r in R], [r[0] for r in R], color=[r[2] for r in R], height=0.6)
for i, r in enumerate(R):
    ax.text(r[0] + 1.5, i, f"{r[0]}%", va="center")
ax.set_xlim(0, 108)
ax.set_xticks([])
ax.tick_params(length=0)
[ax.spines[s].set_visible(False) for s in ("top", "right", "bottom")]
ax.set_title("Runs finished with one sense switched off", loc="left", fontweight="bold")
fig.savefig("media/how/senses_off.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# 3. PPO: one real run of a one-action toy, and the clip
rng = np.random.default_rng(3)
hill = lambda x: np.exp(-((x - 1.7) ** 2) / 0.55) + 0.45 * np.exp(-((x + 1.6) ** 2) / 0.35)
pdf = lambda x, m, s: np.exp(-(((x - m) / s) ** 2) / 2) / s / 2.5066
m, ls, X = -0.1, np.log(1.15), np.linspace(-4, 4, 400)
shots = {0: (m, np.exp(ls), None, None)}
for r in range(1, 11):
    m0, s0 = m, np.exp(ls)
    a = rng.normal(m0, s0, 48)
    A = hill(a)
    A = (A - A.mean()) / (A.std() + 1e-6)
    for _ in range(60):
        s = np.exp(ls)
        q = pdf(a, m, s) / pdf(a, m0, s0)
        w = np.where(((A > 0) & (q > 1.2)) | ((A < 0) & (q < 0.8)), 0, A * q)
        z = (a - m) / s
        m += 0.04 * s * (w * z).mean()
        ls = np.clip(ls + 0.02 * (w * (z * z - 1)).mean(), -2.1, 1.2)
    shots[r] = (m, np.exp(ls), a, A)
fig, ax = plt.subplots(
    1, 4, figsize=(13, 3.1), dpi=130, gridspec_kw=dict(width_ratios=[1, 1, 1, 1.05])
)
for x, r, t in zip(
    ax,
    (1, 4, 10),
    ("Round 1: trying everything", "Round 4: leaning to what works", "Round 10: found the top"),
):
    mm, s, a, A = shots[r]
    x.fill_between(X, hill(X), color="#e6e6e6")
    x.plot(X, np.minimum(pdf(X, mm, s) * 0.45, 1.25), color=INK, lw=2)
    x.scatter(
        a, np.where(A > 0, -0.08, -0.17), s=14, c=np.where(A > 0, "#257de0", "#f47230"), alpha=0.8
    )
    x.set_title(t, loc="left", fontsize=11)
    x.set_yticks([])
    x.set_xticks([])
    x.set_ylim(-0.25, 1.3)
    [x.spines[k].set_visible(False) for k in ("top", "right", "left")]
ax[0].set_xlabel("The action it chooses", color=DIM)
q = np.linspace(0.4, 1.8, 100)
x = ax[3]
x.axvspan(0.8, 1.2, color="#f2f2f0")
x.plot(q, q, "--", color="#aaaaaa")
x.plot(q, np.minimum(q, 1.2), color="#257de0", lw=2.5)
x.text(1.47, 1.62, "without clip", color=DIM, ha="right")
x.text(1.5, 1.08, "with clip")
x.set_title("The clip: no gain past 1.2×", loc="left", fontsize=11)
x.set_xticks([0.5, 0.8, 1, 1.2, 1.5], ["0.5×", "0.8×", "1×", "1.2×", "1.5×"])
x.set_yticks([])
x.set_xlabel("How likely a good action is, vs before", color=DIM)
[x.spines[k].set_visible(False) for k in ("top", "right", "left")]
fig.tight_layout()
fig.savefig("media/how/ppo.png", facecolor="white")
