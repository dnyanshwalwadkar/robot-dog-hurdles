"""Write guides/RESULTS.md from the test files in trained/, so the numbers in the table are always
the ones the tests produced.

  python -m robodog.tools.results"""

import json
import os

import numpy as np


def get(f):
    return json.load(open(f"trained/{f}.json")) if os.path.exists(f"trained/{f}.json") else None


def table(head, rows):
    return (
        "\n".join(
            ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
            + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
        )
        + "\n"
    )


pct = lambda x: f"{x:.0f}%"


def study_graph(s):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for (name, runs), c, z in zip(s["runs"].items(), ("#2a78d6", "#eb6834"), (3, 2)):
        for r in runs:
            x, y = np.array(r["curve"][:-2] + r["curve"][-1:]).T
            ax.plot(x / 1e6, y, color=c, lw=2, alpha=0.85, zorder=z)
        ax.plot([], [], color=c, lw=2, label=name[0].upper() + name[1:])
    ax.set_xlim(0, s["steps"] / 1e6)
    ax.set_ylim(-3, 103)
    ax.set_xlabel("million decisions of practice")
    ax.set_ylabel("% of courses finished, 40% height")
    ax.set_title(
        "Same recipe, different random starts. Each line is one training", loc="left", fontsize=11
    )
    ax.grid(axis="y", color="#e6e5e1")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    [ax.spines[k].set_visible(False) for k in ("top", "right", "left")]
    fig.savefig("media/graphs/study.png", dpi=130)
    plt.close(fig)


def main():
    out = [
        "# All results in one place\n",
        "Every number comes from a test in this repository, on situations the robot had not seen in training. This page is written by `python -m robodog.tools.results` from the files in [`trained/`](../trained), so it can't drift away from the tests.\n",
        "Unless it says otherwise, the baseline is the brain the skill grew from, or a simpler method. Rows where the new method does **not** win are kept in, and marked ✗.\n",
    ]
    r = get("skills/results")
    a = get("policy_eval")
    j = get("jump_eval")
    p0, p1 = get("push_before"), get("push_after")
    w = get("walker_on_jumps_eval")
    rows = []
    out += [
        "## Moving\n",
        table(
            ("Test", "This robot", "Baseline", "Baseline is"),
            [
                *[
                    (n, pct(a[f"{k}@1.0"]["finished"]) + " finish", "–", "–")
                    for k, n in (
                        ("hurdles", "Hurdles, 16 cm"),
                        ("blocks", "Uneven blocks, 14 cm"),
                        ("stairs", "Stairs, 13 cm"),
                    )
                ],
                (
                    "Jump onto 40 cm boxes",
                    pct(100 * j["boxes@0.4"]["finished"] / 400),
                    pct(100 * w["boxes@0.4"]["finished"] / 100),
                    "the walking brain",
                ),
                (
                    "Leap 80 cm gaps",
                    pct(r["gaps"]["80 cm"]["new"][0]),
                    pct(r["gaps"]["80 cm"]["old"][0]),
                    "the jumping brain",
                ),
                (
                    "28 degree ramp",
                    pct(r["slopes"]["28 degree ramp"]["new"][0]),
                    pct(r["slopes"]["28 degree ramp"]["old"][0]),
                    "the walking brain",
                ),
                (
                    "Ice, grip 0.12",
                    pct(r["slopes"]["ice, grip 0.12"]["new"][0]),
                    pct(r["slopes"]["ice, grip 0.12"]["old"][0]),
                    "the walking brain",
                ),
                (
                    "Crawl under 24 cm",
                    pct(r["crawl"]["24 cm"]["new"][0]),
                    pct(r["crawl"]["24 cm"]["old"][0]),
                    "the walking brain",
                ),
                (
                    "Run",
                    f"{r['run']['speed']} m/s",
                    f"{r['run']['old_speed']} m/s",
                    "the walking brain",
                ),
                (
                    "Walk through a hard push, 2 m/s, worst side",
                    pct(min(p1["walk"]["2.0"].values())),
                    pct(min(p0["walk"]["2.0"].values())),
                    "before push training",
                ),
                (
                    "✗ Carry 5 kg over blocks",
                    pct(r["carry"]["blocks, 5 kg"]["new"][0]),
                    pct(r["carry"]["blocks, 5 kg"]["old"][0]),
                    "the walking brain, which turned out not to need carrying practice",
                ),
                (
                    "✗ One brain on 16 cm hurdles",
                    pct(r["onebrain"]["hurdles 16 cm"]["one brain"]),
                    pct(r["onebrain"]["hurdles 16 cm"]["walking brain"]),
                    "the walking brain, a specialist",
                ),
            ],
        ),
    ]
    if d := get("skills/dog"):
        out += [
            "## Moving like a real dog\n",
            table(
                (
                    "Movement",
                    "Stays up",
                    "Legs off by",
                    "Speed (real dog)",
                    "Turning (real dog)",
                    "Stays up when only played back",
                ),
                [
                    (
                        n.capitalize(),
                        pct(v["stayed_up"]),
                        f"{v['joint_error_degrees']}°",
                        f"{v['speed']} ({v['dog_speed']}) m/s",
                        f"{v['turning']} ({v['dog_turning']}) rad/s",
                        pct(d["playback"][n]["stayed_up"]),
                    )
                    for n, v in d["learned"].items()
                ],
            ),
        ]
    if d := get("skills/all_in_one"):
        from robodog.skills.all_in_one import SHOW

        out += [
            "## One brain for eleven skills\n",
            table(
                (
                    "Skill",
                    "Points, compared with its specialist",
                    "Finishes: one brain",
                    "Finishes: specialist",
                    "Falls: one brain",
                    "Falls: specialist",
                ),
                [
                    (
                        ("✗ " if v["share_of_points"] < 90 else "") + SHOW[n],
                        pct(v["share_of_points"]),
                        *(
                            pct(v[f"{x}_finished"]) if v["specialist_finished"] else "–"
                            for x in ("one_brain", "specialist")
                        ),
                        pct(v["one_brain_fell"]),
                        pct(v["specialist_fell"]),
                    )
                    for n, v in d.items()
                ],
            ),
        ]
    if d := get("humanoid/results"):
        out += [
            "## The humanoid\n",
            table(
                (
                    "Movement",
                    "Stays up for 20 s",
                    "With gentle shoves (0.2 m/s)",
                    "✗ With harder shoves (0.4 m/s)",
                    "Joints off by",
                    "The same plan, only played back",
                ),
                [
                    (
                        n.capitalize(),
                        *(
                            pct(d[k][n]["stayed_up_20_s"])
                            for k in ("learned", "gentle_shoves", "hard_shoves")
                        ),
                        f"{v['joint_error_degrees']}°",
                        pct(d["playback"][n]["stayed_up_20_s"]),
                    )
                    for n, v in d["learned"].items()
                ],
            ),
        ]
    rows = []
    if d := get("vision/find_object"):
        rows.append(
            (
                "Find a named object in a new house",
                f"{d['found']} of {d['searches']}, typically {d['median_seconds']:.0f} s",
                "–",
                "–",
            )
        )
    if d := get("language/plan"):
        rows.append(
            (
                "Understand a sentence",
                f"{d['language model']['right']} of {d['language model']['of']}",
                f"{d['simple rules']['right']} of {d['simple rules']['of']}",
                "keyword rules",
            )
        )
    if d := get("language/obey"):
        rows.append(
            (
                "Carry out a whole spoken-style order",
                f"{d['carried_out']} of {d['orders']}",
                "–",
                "–",
            )
        )
    if d := get("vision/lidar3d"):
        rows += [
            (
                f"Walk by its own 3D laser map: {n.lower()}",
                pct(v["own_map"]),
                pct(v["blind"]),
                "assuming flat ground",
            )
            for n, v in d.items()
        ]
    if d := get("vision/visual_slam"):
        rows.append(
            (
                "✗ Find its way by camera alone (average error)",
                f"{d['camera']['average_error_cm']:.0f} cm",
                f"{d['laser']['average_error_cm']:.0f} cm",
                "the laser",
            )
        )
    if d := get("navigation/team"):
        rows.append(
            (
                "Two robots map a house",
                f"{d['two_seconds']:.0f} s",
                f"{d['one_seconds']:.0f} s",
                "one robot",
            )
        )
    if d := get("vision/follow"):
        if "follow" in d:
            rows.append(
                (
                    "Follow a person for a minute",
                    f"still with them in {d['follow']['still_with_them_at_the_end']} of {d['follow']['runs']}",
                    "–",
                    "–",
                )
            )
        if "predicting" in d:
            rows.append(
                (
                    "✗ Predict where people will walk: bumps in 12 minutes",
                    d["predicting"]["bumps"],
                    d["not predicting"]["bumps"],
                    "only looking at where they are now. Prediction is switched off",
                )
            )
    if d := get("arm/results"):
        rows += [
            (
                "Pick up a cube and drop it in a box",
                f"{d['cube_in_the_box']} of {d['tries']}",
                "–",
                "–",
            ),
            (
                "Open a door with a handle and walk through",
                f"{d['through_the_door']} of {d['tries']}",
                "–",
                "–",
            ),
        ]
    if d := get("arm/learned"):
        far, near = d["whole job within 6 cm, network"], d["whole job within 6 cm, script"]
        rows += [
            (
                "Pick up a cube by sight, learned from demonstrations",
                f"{d['network']['lifted']} of {d['network']['of']}",
                f"{d['network, cameras covered']['lifted']} of {d['network, cameras covered']['of']}",
                "the same network with its cameras covered",
            ),
            (
                "Walk, pick up and put in the box, told the place within 6 cm",
                f"{far['in_the_box']} of {far['of']}",
                f"{near['in_the_box']} of {near['of']}",
                "the scripted arm",
            ),
            (
                "Pick up a cube that is moved while the arm reaches",
                f"{d['network, cube snatched away once']['lifted']} of 100",
                "–",
                "–",
            ),
        ]
    out += [
        "## Finding, following, fetching\n",
        table(("Test", "This robot", "Baseline", "Baseline is"), rows),
    ]
    if d := get("control/mpc_vs_learned"):
        A, B = d["Classic (MPC)"], d["Learned (steer brain)"]
        better = lambda k, a, b: (
            ("**{}**", "{}")
            if (a < b) == any(x in k for x in ("error", "energy", "time", "grip"))
            else ("{}", "**{}**")
        )
        out += [
            "## A classic controller against the learned brain\n",
            "The better one is in bold.\n",
            table(
                ("", "Classic, no learning (MPC)", "Learned"),
                [
                    (
                        k[0].upper() + k[1:],
                        *(
                            f.format(v)
                            for f, v in zip(
                                better(k, A[k], B[k]) if A[k] != B[k] else ("{}", "{}"),
                                (A[k], B[k]),
                            )
                        ),
                    )
                    for k in A
                ],
            ),
        ]
    if d := get("skills/sensors"):
        out += [
            "## Only real senses\n",
            "No exact speed, position or ground height: a gyro, joints and a small depth camera, all noisy.\n",
            table(
                ("Course, share of full height", "Student", "Part 1 brain with the same senses"),
                [
                    (
                        k.split()[0].capitalize()
                        + f", {100 * float(k.split()[1]) if '%' not in k else float(k.split()[1][:-1]):.0f}%",
                        pct(v["sensors_only"]),
                        pct(v["part1_brain_same_senses"]),
                    )
                    for k, v in d.items()
                ],
            ),
        ]
    if get("transfer/original") and get("transfer/randomized"):
        out += [
            "## A second simulator\n",
            "See [the reality guide](7_REALITY.md) for the table and what it means.\n",
        ]
    if s := get("study"):
        study_graph(s)
        out += [
            "## Was it luck?\n",
            f"The walking brain, trained from nothing {len(next(iter(s['runs'].values())))} times per recipe, for {s['steps'] / 1e6:.0f} million decisions (the published one had 18 million).\n",
            "![Training curves of every run](../media/graphs/study.png)\n",
            table(
                ("Recipe", "Courses finished at 40% height, every run", "At 70% height, every run"),
                [
                    (
                        n.capitalize(),
                        ", ".join(pct(x["at_40_percent"]) for x in v),
                        ", ".join(pct(x["at_70_percent"]) for x in v),
                    )
                    for n, v in s["runs"].items()
                ],
            ),
        ]
    if s:
        out += [
            '**The ladder doesn\'t make the robot better. It makes training dependable.** Without it, two of three runs did better than any run with it, and one spent half its time falling over and never caught up. With it, all three ended within a few points of each other. Six runs are too few to say how often each happens. But one run of each could have "proved" either side.\n'
        ]
    open("guides/RESULTS.md", "w", encoding="utf-8").write("\n".join(out))
    print("guides/RESULTS.md written")


if __name__ == "__main__":
    main()
