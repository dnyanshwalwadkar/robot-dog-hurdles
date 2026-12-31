"""Tests for skills 6 to 13. Run them through evaluate_skill.py."""

import numpy as np
from stable_baselines3 import PPO

from robodog.skills import skills_more as M


def E():
    import sys

    return sys.modules.get("evaluate_skill") or sys.modules["__main__"]


def onebrain():
    e = E()
    out = {}
    b = {
        "one brain": e.skill("onebrain"),
        "walking brain": e.brain("trained/before_push/policy.zip"),
        "jumping brain": e.brain("trained/before_push/jump.zip"),
    }
    for label, kind, l in (
        ("mixed course, 75% height", "medley", 0.75),
        ("mixed course, full height", "medley", 1.0),
        ("hurdles 16 cm", "hurdles", 1.0),
        ("stairs 13 cm", "stairs", 1.0),
        ("blocks 14 cm", "blocks", 1.0),
        ("boxes 40 cm", "boxes", 0.75),
        ("walls 40 cm", "walls", 1.0),
    ):
        out[label] = {
            k: e.runs(f, M.OneBrain, 200, level=l, kinds=[kind], secs=30)[0] for k, f in b.items()
        }
    return out


def tricks():
    e = E()
    b = e.skill("tricks")
    out = {}
    for kind in ("stand", "spin", "dance"):
        n = 100
        s = M.Tricks(n, level=1.0, kinds=[kind], seed=5, max_seconds=99)
        o = s.reset()
        bad = np.zeros(n, bool)
        A, S, D = [], [], []
        for k in range(400):
            o, _, d, _ = s.step(b(o))
            bad |= d
            p = s.parts(np.zeros((n, 45)))
            if k > 100:
                A.append(p.R[:, 2, 0].copy())
                S.append(p.v[:, 5].copy())
                r, q, h = s.moves()
                D.append(
                    [
                        np.abs(np.arcsin(p.R[:, 2, 1].clip(-1, 1)) - r),
                        np.abs(-np.arcsin(p.R[:, 2, 0].clip(-1, 1)) - q),
                        np.abs(p.q[:, 2] - h),
                    ]
                )
        g = ~bad
        out[kind] = dict(fell_in_8s=int(bad.sum()))
        if not g.any():
            continue
        if kind == "stand":
            out[kind].update(
                lean_degrees=round(
                    float(np.degrees(np.arcsin(np.mean(A, 0)[g].mean().clip(-1, 1))))
                )
            )
        if kind == "spin":
            out[kind].update(turns_per_second=round(float(np.mean(S, 0)[g].mean() / 2 / np.pi), 2))
        if kind == "dance":
            m = np.mean(D, 0)[:, g].mean(1)
            out[kind].update(
                roll_error_deg=round(float(np.degrees(m[0])), 1),
                pitch_error_deg=round(float(np.degrees(m[1])), 1),
                height_error_cm=round(float(m[2] * 100), 1),
            )
    return out


def carry():
    e = E()
    out = {}

    def weigh(kg):
        def prep(s):
            old = s.course

            def course(i):
                r = old(i)
                s.weigh(i, kg)
                return r

            s.course = course

        return prep

    for kind in ("flat", "blocks", "hurdles"):
        for kg in (1, 3, 5, 7):
            out[f"{kind}, {kg} kg"] = dict(
                new=e.runs(e.skill("carry"), M.Carry, 150, kinds=[kind], secs=30, prep=weigh(kg)),
                old=e.runs(
                    e.brain("trained/before_push/policy.zip"),
                    M.Carry,
                    100,
                    kinds=[kind],
                    secs=30,
                    prep=weigh(kg),
                ),
            )
    return out


def crawl():
    e = E()
    out = {}
    for c in (0.34, 0.30, 0.27, 0.24, 0.22):
        l = (0.38 - c) / 0.14
        out[f"{round(c * 100)} cm"] = dict(
            new=e.runs(e.skill("crawl"), M.Crawl, level=l, secs=30),
            old=e.runs(e.brain("trained/before_push/policy.zip"), M.Crawl, 100, level=l, secs=30),
        )
    return out


def findway():
    from robodog.navigation import find_way as F

    nav, legs, out = PPO.load(f"{E().DIR}/navigator.zip", device="cpu"), E().skill("steer"), {}
    for kind, sizes in (("maze", (3, 4, 5, 6)), ("field", (16,))):
        for n in sizes:
            won, fell, t = F.solve(nav, legs, kind, n, 200 if kind == "maze" else 300)
            out[f"maze, {n} x {n - 1} rooms" if kind == "maze" else f"field, {n} obstacles"] = dict(
                reached=round(won), crashed_or_fell=round(fell), seconds=round(float(t), 1)
            )
    return out


def camera():
    import torch

    from robodog.skills import camera as C

    net = C.Student()
    net.load_state_dict(torch.load(f"{E().DIR}/camera.pt"))
    out = {}
    for k in ("hurdles", "blocks", "stairs"):
        for l in (0.5, 0.75, 1.0):
            out[f"{k} {round(l * 100)}%"] = dict(
                camera=round(C.test(net, k, l, 200) / 2), covered=C.test(net, k, l, 100, blind=True)
            )
    return out


def real():
    """Same messy conditions for both brains: how well do they follow orders, and how often do they
    fall in 10 s?"""
    e = E()
    out = {}
    for sev in (0.0, 0.5, 1.0):
        row = {}
        for name in ("real", "steer"):
            b, n = e.skill(name), 300
            s = M.Real(n, level=1.0, seed=5, max_seconds=99)
            s.fixed_severity = sev
            o = s.reset()
            bad, err = np.zeros(n, bool), []
            for k in range(500):
                o, _, d, _ = s.step(b(o))
                bad |= d
                if k > 50:
                    p = s.parts(np.zeros((n, 45)))
                    err.append(np.abs(p.vx - s.x[:, 0]))
            row[name] = dict(
                fell=round(100 * bad.mean()),
                speed_error=round(float(np.mean(err, 0)[~bad].mean()), 3) if (~bad).any() else None,
            )
        out[f"severity {sev}"] = dict(new=row["real"], old=row["steer"])
    return out


def backflip():
    e = E()
    b = e.skill("backflip")
    n = 300
    s = M.Backflip(n, level=1.0, seed=5, max_seconds=99)
    o = s.reset()
    done = np.zeros(n, bool)
    won = np.zeros(n, bool)
    face = np.full(n, 180.0)
    top = np.zeros(n)
    turn = np.zeros(n)
    for k in range(200):
        live = ~done
        keep = s.turn.copy()
        q = s.qpos.copy()
        o, _, d, _ = s.step(b(o))
        top[live] = (
            np.maximum(top, s.qpos[:, 2])[live]
            if not d.any()
            else np.where(d, top, np.maximum(top, s.qpos[:, 2]))[live]
        )
        turn[live] = np.maximum(turn, keep)[live]
        for i, x in zip(np.flatnonzero(d), s.stats[-d.sum() :] if d.any() else []):
            if not done[i]:
                won[i] = x[2]
                done[i] = True
                w, a, c, z = q[i, 3:7]
                face[i] = abs(np.degrees(np.arctan2(2 * (w * z + a * c), 1 - 2 * (c * c + z * z))))
    return dict(
        landed=round(100 * won.mean()),
        landed_facing_forward=round(100 * np.mean(won & (face < 45))),
        turned_past_300_degrees=round(100 * np.mean(turn > 5.24)),
        body_height_cm=round(float(top.mean() * 100)),
        gravity=9.81,
    )


TESTS = dict(
    onebrain=onebrain,
    tricks=tricks,
    carry=carry,
    crawl=crawl,
    findway=findway,
    camera=camera,
    real=real,
    backflip=backflip,
)
