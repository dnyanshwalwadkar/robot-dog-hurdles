"""Quick checks that nothing is broken. About a minute:   pytest"""
import glob, importlib, os, re
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); torch.set_num_threads(1)
from robodog.core.env import DogEnv
from robodog.jumping.jump import JumpEnv
from robodog.navigation import find_way, slam
from robodog.pushes import push_test
from robodog.skills import skills, skills_more


def brain(path): m = PPO.load(path, device="cpu"); n = m.observation_space.shape[0]; return lambda o: m.predict(o[:, :n], deterministic=True)[0]


def finished(env, act, n):
    """Share of the first n runs that finished."""
    o = env.reset(); first = {}
    while len(first) < n:
        o, _, d, _ = env.step(act(o))
        for i, s in zip(np.flatnonzero(d), env.stats[-int(d.sum()):] if d.any() else []): first.setdefault(int(i), s)
    return np.mean([s[2] for s in first.values()])


def test_walks_over_every_obstacle(): assert finished(DogEnv(18, seed=1, kinds=["hurdles", "blocks", "stairs"], level=.75), brain("trained/policy.zip"), 18) >= .8
def test_jumps(): assert finished(JumpEnv(10, seed=1, kinds=["boxes"], level=.7), brain("trained/jump.zip"), 10) >= .8


@pytest.mark.parametrize("name", list(skills.SKILLS))
def test_every_skill_loads_and_runs(name):
    e = skills.SKILLS[name][0](2, seed=1, level=.5); act = brain(f"trained/skills/{name}.zip"); o = e.reset()
    for _ in range(50): o, r, _, _ = e.step(act(o))
    assert np.isfinite(o).all() and np.isfinite(r).all()


def test_stays_up_when_pushed(): assert push_test.survive(push_test.load(push_test.path("steer")), "steer", 1.0, "left", n=20) >= 85


def test_mazes_have_a_way_through():
    r = np.random.default_rng(0)
    for n in (2, 3, 4, 5, 6):
        B, goal = find_way.maze(r, n); assert np.isfinite(find_way.route(B, goal)[find_way.at(0., 0.)])


def test_solves_a_maze_and_remembers_the_map():
    legs = brain("trained/skills/steer.zip"); a, _, memory, _ = slam.run(legs, 3, 5); b, *_ = slam.run(legs, 3, 5, memory)
    assert a["ok"] and b["ok"] and a["worst"] < .15 and b["seconds"] < a["seconds"]


def test_every_module_imports():
    for f in glob.glob("robodog/*/*.py"):
        if "/tools/" not in f and not f.endswith("__init__.py"): importlib.import_module(f[:-3].replace(os.sep, "."))


def test_links_in_the_guides_work():
    bad = []
    for f in ["README.md"] + glob.glob("guides/*.md"):
        for u in re.findall(r"\]\(([^)\s]+)\)", open(f, encoding="utf-8").read()):
            if not re.match(r"https?:|#|mailto:", u) and not os.path.exists(os.path.join(os.path.dirname(f), u.split("#")[0])): bad.append((f, u))
    assert not bad, bad


def test_finds_an_object_it_was_asked_for():
    """The whole chain: explore, map, see, walk there. Needs a graphics driver, so it is skipped where there is none."""
    try:
        from robodog.vision.rooms import Rooms
        rooms = Rooms(10)
    except Exception as e: pytest.skip(f"no graphics here: {type(e).__name__}")
    from robodog.vision.find_object import search
    result, _ = search("ball", "red", 7, rooms=rooms, limit=60); assert result["found"]


def test_keyword_rules_understand_simple_orders():
    from robodog.language.plan import rules
    assert rules("find the red ball, then come back and dance") == [dict(do="find", kind="ball", colour="red"), dict(do="return"), dict(do="trick", name="dance")]


def test_arm_picks_up_and_opens_a_door():
    from robodog.arm.pick import door, fetch
    assert fetch(1)[0]["ok"] and door(1)[0]["ok"]


def test_classic_controller_walks():
    pytest.importorskip("osqp"); from robodog.control.mpc import Classic, run
    ok, error, _ = run(Classic, (.6, 0, 0), 4); assert ok and error < .1
