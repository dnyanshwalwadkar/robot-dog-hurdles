"""Give the robot orders in plain English. It plans the steps, then carries them out in a house it
has never seen.

  python -m robodog.language.obey "find the red ball, then come back and dance" [--house 4] [--video
  out.mp4]
  python -m robodog.language.obey test [n]

The language model only makes the plan. Walking, mapping, seeing and tricks are the robot's own
trained skills."""

import json
import sys

import numpy as np

from robodog.language.plan import planner
from robodog.navigation import slam as S
from robodog.vision.detector import load
from robodog.vision.house import Resident, house
from robodog.vision.rooms import Rooms


class Servant(Resident):
    """The house robot, carrying out a list of steps one by one."""

    def start_plan(self, steps):
        self.steps = list(steps)
        self.done = []
        self.begin()

    def begin(self):
        self.now = self.steps.pop(0) if self.steps else None
        self.rounds = 0
        self.maybe = None
        self.t0 = self.k
        self.from_ = self.map.pose.copy()
        self.turned = 0.0
        self.last_a = self.map.pose[2]

    def end(self, ok, note=""):
        self.done.append(
            dict(self.now, ok=ok, note=note, seconds=round((self.k - self.t0) * 0.02, 1))
        )
        self.begin()
        return np.zeros(3)

    def decide(self):
        q = self.now
        sec = (self.k - self.t0) * 0.02
        if q is None:
            return None
        do = q["do"]
        if sec > 240:
            return self.end(False, "took too long")
        if do == "find":
            v = self.hunt(q["kind"], None if q["colour"] == "any" else q["colour"])
            return (
                self.end(True)
                if v is None
                else self.end(False, "looked everywhere, not found")
                if v is False
                else v
            )
        if do == "return":
            self.said = "Coming back"
            v = self.go(np.zeros(2), 0.35, False)
            return self.end(True) if v is None else v
        if do == "explore":
            self.said = "Exploring"
            v = self.explore()
            return self.end(True) if v is None else v
        if do == "walk":
            self.said = f"Walking {q['metres']} metres"
            m = q["metres"]
            a = self.from_[2]
            target = self.from_[:2] + m * np.array([np.cos(a), np.sin(a)])
            d = target - self.map.pose[:2]
            along = d @ np.array([np.cos(a), np.sin(a)]) * np.sign(m)
            if along < 0.08:
                return self.end(True)
            if sec > 6 + 5 * abs(m):
                return self.end(False, "something is in the way")
            return (
                self.map.move(*d)
                if m > 0
                else np.array([-0.4, 0, np.clip(2 * S.wrap(a - self.map.pose[2]), -0.6, 0.6)])
            )
        if do == "turn":
            self.said = f"Turning {q['degrees']} degrees"
            self.turned += S.wrap(self.map.pose[2] - self.last_a)
            self.last_a = self.map.pose[2]
            e = np.radians(q["degrees"]) - self.turned
            return (
                self.end(True) if abs(e) < 0.08 else np.array([0, 0, np.clip(2.5 * e, -1.1, 1.1)])
            )
        if do == "wait":
            self.said = "Waiting"
            return self.end(True) if sec >= q["seconds"] else np.zeros(3)
        if do == "trick":
            self.said = {"stand": "Standing up", "spin": "Spinning", "dance": "Dancing"}[q["name"]]
            self.tricking = (
                q["name"]
                if sec < 4.4
                else "up"
                if q["name"] == "stand" and (sec < 6 or self.dog.fallen and sec < 11)
                else None
            )
            return (
                self.end(not self.dog.fallen)
                if sec > 8 and (not self.dog.fallen or sec > 12)
                else np.zeros(3)
            )
        if do == "report":
            k = self.known()
            self.said = "I have seen: " + (
                ", ".join(f"{o['colour']} {o['kind']}" for o in k) or "nothing yet"
            )
            return self.end(True, self.said) if sec > 3 else np.zeros(3)
        if do == "refuse":
            self.said = "Sorry, I can't do that"
            return self.end(True, "refused") if sec > 2 else np.zeros(3)
        if do == "follow":
            self.said = "There is nobody here to follow"
            return (
                self.end(False, "nobody here") if sec > 2 else np.zeros(3)
            )  # people live in robodog.vision.follow

    def tick(self, plan=None):
        name = getattr(self, "tricking", None)
        if not name:
            return super().tick(plan or self.decide)
        self.map.odometry(self.dog.odometry(), 0.02)
        if self.k % 10 == 0:
            self.sense()
            self.decide()
        self.dog.step() if not self.tricking else self.dog.get_up() if name == "up" else self.dog.trick(
            name
        )
        self.k += 1


def obey(text, steps, seed, net=None, rooms=None, watch=None, limit=600):
    walls, things = house(seed)
    g = Servant(walls, things, net, seed, rooms=rooms)
    g.text = text
    g.start_plan(steps)
    a = g.dog.pose[:2]
    while (
        g.k * 0.02 < limit
        and (not g.dog.fallen or (g.now or {}).get("do") == "trick")
        and (g.now or g.k % 10 != 1)
    ):  # upright on its back legs is not a fall
        g.tick()
        if watch:
            watch(g)
        if g.now is None:
            break
    return dict(
        done=g.done,
        fell=bool(g.dog.fallen),
        all_ok=bool(g.now is None and all(q["ok"] for q in g.done) and not g.dog.fallen),
        home=float(np.hypot(*(g.dog.pose[:2] - a))),
    ), g


if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    a = sys.argv[1:]
    P = planner(a[a.index("--model") + 1] if "--model" in a else None)
    net, R = load(), Rooms(10)
    if a[0] != "test":
        steps = P(a[0])
        print("plan:", json.dumps(steps))
        want = {
            (q["kind"], q["colour"]) for q in steps if q["do"] == "find" and q["colour"] != "any"
        }
        seed = (
            int(a[a.index("--house") + 1])
            if "--house" in a
            else next((s for s in range(3000) if want <= {t[:2] for t in house(s)[1]}), 0)
        )
        print("house", seed)
        w = None
        if "--video" in a:
            from robodog.vision.film import Film

            w = Film(a[a.index("--video") + 1], R)
        r, _ = obey(a[0], steps, seed, net, R, w)
        w and w.close()
        [print(q) for q in r["done"]]
        print("fell over" if r["fell"] else "done")
    else:
        n = int(a[1]) if len(a) > 1 else 12
        out = []
        SAY = [
            "find the {0}, then come back and dance",
            "go to the {0}, wait 3 seconds, then go to the {1}",
            "spin, then look for the {0} and return",
            "take me to the {0} and stand up on your back legs",
            "walk 1 metre, turn around, then find the {1}",
            "explore everything, tell me what you saw, then go to the {0}",
        ]
        for i in range(n):
            T = house(7600 + i)[1]
            r = np.random.default_rng(i)
            p = [f"{t[1]} {t[0]}" for t in (T[k] for k in r.permutation(len(T))[:2])]
            text = SAY[i % 6].format(*p)
            steps = P(text)
            q, g = obey(text, steps, 7600 + i, net, R)
            near = min(
                np.hypot(*(np.array(t[2:4]) - g.dog.pose[:2])) for t in T if f"{t[1]} {t[0]}" in p
            )
            out.append(dict(q, text=text))
            print(i, text, "->", "OK" if q["all_ok"] else q, flush=True)
        s = dict(
            orders=n, carried_out=sum(q["all_ok"] for q in out), falls=sum(q["fell"] for q in out)
        )
        print(s)
        json.dump(s, open("trained/language/obey.json", "w"), indent=1)
