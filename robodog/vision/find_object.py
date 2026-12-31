"""Tell the robot what to find. It explores the house, maps it, sees the thing and walks up to it.

  python -m robodog.vision.find_object "red ball" [--house 3]        one search
  python -m robodog.vision.find_object test
      many searches in houses it has never seen

Nobody tells it where anything is, or where it is itself. The map comes from its laser, the object
from its camera and the network of detector.py."""

import json
import sys

import numpy as np

from robodog.navigation.slam import to_map
from robodog.vision.detector import load
from robodog.vision.house import Resident, house
from robodog.vision.rooms import CLASSES, COLOURS, Rooms


def search(kind, colour, seed, net=None, rooms=None, limit=300, watch=None):
    walls, things = house(seed)
    g = Resident(walls, things, net, seed, rooms=rooms)
    origin = g.dog.pose
    g.text = f"Find the {colour} {kind}"

    def plan():
        v = g.hunt(kind, colour)
        return None if v is False else v

    while g.k * 0.02 < limit:
        g.tick(plan)
        if watch:
            watch(g)
        if g.dog.fallen or (g.k % 10 == 1 and g.idle):
            break
    true = [t for t in things if t[:2] == (kind, colour)]
    here = g.dog.pose[:2]
    off = min([np.hypot(t[2] - here[0], t[3] - here[1]) for t in true], default=None)
    o = g.find(kind, colour)
    err = [
        float(np.hypot(*(q["at"] - to_map(origin, t[2:4]))))
        for q in g.known()
        for t in things
        if t[:2] == (q["kind"], q["colour"])
    ]
    wrong = sum(
        all(
            t[:2] != (q["kind"], q["colour"]) or np.hypot(*(q["at"] - to_map(origin, t[2:4]))) > 0.8
            for t in things
        )
        for q in g.known()
    )
    return dict(
        found=bool(o is not None and off is not None and off < 1.2 and not g.dog.fallen),
        fell=bool(g.dog.fallen),
        seconds=round(g.k * 0.02, 1),
        first_seen=getattr(g, "seen", None),
        distance=off,
        objects=len(g.known()),
        wrong=int(wrong),
        object_error=float(np.median(err)) if err else None,
    ), g


if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    a = sys.argv[1:]
    net, R = load(), Rooms(10)
    if a and a[0] != "test":
        colour, kind = a[0].split()
        assert kind in CLASSES and colour in COLOURS, f"kinds: {CLASSES}, colours: {list(COLOURS)}"
        seed = (
            int(a[a.index("--house") + 1])
            if "--house" in a
            else next(s for s in range(999) if (kind, colour) in [t[:2] for t in house(s)[1]])
        )
        print("house", seed, search(kind, colour, seed, net, R)[0])
    else:
        n = int(a[1]) if len(a) > 1 else 40
        out = []
        for i in range(n):
            r = np.random.default_rng(i)
            T = house(7100 + i)[1]
            far = sorted(T, key=lambda t: -np.hypot(*t[2:4]))[:5]
            t = far[r.integers(len(far))]
            q, _ = search(t[0], t[1], 7100 + i, net, R)
            q["what"] = f"{t[1]} {t[0]}"
            out.append(q)
            print(i, q, flush=True)
        ok = [q for q in out if q["found"]]
        s = dict(
            searches=n,
            found=len(ok),
            fell=sum(q["fell"] for q in out),
            median_seconds=float(np.median([q["seconds"] for q in ok])),
            object_position_error_cm=round(
                100 * float(np.median([q["object_error"] for q in out if q["object_error"]])), 1
            ),
            wrong_objects_on_maps=sum(q["wrong"] for q in out),
            objects_on_maps=sum(q["objects"] for q in out),
        )
        print(s)
        json.dump(s, open("trained/vision/find_object.json", "w"), indent=1)
