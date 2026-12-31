"""Obstacle courses. Each course is a list of boxes: (x, y, half_length, half_width, height, kind)."""
import numpy as np
from robodog.core.robot import N_BOXES, LANE_HALF

KINDS = ["flat", "hurdles", "blocks", "stairs"]
MAX_HURDLE, MAX_BLOCK, MAX_STEP = 0.16, 0.14, 0.13   # metres, at difficulty 1.0
COLORS = {"hurdles": (.91, .42, .18, 1), "blocks": (.20, .55, .58, 1), "stairs": (.36, .42, .62, 1)}


def hurdles(rng, d, x, n):
    out = []
    for _ in range(n):
        h = max(.02, MAX_HURDLE * d * rng.uniform(.8, 1.0))
        out.append((x, 0, rng.uniform(.025, .06), LANE_HALF, h, "hurdles"))
        x += rng.uniform(1.0, 1.5)
    return out, x


def blocks(rng, d, x, rows):
    out, hx = [], .2
    for _ in range(rows):
        for c in (-1, 0, 1):
            h = max(.01, MAX_BLOCK * d * rng.uniform(.1, 1.0))
            out.append((x + hx, c * LANE_HALF * 2 / 3, hx, LANE_HALF / 3, h, "blocks"))
        x += 2 * hx
    return out, x + .8


def stairs(rng, d, x, up=4):
    out, r, tread = [], max(.02, MAX_STEP * d * rng.uniform(.85, 1.0)), rng.uniform(.28, .36)
    levels = list(range(1, up + 1)) + list(range(up - 1, 0, -1))
    for k in levels:
        L = 1.0 if k == up else tread
        out.append((x + L / 2, 0, L / 2, LANE_HALF, k * r, "stairs"))
        x += L
    return out, x + 1.0


def make_course(kind, d, rng):
    """kind: one of KINDS, or 'mixed' for all three in a row. d: difficulty 0..1. Returns boxes, finish x."""
    x = rng.uniform(.9, 1.3)
    if kind == "flat":
        return [], 7.0
    if kind == "hurdles":
        b, x = hurdles(rng, d, x, 6)
    elif kind == "blocks":
        a, x = blocks(rng, d, x, 4)
        b, x = blocks(rng, d, x, 4); b = a + b
    elif kind == "stairs":
        a, x = stairs(rng, d, x)
        b, x = stairs(rng, d, x); b = a + b
    elif kind == "mixed":
        a, x = hurdles(rng, d, x, 4)
        b, x = blocks(rng, d, x, 4)
        c, x = stairs(rng, d, x); b = a + b + c
    return b, x


def pack(boxes):
    """-> (N_BOXES, 5) array: x, y, half_length, half_width, height. Unused boxes get height 0."""
    a = np.zeros((N_BOXES, 5)); a[:, 0] = -100
    for i, b in enumerate(boxes): a[i] = b[:5]
    return a


def apply_to_model(model, boxes, first_geom):
    """Move and resize the obstacle geoms inside a compiled model."""
    for i in range(N_BOXES):
        g = first_geom + i
        if i < len(boxes):
            x, y, hx, hy, h, kind = boxes[i]
            size = np.array([hx, hy, h / 2 + .05]); pos = (x, y, h / 2 - .05)
            c = np.array(COLORS[kind]); c[:3] *= 1 - .10 * (i % 2); model.geom_rgba[g] = c
        else:
            size, pos = np.array([.1, .1, .1]), (0, 0, -5)
        model.geom_size[g] = size; model.geom_pos[g] = pos
        model.geom_rbound[g] = np.linalg.norm(size)
        model.geom_aabb[g] = [0, 0, 0, *size]


def height_at(packed, x, y):
    """Ground height. packed: (E,N_BOXES,5); x,y: (E,P) -> (E,P)."""
    B = packed[:, None]
    inside = (np.abs(x[..., None] - B[..., 0]) <= B[..., 2]) & (np.abs(y[..., None] - B[..., 1]) <= B[..., 3])
    return np.where(inside, B[..., 4], 0).max(-1)
