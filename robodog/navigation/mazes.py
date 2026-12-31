"""The mazes. Plain numpy."""

import numpy as np

from robodog.core.robot import N_BOXES

ROOM, WALL, DOOR = (
    1.2,
    0.05,
    0.9,
)  # maze: corridor spacing, half a wall's thickness, where the entrance is


def pack(b):
    B = np.zeros((N_BOXES, 4))
    B[:, 0] = -100
    B[: len(b)] = b
    return B


def maze(r, n):
    """n rooms deep and n-1 wide, one entrance, exactly one route between any two rooms. -> boxes
    (N,4): x, y, half sizes; target"""
    while True:
        W, H = n, n - 1
        door = r.integers(H)
        ox, oy = DOOR, -(door + 0.5) * ROOM
        right, up = np.ones((W, H), bool), np.ones((W, H), bool)
        seen = {(0, door)}
        path = [(0, door)]  # walls to the right of and above each room
        while path:
            x, y = path[-1]
            go = [
                (x + a, y + b)
                for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if 0 <= x + a < W and 0 <= y + b < H and (x + a, y + b) not in seen
            ]
            if not go:
                path.pop()
                continue
            u, v = go[r.integers(len(go))]
            seen.add((u, v))
            path.append((u, v))
            if u != x:
                right[min(u, x), y] = False
            else:
                up[x, min(v, y)] = False
        b = []

        def wall(x1, y1, x2, y2):
            b.append(
                (
                    ox + (x1 + x2) / 2 * ROOM,
                    oy + (y1 + y2) / 2 * ROOM,
                    (x2 - x1) / 2 * ROOM + WALL,
                    (y2 - y1) / 2 * ROOM + WALL,
                )
            )

        wall(0, 0, W, 0)
        wall(0, H, W, H)
        wall(W, 0, W, H)
        if door > 0:
            wall(0, 0, 0, door)
        if door < H - 1:
            wall(0, door + 1, 0, H)
        for x in range(W - 1):  # join neighbouring pieces into long walls
            y = 0
            while y < H:
                s = y
                while y < H and right[x, y]:
                    y += 1
                if y > s:
                    wall(x + 1, s, x + 1, y)
                y += 1
        for y in range(H - 1):
            x = 0
            while x < W:
                s = x
                while x < W and up[x, y]:
                    x += 1
                if x > s:
                    wall(s, y + 1, x, y + 1)
                x += 1
        if len(b) <= N_BOXES:
            return pack(b), np.array([ox + (W - 0.5) * ROOM, oy + (r.integers(H) + 0.5) * ROOM])


def closed_maze(r, n):
    """A maze with a small closed room to start in, so that everything it can see belongs to the
    maze."""
    while True:
        B, goal = maze(r, n)
        b = B[B[:, 0] > -50]
        if len(b) + 3 <= N_BOXES:
            return pack(
                np.vstack(
                    [
                        b,
                        [(DOOR - 0.8, s * ROOM / 2, 0.8 + WALL, WALL) for s in (1, -1)],
                        [(-0.7, 0, WALL, ROOM / 2 + WALL)],
                    ]
                )
            ), goal
