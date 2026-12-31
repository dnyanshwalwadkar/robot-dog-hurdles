"""An object detector, trained from scratch on pictures from the robot's own camera. No downloaded
network.

  python -m robodog.vision.detector pictures data.npz --n 9000
      take labelled practice pictures (random rooms, light and colours)
  python -m robodog.vision.detector train data.npz --out my_detector.pt
  python -m robodog.vision.detector test [detector.pt]                grade it on new rooms

It is a small YOLO-style network: the picture is cut into a 14 x 10 grid, and every cell says "an
object's centre is here", which kind, and its box.
The colour is read from the pixels inside the box, and the distance from the depth camera."""

import argparse
import json
import time

import numpy as np
import torch
from torch import nn

from robodog.core.robot import HOME
from robodog.vision.rooms import CLASSES, COLOURS, H, Rooms, W

S, GW, GH, C = 16, W // 16, H // 16, len(CLASSES)


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        d = lambda a, b, s=1: nn.Sequential(
            nn.Conv2d(a, b, 3, s, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU()
        )
        self.body = nn.Sequential(
            d(3, 16, 2),
            d(16, 32, 2),
            d(32, 32),
            d(32, 64, 2),
            d(64, 64),
            d(64, 128, 2),
            d(128, 128),
            d(128, 128),
        )
        self.head = nn.Conv2d(128, 5 + C, 1)
        self.head.bias.data[0] = -3.5

    def forward(self, x):
        return self.head(self.body(x)).permute(0, 2, 3, 1)  # (B, 10, 14, 1 + 4 + classes)


def to_input(p):
    return torch.from_numpy(p).permute(0, 3, 1, 2).float() / 127.5 - 1


def scene(R, r, n=6):
    """A random room with random things in it, and the robot somewhere looking at them."""
    a, b = r.uniform(2, 5), r.uniform(1.5, 3)
    w = [(a, 0, 0.05, b), (0, b, a, 0.05), (0, -b, a, 0.05)] + [
        (
            r.uniform(0.8, a),
            r.uniform(-b, b),
            *((0.05, r.uniform(0.3, 1.0)) if r.random() < 0.5 else (r.uniform(0.3, 1.0), 0.05)),
        )
        for _ in range(r.integers(0, 4))
    ]
    R.set_walls(w, r)
    for i in range(R.n):
        if i < r.integers(1, n + 1):
            d = r.uniform(0.5, 1) ** 0.6 * a if r.random() < 0.6 else r.uniform(0.8, 2.2)
            y = r.uniform(-0.75, 0.75) * d
            R.put(
                i,
                CLASSES[r.integers(C)],
                list(COLOURS)[r.integers(6)],
                min(d, a - 0.3),
                np.clip(y, -b + 0.3, b - 0.3),
                r.uniform(-3.14, 3.14),
                r,
            )
        else:
            R.remove(i)
    roll, pitch, yaw = r.normal(0, 0.04), r.normal(0, 0.07), r.uniform(-0.35, 0.35)
    cr, sr, cp, sp, cy, sy = (f(x / 2) for x in (roll, pitch, yaw) for f in (np.cos, np.sin))
    return np.r_[
        r.uniform(-0.3, 0.3),
        r.uniform(-0.4, 0.4),
        r.uniform(0.22, 0.32),
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        HOME + r.normal(size=12) * 0.1,
    ]


def pictures(out, n, seed=0):
    R, r = Rooms(6), np.random.default_rng(seed)
    P, L, t = np.zeros((n, H, W, 3), np.uint8), [], time.time()
    for k in range(n):
        p, _, s = R.look(scene(R, r), True)
        P[k] = p
        L += [(k, *a[:5]) for a in R.answers(s)]
        if k % 1000 == 999:
            print(k + 1, f"{time.time() - t:.0f}s", flush=True)
    np.savez_compressed(out, pictures=P, labels=np.array(L))


def targets(L, k, flip):
    """Which grid cell is responsible for which object. Also its neighbours, if they are close to
    the centre."""
    T = np.zeros((len(k), GH, GW, 7), np.float32)  # there, x, y, w, h, class, weight
    for a, i in enumerate(k):
        q = L.get(i, ())
        for c, x0, y0, x1, y1 in sorted(q, key=lambda v: -(v[3] - v[1]) * (v[4] - v[2])):
            if flip[a]:
                x0, x1 = W - x1, W - x0
            x, y, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
            for gy in range(GH):
                if abs((gy + 0.5) * S - y) > max(0.75 * S, 0.18 * h):
                    continue
                for gx in range(GW):
                    if abs((gx + 0.5) * S - x) <= max(0.75 * S, 0.18 * w):
                        T[a, gy, gx] = (
                            1,
                            x / S - gx - 0.5,
                            y / S - gy - 0.5,
                            np.log(w / S),
                            np.log(h / S),
                            c,
                            1,
                        )
    return torch.from_numpy(T)


def train(data, out, epochs=20):
    torch.set_num_threads(2)
    torch.manual_seed(0)
    r = np.random.default_rng(0)
    z = np.load(data)
    P, L = z["pictures"], {}
    [L.setdefault(q[0], []).append(tuple(q[1:])) for q in z["labels"].tolist()]
    net = Detector().to(memory_format=torch.channels_last)
    grain = torch.randn(4 * 48 * 3 * H * W)
    n = len(P)
    B = 48
    N = epochs * (n // B)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, N, pct_start=0.1)
    t = time.time()
    print(sum(p.numel() for p in net.parameters()), "weights")
    for ep in range(epochs):
        o = r.permutation(n)
        tot = 0
        net.train()
        for b in range(n // B):
            k = o[b * B : b * B + B]
            fl = r.random(B) < 0.5
            x = P[k].copy()
            x[fl] = x[fl][:, :, ::-1]
            x = to_input(x)
            T = targets(L, k, fl)
            x = (
                (
                    x * torch.rand(B, 1, 1, 1).mul(0.6).add(0.7)
                    + torch.rand(B, 1, 1, 1).mul(0.4).sub(0.2)
                    + grain[(g := int(r.integers(3 * x.numel()))) : g + x.numel()].view_as(x)
                    * torch.rand(B, 1, 1, 1)
                    * 0.12
                )
                .clamp(-1, 1)
                .contiguous(memory_format=torch.channels_last)
            )  # light, contrast, noise
            y = net(x)
            there = T[..., 0]
            pos = there > 0
            p = torch.sigmoid(y[..., 0])
            ce = nn.functional.binary_cross_entropy_with_logits(y[..., 0], there, reduction="none")
            foc = (torch.where(pos, 0.6 * (1 - p) ** 1.5, 0.4 * p**1.5) * ce).sum()
            m = pos.sum().clamp(min=1)
            loss = (
                6 * foc / m
                + 1.5
                * nn.functional.smooth_l1_loss(y[..., 1:5][pos], T[..., 1:5][pos], reduction="sum")
                / m
                + nn.functional.cross_entropy(
                    y[..., 5:][pos], T[..., 5][pos].long(), label_smoothing=0.03
                )
            )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sch.step()
            tot += loss.item()
        if ep % 3 == 2 or ep == epochs - 1:
            print(
                f"epoch {ep + 1}/{epochs} {time.time() - t:.0f}s loss {tot / (n // B):.3f}",
                flush=True,
            )
            torch.save(net.state_dict(), out)


def load(path="trained/vision/detector.pt"):
    net = Detector()
    net.load_state_dict(torch.load(path))
    return net.eval()


def iou(a, b):
    x = np.maximum(0, np.minimum(a[2:], b[..., 2:]) - np.maximum(a[:2], b[..., :2]))
    i = x[..., 0] * x[..., 1]
    return i / (
        (a[2] - a[0]) * (a[3] - a[1]) + (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1]) - i
    )


def detect(net, pics, least=0.35):
    """-> for every picture, a list of (class number, how sure, box)"""
    with torch.no_grad():
        y = net(to_input(pics)).numpy()
    out = []
    gy, gx = np.mgrid[:GH, :GW]
    for q in y:
        p = 1 / (1 + np.exp(-q[..., 0]))
        k = p > least
        c = q[..., 5:]
        c = np.exp(c - c.max(-1, keepdims=True))
        c /= c.sum(-1, keepdims=True)
        x, z = (q[..., 1] + gx + 0.5) * S, (q[..., 2] + gy + 0.5) * S
        w, h = np.exp(q[..., 3].clip(-3, 3)) * S, np.exp(q[..., 4].clip(-3, 3)) * S
        b = np.stack([x - w / 2, z - h / 2, x + w / 2, z + h / 2], -1)[k].clip(0, [W, H, W, H])
        s = (p * c.max(-1))[k]
        cl = c.argmax(-1)[k]
        o = np.argsort(-s)
        keep = []
        for i in o:
            if all(iou(b[i], b[j]) < (0.45 if cl[i] == cl[j] else 0.8) for j in keep):
                keep.append(i)
        out.append([(int(cl[i]), float(s[i]), b[i]) for i in keep])
    return out


REF = np.array(list(COLOURS.values()))


def colour_of(pic, box, kind=None):
    """The object's colour: what most of the strongly coloured pixels in the box agree on."""
    x0, y0, x1, y1 = np.round(box).astype(int)
    h = y1 - y0
    w = x1 - x0
    if kind == "plant":
        y0 = y1 - max(2, h // 3)
    if kind == "chair":
        y1 = y0 + int(h * 0.6)  # back and seat, not the wooden legs
    if kind == "person":
        y0, y1 = (
            (y0, y0 + int(h * 0.3)) if y0 < 3 else (y0 + h // 6, y0 + int(h * 0.55))
        )  # the shirt, also when the head is out of the picture
    p = (
        pic[max(y0, 0) : y1, max(x0 + w // 8, 0) : max(x1 - w // 8, x0 + w // 8 + 1)].reshape(-1, 3)
        / 255.0
    )
    if not len(p):
        return None
    s = p.max(1) - p.min(1)
    k = s > max(0.12, 0.5 * np.quantile(s, 0.9))
    p = p[k]
    if len(p) < 4:
        return None
    u = lambda a: (
        (a - a.min(1, keepdims=True)) / np.maximum(np.ptp(a, 1)[:, None], 1e-6)
    )  # compare the hue, not the brightness
    v = np.argmin(((u(p)[:, None] - u(REF)[None]) ** 2).sum(-1), 1)
    return list(COLOURS)[np.bincount(v, minlength=len(REF)).argmax()]


def grade(net, n=800, seed=999):
    """Average precision per class, and how often the colour is right."""
    R, r = Rooms(6), np.random.default_rng(seed)
    G, D, col = [], [], []
    for k in range(n):
        p, _, s = R.look(scene(R, r), True)
        A = R.answers(s, 30)
        f = detect(net, p[None], 0.05)[0]
        G.append(A)
        D.append(f)
        for c, x0, y0, x1, y1, i in A:
            m = [
                q
                for q in f
                if q[0] == c and q[1] > 0.4 and iou(np.array([x0, y0, x1, y1]), q[2]) > 0.5
            ]
            if m and CLASSES[c] not in ("plant",):
                col.append(colour_of(p, m[0][2], CLASSES[c]) == R.colour[i])
    out = {}
    for c, name in enumerate(CLASSES):
        ds = sorted(
            ((q[1], k, q[2]) for k, f in enumerate(D) for q in f if q[0] == c), key=lambda v: -v[0]
        )
        gt = {k: np.array([a[1:5] for a in A if a[0] == c]) for k, A in enumerate(G)}
        used = {k: np.zeros(len(v), bool) for k, v in gt.items()}
        tp = []
        for s, k, b in ds:
            o = iou(b, gt[k]) if len(gt[k]) else np.zeros(1)
            j = int(np.argmax(o))
            ok = o[j] > 0.5 and not used[k][j]
            tp.append(ok)
            if ok:
                used[k][j] = True
        tp = np.array(tp, float)
        rec = np.cumsum(tp) / max(1, sum(map(len, gt.values())))
        pre = np.cumsum(tp) / np.arange(1, len(tp) + 1)
        out[name] = round(
            100
            * float(
                np.mean(
                    [pre[rec >= t].max() if (rec >= t).any() else 0 for t in np.linspace(0, 1, 101)]
                )
            ),
            1,
        )
    out["mean"] = round(float(np.mean(list(out.values()))), 1)
    out["colour right"] = round(100 * float(np.mean(col)), 1)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["pictures", "train", "test"])
    p.add_argument("file", nargs="?")
    p.add_argument("--n", type=int, default=9000)
    p.add_argument("--out", default="my_detector.pt")
    a = p.parse_args()
    if a.what == "pictures":
        pictures(a.file or "data.npz", a.n)
    elif a.what == "train":
        train(a.file or "data.npz", a.out)
    else:
        torch.set_num_threads(2)
        g = grade(load(a.file) if a.file else load())
        print("average precision (box overlap above 50%):", g)
        if not a.file:
            json.dump(g, open("trained/vision/detector.json", "w"), indent=1)
