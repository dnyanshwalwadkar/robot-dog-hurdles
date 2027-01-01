"""The arm learns to pick up a cube from camera pictures, by watching (imitation learning, ACT).

  python -m robodog.arm.learned_pick record demos.npz [episodes] [first seed]
  python -m robodog.arm.learned_pick train out.pt demos.npz [more.npz ...]
  python -m robodog.arm.learned_pick test sight 100      (or: script 100, job 40)
  python -m robodog.arm.learned_pick video out.mp4

The teacher is the arm of pick.py, which is told where the cube is. The pupil never is. It gets two
small cameras, one on the chest and one on the hand, and the angles of its own joints."""

import json
import os
import sys
import time

import mujoco
import numpy as np

from robodog.arm.pick import STOW, ArmDog, fetch

WEIGHTS = "trained/arm/act.pt"
OPEN, SLOW = 0.045, 5  # gripper opening in m, and 50 / 5 = 10 pictures and decisions a second
CAMERAS = ("chest", "hand")
COLOURS = dict(
    red=(0.90, 0.15, 0.12),
    green=(0.15, 0.65, 0.25),
    blue=(0.15, 0.35, 0.85),
    yellow=(0.95, 0.80, 0.15),
    purple=(0.55, 0.25, 0.70),
)  # orange is never shown in training


def add_cameras(spec):
    def look(body, name, pos, down, fov):
        """A camera that looks along the body's x axis, tilted down by an angle."""
        c, s = np.cos(down), np.sin(down)
        axes = np.array([[0, -1, 0], [s, 0, c], [-c, 0, s]]).T  # right, up, backwards
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, axes.ravel())
        spec.body(body).add_camera(name=name, pos=pos, quat=quat, fovy=fov)

    look("base", "chest", [0.33, 0, 0.09], np.radians(62), 85)
    look("arm_roll", "hand", [0.0, 0, 0.06], np.radians(18), 80)


class Senses:
    """What the network gets: two small pictures, and what the arm feels."""

    def __init__(self, g):
        from robodog.arm.act import SIZE

        self.g = g
        g.m.vis.quality.offsamples, g.m.vis.quality.shadowsize = 0, 1024  # small and quick
        self.eyes = mujoco.Renderer(g.m, SIZE, SIZE)
        self.show = mujoco.MjvOption()
        self.show.sitegroup[:] = 0  # no helper marks that a real camera wouldn't see
        self.show.geomgroup[2] = 0  # nor the smooth body panels, which only films use

    def pictures(self):
        out = []
        for name in CAMERAS:
            self.eyes.update_scene(self.g.d, name, self.show)
            out.append(self.eyes.render())
        return np.stack(out)

    def state(self):
        """What the arm feels: joint angles, how wide the gripper is, and the tilt of the body."""
        g, d = self.g, self.g.d
        q = d.qpos
        w, x, y, z = q[3:7]
        fingers = [q[g.m.joint(n).qposadr[0]] * 20 for n in ("finger_left", "finger_right")]
        tilt = 2 * (x * z - w * y), 2 * (y * z + w * x)
        return np.r_[q[g.qa], fingers, tilt].astype(np.float32)


class PickTask:
    """The robot stands. A cube lies somewhere in front of it, within reach. Lift it."""

    def __init__(self, seed, looks="training", visual=False):
        self.r = r = np.random.default_rng(seed)
        self.g = g = ArmDog(seed, visual=visual, extra=add_cameras)
        m, d = g.m, g.d
        self.cube, self.at = m.body("cube").id, m.joint("cube").qposadr[0]
        g.open = OPEN
        a = r.uniform(-3.1, 3.1)
        d.qpos[3], d.qpos[6] = np.cos(a / 2), np.sin(a / 2)
        g.goal = STOW + r.normal(0, 0.05, 5)
        d.qpos[g.qa] = g.goal
        self.paint(looks)
        self.senses = Senses(g)
        for _ in range(40):  # settle first
            g.step()
        self.put(r.uniform(0.41, 0.59), r.uniform(-0.13, 0.13), r.uniform(-0.75, 0.75))
        self.was = d.qpos[self.at : self.at + 2].copy()

    def paint(self, looks):
        """New light, floor and cube colours for every try."""
        r, m = self.r, self.g.m
        self.colour = str(r.choice(list(COLOURS)))
        colour, light, floor = np.array(COLOURS[self.colour]), (0.7, 1.15), (0.55, 1.0)
        if looks == "new colour":
            self.colour, colour = "orange", np.array([0.95, 0.45, 0.10])
        if looks == "dark":
            light = (0.35, 0.5)
        if looks == "wooden floor":
            floor = None
        tint = r.uniform(*floor, 3) if floor else np.array([0.62, 0.42, 0.24])
        m.mat_rgba[m.material("grid").id][:3] = tint
        m.geom_rgba[m.geom("cube").id][:3] = np.clip(colour + r.normal(0, 0.04, 3), 0, 1)
        k = r.uniform(*light)
        m.light_diffuse[:] = m.light_diffuse * k
        m.vis.headlight.diffuse[:] = np.array(m.vis.headlight.diffuse) * k
        m.vis.headlight.ambient[:] = np.array(m.vis.headlight.ambient) * k
        m.light_pos[:, :2] += r.uniform(-1, 1, 2)

    def put(self, ahead, left, turn=0.0):
        """Put the cube on the floor, measured from the robot."""
        d, (x, y, a) = self.g.d, self.g.pose
        c, s = np.cos(a), np.sin(a)
        d.qpos[self.at : self.at + 3] = x + c * ahead - s * left, y + s * ahead + c * left, 0.0245
        t = a + turn
        d.qpos[self.at + 3 : self.at + 7] = np.cos(t / 2), 0, 0, np.sin(t / 2)
        v = self.g.m.joint("cube").dofadr[0]
        d.qvel[v : v + 6] = 0
        mujoco.mj_forward(self.g.m, d)

    @property
    def height(self):
        return self.g.d.xpos[self.cube, 2]


class Teacher:
    """The scripted arm of pick.py: it is told where the cube is, wrong by `error` metres."""

    def __init__(self, task, error=(0.0, 0.0)):
        self.task, self.error = task, np.r_[error, 0]
        self.stage, self.n, self.hold = 1, 0, None

    def __call__(self):
        g, n = self.task.g, self.n + 1
        see = g.d.xpos[self.task.cube] + self.error
        p = g.pose
        go = None
        if self.stage == 1:  # above it
            g.open = OPEN
            e = g.reach(see * (1, 1, 0) + (0, 0, 0.135))
            go = 2 if e < 0.025 and n > 25 else None
        elif self.stage == 2:  # down
            e = g.reach(np.r_[see[:2], 0.022 + max(0, 0.11 - 0.0025 * n)])
            go = 3 if (n > 50 and e < 0.012) or n > 120 else None
        elif self.stage == 3:  # grip
            g.open = 0.0
            self.hold = np.r_[see[:2], 0.022] if n == 1 else self.hold
            g.reach(self.hold)
            go = 4 if n > 22 else None
        else:  # lift, and look whether it came along
            f = np.array([np.cos(p[2]), np.sin(p[2])])
            g.reach(np.r_[p[:2] + 0.42 * f, min(0.03 + 0.006 * n, 0.42)])
            go = 1 if n > 60 and self.task.height < 0.1 else None
        self.stage, self.n = (go, 0) if go else (self.stage, n)


def record(path, episodes, seed):
    """Demonstrations. The teacher's arm is pushed off course and the cube is moved now and then, so
    that the pupil also sees how to put mistakes right."""
    pictures, states, actions, starts, t0 = [], [], [], [], time.time()
    wins = 0
    for i in range(episodes):
        task = PickTask(seed + i)
        g, r = task.g, task.r
        teacher = Teacher(task)
        push, noise = np.zeros(5), r.choice([0, 0.015, 0.03])
        move = r.integers(20, 90) if r.random() < 0.3 else -1
        slow, first = [], len(states)
        for k in range(300):
            if k == move and teacher.stage < 3:
                task.put(r.uniform(0.41, 0.59), r.uniform(-0.13, 0.13), r.uniform(-0.75, 0.75))
            if k % SLOW == 0:
                pictures.append(task.senses.pictures())
                states.append(task.senses.state())
            teacher()
            if k % SLOW == SLOW - 1:
                slow.append(np.r_[g.goal, g.open / OPEN])
            push = 0.93 * push + r.normal(0, noise, 5) * (teacher.stage < 3)
            clean, g.goal = g.goal, g.goal + push
            g.step()
            g.goal = clean
        good = task.height > 0.2 and not g.fallen
        if not good:  # a teacher's failure is no lesson
            del pictures[first:], states[first:]
        else:
            wins += 1
            starts.append(first)
            actions += slow
        task.senses.eyes.close()
        if i % 50 == 49:
            print(f"{i + 1} tries, {wins} good, {time.time() - t0:.0f}s", flush=True)
    np.savez(
        path,
        pictures=np.array(pictures),
        states=np.array(states),
        actions=np.array(actions, np.float32),
        starts=np.array(starts),
    )


def train(out, files, steps=7000, batch=48, chunk=None, blind=False, limit=None):
    import torch

    from robodog.arm.act import ACT, CHUNK

    torch.manual_seed(0)
    chunk = chunk or CHUNK
    P, S, A, end = [], [], [], []
    for f in files:
        z = np.load(f)
        stop = np.r_[z["starts"][1:], len(z["states"])]
        P.append(z["pictures"])
        S.append(z["states"])
        A.append(z["actions"])
        end.append(sum(map(len, S[:-1])) + np.repeat(stop, stop - z["starts"]))
    P, S, A, end = map(np.concatenate, (P, S, A, end))
    if limit:  # only the first `limit` demonstrations
        n = np.unique(end)[limit - 1]
        P, S, A, end = P[:n], S[:n], A[:n], end[:n]
    n = len(S)
    ahead = np.minimum(np.arange(n)[:, None] + np.arange(chunk), end[:, None] - 1)
    net = ACT(chunk=chunk)
    for name, x in (("state", S), ("action", A)):
        getattr(net, name + "_mean")[:] = torch.from_numpy(x.mean(0))
        getattr(net, name + "_std")[:] = torch.from_numpy(x.std(0) + 0.01)
    size = sum(p.numel() for p in net.parameters())
    print(f"{len(np.unique(end))} demonstrations, {n} moments, {size:,} weights", flush=True)
    opt = torch.optim.AdamW(net.parameters(), 4e-4, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-4, total_steps=steps, pct_start=0.05)
    r, t0, mean = np.random.default_rng(0), time.time(), 0
    grain = 0.02 * torch.randn(256, 2, 3, *P.shape[2:4])  # camera noise to pick from
    for k in range(steps):
        i = r.integers(0, n, batch)
        x = torch.from_numpy(P[i]).permute(0, 1, 4, 2, 3).float() / 255
        # another light and a little camera noise every time
        x = x * (0.8 + 0.4 * torch.rand(batch, 1, 3, 1, 1)) + 0.1 * (
            torch.rand(batch, 1, 1, 1, 1) - 0.5
        )
        x = (x + grain[torch.from_numpy(r.integers(0, 256, batch))]).clamp(0, 1) * (not blind)
        with torch.autocast("cpu", torch.bfloat16):
            loss, error, kl = net.loss(x, torch.from_numpy(S[i]), torch.from_numpy(A[ahead[i]]))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        plan.step()
        mean += error.item() / 250
        if k % 250 == 249:
            print(
                f"{k + 1}/{steps} {time.time() - t0:.0f}s error {mean:.4f} kl {kl:.2f}", flush=True
            )
            mean = 0
            torch.save(dict(net=net.state_dict(), chunk=chunk, blind=blind), out)


def load(path=WEIGHTS):
    import torch

    from robodog.arm.act import ACT

    z = torch.load(path, map_location="cpu")
    net = ACT(chunk=z["chunk"])
    net.load_state_dict(z["net"])
    net.blind = z["blind"]
    return net


def pupil(g, senses, net, blend=True):
    """Lets the network move the arm. Call the result once for every 20 ms step."""
    from robodog.arm.act import Driver

    act = Driver(net, blend)
    last = [g.goal.copy(), g.goal.copy(), 0]

    def step():
        k = last[2]
        if k % SLOW == 0:
            a = act(senses.pictures() * (not net.blind), senses.state())
            last[0], last[1] = g.goal.copy(), np.clip(a[:5], g.lo, g.hi)
            g.open = OPEN if a[5] > 0.5 else 0.0
        g.goal = last[0] + (last[1] - last[0]) * (k % SLOW + 1) / SLOW
        last[2] += 1

    return step


def attempt(seed, who, looks="training", seconds=12, move=False, visual=False, watch=None):
    """One try. who(task) gives the thing that moves the arm. It counts when the cube is held 20 cm
    above the floor for half a second."""
    task = PickTask(seed, looks, visual)
    g, held = task.g, 0
    mover = who(task)
    for k in range(int(seconds * 50)):
        if move and k == 60:  # snatch it away just before the arm gets there
            task.put(task.r.uniform(0.41, 0.59), task.r.uniform(-0.13, 0.13), 0.0)
        mover()
        g.step()
        held = held + 1 if task.height > 0.2 else 0
        if watch:
            watch(task)
        if g.fallen or held > 25:
            break
    task.senses.eyes.close()
    return dict(ok=held > 25, seconds=round(k * 0.02, 1), fell=bool(g.fallen))


def by_sight(net):
    """For pick.fetch: the network does the picking up, the rest stays as it was."""
    seen = []

    def hand(g):
        if not seen or seen[0].g is not g:
            seen[:] = [Senses(g)]
        return pupil(g, seen[0], net)

    return hand


def many(n, who, first=5000, **more):
    q = [attempt(first + i, who, **more) for i in range(n)]
    won = [t["seconds"] for t in q if t["ok"]]
    return dict(
        lifted=len(won),
        of=n,
        seconds=round(float(np.median(won)), 1) if won else None,
        fell=sum(t["fell"] for t in q),
    )


def test(part, n):
    """Every try is new: another place, turn, colour, light and floor."""
    net, out = load(), {}
    sight = lambda task: pupil(task.g, task.senses, net)
    wrong = lambda metres: lambda task: Teacher(task, task.r.normal(0, metres, 2))

    def note(name, **result):
        out[name] = result
        print(f"{name:42s} {result}", flush=True)

    if part == "sight":
        note("network", **many(n, sight))
        note("network, cube snatched away once", **many(n, sight, move=True))
        note("network, orange cube (never seen)", **many(n, sight, looks="new colour"))
        note("network, half the light (never seen)", **many(n, sight, looks="dark"))
        note("network, brown floor (never seen)", **many(n, sight, looks="wooden floor"))
        net.blind = True
        note("network, cameras covered", **many(n // 2, sight))
    if part == "script":
        for cm in (0, 1, 2, 3, 6):
            note(f"script, told the place within {cm} cm", **many(n, wrong(cm / 100)))
    if part == "job":
        for cm in (1, 3, 6):
            for name, hand in (("script", None), ("network", by_sight(net))):
                more = dict(error=cm / 100, hand=hand, extra=add_cameras)
                q = [fetch(9000 + i, **more)[0] for i in range(n)]
                note(
                    f"whole job within {cm} cm, {name}",
                    in_the_box=sum(t["ok"] for t in q),
                    first_try=sum(t["ok"] and t["tries"] == 1 for t in q),
                    of=n,
                    fell=sum(t["fell"] for t in q),
                )
    return out


def film(out, seeds=(5003, 5006, 5001), job=9000):
    """Two single tries, one where the cube is snatched away, then the whole job. On the right: the two
    pictures that the network gets, and nothing else tells it where the cube is."""
    import imageio
    from PIL import Image, ImageDraw

    from robodog.core.shot import Shot, font

    net, video = load(), imageio.get_writer(out, fps=25, quality=8, macro_block_size=8)

    def sharp(m):
        m.vis.quality.offsamples, m.vis.quality.shadowsize = 4, 4096

    class Panel:
        """Puts the network's two pictures beside the film."""

        def __init__(self):
            self.senses = None

        def append_data(self, frame):
            im = Image.fromarray(frame)
            draw = ImageDraw.Draw(im)
            for i, pic in enumerate(self.senses.pictures()):
                at = 960, 60 + i * 330
                im.paste(Image.fromarray(pic).resize((290, 290), 0), at)
                draw.text((960, at[1] - 28), f"{CAMERAS[i]} camera", font=font(19), fill="#1b2733")
            video.append_data(np.asarray(im))

    for i in seeds:
        panel, shot, snatch = Panel(), [], i == seeds[-1]
        text = "By sight, and the cube is moved" if snatch else "By sight alone"

        def watch(task, panel=panel, shot=shot, text=text):
            if not shot:
                sharp(task.g.m)
                turn = np.degrees(task.g.pose[2]) + 128
                shot.append(Shot(panel, task.g.m, far=1.5, tilt=-24, turn=turn))
                panel.senses = Senses(task.g)
            x, y, a = task.g.pose
            shot[0](task.g.d, (x + 0.3 * np.cos(a), y + 0.3 * np.sin(a), 0.2), text)

        print(
            attempt(i, lambda t: pupil(t.g, t.senses, net), move=snatch, visual=True, watch=watch)
        )
        shot[0].hold(0.6)
    panel, shot = Panel(), []

    def watch_job(g):
        if not shot:
            sharp(g.m)
            shot.append(Shot(panel, g.m, far=2.0, tilt=-24, turn=130))
            panel.senses = Senses(g)
        shot[0](g.d, (*g.d.qpos[:2], 0.25), g.said, "It knows the place only within 6 cm")

    print(fetch(job, watch_job, True, error=0.06, hand=by_sight(net), extra=add_cameras)[0])
    shot[0].hold(1)
    video.close()


if __name__ == "__main__":
    job, args = sys.argv[1], sys.argv[2:]
    if job == "record":
        episodes, seed = (args[1:] + [350, 100000][len(args) - 1 :])[:2]
        record(args[0], int(episodes), int(seed))
    elif job == "train":
        train(args[0], args[1:])
    elif job == "test":  # sight, script or job
        path = "trained/arm/learned.json"
        result = test(args[0], int(args[1]))
        known = json.load(open(path)) if os.path.exists(path) else {}
        json.dump(known | result, open(path, "w"), indent=1)
    elif job == "video":
        film(args[0])
