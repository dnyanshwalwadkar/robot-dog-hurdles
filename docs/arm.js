// The arm on its back, the same as robodog/arm/pick.py: pick up a cube and drop it in a box, or open a door with a handle. No drawing here, so it also runs in Node.
// The legs are a trained brain. The arm is worked out: which five joint angles put the fingers at the right spot (inverse kinematics), 50 times a second.
const STOW = [0, -1.9, 2.6, -0.3, 0],
  JOINTS = ['arm_turn', 'arm_shoulder', 'arm_elbow', 'arm_wrist', 'arm_roll'],
  FINGERS = ['finger_left', 'finger_right'],
  OPEN = 0.045;
const clip = (v, a, b) => Math.min(b, Math.max(a, v)),
  wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a)),
  add = (a, b) => a.map((v, i) => v + b[i]),
  sub = (a, b) => a.map((v, i) => v - b[i]),
  len = (a) => Math.hypot(...a),
  cross = (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
function solve(A, b) {
  const n = b.length;
  A = A.map((r, i) => [...r, b[i]]);
  for (let i = 0; i < n; i++) {
    let p = i;
    for (let k = i + 1; k < n; k++) if (Math.abs(A[k][i]) > Math.abs(A[p][i])) p = k;
    [A[i], A[p]] = [A[p], A[i]];
    for (let k = i + 1; k < n; k++) {
      const f = A[k][i] / A[i][i];
      for (let j = i; j <= n; j++) A[k][j] -= f * A[i][j];
    }
  }
  const x = new Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let s = A[i][n];
    for (let j = i + 1; j < n; j++) s -= A[i][j] * x[j];
    x[i] = s / A[i][i];
  }
  return x;
}
export const STEPS = {
  pick: ['Walk to the cube', 'Reach down', 'Grip', 'Lift', 'Carry it to the box', 'Let go'],
  door: ['Walk to the door', 'Reach for the handle', 'Press it down', 'Push', 'Walk through'],
};

export class Arm {
  // sight: a trained network does the picking up, from camera pictures. error: how wrongly it knows where the cube is, in metres
  constructor(lab, kind, place, sight = false, error = 0.006) {
    const { mj, model: m, data: d, r } = lab,
      id = (t, n) => mj.mj_name2id(m, t, n),
      J = JOINTS.map((n) => id(3, n));
    Object.assign(this, {
      lab,
      kind,
      m,
      d,
      r,
      J,
      open: 0,
      goal: [...STOW],
      stage: 0,
      since: 0,
      tries: 1,
      lifted: false,
      result: null,
      at: 0,
      sight,
      error,
      plans: [],
      held: 0,
    });
    this.qa = J.map((j) => m.jnt_qposadr[j]);
    this.lo = J.map((j) => m.jnt_range[2 * j]);
    this.hi = J.map((j) => m.jnt_range[2 * j + 1]);
    this.ca = JOINTS.map((n) => id(19, n));
    this.cf = FINGERS.map((n) => id(19, n));
    this.site = id(6, 'grip');
    this.w = new mj.MjData(m);
    this.cubeBody = id(1, 'cube');
    const q = d.qpos,
      c = m.jnt_qposadr[id(3, 'cube')];
    this.qa.forEach((a, i) => {
      q[a] = STOW[i];
      d.ctrl[this.ca[i]] = STOW[i];
    });
    if (kind === 'pick') {
      let a,
        b,
        t = r.u(-0.7, 0.7);
      do {
        a = r.u(-2.5, 2.5);
        b = r.u(1.2, 2.2);
        this.cube = place?.cube || [b * Math.cos(a), b * Math.sin(a)];
        a = r.u(-3, 3);
        b = r.u(1.4, 2.4);
        this.box = place?.box || [b * Math.cos(a), b * Math.sin(a)];
      } while (!(place?.cube && place?.box) && len(sub(this.box, this.cube)) <= 1.4);
      q[c] = this.cube[0];
      q[c + 1] = this.cube[1];
      q[c + 3] = Math.cos(t / 2);
      q[c + 6] = Math.sin(t / 2);
      d.mocap_pos[0] = this.box[0];
      d.mocap_pos[1] = this.box[1];
      d.mocap_pos[2] = 0;
      this.look();
    } else {
      const a = r.u(-0.5, 0.5);
      q[0] = r.u(-0.2, 0.5);
      q[1] = r.u(-0.5, 0.5);
      q[3] = Math.cos(a / 2);
      q[4] = q[5] = 0;
      q[6] = Math.sin(a / 2);
      q[c] = -3;
      q[c + 1] = 2;
      q[c + 2] = 0.03;
      this.blur = [0, 1, 2].map(() => 0.005 * r.n());
      this.handle = m.jnt_qposadr[id(3, 'handle')];
      this.hinge = m.jnt_qposadr[id(3, 'door')];
      this.grip = id(5, 'handle');
    }
    mj.mj_forward(m, d);
  }
  free() {
    this.w.delete();
  }
  look() {
    this.blur = [this.error * this.r.n(), this.error * this.r.n(), 0.5 * this.error * this.r.n()];
  } // where it thinks the cube is
  xyz(a, i) {
    return [a[3 * i], a[3 * i + 1], a[3 * i + 2]];
  }
  // joint angles that bring the grip to a spot, with the fingers pointing along `point`. Returns how far off it is now
  reach(target, point = [0, 0, -1]) {
    const { m, w, d, goal, J } = this,
      real = this.xyz(d.site_xpos, this.site),
      last = this.aim || target;
    this.fix =
      len(sub(target, last)) > 0.04 || !this.fix
        ? [0, 0, 0]
        : this.fix.map((f, i) => clip(f + 0.06 * (target[i] - real[i]), -0.03, 0.03));
    this.aim = [...target];
    const to = add(target, this.fix); // the arm sags under its own weight: aim that much higher
    w.qpos.set(d.qpos);
    let q = [...goal];
    for (let k = 0; k < 12; k++) {
      this.qa.forEach((a, i) => (w.qpos[a] = q[i]));
      this.lab.mj.mj_kinematics(m, w);
      const s = this.xyz(w.site_xpos, this.site),
        X = [0, 3, 6].map((i) => w.site_xmat[9 * this.site + i]),
        e = [...sub(to, s), ...cross(X, point).map((v) => 0.25 * v)];
      const cols = J.map((j) => {
          const ax = this.xyz(w.xaxis, j);
          return [...cross(ax, sub(s, this.xyz(w.xanchor, j))), ...ax.map((v) => 0.25 * v)];
        }),
        A = e.map((_, i) =>
          e.map((_, j) => cols.reduce((t, c) => t + c[i] * c[j], i === j ? 2e-4 : 0)),
        ),
        y = solve(A, e);
      q = q.map((v, i) =>
        clip(
          v +
            clip(
              cols[i].reduce((t, c, n) => t + c * y[n], 0),
              -0.25,
              0.25,
            ),
          this.lo[i],
          this.hi[i],
        ),
      );
      q[4] *= 0.85;
    }
    this.goal = goal.map((v, i) => v + clip(q[i] - v, -0.06, 0.06));
    return len(sub(real, target));
  }
  stow() {
    this.goal = this.goal.map((v, i) => v + clip(STOW[i] - v, -0.04, 0.04));
  }
  order(x, y, a) {
    this.want = [x, y, a];
  }
  face(x, y, a, tol = [0.04, 0.06]) {
    // walk to a spot and turn to a heading. true when there
    const p = this.pose,
      dx = x - p[0],
      dy = y - p[1],
      n = Math.hypot(dx, dy),
      c = Math.cos(p[2]),
      s = Math.sin(p[2]),
      e = wrap(a - p[2]);
    if (n > 0.5) {
      const h = wrap(Math.atan2(dy, dx) - p[2]);
      this.order(0.7 * Math.max(0, Math.cos(h)), 0, clip(2.2 * h, -1.1, 1.1));
      return false;
    }
    this.order(
      clip(1.6 * (c * dx + s * dy), -0.3, 0.4),
      clip(1.8 * (c * dy - s * dx), -0.25, 0.25),
      clip(2 * e, -0.9, 0.9),
    );
    return n < tol[0] && Math.abs(e) < tol[1];
  }
  tick() {
    // before every decision of the legs
    this.pose = [this.d.qpos[0], this.d.qpos[1], this.lab.yaw];
    this.since++;
    this.want ??= [0, 0, 0];
    this[this.kind]();
    const k = [0.05, 0.03, 0.1],
      now = this.lab.now;
    for (let i = 0; i < 3; i++) now[i] += clip(this.want[i] - now[i], -k[i], k[i]);
    const u = this.d.ctrl;
    this.ca.forEach((a, i) => (u[a] = this.goal[i]));
    this.cf.forEach((a) => (u[a] = this.open));
  }
  after() {
    if (this.kind === 'door' && this.d.eq_active[0] && this.d.qpos[this.handle] > 0.45)
      this.d.eq_active[0] = 0;
  } // handle pressed: the latch lets go
  go(s) {
    this.stage = s;
    this.since = 0;
  }
  pick() {
    const p = this.pose,
      c = this.xyz(this.d.xpos, this.cubeBody),
      see = add(c, this.blur),
      n = this.since,
      box = this.box,
      f = [Math.cos(p[2]), Math.sin(p[2])];
    if (this.stage === 0) {
      this.at = 0;
      this.stow();
      this.open = OPEN;
      const u = [see[0] - p[0], see[1] - p[1]],
        k = 0.5 / len(u);
      if (this.face(see[0] - k * u[0], see[1] - k * u[1], Math.atan2(u[1], u[0]))) this.go(1);
    } else if (this.stage === 1 && this.sight) this.bySight(n, c[2]);
    else if (this.stage === 1) {
      this.at = 1;
      this.order(0, 0, 0);
      const e = this.reach([see[0], see[1], see[2] + 0.11]);
      if (e < 0.02 && n > 40) this.go(2);
      else if (n > 200) this.go(0);
    } else if (this.stage === 2) {
      const e = this.reach([see[0], see[1], 0.022 + Math.max(0, 0.09 - 0.002 * n)]);
      if (n > 50 && e < 0.012) this.go(3);
      else if (n > 170) this.go(0);
    } else if (this.stage === 3) {
      this.at = 2;
      this.open = 0;
      if (n === 1) this.hold = [see[0], see[1], 0.022];
      this.reach(this.hold);
      if (n > 25) this.go(4);
    } else if (this.stage === 4) {
      this.at = 3;
      this.reach([p[0] + 0.42 * f[0], p[1] + 0.42 * f[1], Math.min(0.03 + 0.006 * n, 0.46)]);
      if (n > 90) {
        if (c[2] > 0.2) {
          this.lifted = true;
          this.go(5);
        } else {
          this.tries++;
          this.look();
          this.go(0);
        }
      }
    } // it slipped: look again, try again
    else if (this.stage === 5) {
      this.at = 4;
      this.reach([p[0] + 0.4 * f[0], p[1] + 0.4 * f[1], 0.46]);
      const u = [box[0] - p[0], box[1] - p[1]],
        k = 0.58 / len(u);
      if (c[2] < 0.15) {
        this.tries++;
        this.go(0);
      } else if (
        this.face(box[0] - k * u[0], box[1] - k * u[1], Math.atan2(u[1], u[0]), [0.06, 0.08])
      )
        this.go(6);
    } else if (this.stage === 6) {
      this.order(0, 0, 0);
      const e = this.reach([...box, 0.33]);
      if ((e < 0.03 && n > 30) || n > 200) this.go(7);
    } else if (this.stage === 7) {
      this.at = 5;
      this.open = OPEN;
      this.reach([...box, 0.33]);
      if (n > 40) this.go(8);
    } else {
      this.at = 6;
      this.order(n < 40 ? -0.3 : 0, 0, 0);
      this.stow();
      if (n > 100)
        this.result =
          Math.max(Math.abs(c[0] - box[0]), Math.abs(c[1] - box[1])) < 0.125 && c[2] < 0.2
            ? 'In the box'
            : 'Missed the box';
    }
  }
  // ---------- picking up by sight: see docs/hand.js for the network ----------
  get moment() {
    return this.stage === 1 && this.sight ? Math.floor((this.since - 1) / 5) : -1; // ten a second
  }
  feels() {
    const q = this.d.qpos,
      [w, x, y, z] = [q[3], q[4], q[5], q[6]],
      fingers = FINGERS.map(
        (n) => 20 * q[this.m.jnt_qposadr[this.lab.mj.mj_name2id(this.m, 3, n)]],
      );
    return [...this.qa.map((a) => q[a]), ...fingers, 2 * (x * z - w * y), 2 * (y * z + w * x)];
  }
  // a plan for the next 2 seconds, made from the pictures of moment k of this try
  planned(k, plan, tries) {
    if (this.stage === 1 && tries === this.tries) this.plans.push({ k, plan });
  }
  bySight(n, height) {
    this.order(0, 0, 0);
    if (n === 1) {
      this.plans = [];
      this.held = 0;
      this.from = this.to = [...this.goal];
    }
    const k = this.moment,
      part = (n - 1) % 5;
    if (!part) {
      // blend all plans that cover this moment, the oldest counting most
      this.plans = this.plans.filter((p) => k - p.k < p.plan.length);
      this.from = [...this.goal];
      if (this.plans.length) {
        const w = this.plans.map((_, i) => Math.exp(-0.05 * i)),
          all = w.reduce((a, b) => a + b),
          mix = [0, 1, 2, 3, 4, 5].map(
            (j) => this.plans.reduce((t, p, i) => t + w[i] * p.plan[k - p.k][j], 0) / all,
          );
        this.to = mix.slice(0, 5).map((v, i) => clip(v, this.lo[i], this.hi[i]));
        this.open = mix[5] > 0.5 ? OPEN : 0;
      }
    }
    this.goal = this.from.map((v, i) => v + ((this.to[i] - v) * (part + 1)) / 5);
    this.at = height > 0.06 ? 3 : this.open ? 1 : 2;
    this.held = height > 0.2 ? this.held + 1 : 0;
    if (this.held > 25) {
      this.lifted = true;
      this.go(5);
    } else if (n > 500) {
      this.tries++;
      this.look();
      this.go(0);
    }
  }
  door() {
    const { d } = this,
      p = this.pose,
      n = this.since,
      h = add(this.xyz(d.geom_xpos, this.grip), this.blur),
      end = add(h, [0, -0.045, 0]),
      point = [0.94, 0, -0.34],
      shut = d.eq_active[0];
    this.open = 0;
    if (this.stage === 0) {
      this.at = 0;
      this.stow();
      if (this.face(1.4, 0.2, 0, [0.04, 0.05])) this.go(1);
    } else if (this.stage === 1) {
      this.at = 1;
      this.order(0, 0, 0);
      const over = n > 45,
        e = this.reach(add(end, over ? [-0.005, 0, 0.055] : [-0.12, 0, 0.1]), point);
      if (!shut) this.go(3);
      else if (over && e < 0.02 && n > 70) this.go(2);
      else if (n > 300) this.go(0);
    } else if (this.stage === 2) {
      this.at = 2;
      this.reach(add(end, [0, 0, 0.055 - 0.0025 * n]), point);
      if (!shut) this.go(3);
      else if (n > 90) this.go(0);
    } else if (this.stage === 3) {
      // a nudge at the handle, then the flat of the door
      this.at = 3;
      const w = d.qpos[this.hinge],
        c = Math.cos(w),
        s = Math.sin(w);
      this.reach(
        n < 30
          ? add(end, [0.04 * c, 0.04 * s, -0.055])
          : [2.2 - 0.66 * s + 0.05 * c, -0.47 + 0.66 * c + 0.05 * s, n > 45 ? 0.5 : 0.42],
        point,
      );
      this.order(
        n > 45 ? 0.35 : 0,
        clip(1.5 * (0.12 - p[1]), -0.2, 0.2),
        clip(-2 * p[2], -0.5, 0.5),
      );
      if (w < -1 || p[0] > 2.05) this.go(4);
      else if (n > 400) this.go(0);
    } else {
      this.at = 4;
      this.stow();
      this.order(0.5, clip(1.5 * (0.1 - p[1]), -0.25, 0.25), clip(-2 * p[2], -0.8, 0.8));
      if (p[0] > 3.1) {
        this.at = 5;
        this.result = 'Through the door';
      }
    }
  }
}
