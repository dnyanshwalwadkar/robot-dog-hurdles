// Robot dog physics + trained neural network. No drawing here, so it also runs in Node for testing.
export const SPEED = 0.7,
  GAIT_HZ = 2,
  DT = 0.02,
  SUB = 5,
  LANE = 0.75;
export const MAX = { hurdles: 0.16, blocks: 0.14, stairs: 0.13 }; // tallest obstacles used in training, metres
const HOME = [0, 0.9, -1.8, 0, 0.9, -1.8, 0, 0.9, -1.8, 0, 0.9, -1.8],
  SCALE = [0.2, 0.45, 0.45];
const SCAN = [];
for (let i = 0; i < 16; i++) for (const y of [-0.15, 0, 0.15]) SCAN.push([-0.45 + i * 0.09, y]);

export function rng(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// scale: 1 = the tallest obstacles seen in training
export function makeCourse(kind, scale, seed) {
  const r = rng(seed),
    u = (a, b) => a + (b - a) * r(),
    out = [];
  let x = u(1.1, 1.4);
  const add = (cx, cy, hx, hy, h, k) => out.push({ x: cx, y: cy, hx, hy, h: Math.max(h, 0.01), k });
  const hurdles = (n) => {
    for (let i = 0; i < n; i++) {
      add(x, 0, u(0.025, 0.06), LANE, MAX.hurdles * scale * u(0.8, 1), 'hurdles');
      x += u(1, 1.5);
    }
  };
  const blocks = (n) => {
    for (let i = 0; i < n; i++, x += 0.4)
      for (const c of [-1, 0, 1])
        add(x + 0.2, (c * LANE * 2) / 3, 0.2, LANE / 3, MAX.blocks * scale * u(0.1, 1), 'blocks');
    x += 0.8;
  };
  const stairs = () => {
    const h = MAX.stairs * scale * u(0.85, 1),
      t = u(0.28, 0.36);
    for (const k of [1, 2, 3, 4, 3, 2, 1]) {
      const L = k === 4 ? 1 : t;
      add(x + L / 2, 0, L / 2, LANE, k * h, 'stairs');
      x += L;
    }
    x += 1;
  };
  if (kind === 'flat') x = 7;
  if (kind === 'hurdles') hurdles(6);
  if (kind === 'blocks') {
    blocks(4);
    blocks(4);
  }
  if (kind === 'stairs') {
    stairs();
    stairs();
  }
  if (kind === 'mixed') {
    hurdles(4);
    blocks(4);
    stairs();
  }
  return { boxes: out, finish: x };
}

export function heightAt(boxes, x, y) {
  let h = 0;
  for (const b of boxes)
    if (b.h > h && Math.abs(x - b.x) <= b.hx && Math.abs(y - b.y) <= b.hy) h = b.h;
  return h;
}

export class Dog {
  constructor(mujoco, xml) {
    this.mj = mujoco;
    this.xml = xml.replace(/<geom name="obs\d+"[^>]*\/>/g, '');
  }
  load(course, r) {
    this.data?.delete();
    this.model?.delete();
    const g = course.boxes
      .map(
        (b) =>
          `<geom type="box" size="${b.hx} ${b.hy} ${b.h / 2 + 0.05}" pos="${b.x} ${b.y} ${b.h / 2 - 0.05}" contype="1" conaffinity="0" friction="0.8 0.02 0.01"/>`,
      )
      .join('');
    this.model = this.mj.MjModel.from_xml_string(
      this.xml.replace('</worldbody>', g + '</worldbody>'),
    );
    this.data = new this.mj.MjData(this.model);
    this.course = course;
    this.act = new Float64Array(12);
    this.t = r ? r() / GAIT_HZ : 0;
    this.time = 0;
    this.state = 'running';
    const q = this.data.qpos,
      yaw = r ? (r() - 0.5) * 0.3 : 0;
    q.set([
      0,
      r ? (r() - 0.5) * 0.2 : 0,
      0.29,
      Math.cos(yaw / 2),
      0,
      0,
      Math.sin(yaw / 2),
      ...HOME,
    ]);
    this.mj.mj_forward(this.model, this.data);
  }
  observe() {
    const q = this.data.qpos,
      v = this.data.qvel,
      o = [],
      [w, x, y, z] = [q[3], q[4], q[5], q[6]];
    const R = [
      1 - 2 * (y * y + z * z),
      2 * (x * y - w * z),
      2 * (x * z + w * y),
      2 * (x * y + w * z),
      1 - 2 * (x * x + z * z),
      2 * (y * z - w * x),
      2 * (x * z - w * y),
      2 * (y * z + w * x),
      1 - 2 * (x * x + y * y),
    ];
    this.up = R[8];
    for (let i = 0; i < 3; i++) o.push(2 * (R[i] * v[0] + R[3 + i] * v[1] + R[6 + i] * v[2]));
    for (let i = 3; i < 6; i++) o.push(v[i] * 0.25);
    o.push(R[6], R[7], R[8]);
    const yaw = Math.atan2(R[3], R[0]),
      c = Math.cos(yaw),
      s = Math.sin(yaw),
      cl = (a) => Math.min(1, Math.max(-1, a));
    o.push(yaw * 2, cl(q[1]) * 2);
    for (let i = 0; i < 12; i++) o.push(q[7 + i] - HOME[i]);
    for (let i = 0; i < 12; i++) o.push(v[6 + i] * 0.05);
    o.push(...this.act);
    const p = 2 * Math.PI * GAIT_HZ * this.t;
    o.push(Math.sin(p), Math.cos(p));
    this.scan = SCAN.map(([a, b]) => {
      const px = q[0] + c * a - s * b,
        py = q[1] + s * a + c * b,
        h = heightAt(this.course.boxes, px, py);
      o.push(cl(q[2] - 0.3 - h) * 5);
      return [px, py, h];
    });
    return o;
  }
  think(net, x) {
    for (let k = 0; k < net.length; k++) {
      const { rows, cols, w, b } = net[k],
        y = new Float64Array(rows);
      for (let i = 0; i < rows; i++) {
        let s = b[i];
        for (let j = 0, m = i * cols; j < cols; j++) s += w[m + j] * x[j];
        y[i] = k < 2 && s < 0 ? Math.exp(s) - 1 : s;
      }
      x = y;
    }
    return x;
  }
  step(net) {
    // one decision = 0.02 s
    this.act = this.think(net, this.observe()).map((a) => Math.min(5, Math.max(-5, a)));
    const u = this.data.ctrl;
    for (let i = 0; i < 12; i++) u[i] = HOME[i] + SCALE[i % 3] * this.act[i];
    for (let i = 0; i < SUB; i++) this.mj.mj_step(this.model, this.data);
    this.t += DT;
    this.time += DT;
    const q = this.data.qpos;
    if (this.state === 'running') {
      if (q[0] > this.course.finish) this.state = 'finished';
      else if (this.up < 0.4 || this.data.sensordata[32] > 1) this.state = 'fell';
      else if (this.time > 40) this.state = 'stuck';
    }
  }
  hold() {
    const u = this.data.ctrl;
    for (let i = 0; i < 12; i++) u[i] = HOME[i];
    for (let i = 0; i < SUB; i++) this.mj.mj_step(this.model, this.data);
  }
  shove(vy) {
    this.data.qvel[1] += vy;
  }
}
