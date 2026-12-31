// What the "inside the brain" page needs on top of the lab: named inputs, switching senses off, and the Part 1 reward.
import { Lab, heightAt, DT } from './lab-sim.js';
const LEG = ['Front left', 'Front right', 'Rear left', 'Rear right'],
  JOINT = ['hip', 'thigh', 'knee'],
  HOME = [0, 0.9, -1.8, 0, 0.9, -1.8, 0, 0.9, -1.8, 0, 0.9, -1.8];
const joints = LEG.flatMap((l) => JOINT.map((j) => `${l} ${j}`));
export { joints, LEG };
// where: what it is on the robot. sim: where the number comes from here. real: what would measure it on a real Go2.
export const GROUPS = [
  {
    id: 'speed',
    name: 'Body speed',
    from: 0,
    n: 3,
    part: 'The whole body',
    what: 'How fast the body moves forward, sideways and up.',
    real: 'No sensor measures this directly. A real robot estimates it from its legs and motion sensor.',
    labels: ['Forward speed', 'Sideways speed', 'Upward speed'],
    unit: 'm/s',
    k: 1 / 2,
  },
  {
    id: 'balance',
    name: 'Balance',
    from: 3,
    n: 6,
    part: 'Middle of the body',
    what: 'How fast it is turning, and which way is up.',
    real: 'A motion sensor (IMU) inside the body: a gyroscope and an accelerometer.',
    labels: [
      'Rolling speed',
      'Pitching speed',
      'Turning speed',
      'Up direction, front to back',
      'Up direction, side to side',
      'Up direction, vertical',
    ],
    unit: ['rad/s', 'rad/s', 'rad/s', '', '', ''],
    k: [4, 4, 4, 1, 1, 1],
  },
  {
    id: 'lane',
    name: 'Place in the lane',
    from: 9,
    n: 2,
    part: 'The whole body',
    what: 'Which way it points, and how far it is from the middle of the lane.',
    real: 'Would need a camera or laser scanner that knows the track.',
    labels: ['Heading', 'Distance from the middle'],
    unit: ['rad', 'm'],
    k: 1 / 2,
  },
  {
    id: 'angles',
    name: 'Joint angles',
    from: 11,
    n: 12,
    part: 'All 12 joints',
    what: 'How far each joint is bent, compared with its standing pose.',
    real: 'An angle sensor (encoder) in every motor.',
    labels: joints.map((j) => j + ' angle'),
    unit: 'rad',
    k: 1,
  },
  {
    id: 'jspeeds',
    name: 'Joint speeds',
    from: 23,
    n: 12,
    part: 'All 12 joints',
    what: 'How fast each joint is moving.',
    real: 'The same encoders, measured over time.',
    labels: joints.map((j) => j + ' speed'),
    unit: 'rad/s',
    k: 20,
  },
  {
    id: 'last',
    name: 'Its last decision',
    from: 35,
    n: 12,
    part: 'Its own memory',
    what: 'The 12 numbers it chose a moment ago, so that it can move smoothly.',
    real: 'Kept in the computer. No sensor needed.',
    labels: joints.map((j) => j + ', last decision'),
    unit: '',
    k: 1,
  },
  {
    id: 'clock',
    name: 'Rhythm clock',
    from: 47,
    n: 2,
    part: 'Its own memory',
    what: 'A steady beat, two steps a second, that tells it which feet should be in the air.',
    real: 'Kept in the computer. No sensor needed.',
    labels: ['Beat (sine)', 'Beat (cosine)'],
    unit: '',
    k: 1,
  },
  {
    id: 'ground',
    name: 'Ground height',
    from: 49,
    n: 48,
    part: 'Under and ahead of the body',
    what: 'The height of the ground at 48 points, up to 90 cm ahead.',
    real: 'A laser scanner or depth camera. Here the simulator simply tells it.',
    labels: Array.from({ length: 48 }, (_, i) => {
      const x = Math.round((-0.45 + Math.floor(i / 3) * 0.09) * 100);
      return `Ground ${x < 0 ? -x + ' cm behind' : x + ' cm ahead'} of the middle, ${['right', 'centre', 'left'][i % 3]}`;
    }),
    unit: 'm below the body, minus 0.3',
    k: 1 / 5,
  },
];
export const groupOf = (i) => GROUPS.find((g) => i >= g.from && i < g.from + g.n);
export const REWARDS = [
  ['speed', 'Walk at 0.7 m/s'],
  ['progress', 'Make progress'],
  ['lane', 'Stay in the lane'],
  ['rhythm', 'Keep the trot rhythm'],
  ['lift', 'Lift feet over the ground'],
  ['bounce', 'Bouncing'],
  ['wobble', 'Wobbling'],
  ['level', 'Tilting'],
  ['smooth', 'Jerky decisions'],
  ['energy', 'Wasted energy'],
  ['pose', 'Odd leg poses'],
  ['slide', 'Sliding feet'],
  ['shin', 'Hitting shins'],
];
// Part 1's _reward from env.py: points per second for each rule
export function reward(q, v, s, act, prev, t, boxes) {
  const [w, x, y, z] = [q[3], q[4], q[5], q[6]],
    r20 = 2 * (x * z - w * y),
    r21 = 2 * (y * z + w * x),
    yaw = Math.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z)),
    sq = (a) => a * a,
    r = {};
  r.speed = 2 * Math.exp(-sq(v[0] - 0.7) / 0.1);
  r.progress = Math.min(0.7, Math.max(-1, v[0]));
  r.lane = 0.5 * Math.exp(-sq(q[1]) / 0.1) + 0.5 * Math.exp(-sq(yaw) / 0.1);
  r.rhythm = r.lift = r.slide = r.shin = r.smooth = r.energy = r.pose = 0;
  for (let i = 0; i < 4; i++) {
    const p = (((2 * t + [0, 0.5, 0.5, 0][i]) % 1) + 1) % 1,
      swing = p < 0.5,
      c = s[24 + i] > 1,
      fx = s[3 * i],
      fy = s[3 * i + 1],
      g = Math.max(heightAt(boxes, fx, fy), heightAt(boxes, fx + 0.08, fy));
    if (c !== swing) r.rhythm += 0.15;
    if (swing)
      r.lift +=
        ((0.6 * Math.min(0.07, Math.max(0, s[3 * i + 2] - 0.022 - g))) / 0.07) *
        Math.max(0, Math.sin(2 * Math.PI * p));
    if (c) r.slide -= 0.1 * Math.min(4, sq(s[12 + 3 * i]) + sq(s[13 + 3 * i]));
    if (s[28 + i] > 1) r.shin -= 0.3;
  }
  r.bounce = -0.6 * sq(v[2]);
  r.wobble = -0.05 * (sq(v[3]) + sq(v[4]) + sq(v[5]));
  r.level = -sq(r21) - 0.4 * sq(r20);
  for (let i = 0; i < 12; i++) {
    r.smooth -= 0.012 * sq(act[i] - prev[i]);
    r.energy -= 2e-4 * sq(s[33 + i]);
    r.pose -= 0.04 * sq(q[7 + i] - HOME[i]) * [4, 1, 0.5][i % 3];
  }
  return r;
}
export function trace(net, x) {
  // the network's calculation, keeping every neuron's value
  const out = [Float64Array.from(x)];
  net.layers.forEach((l, k) => {
    const a = out[k],
      y = new Float64Array(l.rows);
    for (let i = 0, m = 0; i < l.rows; i++) {
      let s = l.b[i];
      for (let j = 0; j < l.cols; j++, m++) s += l.w[m] * a[j];
      y[i] = k < 2 && s < 0 ? Math.exp(s) - 1 : s;
    }
    out.push(y);
  });
  return out;
}
export class Study extends Lab {
  constructor(...a) {
    super(...a);
    this.off = new Set();
  }
  start(set, seed) {
    super.start(set, seed);
    this.obs = null;
    this.points = null;
  }
  senses(lane, boxes, hz) {
    // a sense that is off always reports its calm, neutral value
    const o = super.senses(lane, this.off.has('ground') ? [] : boxes, hz);
    for (const g of GROUPS)
      if (this.off.has(g.id) && g.id !== 'ground')
        for (let i = 0; i < g.n; i++)
          o[g.from + i] = (g.id === 'balance' && i === 5) || (g.id === 'clock' && i === 1) ? 1 : 0;
    return (this.obs = o);
  }
  step() {
    const prev = this.act;
    super.step();
    if (this.state === 'running')
      this.points = reward(
        this.data.qpos,
        this.data.qvel,
        this.data.sensordata,
        this.act,
        prev,
        this.clock0 + this.clock,
        this.boxes,
      );
  }
}
