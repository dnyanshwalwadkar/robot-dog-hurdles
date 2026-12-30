// The playground robot: one body, four brains (steering, tricks, backflip, getting up). No drawing here, so it can be tested in Node.
import { Dog } from './sim.js';
const HOME = [0, .9, -1.8, 0, .9, -1.8, 0, .9, -1.8, 0, .9, -1.8], SCALE = [.2, .45, .45], REACH = [3, 1.5, 1.5], DT = .02;
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const floats = s => new Float32Array(Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer);
export const unpack = all => Object.fromEntries(Object.entries(all).map(([k, L]) => [k, L.map(l => ({ rows: l.rows, cols: l.cols, w: floats(l.w), b: floats(l.b) }))]));
export const MODES = { drive: ['steer', 2], stand: ['tricks', 1], spin: ['tricks', 1], dance: ['tricks', 1], flip: ['backflip', 2], getup: ['getup', 2] };

export class Player extends Dog {
  constructor(mj, xml, brains) { super(mj, xml); this.brains = brains; this.command = [0, 0, 0]; this.now = [0, 0, 0]; this.mode = 'drive'; }
  begin() { this.load({ boxes: [], finish: 1e9 }); this.set('drive'); }
  set(mode) { this.mode = mode; this.clock = 0; this.time = 0; this.turn = 0; this.calm = 0; }
  extras() {
    const x = new Array(8).fill(0), m = this.mode;
    if (m === 'drive') { for (let i = 0; i < 3; i++) x[i] = this.now[i]; x[3] = Math.abs(x[0]) + Math.abs(x[1]) + Math.abs(x[2]) < .05 ? 1 : 0; }
    if (m === 'stand') x[4] = 1; if (m === 'spin') x[5] = 1; if (m === 'dance') x[6] = 1; if (m === 'getup') x[3] = 1;
    if (m === 'flip') { x[4] = 1; x[5] = this.time; x[6] = clamp(this.turn, -1, 7) / 3; x[7] = Math.sin(Math.PI * this.time); }
    return x;
  }
  tick() {                                                  // one decision, 0.02 s
    const [brain, hz] = MODES[this.mode], step = [.05, .03, .08];
    for (let i = 0; i < 3; i++) this.now[i] += clamp(this.command[i] - this.now[i], -step[i], step[i]);
    this.t = this.clock * hz / 2;
    const o = this.observe(); o[9] = o[10] = 0;
    this.act = this.think(this.brains[brain], o.concat(this.extras())).map((a, i) => clamp(a, -5, 5) * (this.mode === 'getup' ? REACH[i % 3] : 1));
    const u = this.data.ctrl; for (let i = 0; i < 12; i++) u[i] = HOME[i] + SCALE[i % 3] * this.act[i];
    for (let i = 0; i < 5; i++) this.mj.mj_step(this.model, this.data);
    this.clock += DT; this.time += DT; const q = this.data.qpos, v = this.data.qvel; this.turn -= v[4] * DT;
    const up = 1 - 2 * (q[4] ** 2 + q[5] ** 2); this.up = up;
    this.calm = up > .9 && q[2] > .18 && q[2] < .36 ? this.calm + 1 : 0;
    // hand over between brains
    if (this.mode === 'flip' && this.time > 2.2) this.set(up > .8 ? 'drive' : 'getup');
    else if (this.mode === 'getup' && this.calm > 40) this.set('drive');
    else if (this.mode === 'getup' && this.time > 6) this.set('getup');
    else if ((this.mode === 'drive' || this.mode === 'spin' || this.mode === 'dance') && up < .3) this.set('getup');
    else if (this.mode === 'stand' && up < -.5) this.set('getup');
  }
  leave() { if (this.mode === 'stand') { this.set('getup'); return; } this.set('drive'); }
  tip() { this.data.qvel[3] += (Math.random() < .5 ? -1 : 1) * 9; this.data.qvel[2] += 1.5; }
}
