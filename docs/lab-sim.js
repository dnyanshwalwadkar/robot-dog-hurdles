// The robot dog lab: every brain, course and test, with real MuJoCo physics. No drawing here, so it also runs in Node.
import { Slam, RAYS as BEAMS, RANGE } from './slam.js';
import { Errands, house } from './house.js';
import { Arm } from './arm.js';
const HOME = [0, 0.9, -1.8, 0, 0.9, -1.8, 0, 0.9, -1.8, 0, 0.9, -1.8],
  SCALE = [0.2, 0.45, 0.45],
  REACH = [3, 1.5, 1.5];
export const DT = 0.02,
  LANE = 0.75,
  PLATFORM = 0.6;
const clamp = (v, a, b) => Math.min(b, Math.max(a, v)),
  PI = Math.PI;
export function rng(seed) {
  const f = () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  f.u = (a, b) => a + (b - a) * f();
  f.n = () => Math.sqrt(-2 * Math.log(1 - f())) * Math.cos(2 * PI * f());
  return f;
}

// ---------- brains ----------
const floats = (s) => new Float32Array(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer);
export function unpack(b) {
  if (b.kind === 'mlp')
    return {
      kind: 'mlp',
      layers: b.layers.map((l) => ({ rows: l.rows, cols: l.cols, w: floats(l.w), b: floats(l.b) })),
    };
  return {
    kind: 'camera',
    L: Object.fromEntries(
      Object.entries(b.layers).map(([k, l]) => [k, { rows: l.rows, cols: l.cols, w: floats(l.w) }]),
    ),
  };
}
function mul(w, rows, cols, x, b) {
  const y = new Float64Array(rows);
  for (let i = 0, m = 0; i < rows; i++) {
    let s = b ? b[i] : 0;
    for (let j = 0; j < cols; j++, m++) s += w[m] * x[j];
    y[i] = s;
  }
  return y;
}
const elu = (v) => {
    for (let i = 0; i < v.length; i++) if (v[i] < 0) v[i] = Math.exp(v[i]) - 1;
    return v;
  },
  sig = (x) => 1 / (1 + Math.exp(-x));
function think(net, x) {
  net.layers.forEach((l, k) => {
    x = mul(l.w, l.rows, l.cols, x, l.b);
    if (k < 2) elu(x);
  });
  return x;
} // extra inputs an older brain doesn't know are ignored
function thinkCamera(net, body, pic, h) {
  const L = net.L,
    lin = (n, x) =>
      mul(L[n + '.weight'].w, L[n + '.weight'].rows, L[n + '.weight'].cols, x, L[n + '.bias'].w),
    H = 192;
  const eye = elu(
      lin(
        'eye.2',
        elu(
          lin(
            'eye.0',
            pic.map((v) => 1 - v),
          ),
        ),
      ),
    ),
    x = [...eye, ...body];
  const a = mul(L['memory.weight_ih_l0'].w, 3 * H, x.length, x, L['memory.bias_ih_l0'].w),
    b = mul(L['memory.weight_hh_l0'].w, 3 * H, H, h, L['memory.bias_hh_l0'].w),
    out = new Float64Array(H);
  for (let i = 0; i < H; i++) {
    const r = sig(a[i] + b[i]),
      z = sig(a[H + i] + b[H + i]),
      n = Math.tanh(a[2 * H + i] + r * b[2 * H + i]);
    out[i] = (1 - z) * n + z * h[i];
  }
  return [lin('act.2', elu(lin('act.0', [...out, ...body]))), out];
}

// ---------- courses: boxes {x,y,hx,hy,h,k} + slope (ramps) or under (bars hanging in the air) ----------
const box = (x, y, hx, hy, h, k, o) => ({ x, y, hx, hy, h: Math.max(h, 0.004), k, ...o });
export const PIECES = {
  // each adds boxes from x and returns the new x. h in metres (ramp: degrees)
  hurdle(r, x, h, o) {
    o.push(box(x, 0, r.u(0.025, 0.06), LANE, h * r.u(0.8, 1), 'hurdle'));
    return x + r.u(1, 1.5);
  },
  blocks(r, x, h, o) {
    for (let i = 0; i < 4; i++, x += 0.4)
      for (const c of [-1, 0, 1])
        o.push(
          box(x + 0.2, (c * LANE * 2) / 3, 0.2, LANE / 3, Math.max(0.01, h * r.u(0.1, 1)), 'block'),
        );
    return x + 0.8;
  },
  stairs(r, x, h, o, up = 4) {
    const s = h * r.u(0.85, 1),
      t = r.u(0.28, 0.36);
    for (let i = 1; i < 2 * up; i++) {
      const k = i <= up ? i : 2 * up - i,
        L = k === up ? 1 : t;
      o.push(box(x + L / 2, 0, L / 2, LANE, k * s, 'stair'));
      x += L;
    }
    return x + 1;
  },
  box(r, x, h, o) {
    const L = r.u(1.3, 1.7);
    o.push(box(x + L / 2, 0, L / 2, LANE, h * r.u(0.93, 1), 'box'));
    return x + L + r.u(1.8, 2.3);
  },
  wall(r, x, h, o) {
    const L = r.u(0.06, 0.12);
    o.push(box(x + L / 2, 0, L / 2, LANE, h * r.u(0.93, 1), 'wall'));
    return x + L + r.u(1.8, 2.3);
  },
  ramp(r, x, deg, o) {
    const m = Math.tan(((deg * PI) / 180) * r.u(0.9, 1)),
      L = r.u(1.1, 1.5),
      h = m * L;
    o.push(
      box(x + L / 2, 0, L / 2, LANE, h / 2, 'ramp', { slope: m }),
      box(x + L + 0.5, 0, 0.5, LANE, h, 'ramp'),
      box(x + 1.5 * L + 1, 0, L / 2, LANE, h / 2, 'ramp', { slope: -m }),
    );
    return x + 2 * L + 1.8;
  },
  bar(r, x, c, o) {
    const L = r.u(0.08, 0.7);
    o.push(
      box(x + L / 2, 0, L / 2, LANE + 0.1, 0, 'bar', { under: c * r.u(1, 1.05), a: x, b: x + L }),
    );
    return x + L + r.u(1.4, 1.9);
  },
};
const repeat = (n, p) => (r, h, o) => {
  let x = r.u(...(p === 'box' || p === 'wall' ? [1.5, 1.9] : [0.9, 1.3]));
  for (let i = 0; i < n; i++) x = PIECES[p](r, x, h, o);
  return x - (p === 'box' || p === 'wall' ? 0.8 : p === 'bar' ? 0.6 : 0);
};
function gaps(r, w, o) {
  let a = -1.2,
    b = r.u(1.4, 1.8);
  for (let k = 0; k < 4; k++) {
    o.push(box((a + b) / 2, 0, (b - a) / 2, LANE, PLATFORM, 'platform'));
    a = b + w * r.u(0.93, 1);
    b = a + r.u(1.6, 2.1);
  }
  o.push(box((a + b) / 2 + 0.6, 0, (b - a) / 2 + 0.6, LANE, PLATFORM, 'platform'));
  return b;
}
function medley(r, d, o) {
  let x = r.u(1.2, 1.6);
  const p = ['hurdle', 'box', 'stairs', 'wall'];
  for (let i = 3; i > 0; i--) {
    const j = Math.floor(r() * (i + 1));
    [p[i], p[j]] = [p[j], p[i]];
  }
  for (const k of p) {
    if (k === 'hurdle') {
      x = PIECES.hurdle(r, x, 0.16 * d, o);
      x = PIECES.hurdle(r, x, 0.16 * d, o) + 0.5;
    } else if (k === 'stairs') x = PIECES.stairs(r, x, 0.13 * d, o, 3) + 0.6;
    else x = PIECES[k](r, x, Math.min(k === 'box' ? 0.1 + 0.4 * d : 0.1 + 0.3 * d, 0.4), o);
  }
  return x - 0.5;
}
const ROOM = 1.2,
  WALL = 0.05,
  DOOR = 0.9; // corridor spacing, half a wall's thickness, where the entrance is
// n rooms deep and n - 1 wide, closed all round, one entrance, exactly one route between any two rooms. Returns the target.
function maze(r, n, o) {
  const W = n,
    H = n - 1,
    pick = (k) => Math.min(k - 1, Math.floor(r() * k)),
    door = pick(H),
    ox = DOOR,
    oy = -(door + 0.5) * ROOM,
    grid = () => Array.from({ length: W }, () => new Array(H).fill(true)),
    right = grid(),
    up = grid(),
    seen = new Set([door * 100]),
    path = [[0, door]];
  while (path.length) {
    const [x, y] = path[path.length - 1],
      go = [
        [1, 0],
        [-1, 0],
        [0, 1],
        [0, -1],
      ]
        .map(([a, b]) => [x + a, y + b])
        .filter(([u, v]) => u >= 0 && u < W && v >= 0 && v < H && !seen.has(v * 100 + u));
    if (!go.length) {
      path.pop();
      continue;
    }
    const [u, v] = go[pick(go.length)];
    seen.add(v * 100 + u);
    path.push([u, v]);
    if (u !== x) right[Math.min(u, x)][y] = false;
    else up[x][Math.min(v, y)] = false;
  }
  const wall = (x1, y1, x2, y2) =>
    o.push(
      box(
        ox + ((x1 + x2) / 2) * ROOM,
        oy + ((y1 + y2) / 2) * ROOM,
        ((x2 - x1) / 2) * ROOM + WALL,
        ((y2 - y1) / 2) * ROOM + WALL,
        0.45,
        'pillar',
      ),
    );
  wall(0, 0, W, 0);
  wall(0, H, W, H);
  wall(W, 0, W, H);
  if (door > 0) wall(0, 0, 0, door);
  if (door < H - 1) wall(0, door + 1, 0, H);
  for (let x = 0; x < W - 1; x++)
    for (let y = 0; y < H; y++) {
      const a = y;
      while (y < H && right[x][y]) y++;
      if (y > a) wall(x + 1, a, x + 1, y);
    } // join neighbouring pieces into long walls
  for (let y = 0; y < H - 1; y++)
    for (let x = 0; x < W; x++) {
      const a = x;
      while (x < W && up[x][y]) x++;
      if (x > a) wall(a, y + 1, x, y + 1);
    }
  return [ox + (W - 0.5) * ROOM, oy + (pick(H) + 0.5) * ROOM];
}
// pillars and short walls inside a fence. Only layouts with a way through are used
function field(r, n, o) {
  for (;;) {
    const goal = [r.u(6, 8), r.u(-1.5, 1.5)],
      e = goal[0] + 1,
      b = [];
    for (const s of [-1, 1])
      b.push(
        box((0.7 + e) / 2, s * 2.9, (e - 0.7) / 2, WALL, 0.45, 'pillar'),
        box(0.7, s * 1.8, WALL, 1.1, 0.45, 'pillar'),
      );
    b.push(box(e, 0, WALL, 2.9, 0.45, 'pillar'));
    while (b.length < n + 5) {
      const hx = r.u(0.12, 0.25),
        hy = r() < 0.35 ? r.u(0.5, 0.9) : r.u(0.12, 0.25),
        x = r.u(1.5, goal[0] - 0.3),
        y = r.u(-2.6, 2.6);
      if (
        Math.hypot(
          Math.max(Math.abs(goal[0] - x) - hx, 0),
          Math.max(Math.abs(goal[1] - y) - hy, 0),
        ) >= 0.7
      )
        b.push(box(x, y, hx, hy, 0.45, 'pillar'));
    }
    if (reachable(b, goal, [0, 0], 0.42)) {
      o.push(...b);
      return goal;
    }
  }
}
const X0 = -1.5,
  Y0 = -7,
  GRID = 0.2,
  NX = 60,
  NY = 70,
  cell = (v, o, n) => clamp(Math.round((v - o) / GRID), 0, n - 1); // 20 cm squares, for the memory and for checking routes
export function reachable(boxes, goal, from = [0, 0], gap = 0.33) {
  // is there a way from here to there that is wide enough for the robot?
  const free = (i, j) => {
    const x = X0 + i * GRID,
      y = Y0 + j * GRID;
    return boxes.every(
      (b) =>
        Math.hypot(Math.max(Math.abs(x - b.x) - b.hx, 0), Math.max(Math.abs(y - b.y) - b.hy, 0)) >
        gap,
    );
  };
  const seen = new Uint8Array(NX * NY),
    todo = [[cell(from[0], X0, NX), cell(from[1], Y0, NY)]],
    gi = cell(goal[0], X0, NX),
    gj = cell(goal[1], Y0, NY);
  seen[todo[0][0] * NY + todo[0][1]] = 1;
  while (todo.length) {
    const [i, j] = todo.pop();
    if (Math.abs(i - gi) < 2 && Math.abs(j - gj) < 2) return true;
    for (const [a, b] of [
      [1, 0],
      [-1, 0],
      [0, 1],
      [0, -1],
    ]) {
      const u = i + a,
        v = j + b;
      if (u < 0 || v < 0 || u >= NX || v >= NY || seen[u * NY + v]) continue;
      seen[u * NY + v] = 1;
      if (free(u, v)) todo.push([u, v]);
    }
  }
  return false;
}
const AROUND = [];
for (let i = -2; i < 3; i++)
  for (let j = -2; j < 3; j++) if (Math.hypot(i, j) * GRID <= 0.35) AROUND.push([i, j]);
class Crumbs {
  // the navigator's memory: which squares it has been in, how often and how recently
  constructor() {
    this.visits = new Float64Array(NX * NY);
    this.seen = new Float64Array(NX * NY).fill(-1e3);
    this.t = 0;
  }
  drop(x, y) {
    this.t += 0.2;
    const i = cell(x, X0, NX),
      j = cell(y, Y0, NY),
      done = new Set();
    for (const [a, b] of AROUND) done.add(clamp(i + a, 0, NX - 1) * NY + clamp(j + b, 0, NY - 1));
    for (const k of done) {
      if (this.t - this.seen[k] > 4) this.visits[k]++;
      this.seen[k] = this.t;
    }
  }
  feel(x, y, yaw, far) {
    const near = [],
      next = [],
      ago = [];
    for (let k = 0; k < 24; k++) {
      const a = yaw - PI + (2 * PI * k) / 24,
        at = (d) => {
          const m = clamp(far[k] - 0.15, 0, d);
          return cell(x + m * Math.cos(a), X0, NX) * NY + cell(y + m * Math.sin(a), Y0, NY);
        },
        p = at(0.6),
        q = at(1.2);
      near.push(Math.min(this.visits[p], 3) / 3);
      next.push(Math.min(this.visits[q], 3) / 3);
      ago.push(Math.exp(-(this.t - this.seen[p]) / 6));
    }
    return [...near, ...next, ...ago];
  }
}
export function heightAt(boxes, x, y) {
  let h = 0;
  for (const b of boxes)
    if (b.under === undefined && Math.abs(x - b.x) <= b.hx && Math.abs(y - b.y) <= b.hy)
      h = Math.max(h, b.h + (b.slope || 0) * (x - b.x));
  return h;
}

// ---------- every activity. dial: the difficulty control; max = hardest value seen in training ----------
const cm = (v) => `${Math.round(v * 100)} cm`,
  pc = (v) => `${Math.round(v * 100)}%`;
export const SCENES = {
  drive: {
    name: 'Drive it',
    short: 'Drive',
    group: 'Play',
    own: 'steer',
    brains: ['steer', 'real'],
    secs: 10,
    test: 'follow random orders for 10 seconds without falling',
  },
  find: {
    name: 'Find the red ball',
    short: 'Find it',
    group: 'Play',
    own: 'steer',
    brains: ['steer', 'real'],
    secs: 1e9,
    dial: { name: 'House', min: 2, max: 3, top: 3, step: 1, at: 3, show: (v) => `${2 * v} rooms` },
  },
  build: {
    name: 'Build a course',
    group: 'Play',
    own: 'onebrain',
    brains: ['onebrain', 'walk', 'jump'],
    secs: 60,
  },
  mixed: {
    name: 'Mixed course',
    short: 'Mixed course',
    group: 'Play',
    own: 'onebrain',
    brains: ['onebrain', 'jump', 'walk'],
    secs: 30,
    make: medley,
    dial: { name: 'Difficulty', min: 0.1, max: 1, top: 1.3, step: 0.05, at: 0.75, show: pc },
  },
  findway: {
    name: 'Solve a maze',
    short: 'Maze',
    group: 'Play',
    own: 'steer',
    brains: ['steer', 'real'],
    secs: 90,
    dial: {
      name: 'Maze size',
      min: 2,
      max: 6,
      top: 7,
      step: 1,
      at: 5,
      show: (v) => `${v} × ${v - 1} rooms`,
    },
    test: 'reach the target inside the maze',
  },
  slam: {
    name: 'Map a maze (SLAM)',
    short: 'Map it',
    group: 'Play',
    own: 'steer',
    brains: ['steer', 'real'],
    secs: 300,
    dial: {
      name: 'Maze size',
      min: 2,
      max: 7,
      top: 7,
      step: 1,
      at: 5,
      show: (v) => `${v} × ${v - 1} rooms`,
    },
    test: 'map the whole maze, then walk to the target',
  },
  field: {
    name: 'Cross an obstacle field',
    short: 'Field',
    group: 'Play',
    own: 'steer',
    brains: ['steer', 'real'],
    secs: 90,
    dial: { name: 'Obstacles', min: 0, max: 16, top: 22, step: 1, at: 12, show: (v) => `${v}` },
    test: 'reach the target through the obstacles',
  },
  pick: {
    name: 'Pick up a cube',
    short: 'Pick up',
    group: 'Arm',
    own: 'laden',
    brains: ['laden', 'steer'],
    secs: 60,
    arm: 'arm',
    test: 'drop the cube in the box within a minute',
  },
  door: {
    name: 'Open a door',
    short: 'Open a door',
    group: 'Arm',
    own: 'laden',
    brains: ['laden', 'steer'],
    secs: 60,
    arm: 'door',
    test: 'open the door and walk through within a minute',
  },
  hurdles: {
    name: 'Hurdles',
    group: 'Walk',
    own: 'walk',
    brains: ['walk', 'onebrain', 'jump', 'camera'],
    secs: 30,
    make: repeat(6, 'hurdle'),
    dial: {
      name: 'Hurdle height',
      min: 0.02,
      max: 0.16,
      top: 0.26,
      step: 0.01,
      at: 0.14,
      show: cm,
    },
  },
  blocks: {
    name: 'Uneven blocks',
    short: 'Blocks',
    group: 'Walk',
    own: 'walk',
    brains: ['walk', 'onebrain', 'jump', 'camera'],
    secs: 30,
    make: repeat(2, 'blocks'),
    dial: { name: 'Block height', min: 0.02, max: 0.14, top: 0.24, step: 0.01, at: 0.12, show: cm },
  },
  stairs: {
    name: 'Stairs',
    group: 'Walk',
    own: 'walk',
    brains: ['walk', 'onebrain', 'jump', 'camera'],
    secs: 30,
    make: repeat(2, 'stairs'),
    dial: { name: 'Step height', min: 0.02, max: 0.13, top: 0.2, step: 0.01, at: 0.12, show: cm },
  },
  ramps: {
    name: 'Slopes',
    group: 'Walk',
    own: 'slopes',
    brains: ['slopes', 'walk', 'onebrain'],
    secs: 30,
    grip: 0.8,
    make: repeat(2, 'ramp'),
    dial: { name: 'Steepness', min: 5, max: 28, top: 38, step: 1, at: 24, show: (v) => `${v}°` },
  },
  ice: {
    name: 'Ice',
    group: 'Walk',
    own: 'slopes',
    brains: ['slopes', 'walk', 'real'],
    secs: 24,
    dial: {
      name: 'Grip',
      min: 0.8,
      max: 0.12,
      top: 0.05,
      step: 0.01,
      at: 0.15,
      show: (v) => v.toFixed(2),
    },
  },
  run: {
    name: 'Run',
    group: 'Walk',
    own: 'run',
    brains: ['run', 'walk'],
    secs: 8,
    test: 'run for 8 seconds without falling',
  },
  boxes: {
    name: 'Jump on boxes',
    short: 'Boxes',
    group: 'Jump',
    own: 'jump',
    brains: ['jump', 'onebrain', 'walk'],
    secs: 25,
    make: repeat(3, 'box'),
    dial: { name: 'Box height', min: 0.1, max: 0.5, top: 0.65, step: 0.01, at: 0.4, show: cm },
  },
  walls: {
    name: 'Jump over walls',
    short: 'Walls',
    group: 'Jump',
    own: 'jump',
    brains: ['jump', 'onebrain', 'walk'],
    secs: 25,
    make: repeat(3, 'wall'),
    dial: { name: 'Wall height', min: 0.1, max: 0.4, top: 0.55, step: 0.01, at: 0.35, show: cm },
  },
  gaps: {
    name: 'Jump gaps',
    short: 'Gaps',
    group: 'Jump',
    own: 'gaps',
    brains: ['gaps', 'jump'],
    secs: 20,
    lift: PLATFORM,
    make: gaps,
    dial: { name: 'Gap width', min: 0.1, max: 0.8, top: 1.2, step: 0.02, at: 0.8, show: cm },
  },
  flip: {
    name: 'Backflip',
    group: 'Tricks',
    own: 'backflip',
    brains: ['backflip'],
    secs: 2.6,
    test: 'land on its feet after a full turn',
  },
  crawl: {
    name: 'Crawl under bars',
    short: 'Crawl',
    group: 'Body',
    own: 'crawl',
    brains: ['crawl', 'walk'],
    secs: 30,
    make: repeat(3, 'bar'),
    dial: { name: 'Bar height', min: 0.38, max: 0.24, top: 0.2, step: 0.01, at: 0.26, show: cm },
  },
  carry: {
    name: 'Carry a load',
    short: 'Carry',
    group: 'Body',
    own: 'carry',
    brains: ['carry', 'walk'],
    secs: 30,
    load: true,
    make: (r, kg, o, s) =>
      s.ground === 'flat'
        ? 7
        : repeat(s.ground === 'hurdles' ? 6 : 2, s.ground === 'hurdles' ? 'hurdle' : 'blocks')(
            r,
            s.ground === 'hurdles' ? 0.096 : 0.084,
            o,
          ),
    dial: { name: 'Load', min: 1, max: 5, top: 12, step: 0.5, at: 3, show: (v) => `${v} kg` },
  },
  getup: {
    name: 'Get up',
    group: 'Body',
    own: 'getup',
    brains: ['getup'],
    secs: 4.5,
    dial: {
      name: 'Starting tilt',
      min: 20,
      max: 180,
      top: 180,
      step: 5,
      at: 180,
      show: (v) => `${v}°`,
    },
    test: 'be standing still within 4.5 seconds',
  },
  stand: {
    name: 'Stand up tall',
    short: 'Stand',
    group: 'Tricks',
    own: 'tricks',
    brains: ['tricks'],
    secs: 8,
    test: 'stay up for 8 seconds',
  },
  spin: {
    name: 'Spin',
    group: 'Tricks',
    own: 'tricks',
    brains: ['tricks'],
    secs: 8,
    test: 'spin for 8 seconds without falling',
  },
  dance: {
    name: 'Dance',
    group: 'Tricks',
    own: 'tricks',
    brains: ['tricks'],
    secs: 8,
    test: 'dance for 8 seconds without falling',
  },
};
export const BRAINS = {
  walk: 'Walker',
  jump: 'Jumper',
  steer: 'Steering',
  laden: 'Used to the arm',
  gaps: 'Gap jumper',
  slopes: 'Slopes and ice',
  run: 'Runner',
  getup: 'Getting up',
  onebrain: 'One brain',
  tricks: 'Tricks',
  carry: 'Load carrier',
  crawl: 'Crawler',
  real: 'Ready for reality',
  backflip: 'Backflip',
  camera: 'Camera walker',
  navigator: 'Navigator',
};
export const WORLD = {
  gravity: 9.81,
  weight: 0,
  strength: 1,
  noise: 0,
  delay: 0,
  grip: null,
  shoves: false,
  push: 0.5,
  cover: false,
}; // grip null = the course's own floor
export const WORST = { ...WORLD, weight: 4, strength: 0.7, noise: 1, delay: 2, grip: 0.32 };
const NOISE = [
  ...Array(3).fill(0.2),
  ...Array(3).fill(0.06),
  ...Array(3).fill(0.03),
  0,
  0,
  ...Array(12).fill(0.02),
  ...Array(12).fill(0.06),
];
const SCAN = [];
for (let i = 0; i < 16; i++) for (const y of [-0.15, 0, 0.15]) SCAN.push([-0.45 + i * 0.09, y]);
const RAYS = [];
{
  const c = Math.cos((32 * PI) / 180),
    s = Math.sin((32 * PI) / 180),
    tu = Math.tan((35 * PI) / 180),
    tv = Math.tan((29 * PI) / 180);
  for (let j = 0; j < 12; j++)
    for (let i = 0; i < 16; i++) {
      const y = -tu * (-1 + (2 * i) / 15),
        z = -tv * (-1 + (2 * j) / 11);
      RAYS.push([c + s * z, y, -s + c * z]);
    }
}
const LO = [-0.2, -0.3, -1.1],
  HI = [0.9, 0.3, 1.1];

export class Lab {
  constructor(mj, xml, xmlLoad, brains, xmlArm = {}) {
    this.mj = mj;
    const strip = (x) => x.replace(/<geom name="obs\d+"[^>]*\/>/g, '');
    this.xml = strip(xml);
    this.xmlLoad = strip(xmlLoad);
    this.xmlArm = Object.fromEntries(Object.entries(xmlArm).map(([k, x]) => [k, strip(x)]));
    this.brains = brains;
    this.command = [0, 0, 0];
  }

  // set: {scene, brain, dial, ground, pieces, world}
  start(set, seed) {
    const S = SCENES[set.scene],
      r = (this.r = rng(seed)),
      W = (this.world = { ...WORLD, ...set.world }),
      o = [],
      d = S.dial ? (set.dial ?? S.dial.at) : 0;
    this.set = set;
    this.S = S;
    this.d = d;
    this.goal = null;
    this.slam = null;
    this.errands = null;
    this.things = [];
    let finish = 1e9;
    if (set.scene === 'build') {
      let x = r.u(1.2, 1.5);
      for (const p of set.pieces || []) x = PIECES[p.k](r, x, p.h, o);
      finish = (set.pieces || []).length ? x - 0.3 : 4;
    } else if (set.scene === 'slam') {
      // the same mazes, with a small closed room to start in
      this.goal = maze(r, d, o);
      o.push(
        box(0.1, ROOM / 2, 0.8 + WALL, WALL, 0.45, 'pillar'),
        box(0.1, -ROOM / 2, 0.8 + WALL, WALL, 0.45, 'pillar'),
        box(-0.7, 0, WALL, ROOM / 2 + WALL, 0.45, 'pillar'),
      );
      this.trail = [[0, 0]];
      this.slam = new Slam(set.memory?.map);
      this.drift = [r.u(-0.06, 0.06), r.u(-0.06, 0.06), r.u(-0.01, 0.01)]; // this run's odometry errors: speed 6% off, turning 0.01 rad/s off
    } else if (set.scene === 'find') {
      this.things = house(r, d, o);
      this.slam = new Slam();
      this.drift = [r.u(-0.06, 0.06), r.u(-0.06, 0.06), r.u(-0.01, 0.01)];
      this.trail = [[0, 0]];
      this.errands = new Errands(this);
    } else if (set.scene === 'findway' || set.scene === 'field') {
      this.goal = (set.scene === 'field' ? field : maze)(r, d, o);
      this.crumbs = new Crumbs();
      this.trail = [[0, 0]];
    } else if (set.scene === 'ice') {
      o.push(box(4.2, 0, 3.4, LANE, 0.004, 'ice'));
      finish = 7;
    } else if (S.make) finish = S.make(r, d, o, set);
    this.boxes = o;
    this.finish = finish;
    this.bars = o.filter((b) => b.k === 'bar');
    this.arm?.free();
    this.arm = null;
    this.data?.delete();
    this.model?.delete();
    const g = o
      .map((b) => {
        const f = 'type="box" contype="1" conaffinity="0" friction="0.8 0.02 0.01"';
        if (b.under !== undefined)
          return `<geom ${f} size="${b.hx} ${b.hy} .03" pos="${b.x} ${b.y} ${b.under + 0.03}"/>`;
        if (b.slope) {
          const a = Math.atan(b.slope),
            c = Math.cos(a),
            s = Math.sin(a);
          return `<geom ${f} size="${b.hx / c} ${b.hy} .05" pos="${b.x + s * 0.05} ${b.y} ${b.h - c * 0.05}" quat="${Math.cos(-a / 2)} 0 ${Math.sin(-a / 2)} 0"/>`;
        }
        return `<geom ${f} size="${b.hx} ${b.hy} ${b.h / 2 + 0.05}" pos="${b.x} ${b.y} ${b.h / 2 - 0.05}"/>`;
      })
      .join('');
    const xml = (
      S.arm
        ? this.xmlArm[S.arm === 'arm' && set.sight ? 'see' : S.arm]
        : S.load
          ? this.xmlLoad
          : this.xml
    )
      .replace('<option ', `<option gravity="0 0 ${-W.gravity}" `)
      .replace('</worldbody>', g + '</worldbody>');
    const m = (this.model = this.mj.MjModel.from_xml_string(xml)),
      D = (this.data = new this.mj.MjData(m));
    // the world settings
    if (!this.feet) {
      this.feet = [];
      for (let i = 0; i < m.ngeom; i++)
        if (['FL', 'FR', 'RL', 'RR'].includes(this.mj.mj_id2name(m, 5, i))) this.feet.push(i);
    }
    const feet = this.feet,
      grip = W.grip ?? (set.scene === 'ice' ? d : S.grip);
    if (grip != null) for (const i of feet) m.geom_friction[3 * i] = grip;
    let changed = false;
    if (W.weight) {
      const k = (m.body_mass[1] + W.weight) / m.body_mass[1];
      m.body_mass[1] *= k;
      for (let i = 3; i < 6; i++) m.body_inertia[i] *= k;
      changed = true;
    }
    if (S.load) {
      const b = m.nbody - 1;
      m.body_mass[b] *= d;
      for (let i = 0; i < 3; i++) m.body_inertia[3 * b + i] *= d;
      changed = true;
    }
    if (W.strength !== 1)
      for (const a of ['actuator_gainprm', 'actuator_biasprm', 'actuator_forcerange']) {
        const v = m[a];
        for (let i = 0; i < v.length; i++) v[i] *= W.strength;
      }
    if (changed) this.mj.mj_setConst(m, D);
    // starting position
    const yaw = r.u(-0.2, 0.2),
      q = D.qpos,
      z = 0.29 + (S.lift || 0) + (S.load ? 0.01 : 0);
    let quat = [Math.cos(yaw / 2), 0, 0, Math.sin(yaw / 2)],
      z0 = z,
      j = 0.1;
    if (set.scene === 'getup') {
      const a = ((d * PI) / 180) * (r() < 0.5 ? -1 : 1),
        w = r.n() * 0.5;
      quat = [Math.cos(a / 2), Math.sin(a / 2) * Math.cos(w), Math.sin(a / 2) * Math.sin(w), 0];
      z0 = 0.34;
      j = 0.6;
    }
    const y = set.scene === 'getup' ? 0 : r.u(-0.15, 0.15);
    [0, y, z0, ...quat].forEach((v, i) => (q[i] = v));
    for (let i = 0; i < 12; i++) q[7 + i] = HOME[i] + r.u(-j, j);
    if (S.load) [-0.01, y, z0 + 0.145, ...quat].forEach((v, i) => (q[19 + i] = v));
    this.mj.mj_forward(m, D);
    if (S.arm)
      this.arm = new Arm(this, set.scene, set.place, S.arm === 'arm' && set.sight, set.error);
    this.act = new Float64Array(12);
    this.queue = [new Float64Array(12), new Float64Array(12), new Float64Array(12)];
    this.bias = NOISE.map((s) => s * W.noise * r.n() * 0.7);
    this.clock0 = set.scene === 'flip' ? 0 : r.u(0, 0.5);
    this.clock = 0;
    this.time = 0;
    this.turn = 0;
    this.steady = 0;
    this.next = 0;
    this.mapped = null;
    this.want = null;
    this.state = 'running';
    this.why = '';
    this.air = this.bestAir = 0;
    this.topSpeed = 0;
    this.h = new Float64Array(192);
    this.n = 0;
    this.last = [0, 0, 0];
    this.tipped = null;
    this.now = [0, 0, 0];
    this.command = [0, 0, 0];
    this.trick =
      { flip: 'flip', stand: 'stand', spin: 'spin', dance: 'dance', getup: 'getup' }[set.scene] ||
      null;
    this.brain = set.brain || S.own;
    this.pose();
    if (this.slam) this.origin = set.memory?.origin || [q[0], q[1], this.yaw];
  }
  pose() {
    const q = this.data.qpos,
      [w, x, y, z] = [q[3], q[4], q[5], q[6]];
    this.R = [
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
    this.up = this.R[8];
    this.yaw = Math.atan2(this.R[3], this.R[0]);
  }

  senses(lane, boxes, hz) {
    const q = this.data.qpos,
      v = this.data.qvel,
      R = this.R,
      o = [],
      c = Math.cos(this.yaw),
      s = Math.sin(this.yaw);
    for (let i = 0; i < 3; i++) o.push(2 * (R[i] * v[0] + R[3 + i] * v[1] + R[6 + i] * v[2]));
    for (let i = 3; i < 6; i++) o.push(v[i] * 0.25);
    o.push(R[6], R[7], R[8]);
    o.push(lane ? this.yaw * 2 : 0, lane ? clamp(q[1], -1, 1) * 2 : 0);
    for (let i = 0; i < 12; i++) o.push(q[7 + i] - HOME[i]);
    for (let i = 0; i < 12; i++) o.push(v[6 + i] * 0.05);
    o.push(...this.act);
    const p = 2 * PI * 2 * (this.clock0 + (this.clock * hz) / 2);
    o.push(Math.sin(p), Math.cos(p));
    this.scan = SCAN.map(([a, b]) => {
      const x = q[0] + c * a - s * b,
        y = q[1] + s * a + c * b,
        h = heightAt(boxes, x, y);
      o.push(clamp(q[2] - 0.3 - h, -1, 1) * 5);
      return [x, y, h];
    });
    if (this.world.noise)
      for (let i = 0; i < NOISE.length; i++)
        o[i] += this.bias[i] + NOISE[i] * this.world.noise * this.r.n();
    return o;
  }
  extras(brain) {
    const x = new Array(8).fill(0),
      t = this.trick,
      X = this.data.qpos[0];
    if (['steer', 'real', 'laden'].includes(brain)) {
      for (let i = 0; i < 3; i++) x[i] = this.now[i];
      x[3] = Math.abs(x[0]) + Math.abs(x[1]) + Math.abs(x[2]) < 0.05 ? 1 : 0;
    }
    if (brain === 'tricks') x[{ stand: 4, spin: 5, dance: 6 }[t]] = 1;
    if (brain === 'getup') x[3] = 1;
    if (brain === 'backflip') {
      x[4] = 1;
      x[5] = this.time;
      x[6] = clamp(this.turn, -1, 7) / 3;
      x[7] = Math.sin(PI * this.time);
    }
    if (brain === 'crawl') {
      const b = this.bars[this.next];
      x[4] = b ? clamp(b.a - X, -0.8, 1.5) : 1.5;
      x[5] = b && b.a - X < 1.5 ? (0.4 - b.under) * 8 : 0;
      x[6] = b ? clamp(b.b - X, -0.4, 1.5) : 1.5;
    }
    return x;
  }
  photo() {
    // what the depth camera sees: 16 x 12 distances
    const q = this.data.qpos,
      R = this.R,
      S = [0.32, 0, 0.04],
      o = [0, 1, 2].map((i) => q[i] + R[3 * i] * S[0] + R[3 * i + 2] * S[2]),
      near = this.world.cover
        ? []
        : this.boxes.filter((b) => Math.abs(b.x - o[0]) < 3.5 && b.under === undefined);
    return (this.pic = RAYS.map((v) => {
      const d = [0, 1, 2].map((i) => {
        const k = R[3 * i] * v[0] + R[3 * i + 1] * v[1] + R[3 * i + 2] * v[2];
        return Math.abs(k) < 1e-6 ? 1e-6 : k;
      });
      let t = d[2] < 0 ? -o[2] / d[2] : 18;
      for (const b of near) {
        let a = -1e9,
          z = 1e9;
        const lo = [b.x - b.hx, b.y - b.hy, -1],
          hi = [b.x + b.hx, b.y + b.hy, b.h];
        for (let i = 0; i < 3; i++) {
          const p = (lo[i] - o[i]) / d[i],
            n = (hi[i] - o[i]) / d[i];
          a = Math.max(a, Math.min(p, n));
          z = Math.min(z, Math.max(p, n));
        }
        if (z > a && z > 0) t = Math.min(t, Math.max(a, 0));
      }
      return clamp(t, 0, 2) / 2;
    }));
  }
  // --- mapping. The laser and the odometry are worked out from the physics and made imperfect. The map code gets nothing else
  beams() {
    const q = this.data.qpos,
      out = [];
    for (let k = 0; k < BEAMS; k++) {
      const a = this.yaw - PI + (2 * PI * k) / BEAMS,
        dx = Math.cos(a) || 1e-9,
        dy = Math.sin(a) || 1e-9;
      let t = RANGE;
      for (const b of this.boxes) {
        const x1 = (b.x - b.hx - q[0]) / dx,
          x2 = (b.x + b.hx - q[0]) / dx,
          y1 = (b.y - b.hy - q[1]) / dy,
          y2 = (b.y + b.hy - q[1]) / dy,
          n = Math.max(Math.min(x1, x2), Math.min(y1, y2)),
          f = Math.min(Math.max(x1, x2), Math.max(y1, y2));
        if (n > 0 && f > n && n < t) t = n;
      }
      out.push(t < RANGE ? Math.max(0.05, t + 0.015 * this.r.n()) : RANGE);
    }
    return (this.hits = out);
  }
  toMap([x, y]) {
    const [a, b, t] = this.origin,
      c = Math.cos(t),
      s = Math.sin(t);
    return [c * (x - a) + s * (y - b), -s * (x - a) + c * (y - b)];
  }
  error(p) {
    const q = this.toMap(this.data.qpos);
    return Math.hypot(p[0] - q[0], p[1] - q[1]);
  } // how far a position on the map is from the truth, in metres. For showing and testing only
  mapping() {
    const S = this.slam,
      E = this.errands,
      v = this.speed(),
      n = () => 0.05 * this.r.n(),
      lying = this.up < 0.8;
    if (E && lying) {
      this.tipped ??= this.yaw;
      if (this.n % 10 === 0) E.upright();
      return;
    } // on its back or on two legs: the laser points anywhere, so it stops mapping
    if (this.tipped != null) {
      S.pose[2] += Math.atan2(Math.sin(this.yaw - this.tipped), Math.cos(this.yaw - this.tipped));
      this.tipped = null;
      S.first = S.known = true;
    } // up again: the gyro kept the heading, the next scan finds the place
    S.odometry(
      v[0] * (1 + this.drift[0]) + n(),
      v[1] * (1 + this.drift[1]) + n(),
      v[2] + this.drift[2] + n(),
      DT,
    );
    if (this.want) {
      const k = [0.05, 0.03, 0.1];
      for (let i = 0; i < 3; i++) this.now[i] += clamp(this.want[i] - this.now[i], -k[i], k[i]);
    }
    if (this.n % 10) return;
    S.scan(this.beams());
    this.want = E ? E.tick(this.hits) : S.decide(this.toMap(this.goal));
    if (S.mode === 'go' && this.mapped == null) this.mapped = this.time;
    const q = this.data.qpos,
      old = this.trail[this.trail.length - 1];
    if (Math.hypot(q[0] - old[0], q[1] - old[1]) > 0.25) this.trail.push([q[0], q[1]]);
  }
  look() {
    // the navigator's laser scanner: 24 directions, 3 m
    const q = this.data.qpos,
      out = [];
    for (let k = 0; k < 24; k++) {
      const a = this.yaw - PI + (2 * PI * k) / 24,
        d = [Math.cos(a), Math.sin(a)].map((v) => (Math.abs(v) < 1e-6 ? 1e-6 : v));
      let t = 3;
      for (const b of this.boxes) {
        const x1 = (b.x - b.hx - q[0]) / d[0],
          x2 = (b.x + b.hx - q[0]) / d[0],
          y1 = (b.y - b.hy - q[1]) / d[1],
          y2 = (b.y + b.hy - q[1]) / d[1],
          n = Math.max(Math.min(x1, x2), Math.min(y1, y2)),
          f = Math.min(Math.max(x1, x2), Math.max(y1, y2));
        if (f > Math.max(n, 0)) t = Math.min(t, Math.max(n, 0));
      }
      out.push(t);
    }
    return (this.laser = out);
  }
  newGoal(g) {
    this.goal = g;
    if (this.slam) this.slam.k = 0;
    this.crumbs = new Crumbs();
    const q = this.data.qpos;
    this.trail = [[q[0], q[1]]];
  }
  speed() {
    const v = this.data.qvel,
      c = Math.cos(this.yaw),
      s = Math.sin(this.yaw);
    return [c * v[0] + s * v[1], -s * v[0] + c * v[1], v[5]];
  }
  navigate() {
    const q = this.data.qpos,
      g = [this.goal[0] - q[0], this.goal[1] - q[1]],
      D = Math.hypot(...g),
      a = Math.atan2(g[1], g[0]) - this.yaw,
      far = this.look(),
      old = this.trail[this.trail.length - 1];
    this.crumbs.drop(q[0], q[1]);
    if (Math.hypot(q[0] - old[0], q[1] - old[1]) > 0.25) this.trail.push([q[0], q[1]]);
    this.last = Array.from(
      think(this.brains.navigator, [
        ...far.map((v) => v / 3),
        ...this.crumbs.feel(q[0], q[1], this.yaw, far),
        Math.min(D, 8) / 8,
        Math.cos(a),
        Math.sin(a),
        ...this.speed(),
        ...this.last,
      ]),
    ).map((v) => clamp(v, -1, 1));
    this.now = this.last.map((v, i) => LO[i] + ((v + 1) / 2) * (HI[i] - LO[i]));
  }
  step() {
    // one decision, 0.02 s
    this.pose();
    const sc = this.set.scene,
      t = this.trick,
      W = this.world,
      D = this.data;
    if (this.state !== 'running') {
      const u = D.ctrl;
      for (let i = 0; i < 12; i++) u[i] = HOME[i];
      for (let i = 0; i < 5; i++) this.mj.mj_step(this.model, D);
      this.pose();
      return;
    }
    const brain = t ? { flip: 'backflip', getup: 'getup' }[t] || 'tricks' : this.brain,
      hz = brain === 'tricks' ? 1 : brain === 'run' ? 3 : 2;
    if (sc === 'drive') {
      if (this.auto && this.n % 100 === 0)
        this.command =
          this.r() < 0.15
            ? [0, 0, 0]
            : [this.r.u(-0.6, 1), this.r.u(-0.4, 0.4), this.r.u(-1.2, 1.2)];
      const k = [0.05, 0.03, 0.08];
      for (let i = 0; i < 3; i++) this.now[i] += clamp(this.command[i] - this.now[i], -k[i], k[i]);
    }
    if (this.arm) this.arm.tick();
    else if (this.slam) this.mapping();
    else if (this.goal && this.n % 10 === 0) this.navigate();
    const flat = sc === 'drive' || !!this.arm || !!this.slam || !!this.goal,
      o = this.senses(
        !['steer', 'real', 'laden', 'tricks', 'getup', 'backflip'].includes(brain),
        flat ? [] : this.boxes,
        hz,
      );
    let a;
    if (brain === 'camera') {
      if (this.n % 5 === 0) this.photo();
      [a, this.h] = thinkCamera(this.brains.camera, o.slice(0, 49), this.pic, this.h);
    } else
      a = think(
        this.brains[brain],
        brain === 'walk' || brain === 'jump' ? o : o.concat(this.extras(brain)),
      );
    a = Float64Array.from(a, (v, i) => clamp(v, -5, 5) * (brain === 'getup' ? REACH[i % 3] : 1));
    this.queue = [a, this.queue[0], this.queue[1]];
    this.act = this.queue[W.delay];
    const u = D.ctrl;
    for (let i = 0; i < 12; i++) u[i] = HOME[i] + SCALE[i % 3] * this.act[i];
    for (let i = 0; i < 5; i++) this.mj.mj_step(this.model, D);
    this.arm?.after();
    if (W.shoves && this.r() < DT / 4) {
      this.kick(this.r.u(-W.push, W.push), this.r.u(-W.push, W.push));
    }
    this.n++;
    this.clock += DT;
    this.time += DT;
    this.turn -= D.qvel[4] * DT;
    this.pose();
    this.judge(sc);
  }
  judge(sc) {
    const q = this.data.qpos,
      s = this.data.sensordata,
      up = this.up,
      z = q[2],
      belly = s[32] > 1 && !this.arm,
      touch = s[24] > 1 || s[25] > 1 || s[26] > 1 || s[27] > 1;
    this.air = touch ? 0 : this.air + DT;
    this.bestAir = Math.max(this.bestAir, this.air);
    this.steady = up > 0.9 && z > 0.2 ? this.steady + 1 : 0;
    this.topSpeed = Math.max(this.topSpeed, this.speed()[0]);
    const end = (st, why) => {
      this.state = st;
      this.why = why;
    };
    if (!Number.isFinite(q[0])) return end('fell', 'Physics error');
    if (sc === 'drive') {
      if (this.auto) {
        if (up < 0.4 || belly) end('fell', 'Fell');
        else if (this.time > this.S.secs) end('finished', 'Followed every order');
        return;
      }
      return this.play();
    }
    if (sc === 'find') return this.play();
    if (sc === 'getup') {
      if (this.time >= this.S.secs)
        this.steady > 25 ? end('finished', 'Standing') : end('fell', 'Still down');
      return;
    }
    if (sc === 'flip') {
      if (this.time > 2.2 && this.turn > 5.2 && up > 0.9 && z > 0.18) end('finished', 'Landed it');
      else if (belly || this.time > this.S.secs) end('fell', 'Missed the landing');
      return;
    }
    if (sc === 'stand') {
      if (belly || up < -0.5) return end('fell', 'Fell over');
    } else if (up < (['boxes', 'walls', 'mixed', 'build'].includes(sc) ? 0.3 : 0.4) || belly)
      return end('fell', belly && sc === 'crawl' ? 'Touched a bar or fell' : 'Fell');
    if (this.arm?.result)
      return end(this.arm.result === 'Missed the box' ? 'fell' : 'finished', this.arm.result);
    if (sc === 'gaps' && z < PLATFORM + 0.1) return end('fell', 'Fell into the gap');
    if (sc === 'crawl' && this.bars[this.next] && q[0] > this.bars[this.next].b + 0.42) this.next++;
    if (this.S.load) {
      const R = this.R,
        d = [q[19] - q[0], q[20] - q[1], q[21] - q[2]],
        l = [0, 1, 2].map((i) => R[i] * d[0] + R[3 + i] * d[1] + R[6 + i] * d[2]);
      if (l[2] < 0.1 || Math.abs(l[0] + 0.01) > 0.13 || Math.abs(l[1]) > 0.1)
        return end('fell', 'Dropped the load');
    }
    if (
      this.goal &&
      this.slam?.mode !== 'map' &&
      Math.hypot(this.goal[0] - q[0], this.goal[1] - q[1]) < 0.45
    )
      return end('finished', 'Reached the target');
    if (q[0] > this.finish) return end('finished', 'Finished');
    if (this.time > this.S.secs)
      ['run', 'stand', 'spin', 'dance'].includes(sc)
        ? end('finished', sc === 'run' ? `Top speed ${this.topSpeed.toFixed(1)} m/s` : 'Done')
        : end('stuck', 'Ran out of time');
  }
  // free play: hand over between brains so the robot never stays down
  play() {
    const t = this.trick,
      up = this.up;
    if (t === 'flip' && this.time > 2.2) this.do(up > 0.8 ? null : 'getup');
    else if (t === 'getup') {
      if (this.steady > 40) this.do(null);
      else if (this.time > 6) this.do('getup');
    } else if (t === 'stand' ? up < -0.5 : up < 0.3) this.do('getup');
  }
  do(trick) {
    if (this.trick === 'stand' && !trick) trick = 'getup';
    this.trick = trick;
    this.clock = this.clock0 = 0;
    this.time = 0;
    this.turn = 0;
    this.steady = 0;
  }
  tip() {
    this.data.qvel[3] += (Math.random() < 0.5 ? -1 : 1) * 9;
    this.data.qvel[2] += 1.5;
  }
  kick(vx, vy) {
    const v = this.data.qvel;
    v[0] += vx;
    v[1] += vy;
    if (this.S.load) {
      v[18] += vx;
      v[19] += vy;
    }
  } // a push adds speed to the whole body
  shove(x, y) {
    const c = Math.cos(this.yaw),
      s = Math.sin(this.yaw);
    this.kick(c * x - s * y, s * x + c * y);
  }
}

// one hidden run, as fast as the computer allows. Same rules as the Python tests, random shoves included.
export function test(lab, set, seed) {
  lab.auto = true;
  lab.start({ ...set, sight: false, world: { shoves: true, ...set.world } }, seed);
  while (lab.state === 'running') lab.step();
  return { state: lab.state, why: lab.why, time: lab.time, air: lab.bestAir, top: lab.topSpeed };
}
export const needs = (set) => {
  const b = new Set([set.brain || SCENES[set.scene].own]);
  if (set.scene === 'findway' || set.scene === 'field') b.add('navigator');
  if (set.scene === 'drive' || set.scene === 'find')
    ['tricks', 'backflip', 'getup'].forEach((x) => b.add(x));
  return [...b];
};
