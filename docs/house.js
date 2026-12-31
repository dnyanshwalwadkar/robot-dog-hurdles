// "Find the red ball": a house with things in it, orders in plain words, and the errands that carry them out. The same method as robodog/vision/house.py.
// The robot is never told where anything is. Its laser gives distances, its camera and the detector (eyes.js) say what is where, and it remembers both on its own map.
import { RANGE, NX, NY, X0, Y0 } from './slam.js';
import { KINDS as SEEN, COLOURS } from './eyes.js';
const PI = Math.PI,
  P = 0.1,
  PX = NX / 2,
  PY = NY / 2,
  wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a)),
  clamp = (v, a, b) => Math.min(b, Math.max(a, v));
export const KINDS = SEEN.slice(0, 5),
  TINTS = Object.keys(COLOURS),
  SIZE = {
    ball: [0.13, 0.26],
    box: [0.16, 0.32],
    cone: [0.16, 0.42],
    chair: [0.24, 0.8],
    plant: [0.2, 0.75],
  }; // half width and height, metres
const RX = 3,
  RY = 2.8,
  T = 0.05,
  GAP = 0.5; // room size, half a wall, half a doorway

// walls and things. The robot starts at 0, 0 in the first room. No two things are alike, and there is always a red ball, far from the start
export function house(r, columns, o) {
  const pick = (n) => Math.min(n - 1, Math.floor(r() * n)),
    x0 = -1,
    y0 = -1.4 - (r() < 0.5 ? RY : 0),
    L = columns * RX,
    D = 2 * RY,
    wall = (x, y, a, b) => o.push({ x, y, hx: a, hy: b, h: 0.9, k: 'pillar' }),
    doors = [],
    links = [];
  wall(x0 + L / 2, y0, L / 2 + T, T);
  wall(x0 + L / 2, y0 + D, L / 2 + T, T);
  wall(x0, y0 + D / 2, T, D / 2 + T);
  wall(x0 + L, y0 + D / 2, T, D / 2 + T);
  for (let i = 0; i < columns - 1; i++)
    for (let j = 0; j < 2; j++)
      links.push([
        [i, j],
        [i + 1, j],
      ]);
  for (let i = 0; i < columns; i++)
    links.push([
      [i, 0],
      [i, 1],
    ]);
  const group = {},
    id = (a) => a.join(),
    root = (a) => {
      while (group[a] !== undefined && group[a] !== a) a = group[a];
      return a;
    },
    open = new Set(),
    order = links.map((_, k) => k);
  for (let k = order.length - 1; k > 0; k--) {
    const j = pick(k + 1);
    [order[k], order[j]] = [order[j], order[k]];
  }
  for (const k of order) {
    const a = root(id(links[k][0])),
      b = root(id(links[k][1]));
    if (a !== b || r() < 0.5) {
      if (a !== b) group[a] = b;
      open.add(k);
    }
  } // every room can be reached
  links.forEach(([a, b], k) => {
    const along = a[0] === b[0],
      n = along ? RX : RY,
      c = r.u(0.9, n - 0.9),
      x = x0 + b[0] * RX,
      y = y0 + b[1] * RY;
    for (const [lo, hi] of open.has(k)
      ? [
          [0, c - GAP],
          [c + GAP, n],
        ]
      : [[0, n]]) {
      const m = (lo + hi) / 2,
        h = (hi - lo) / 2;
      along ? wall(x + m, y, h + T, T) : wall(x, y + m, T, h + T);
    }
    if (open.has(k)) doors.push(along ? [x + c, y] : [x, y + c]);
  });
  const things = [],
    used = new Set(),
    many = columns > 2 ? 8 : 6;
  for (let t = 0; things.length < many && t < 9000; t++) {
    const first = !things.length,
      kind = first ? 'ball' : KINDS[pick(5)],
      colour = first ? 'red' : TINTS[pick(6)],
      s = SIZE[kind][0],
      m = s + 0.25,
      x = x0 + r() * L,
      y = y0 + r() * D,
      fx = (x - x0) % RX,
      fy = (y - y0) % RY;
    if (
      used.has(kind + colour) ||
      Math.min(fx, RX - fx) < m ||
      Math.min(fy, RY - fy) < m ||
      Math.max(Math.abs(fx - RX / 2), Math.abs(fy - RY / 2)) < 0.75 ||
      Math.hypot(x, y) < (first ? 3 : 1.1) ||
      doors.some((d) => Math.hypot(d[0] - x, d[1] - y) < 1) ||
      things.some((q) => Math.hypot(q.x - x, q.y - y) < 1)
    )
      continue;
    used.add(kind + colour);
    things.push({ kind, colour, x, y, turn: r.u(-3, 3), seed: (r() * 1e9) | 0 });
  }
  for (const q of things)
    o.push({
      x: q.x,
      y: q.y,
      hx: SIZE[q.kind][0] * 0.8,
      hy: SIZE[q.kind][0] * 0.8,
      h: SIZE[q.kind][1],
      k: 'thing',
    });
  return things;
}

// ---------- plain words -> steps. Keywords, no language model: that one is 2 GB, and lives in the Python version
const SAME = {
    ball: 'ball football sphere',
    box: 'box boxes parcel package crate cube',
    cone: 'cone',
    chair: 'chair seat stool',
    plant: 'plant flower tree pot',
  },
  NUM = {
    a: 1,
    one: 1,
    two: 2,
    three: 3,
    four: 4,
    five: 5,
    six: 6,
    seven: 7,
    eight: 8,
    nine: 9,
    ten: 10,
    fifteen: 15,
    twenty: 20,
    thirty: 30,
    half: 0.5,
  };
const kindOf = (p) =>
  KINDS.find((k) => SAME[k].split(' ').some((w) => new RegExp(`\\b${w}(e?s)?\\b`).test(p)));
export function plan(text) {
  let t =
    ' ' +
    text
      .toLowerCase()
      .replace(/[“”"'’]/g, '')
      .replace(/\bstand (next to|by|beside|near|in front of)( it)?\b/g, '') +
    ' ';
  const out = [];
  t = t
    .replace(/\bbefore (?:you )?([^,]+),(.+)$/, '$2, then $1')
    .replace(
      /^([^,]+?)\b(?:once|when|as soon as) (?:you )?(?:have |see |find |reach |get )*(.+)$/,
      (m, a, b) =>
        /\w/.test(a) && (kindOf(b) || /back|home/.test(b)) ? `find ${b}, then ${a}` : m,
    );
  for (const p of t.split(/\bthen\b|\band\b|[,.;!?]|\bafter that\b|\bafterwards\b/)) {
    if (!/\w/.test(p)) continue;
    const has = (q) => new RegExp(`\\b(?:${q})\\b`).test(p),
      kind = kindOf(p),
      colour = TINTS.find((c) => has(c)),
      other = p.match(/\b(pink|white|black|brown|grey|gray|gold|silver)\b/),
      d = p.match(/\d+(\.\d+)?/),
      w = p.split(/\W+/).find((x) => x !== 'a' && NUM[x]),
      n = d ? +d[0] : w ? NUM[w] : null;
    if (
      /\b(find|get|go to|fetch|to) (it|there)\b/.test(p) &&
      !kind &&
      out[out.length - 1]?.do === 'find'
    )
      continue;
    if (kind && !colour && has('any') && out[out.length - 1]?.kind === kind) continue;
    if (kind && other && !colour)
      out.push({ do: 'sorry', why: `I don’t know ${other[1]}. I know ${TINTS.join(', ')}` });
    else if (kind) out.push({ do: 'find', kind, colour });
    else if (has('dance|boogie|groove')) out.push({ do: 'trick', name: 'dance' });
    else if (has('backflip|flip|somersault')) out.push({ do: 'trick', name: 'flip' });
    else if (has('spin|twirl|pirouette')) out.push({ do: 'trick', name: 'spin' });
    else if (has('hind legs|back legs|two legs|stand up|rear up|stand tall|stand'))
      out.push({ do: 'trick', name: 'stand' });
    else if (has('turn|rotate') || has('face the other way|about turn'))
      out.push({
        do: 'turn',
        degrees:
          (has('right') ? -1 : 1) * (n ?? (has('round|around|about|other way|back') ? 180 : 90)),
      });
    else if (has('every room|all the rooms|whole house|floor plan|explore|map'))
      out.push({ do: 'explore' });
    else if (has('what|report|list|tell me|which')) out.push({ do: 'report' });
    else if (n && has('walk|go|move|step|back|forward|forwards|metre|metres|meter|meters|m'))
      out.push({ do: 'walk', metres: has('back|backward|backwards') ? -n : n });
    else if (has('come back|come home|come here|go home|go back|return|home|back'))
      out.push({ do: 'return' });
    else if (has('wait|stay|pause|stop')) out.push({ do: 'wait', seconds: n ?? 3 });
    else if (
      has('explore|map|look around|look round|every room|all the rooms|whole house|search|scout')
    )
      out.push({ do: 'explore' });
    else if (has('find|fetch|get|go to|look for|where|bring'))
      out.push({ do: 'sorry', why: 'I can only find balls, boxes, cones, chairs and plants' });
  }
  return out.length
    ? out.slice(0, 12)
    : [
        {
          do: 'sorry',
          why: 'I didn’t understand that. Try “find the red ball, then come back and dance”',
        },
      ];
}
const name = (q) => `${q.colour ? q.colour + ' ' : ''}${q.kind}`;
export const label = (q) =>
  ({
    find: () => 'Find the ' + name(q),
    return: () => 'Come back',
    explore: () => 'Explore the house',
    trick: () =>
      ({ dance: 'Dance', spin: 'Spin', stand: 'Stand on its back legs', flip: 'Backflip' })[q.name],
    turn: () => `Turn ${Math.abs(q.degrees)}° ${q.degrees < 0 ? 'right' : 'left'}`,
    walk: () => `Walk ${Math.abs(q.metres)} m${q.metres < 0 ? ' backwards' : ''}`,
    wait: () => `Wait ${q.seconds} s`,
    report: () => 'Say what it saw',
    sorry: () => q.why,
  })[q.do]();

// ---------- the robot's memory of the house, and one errand after another
export class Errands {
  constructor(lab) {
    this.lab = lab;
    this.slam = lab.slam;
    this.objects = [];
    this.viewed = new Uint8Array(PX * PY);
    this.steps = [];
    this.done = [];
    this.now = null;
    this.k = 0;
    this.far = 3.2;
    this.said = '';
    this.seen = [];
    this.text = '';
  }
  order(text) {
    this.text = text;
    this.steps = plan(text);
    this.done = [];
    if (this.lab.trick && this.lab.trick !== 'getup') this.lab.do(null);
    this.begin();
  }
  begin() {
    this.now = this.steps.shift() || null;
    this.t0 = this.k;
    this.from = [...this.slam.pose];
    this.turned = 0;
    this.last = this.slam.pose[2];
    this.rounds = 0;
    this.far = 3.2;
    this.maybe = null;
    this.started = false;
    this.goal = null;
  }
  end(ok, note = '') {
    this.done.push({ ...this.now, ok, note });
    this.begin();
    if (!this.now) this.said = ok || note ? note || 'Done' : 'Done';
    return [0, 0, 0];
  }

  // 5 times a second, right after the laser: where to walk
  tick(beams) {
    this.k++;
    const S = this.slam;
    this.scan = { pose: [...S.pose], beams };
    this.fresh = true;
    this.view(beams);
    if (this.lab.trick === 'getup' && !(this.now?.do === 'trick')) {
      this.said = 'Getting up';
      return [0, 0, 0];
    }
    if (this.k % 2 || !S.cost) S.survey();
    if (!this.now) return [0, 0, 0];
    const q = this.now,
      sec = (this.k - this.t0) / 5;
    if (sec > 240) return this.end(false, 'That took too long');
    return this[q.do](q, sec) || [0, 0, 0];
  }
  upright() {
    this.k++;
    if (this.now?.do === 'trick') this.trick(this.now, (this.k - this.t0) / 5);
  } // on two legs, or mid-flip
  find(q) {
    const v = this.hunt(q.kind, q.colour);
    if (v === null) return this.end(true, `Here is the ${name(q)}`);
    if (v === false) return this.end(false, `I looked everywhere. There is no ${name(q)} here`);
    return v;
  }
  return() {
    this.said = 'Coming back';
    return this.go([0, 0], 0.35, false) || this.end(true);
  }
  explore() {
    this.said = 'Exploring';
    return this.wander() || this.end(true);
  }
  wait(q, sec) {
    this.said = 'Waiting';
    return sec >= q.seconds ? this.end(true) : [0, 0, 0];
  }
  sorry(q, sec) {
    this.said = q.why;
    return sec > 1.5 ? this.end(false, q.why) : [0, 0, 0];
  }
  report(q, sec) {
    const k = this.known();
    this.said = k.length ? 'I have seen: ' + k.map(name).join(', ') : 'I haven’t seen anything yet';
    return sec > 3 ? this.end(true, this.said) : [0, 0, 0];
  }
  turn(q) {
    const a = this.slam.pose[2];
    this.turned += wrap(a - this.last);
    this.last = a;
    const e = (q.degrees * PI) / 180 - this.turned;
    this.said = label(q).replace('Turn', 'Turning');
    return Math.abs(e) < 0.08 ? this.end(true) : [0, 0, clamp(2.5 * e, -1.1, 1.1)];
  }
  walk(q, sec) {
    this.said = label(q).replace('Walk', 'Walking');
    const m = q.metres,
      a = this.from[2],
      p = this.slam.pose,
      d = [this.from[0] + m * Math.cos(a) - p[0], this.from[1] + m * Math.sin(a) - p[1]],
      left = (d[0] * Math.cos(a) + d[1] * Math.sin(a)) * Math.sign(m);
    if (left < 0.08) return this.end(true);
    if (sec > 6 + 5 * Math.abs(m)) return this.end(false, 'Something is in the way');
    return m > 0 ? this.slam.move(...d, p[2]) : [-0.4, 0, clamp(2 * wrap(a - p[2]), -0.6, 0.6)];
  }
  trick(q, sec) {
    const L = this.lab;
    this.said = { dance: 'Dancing', spin: 'Spinning', stand: 'Standing up', flip: 'Backflip' }[
      q.name
    ];
    if (!this.started) {
      this.started = true;
      L.do(q.name);
    } else if (L.trick === q.name && sec > 4.2 && q.name !== 'flip') L.do(null);
    return !L.trick && sec > 1.5 && L.up > 0.85 ? this.end(true) : [0, 0, 0];
  }

  // ---- finding
  known(least = 3) {
    return this.objects
      .filter((o) => o.n >= least)
      .map((o) => ({ kind: o.kind, colour: this.tint(o), at: o.at, n: o.n }));
  }
  tint(o) {
    return Object.entries(o.votes).sort((a, b) => b[1] - a[1])[0][0];
  }
  hunt(kind, colour) {
    const o = this.known()
      .filter((o) => o.kind === kind && (!colour || o.colour === colour))
      .sort((a, b) => b.n - a.n)[0];
    if (o) {
      this.maybe = null;
      this.said = `I see the ${colour || o.colour} ${kind}`;
      return this.go(o.at);
    }
    let m = this.maybe;
    if (!m) {
      m = this.maybe =
        this.objects.find(
          (o) => o.kind === kind && o.n < 3 && !o.no && (!colour || this.tint(o) === colour),
        ) || null;
      this.since = this.k;
    }
    if (m) {
      this.said = `Is that the ${name({ kind, colour })}? Going closer`;
      const v = this.go(m.at, 1.1);
      if (!v) m.wait = (m.wait || 0) + 1;
      if (m.wait > 8 || this.k - this.since > 100) {
        m.no = true;
        this.maybe = null;
      }
      return v || [0, 0, 0];
    }
    this.said = `Looking for the ${name({ kind, colour })}`;
    const v = this.wander();
    if (v) return v;
    const near = this.objects
      .filter(
        (o) =>
          o.kind === kind &&
          o.n > 2 &&
          (o.votes[colour] || 0) > 0.3 * Math.max(...Object.values(o.votes)),
      )
      .sort((a, b) => b.votes[colour] - a.votes[colour])[0];
    if (near) {
      near.votes = { [colour]: near.w };
      return [0, 0, 0];
    } // the light may have fooled it about the colour
    if (++this.rounds > 1) return false;
    this.viewed.fill(0);
    this.far = 2.2;
    return [0, 0, 0]; // once more round, looking from closer
  }
  // what the detector saw in a picture, and the laser scan taken at the same moment: the camera says what and which way, the laser how far
  saw(list, scan) {
    this.seen = list;
    const [x, y, t] = scan.pose,
      c = Math.cos(t),
      s = Math.sin(t),
      F = 80 / Math.tan((29 * PI) / 180);
    for (const q of list) {
      const [x0, y0, x1, y1] = q.box;
      q.far = null;
      if (q.kind === 'person' || !q.colour || x0 < 2 || x1 > 222 || (x1 - x0) * (y1 - y0) < 60)
        continue;
      const a = Math.atan((112 - (x0 + x1) / 2) / F),
        wide = Math.max(0.035, (0.25 * (x1 - x0)) / F),
        pts = [];
      scan.beams.forEach((r, k) => {
        if (r >= RANGE) return;
        const b = (2 * PI * k) / scan.beams.length - PI,
          px = r * Math.cos(b),
          py = r * Math.sin(b);
        if (px > 0.4 && Math.abs(Math.atan2(py, px - 0.33) - a) < wide) pts.push([px, py, r]);
      });
      if (!pts.length) continue;
      const d = Math.min(...pts.map((p) => p[2])),
        near = pts.filter((p) => p[2] < d + 0.25),
        m = [0, 1].map((i) => near.reduce((u, p) => u + p[i], 0) / near.length),
        D = Math.hypot(...m),
        tall = (SIZE[q.kind][1] * F) / Math.max(D - 0.33, 0.2),
        h = y1 - y0;
      if (y0 > 2 && y1 < 158 && (h < 0.45 * tall || h > 2 * tall)) continue;
      q.far = D;
      const k = 1 + (SIZE[q.kind][0] * 0.8) / D;
      this.remember(
        q.kind,
        q.colour,
        [x + (c * m[0] - s * m[1]) * k, y + (s * m[0] + c * m[1]) * k],
        q.sure / Math.max(D, 0.5),
      );
    }
  }
  remember(kind, colour, at, w) {
    const o = this.objects
      .filter((o) => o.kind === kind && Math.hypot(o.at[0] - at[0], o.at[1] - at[1]) < 0.6)
      .sort(
        (a, b) =>
          Math.hypot(a.at[0] - at[0], a.at[1] - at[1]) -
          Math.hypot(b.at[0] - at[0], b.at[1] - at[1]),
      )[0];
    if (!o) return void this.objects.push({ kind, at, w, n: 1, votes: { [colour]: w } });
    o.w = Math.min(o.w + w, 8);
    o.at = o.at.map((v, i) => v + ((at[i] - v) * w) / o.w);
    o.n++;
    o.votes[colour] = (o.votes[colour] || 0) + w;
  }

  // ---- getting about, on its own map
  go(at, stop = 0.75, face = true) {
    const S = this.slam,
      d = [at[0] - S.pose[0], at[1] - S.pose[1]],
      n = Math.hypot(...d),
      a = wrap(Math.atan2(d[1], d[0]) - S.pose[2]),
      look = () => (!face || Math.abs(a) < 0.2 ? null : [0, 0, clamp(2 * a, -1, 1)]),
      fresh = !this.goal || Math.hypot(this.goal[0] - at[0], this.goal[1] - at[1]) > 0.4;
    this.goal = [...at];
    if (n < stop) return look();
    if (fresh || this.k % 2) {
      let b = -1,
        e = 1e9;
      for (let q = 0; q < S.cost.length; q++)
        if (S.cost[q] < 1e8 && S.space[q] >= 0.25) {
          const m = S.mid(q),
            v =
              3 * Math.max(0, Math.hypot(m[0] - at[0], m[1] - at[1]) - stop * 0.85) +
              0.05 * S.cost[q];
          if (v < e) {
            e = v;
            b = q;
          }
        }
      S.path = b < 0 ? [] : S.route(b);
    }
    const end = S.path[S.path.length - 1];
    if (!end || Math.hypot(end[0] - S.pose[0], end[1] - S.pose[1]) < 0.15) return look(); // as close as it can get
    return S.follow();
  }
  // first where the map stops, then floor that the camera hasn't looked at. null = seen it all
  wander() {
    const S = this.slam;
    this.goal = null;
    if (!S.complete) {
      const v = S.decide([0, 0]);
      if (!S.complete) return v;
      S.survey();
    }
    if (!this.spot || this.k % 2) this.spot = this.unseen();
    if (!this.spot) return null;
    const [m, there] = this.spot,
      p = S.pose,
      d = Math.hypot(m[0] - p[0], m[1] - p[1]);
    if (d < 0.3) {
      const a = wrap(Math.atan2(there[1] - p[1], there[0] - p[0]) - p[2]);
      if (Math.abs(a) < 0.25) {
        const c = S.cell(...there);
        for (let i = -5; i < 6; i++)
          for (let j = -5; j < 6; j++) if (Math.hypot(i, j) < 5) this.viewed[c + i * PY + j] = 1;
      }
      return [0, 0, clamp(2 * a, -1, 1)];
    }
    S.path = S.route(S.cell(...m));
    return S.follow();
  }
  view(beams) {
    const [x, y, t] = this.slam.pose,
      n = beams.length,
      R = Math.ceil(this.far / P),
      c = this.slam.cell(x, y),
      ci = (c / PY) | 0,
      cj = c % PY;
    for (let i = Math.max(0, ci - R); i <= Math.min(PX - 1, ci + R); i++)
      for (let j = Math.max(0, cj - R); j <= Math.min(PY - 1, cj + R); j++) {
        const dx = X0 + (i + 0.5) * P - x,
          dy = Y0 + (j + 0.5) * P - y,
          d = Math.hypot(dx, dy),
          a = wrap(Math.atan2(dy, dx) - t);
        if (
          d > 0.35 &&
          d < this.far &&
          Math.abs(a) < 0.52 &&
          d < beams[Math.round(((a + PI) / (2 * PI)) * n) % n] + 0.1
        )
          this.viewed[i * PY + j] = 1;
      }
  }
  unseen() {
    const S = this.slam,
      U = new Uint8Array(PX * PY);
    let best = 1e9,
      to = null;
    for (let q = 0; q < U.length; q++)
      U[q] = S.state[q] === 1 && !this.viewed[q] && S.space[q] > 0.12 ? 1 : 0;
    for (let q = 0; q < U.length; q++)
      if (U[q]) {
        const g = [q];
        U[q] = 0;
        for (let k = 0; k < g.length; k++)
          for (const d of [1, -1, PY, -PY, PY + 1, PY - 1, -PY + 1, -PY - 1])
            if (U[g[k] + d]) {
              U[g[k] + d] = 0;
              g.push(g[k] + d);
            }
        if (g.length < 25) continue;
        const mi = g.reduce((s, v) => s + ((v / PY) | 0), 0) / g.length,
          mj = g.reduce((s, v) => s + (v % PY), 0) / g.length,
          c = g.reduce((a, b) =>
            Math.hypot(((a / PY) | 0) - mi, (a % PY) - mj) <
            Math.hypot(((b / PY) | 0) - mi, (b % PY) - mj)
              ? a
              : b,
          ),
          ci = (c / PY) | 0,
          cj = c % PY,
          near = [];
        for (let i = -14; i < 15; i++)
          for (let j = -14; j < 15; j++) {
            const u = ci + i,
              v = cj + j,
              m = u * PY + v;
            if (
              u >= 0 &&
              v >= 0 &&
              u < PX &&
              v < PY &&
              Math.hypot(i, j) < 14 &&
              S.cost[m] < 1e8 &&
              S.space[m] >= 0.28
            )
              near.push(m);
          }
        for (const m of near.sort((a, b) => S.cost[a] - S.cost[b]))
          if (S.clear(...S.mid(m), ...S.mid(c), 0)) {
            if (S.cost[m] < best) {
              best = S.cost[m];
              to = [S.mid(m), S.mid(c)];
            }
            break;
          }
      }
    return to;
  }
}
