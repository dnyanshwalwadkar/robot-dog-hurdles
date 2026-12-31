// SLAM: draw a map and find yourself on it, at the same time. The same method as slam.py. It never sees the robot's true position.
// In: drifting odometry (50 times a second) and a noisy laser scan (5 times a second). Out: a map, a position, and steering orders.
export const RAYS = 240,
  RANGE = 4,
  CELL = 0.05,
  NX = 300,
  NY = 320,
  X0 = -3,
  Y0 = -8; // map: 15 x 16 m in 5 cm squares, measured from where it first stood
const PX = NX / 2,
  PY = NY / 2,
  P = CELL * 2,
  PI = Math.PI,
  clamp = (v, a, b) => Math.min(b, Math.max(a, v)),
  wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a)); // planning uses 10 cm squares
const TIGHT = 0.28,
  ROOMY = 0.5; // never plan closer to a wall than this; prefer this much space
const BODY = [-0.32, -0.16, 0, 0.16, 0.32]; // points along the robot, to keep clear of walls
const disc = (r, c) => {
  const o = [],
    n = Math.ceil(r / c);
  for (let i = -n; i <= n; i++)
    for (let j = -n; j <= n; j++)
      if (Math.hypot(i, j) * c <= r) o.push([i, j, Math.hypot(i, j) * c]);
  return o;
};
const BLUR = disc(0.15, CELL).map(([i, j, d]) => [i, j, Math.exp((-d * d) / (2 * 0.05 * 0.05))]),
  NEAR = disc(ROOMY, P);

export class Slam {
  constructor(memory) {
    // memory: the map from an earlier run, or nothing
    this.odds = memory ? memory.odds.slice() : new Float32Array(NX * NY); // log-odds: above 0 = probably wall, below 0 = probably free, 0 = never seen
    this.known = !!memory;
    this.complete = !!memory?.complete;
    this.pose = [0, 0, 0];
    this.dead = [0, 0, 0];
    this.first = true;
    this.path = [];
    this.target = null;
    this.k = 0;
    this.field = new Float32Array(NX * NY);
    this.mode = 'map';
    this.skip = new Set();
    this.wait = 0;
  }
  save() {
    return { odds: this.odds.slice(), complete: this.complete };
  }
  // 1. guess: add up the measured speed. "dead" does only this, to show how far off it ends up
  odometry(vx, vy, w, dt) {
    const v = (this.speed ||= [0, 0, 0]);
    [vx, vy, w].forEach((n, i) => (v[i] += 0.2 * (n - v[i])));
    for (const p of [this.pose, this.dead]) {
      const c = Math.cos(p[2]),
        s = Math.sin(p[2]);
      p[0] += (c * vx - s * vy) * dt;
      p[1] += (s * vx + c * vy) * dt;
      p[2] = wrap(p[2] + w * dt);
    }
  }
  // 2. correct: move the guess until the laser hits land on walls already in the map.  3. draw: add this scan to the map
  scan(r) {
    const hits = [];
    for (let k = 0; k < RAYS; k++)
      if (r[k] < RANGE) {
        const a = (2 * PI * k) / RAYS - PI;
        hits.push([r[k] * Math.cos(a), r[k] * Math.sin(a)]);
      }
    this.hits = hits;
    if (!this.first || this.known) this.match(hits, this.first);
    this.first = false;
    const [x, y, t] = this.pose,
      O = this.odds,
      seen = new Map();
    for (let k = 0; k < RAYS; k++) {
      const a = t + (2 * PI * k) / RAYS - PI,
        c = Math.cos(a),
        s = Math.sin(a),
        hit = r[k] < RANGE,
        end = Math.min(r[k], RANGE);
      for (let d = 0.1; d < end - 0.06; d += CELL) {
        const q = this.at(x + d * c, y + d * s);
        if (q >= 0 && !seen.has(q)) seen.set(q, -0.4);
      }
      if (hit) {
        const q = this.at(x + end * c, y + end * s);
        if (q >= 0) seen.set(q, 0.9);
      }
    }
    for (const [q, v] of seen) O[q] = clamp(O[q] + v, -4, 5);
  }
  at(x, y) {
    const i = Math.floor((x - X0) / CELL),
      j = Math.floor((y - Y0) / CELL);
    return i < 0 || j < 0 || i >= NX || j >= NY ? -1 : i * NY + j;
  }
  match(hits, wide) {
    if (hits.length < 20) return;
    const F = this.field,
      O = this.odds;
    F.fill(0);
    for (let q = 0; q < O.length; q++)
      if (O[q] > 0.5) {
        const i = (q / NY) | 0,
          j = q % NY;
        for (const [a, b, v] of BLUR) {
          const u = i + a,
            w = j + b;
          if (u >= 0 && w >= 0 && u < NX && w < NY) {
            const m = u * NY + w;
            if (v > F[m]) F[m] = v;
          }
        }
      }
    const guess = [...this.pose],
      n = hits.length,
      score = (p) => {
        const c = Math.cos(p[2]),
          s = Math.sin(p[2]);
        let t = 0;
        for (const [a, b] of hits) {
          const u = (p[0] + c * a - s * b - X0) / CELL - 0.5,
            v = (p[1] + s * a + c * b - Y0) / CELL - 0.5,
            i = Math.floor(u),
            j = Math.floor(v);
          if (i < 0 || j < 0 || i >= NX - 1 || j >= NY - 1) continue;
          const f = u - i,
            g = v - j,
            q = i * NY + j;
          t +=
            (1 - f) * ((1 - g) * F[q] + g * F[q + 1]) +
            f * ((1 - g) * F[q + NY] + g * F[q + NY + 1]);
        }
        return (
          t / n -
          (wide
            ? 0
            : 0.5 * ((p[0] - guess[0]) ** 2 + (p[1] - guess[1]) ** 2) +
              0.5 * wrap(p[2] - guess[2]) ** 2)
        );
      };
    let best = guess,
      top = score(best);
    if (wide)
      for (let a = -0.6; a <= 0.6; a += 0.05)
        for (let u = -0.4; u <= 0.4; u += 0.08)
          for (let v = -0.4; v <= 0.4; v += 0.08) {
            const p = [guess[0] + u, guess[1] + v, guess[2] + a],
              s = score(p);
            if (s > top) {
              top = s;
              best = p;
            }
          } // a new run: first find itself on the old map
    for (let step = 0.04, turn = 0.02, k = 0; k < 40 && step > 0.002; k++) {
      let moved = false;
      for (const [i, d] of [
        [0, step],
        [0, -step],
        [1, step],
        [1, -step],
        [2, turn],
        [2, -turn],
      ]) {
        const p = [...best];
        p[i] += d;
        const s = score(p);
        if (s > top) {
          top = s;
          best = p;
          moved = true;
        }
      }
      if (!moved) {
        step /= 2;
        turn /= 2;
      }
    }
    this.pose = [best[0], best[1], wrap(best[2])];
    this.fit = top;
  }
  // 4. plan on its own map: walls, how close each square is to one, and the cheapest way to every square it can reach
  survey(gap) {
    const O = this.odds,
      state = (this.state = new Uint8Array(PX * PY)),
      space = new Float32Array(PX * PY).fill(9); // 0 never seen, 1 free, 2 wall
    for (let i = 0; i < PX; i++)
      for (let j = 0; j < PY; j++) {
        let w = 0,
          f = 0;
        for (const q of [
          2 * i * NY + 2 * j,
          2 * i * NY + 2 * j + 1,
          (2 * i + 1) * NY + 2 * j,
          (2 * i + 1) * NY + 2 * j + 1,
        ]) {
          if (O[q] > 0.5) w = 1;
          else if (O[q] < 0) f = 1;
        }
        state[i * PY + j] = w ? 2 : f;
      }
    for (let i = 0; i < PX; i++)
      for (let j = 0; j < PY; j++)
        if (state[i * PY + j] === 2)
          for (const [a, b, d] of NEAR) {
            const u = i + a,
              v = j + b;
            if (u >= 0 && v >= 0 && u < PX && v < PY && d < space[u * PY + v])
              space[u * PY + v] = d;
          }
    const cost = new Float64Array(PX * PY).fill(1e9),
      from = (this.from = new Int32Array(PX * PY).fill(-1)),
      heap = [],
      push = (c, q) => {
        let i = heap.length;
        heap.push([c, q]);
        while (i) {
          const p = (i - 1) >> 1;
          if (heap[p][0] <= heap[i][0]) break;
          [heap[p], heap[i]] = [heap[i], heap[p]];
          i = p;
        }
      },
      pop = () => {
        const t = heap[0],
          e = heap.pop();
        if (heap.length) {
          heap[0] = e;
          let i = 0;
          for (;;) {
            let m = i,
              l = 2 * i + 1;
            if (l < heap.length && heap[l][0] < heap[m][0]) m = l;
            if (l + 1 < heap.length && heap[l + 1][0] < heap[m][0]) m = l + 1;
            if (m === i) break;
            [heap[m], heap[i]] = [heap[i], heap[m]];
            i = m;
          }
        }
        return t;
      };
    const s = this.cell(this.pose[0], this.pose[1]);
    cost[s] = 0;
    push(0, s);
    this.space = space;
    this.cost = cost;
    while (heap.length) {
      const [c, q] = pop();
      if (c > cost[q]) continue;
      const i = (q / PY) | 0,
        j = q % PY;
      for (let a = -1; a < 2; a++)
        for (let b = -1; b < 2; b++) {
          const u = i + a,
            v = j + b,
            m = u * PY + v;
          if (
            (!a && !b) ||
            u < 0 ||
            v < 0 ||
            u >= PX ||
            v >= PY ||
            state[m] !== 1 ||
            (space[m] < gap && space[m] <= space[q])
          )
            continue;
          const n = c + P * Math.hypot(a, b) * (1 + 25 * Math.max(0, ROOMY - space[m]) ** 1.5);
          if (n < cost[m] - 1e-6) {
            cost[m] = n;
            from[m] = q;
            push(n, m);
          }
        }
    }
  }
  cell(x, y) {
    return (
      clamp(Math.floor((x - X0) / P), 0, PX - 1) * PY + clamp(Math.floor((y - Y0) / P), 0, PY - 1)
    );
  }
  mid(q) {
    return [X0 + (((q / PY) | 0) + 0.5) * P, Y0 + ((q % PY) + 0.5) * P];
  }
  edges() {
    // where the map stops: free squares next to never-seen ones, in groups of 3 or more
    const E = new Uint8Array(PX * PY),
      S = this.state,
      out = [];
    for (let i = 1; i < PX - 1; i++)
      for (let j = 1; j < PY - 1; j++) {
        const q = i * PY + j;
        if (
          S[q] === 1 &&
          this.space[q] > 0.15 &&
          (!S[q + 1] || !S[q - 1] || !S[q + PY] || !S[q - PY])
        )
          E[q] = 1;
      }
    for (let q = 0; q < E.length; q++)
      if (E[q]) {
        const g = [q];
        E[q] = 0;
        for (let k = 0; k < g.length; k++)
          for (const d of [1, -1, PY, -PY, PY + 1, PY - 1, -PY + 1, -PY - 1])
            if (E[g[k] + d]) {
              E[g[k] + d] = 0;
              g.push(g[k] + d);
            }
        if (g.length > 2) out.push(g);
      }
    return out;
  }
  clear(x1, y1, x2, y2, gap) {
    // is the straight line free of walls, with this much space on both sides?
    const n = Math.ceil(Math.hypot(x2 - x1, y2 - y1) / 0.05);
    for (let k = 1; k <= n; k++) {
      const q = this.cell(x1 + ((x2 - x1) * k) / n, y1 + ((y2 - y1) * k) / n);
      if (this.state[q] === 2 || this.space[q] < gap) return false;
    }
    return true;
  }
  reach(g) {
    // the cheapest square within half a metre of a group from which it can see the group
    const near = new Map();
    for (const q of g)
      for (const [a, e] of NEAR) {
        const m = q + a * PY + e;
        if (this.cost[m] < 1e8 && this.space[m] >= TIGHT && !this.skip.has(m) && !near.has(m))
          near.set(m, q);
      }
    for (const [m, q] of [...near].sort((a, b) => this.cost[a[0]] - this.cost[b[0]]))
      if (this.clear(...this.mid(m), ...this.mid(q), 0)) return [m, this.cost[m]];
    return [-1, 1e9];
  }
  route(q) {
    const o = [];
    while (q >= 0) {
      o.push(this.mid(q));
      q = this.from[q];
    }
    return o.reverse();
  }
  nearest(x, y) {
    let b = -1,
      d = 1e9;
    for (let q = 0; q < this.cost.length; q++)
      if (this.cost[q] < 1e8) {
        const m = this.mid(q),
          e = Math.hypot(m[0] - x, m[1] - y) + 0.001 * this.cost[q];
        if (e < d) {
          d = e;
          b = q;
        }
      }
    return [b, d];
  }
  // 5. decide where to go, 5 times a second. Returns forward, sideways and turning speed for the steering brain
  decide(goal) {
    if (this.k++ % 2 === 0) {
      this.survey(TIGHT);
      this.mode = this.complete ? 'go' : 'map';
      if (!this.complete) {
        // explore: the nearest edge of the map, with a preference for the one it was already heading to
        if (
          this.target &&
          Math.hypot(this.target[0] - this.pose[0], this.target[1] - this.pose[1]) < 0.3 &&
          ++this.wait > 8
        ) {
          const q = this.cell(...this.target);
          for (const [a, b, d] of NEAR) if (d < 0.35) this.skip.add(q + a * PY + b);
          this.wait = 0;
        } // stood there and saw nothing new: try elsewhere
        let best = 1e9,
          to = -1;
        for (const g of this.edges()) {
          let [m, c] = this.reach(g);
          if (m < 0) continue;
          const p = this.mid(m);
          if (this.target && Math.hypot(p[0] - this.target[0], p[1] - this.target[1]) < 0.5) c -= 1;
          if (c < best) {
            best = c;
            to = m;
          }
        }
        if (to < 0) {
          this.none = (this.none || 0) + 1;
          if (this.none > 3) {
            this.complete = true;
            this.mode = 'go';
          }
        } else {
          this.none = 0;
          const old = this.target;
          this.target = this.mid(to);
          if (!old || Math.hypot(old[0] - this.target[0], old[1] - this.target[1]) > 0.3)
            this.wait = 0;
          this.path = this.route(to);
        }
      }
      if (this.mode === 'go') {
        const [q] = this.nearest(...goal);
        this.target = goal;
        this.path = [...this.route(q), goal];
      }
    }
    return this.follow();
  }
  follow() {
    // walk along the planned path
    const [x, y, t] = this.pose,
      A = this.path;
    if (!A.length) return [0, 0, 0.5];
    let i = 0,
      d = 1e9;
    A.forEach((p, k) => {
      const e = Math.hypot(p[0] - x, p[1] - y);
      if (e < d) {
        d = e;
        i = k;
      }
    });
    const start = i,
      room = Math.min(0.36, this.space[this.cell(x, y)] - 0.02); // aim up to 60 cm ahead, but never cut a corner
    while (
      i < A.length - 1 &&
      Math.hypot(A[i + 1][0] - x, A[i + 1][1] - y) < 0.6 &&
      (i < start + 2 || this.clear(x, y, ...A[i + 1], room))
    )
      i++;
    return this.move(A[i][0] - x, A[i][1] - y, t);
  }
  // 6. choose a move: imagine a second of each possible order, keep the ones where nose, body and tail stay clear of what the laser sees, take the best
  move(dx, dy, t) {
    const c = Math.cos(t),
      s = Math.sin(t),
      gx = c * dx + s * dy,
      gy = -s * dx + c * dy,
      near = (this.hits || []).filter((h) => h[0] * h[0] + h[1] * h[1] < 1.7);
    let best = 1e9,
      out = [0, 0, 0];
    for (const f of [-0.25, 0, 0.25, 0.5, 0.8])
      for (const l of [-0.25, 0, 0.25])
        for (const w of [-1.1, -0.6, -0.25, 0, 0.25, 0.6, 1.1]) {
          let [vx, vy, vw] = this.speed || [0, 0, 0],
            x = 0,
            y = 0,
            a = 0,
            gap = 9;
          for (let k = 1; k <= 10; k++) {
            vx += 0.35 * (f - vx);
            vy += 0.35 * (0.7 * l - vy);
            vw += 0.35 * (w - vw);
            const C = Math.cos(a),
              S = Math.sin(a);
            x += (C * vx - S * vy) * 0.1;
            y += (S * vx + C * vy) * 0.1;
            a += vw * 0.1;
            if (k % 2 === 0)
              for (const b of BODY) {
                const px = x + b * Math.cos(a),
                  py = y + b * Math.sin(a);
                for (const h of near) {
                  const d = (h[0] - px) ** 2 + (h[1] - py) ** 2;
                  if (d < gap) gap = d;
                }
              }
          }
          gap = Math.sqrt(gap);
          const left = Math.hypot(gx - x, gy - y),
            turn = left < 0.15 ? 0 : Math.abs(wrap(Math.atan2(gy - y, gx - x) - a)),
            J =
              2 * left +
              0.5 * turn +
              6 * Math.max(0, 0.34 - gap) +
              60 * Math.max(0, 0.24 - gap) +
              (f < 0 ? 0.15 : 0) +
              0.1 * Math.abs(l);
          if (J < best) {
            best = J;
            out = [f, l, w];
          }
        }
    return out;
  }
}
