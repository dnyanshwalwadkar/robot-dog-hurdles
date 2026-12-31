// The robot's eyes: the object detector of robodog/vision/detector.py, in plain JavaScript. Runs in a worker, so that looking doesn't hold up walking.
// In: a 224 x 160 picture from the head camera. Out: what it sees, how sure it is, a box, and the colour.
export const W = 224,
  H = 160,
  KINDS = ['ball', 'box', 'cone', 'chair', 'plant', 'person'];
export const COLOURS = {
  red: [0.85, 0.1, 0.08],
  green: [0.12, 0.6, 0.18],
  blue: [0.1, 0.25, 0.85],
  yellow: [0.95, 0.78, 0.08],
  purple: [0.5, 0.15, 0.65],
  orange: [0.95, 0.42, 0.05],
};
const half = (s) => {
  const u = new Uint16Array(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer);
  return Float32Array.from(u, (h) => {
    const e = (h >> 10) & 31,
      f = h & 1023,
      v = e ? 2 ** (e - 15) * (1 + f / 1024) : (2 ** -14 * f) / 1024;
    return h >> 15 ? -v : v;
  });
};
export const unpack = (L) => L.map((l) => ({ ...l, w: half(l.w), b: half(l.b) }));

// one layer. x: channels first. A border of zeros round the picture keeps the inner loop simple
function conv(l, x, w, h) {
  const { i: I, o: O, s: S, k: K } = l,
    W2 = Math.ceil(w / S),
    H2 = Math.ceil(h / S),
    out = new Float32Array(O * W2 * H2),
    n = W2 * H2,
    silu = K === 3;
  let pad = x,
    pw = w,
    ph = h;
  if (K === 3) {
    pw = w + 2;
    ph = h + 2;
    pad = new Float32Array(I * pw * ph);
    for (let c = 0; c < I; c++)
      for (let r = 0; r < h; r++)
        pad.set(x.subarray((c * h + r) * w, (c * h + r + 1) * w), (c * ph + r + 1) * pw + 1);
  }
  for (let o = 0; o < O; o++) {
    const q = out.subarray(o * n, o * n + n);
    q.fill(l.b[o]);
    for (let c = 0; c < I; c++) {
      const m = (o * I + c) * K * K,
        P = c * pw * ph;
      if (K === 1) {
        const a = l.w[m];
        for (let t = 0; t < n; t++) q[t] += a * x[P + t];
        continue;
      }
      const a = l.w[m],
        b = l.w[m + 1],
        d = l.w[m + 2],
        e = l.w[m + 3],
        f = l.w[m + 4],
        g = l.w[m + 5],
        u = l.w[m + 6],
        v = l.w[m + 7],
        z = l.w[m + 8];
      for (let r = 0, t = 0; r < H2; r++)
        for (
          let p = P + r * S * pw, p1 = p + pw, p2 = p1 + pw, end = t + W2;
          t < end;
          t++, p += S, p1 += S, p2 += S
        )
          q[t] +=
            a * pad[p] +
            b * pad[p + 1] +
            d * pad[p + 2] +
            e * pad[p1] +
            f * pad[p1 + 1] +
            g * pad[p1 + 2] +
            u * pad[p2] +
            v * pad[p2 + 1] +
            z * pad[p2 + 2];
    }
    if (silu) for (let t = 0; t < n; t++) q[t] /= 1 + Math.exp(-q[t]);
  }
  return [out, W2, H2];
}
const overlap = (a, b) => {
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]),
    h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  return (w * h) / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h);
};
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

export function forward(net, rgba) {
  let x = new Float32Array(3 * W * H),
    w = W,
    h = H;
  for (let c = 0; c < 3; c++)
    for (let i = 0; i < W * H; i++) x[c * W * H + i] = rgba[4 * i + c] / 127.5 - 1;
  for (const l of net) [x, w, h] = conv(l, x, w, h);
  return x;
}
export function detect(net, rgba, least = 0.5) {
  const y = forward(net, rgba),
    n = 140,
    f = [];
  for (let q = 0; q < n; q++) {
    const p = 1 / (1 + Math.exp(-y[q]));
    if (p < least) continue;
    const c = KINDS.map((_, k) => y[(5 + k) * n + q]),
      top = Math.max(...c),
      sum = c.reduce((s, v) => s + Math.exp(v - top), 0),
      gx = q % 14,
      gy = (q / 14) | 0;
    const x = (y[n + q] + gx + 0.5) * 16,
      z = (y[2 * n + q] + gy + 0.5) * 16,
      w = Math.exp(clamp(y[3 * n + q], -3, 3)) * 16,
      h = Math.exp(clamp(y[4 * n + q], -3, 3)) * 16;
    f.push({
      kind: KINDS[c.indexOf(top)],
      sure: p / sum,
      box: [
        clamp(x - w / 2, 0, W),
        clamp(z - h / 2, 0, H),
        clamp(x + w / 2, 0, W),
        clamp(z + h / 2, 0, H),
      ],
    });
  }
  f.sort((a, b) => b.sure - a.sure);
  const keep = [];
  for (const a of f)
    if (keep.every((b) => overlap(a.box, b.box) < (a.kind === b.kind ? 0.45 : 0.8))) keep.push(a);
  return keep.map((a) => ({ ...a, colour: colourOf(rgba, a.box, a.kind) }));
}
// the colour that most of the strongly coloured pixels in the box agree on
const hue = (p) => {
    const lo = Math.min(...p),
      d = Math.max(Math.max(...p) - lo, 1e-6);
    return p.map((v) => (v - lo) / d);
  },
  REF = Object.entries(COLOURS).map(([n, c]) => [n, hue(c)]);
export function colourOf(rgba, box, kind) {
  let [x0, y0, x1, y1] = box.map(Math.round);
  const h = y1 - y0,
    w = x1 - x0;
  if (kind === 'plant') y0 = y1 - Math.max(2, (h / 3) | 0);
  if (kind === 'chair') y1 = y0 + ((h * 0.6) | 0);
  if (kind === 'person')
    [y0, y1] = y0 < 3 ? [y0, y0 + ((h * 0.3) | 0)] : [y0 + ((h / 6) | 0), y0 + ((h * 0.55) | 0)];
  const P = [];
  for (let y = Math.max(y0, 0); y < y1; y++)
    for (let x = Math.max(x0 + (w >> 3), 0); x < Math.max(x1 - (w >> 3), x0 + (w >> 3) + 1); x++) {
      const i = 4 * (y * W + x),
        p = [rgba[i] / 255, rgba[i + 1] / 255, rgba[i + 2] / 255];
      P.push([Math.max(...p) - Math.min(...p), p]);
    }
  if (!P.length) return null;
  const s = P.map((p) => p[0]).sort((a, b) => a - b),
    t = Math.max(0.12, 0.5 * s[Math.min(s.length - 1, (s.length * 0.9) | 0)]),
    good = P.filter((p) => p[0] > t);
  if (good.length < 4) return null;
  const vote = {};
  for (const [, p] of good) {
    const u = hue(p);
    let best,
      d = 9;
    for (const [n, r] of REF) {
      const e = (u[0] - r[0]) ** 2 + (u[1] - r[1]) ** 2 + (u[2] - r[2]) ** 2;
      if (e < d) {
        d = e;
        best = n;
      }
    }
    vote[best] = (vote[best] || 0) + 1;
  }
  return Object.entries(vote).sort((a, b) => b[1] - a[1])[0][0];
}
if (typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope) {
  const net = import('./brains/eyes.js').then((m) => unpack(m.default));
  onmessage = async (e) => {
    const n = await net,
      t = performance.now(),
      pic = new Uint8ClampedArray(e.data.pic);
    postMessage({ id: e.data.id, seen: detect(n, pic), ms: performance.now() - t });
  };
}
