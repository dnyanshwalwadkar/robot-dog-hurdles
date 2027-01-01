// The arm that picks up by sight: the network of robodog/arm/act.py in plain JavaScript. Runs in a worker, so that thinking doesn't hold up moving.
// In: two 96 x 96 pictures (chest, hand) and 9 numbers the arm feels. Out: the next 2 seconds of movement, 20 x (5 joints, gripper).
export const SIZE = 96,
  CHUNK = 20;
const D = 128,
  HEADS = 4,
  PER = D / HEADS;

export function unpack(z) {
  const out = {};
  for (const [name, [shape, half, text]] of Object.entries(z)) {
    const bytes = Uint8Array.from(atob(text), (c) => c.charCodeAt(0)).buffer;
    out[name] = half
      ? Float32Array.from(new Uint16Array(bytes), (h) => {
          const e = (h >> 10) & 31,
            f = h & 1023,
            v = e ? 2 ** (e - 15) * (1 + f / 1024) : (2 ** -14 * f) / 1024;
          return h >> 15 ? -v : v;
        })
      : new Float32Array(bytes);
    out[name].shape = shape;
  }
  return out;
}

// 3 x 3 convolution, channels first, with a border of zeros
function conv(w, b, x, size, stride) {
  const [O, I] = w.shape,
    p = size + 2,
    S = Math.ceil(size / stride),
    n = S * S,
    out = new Float32Array(O * n),
    pad = new Float32Array(I * p * p);
  for (let c = 0; c < I; c++)
    for (let r = 0; r < size; r++)
      pad.set(
        x.subarray((c * size + r) * size, (c * size + r + 1) * size),
        (c * p + r + 1) * p + 1,
      );
  for (let o = 0; o < O; o++) {
    const q = out.subarray(o * n, o * n + n);
    q.fill(b[o]);
    for (let c = 0; c < I; c++) {
      const m = (o * I + c) * 9,
        [k0, k1, k2, k3, k4, k5, k6, k7, k8] = w.subarray(m, m + 9);
      for (let r = 0, t = 0; r < S; r++)
        for (
          let a = (c * p + r * stride) * p, e = a + p, f = e + p, end = t + S;
          t < end;
          t++, a += stride, e += stride, f += stride
        )
          q[t] +=
            k0 * pad[a] +
            k1 * pad[a + 1] +
            k2 * pad[a + 2] +
            k3 * pad[e] +
            k4 * pad[e + 1] +
            k5 * pad[e + 2] +
            k6 * pad[f] +
            k7 * pad[f + 1] +
            k8 * pad[f + 2];
    }
  }
  return out;
}

// GroupNorm with 8 groups, then ReLU, in place
function groupNorm(w, b, x) {
  const C = w.length,
    n = x.length / C,
    g = C / 8;
  for (let k = 0; k < 8; k++) {
    const part = x.subarray(k * g * n, (k + 1) * g * n);
    let m = 0,
      v = 0;
    for (const a of part) m += a;
    m /= part.length;
    for (const a of part) v += (a - m) ** 2;
    const s = 1 / Math.sqrt(v / part.length + 1e-5);
    for (let c = 0; c < g; c++)
      for (let i = c * n; i < (c + 1) * n; i++)
        part[i] = Math.max(0, (part[i] - m) * s * w[k * g + c] + b[k * g + c]);
  }
}

// x: (tokens, inputs) -> (tokens, outputs)
function linear(w, b, x, from = 0, rows = w.shape[0]) {
  const I = w.shape[1],
    n = x.length / I,
    out = new Float32Array(n * rows);
  for (let t = 0; t < n; t++)
    for (let o = 0; o < rows; o++) {
      let s = b[from + o],
        k = (from + o) * I,
        j = t * I;
      for (const end = j + I; j < end; j += 4, k += 4)
        s += w[k] * x[j] + w[k + 1] * x[j + 1] + w[k + 2] * x[j + 2] + w[k + 3] * x[j + 3];
      out[t * rows + o] = s;
    }
  return out;
}

function layerNorm(w, b, x) {
  const out = new Float32Array(x.length);
  for (let t = 0; t < x.length; t += D) {
    let m = 0,
      v = 0;
    for (let i = 0; i < D; i++) m += x[t + i];
    m /= D;
    for (let i = 0; i < D; i++) v += (x[t + i] - m) ** 2;
    const s = 1 / Math.sqrt(v / D + 1e-5);
    for (let i = 0; i < D; i++) out[t + i] = (x[t + i] - m) * s * w[i] + b[i];
  }
  return out;
}

// multi-head attention: every token of x looks at every token of y
function attention(z, name, x, y) {
  const W = z[name + '.in_proj_weight'],
    B = z[name + '.in_proj_bias'],
    Q = linear(W, B, x, 0, D),
    K = linear(W, B, y, D, D),
    V = linear(W, B, y, 2 * D, D),
    n = x.length / D,
    m = y.length / D,
    mix = new Float32Array(n * D),
    a = new Float32Array(m),
    scale = 1 / Math.sqrt(PER);
  for (let h = 0; h < HEADS; h++)
    for (let t = 0; t < n; t++) {
      let top = -1e9,
        sum = 0;
      for (let u = 0; u < m; u++) {
        let s = 0;
        for (let i = 0, p = t * D + h * PER, q = u * D + h * PER; i < PER; i++)
          s += Q[p + i] * K[q + i];
        a[u] = s * scale;
        if (a[u] > top) top = a[u];
      }
      for (let u = 0; u < m; u++) sum += a[u] = Math.exp(a[u] - top);
      for (let u = 0; u < m; u++) {
        const s = a[u] / sum;
        if (s < 1e-6) continue;
        for (let i = 0, p = t * D + h * PER, q = u * D + h * PER; i < PER; i++)
          mix[p + i] += s * V[q + i];
      }
    }
  return linear(z[name + '.out_proj.weight'], z[name + '.out_proj.bias'], mix);
}

const plus = (x, y) => {
  for (let i = 0; i < x.length; i++) x[i] += y[i];
  return x;
};
const norm = (z, name, x) => layerNorm(z[name + '.weight'], z[name + '.bias'], x);
function think(z, name, x) {
  const h = linear(z[name + '.linear1.weight'], z[name + '.linear1.bias'], x);
  for (let i = 0; i < h.length; i++) if (h[i] < 0) h[i] = 0;
  return linear(z[name + '.linear2.weight'], z[name + '.linear2.bias'], h);
}

function look(z, name, rgba) {
  const n = SIZE * SIZE;
  let x = new Float32Array(3 * n),
    size = SIZE;
  for (let c = 0; c < 3; c++)
    for (let i = 0; i < n; i++) x[c * n + i] = rgba[4 * i + c] / 127.5 - 1;
  for (let l = 0; l < 4; l++) {
    x = conv(z[`${name}.net.${3 * l}.weight`], z[`${name}.net.${3 * l}.bias`], x, size, 2);
    size /= 2;
    groupNorm(z[`${name}.net.${3 * l + 1}.weight`], z[`${name}.net.${3 * l + 1}.bias`], x);
  }
  x = conv(z[name + '.net.12.weight'], z[name + '.net.12.bias'], x, size, 1);
  const m = size * size,
    out = Float32Array.from(z[name + '.where']);
  for (let t = 0; t < m; t++) for (let c = 0; c < D; c++) out[t * D + c] += x[c * m + t];
  return out;
}

export function plan(z, pictures, state) {
  const feel = Float32Array.from(state, (v, i) => (v - z.state_mean[i]) / z.state_std[i]),
    w = z['state.weight'],
    token = Float32Array.from(z['state.bias'], (b, o) =>
      feel.reduce((s, v, i) => s + v * w[o * feel.length + i], b),
    );
  const parts = [z.style, token, ...pictures.map((p, i) => look(z, 'eyes.' + i, p))],
    memory = new Float32Array(parts.reduce((s, p) => s + p.length, 0));
  parts.reduce((at, p) => (memory.set(p, at), at + p.length), 0);
  for (let l = 0; l < 3; l++) {
    const n = `encoder.layers.${l}`,
      h = norm(z, n + '.norm1', memory);
    plus(memory, attention(z, n + '.self_attn', h, h));
    plus(memory, think(z, n, norm(z, n + '.norm2', memory)));
  }
  const x = Float32Array.from(z.queries);
  for (let l = 0; l < 2; l++) {
    const n = `decoder.layers.${l}`,
      h = norm(z, n + '.norm1', x);
    plus(x, attention(z, n + '.self_attn', h, h));
    plus(x, attention(z, n + '.multihead_attn', norm(z, n + '.norm2', x), memory));
    plus(x, think(z, n, norm(z, n + '.norm3', x)));
  }
  const y = linear(z['out.1.weight'], z['out.1.bias'], norm(z, 'out.0', x)),
    A = 6;
  return Array.from({ length: CHUNK }, (_, t) =>
    Array.from({ length: A }, (_, i) => y[t * A + i] * z.action_std[i] + z.action_mean[i]),
  );
}

if (typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope) {
  const net = import('./brains/hand.js').then((m) => unpack(m.default));
  net.then(() => postMessage({ ready: true }));
  onmessage = async (e) => {
    const z = await net,
      t = performance.now(),
      pictures = e.data.pictures.map((p) => new Uint8ClampedArray(p));
    postMessage({
      id: e.data.id,
      k: e.data.k,
      tries: e.data.tries,
      plan: plan(z, pictures, e.data.state),
      ms: performance.now() - t,
    });
  };
}
