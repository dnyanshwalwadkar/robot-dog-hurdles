// The browser's "Find it" activity without a browser: real physics, real walking brain, real map. Only the camera is replaced by a stand-in.   node tests/browser_find.mjs
import { readFileSync } from 'fs';
const D = new URL('../docs/', import.meta.url).pathname;
const L = await import(D + 'lab-sim.js'),
  { default: load } = await import(D + 'mujoco.js'),
  Hs = await import(D + 'house.js');
const mj = await load({ wasmBinary: readFileSync(D + 'mujoco.wasm') }),
  brains = {},
  lab = new L.Lab(
    mj,
    readFileSync(D + 'robot.xml', 'utf8'),
    readFileSync(D + 'robot-load.xml', 'utf8'),
    brains,
  );
const set = { scene: 'find', dial: 3, brain: 'steer', world: {} };
for (const b of L.needs(set)) brains[b] = L.unpack((await import(D + `brains/${b}.js`)).default);
// stand-in for the camera: what is in view and not behind a wall
function eyes() {
  const q = lab.data.qpos,
    F = 144.3,
    out = [],
    c = Math.cos(lab.yaw),
    s = Math.sin(lab.yaw),
    cx = q[0] + 0.33 * c,
    cy = q[1] + 0.33 * s;
  for (const t of lab.things) {
    const dx = t.x - cx,
      dy = t.y - cy,
      X = c * dx + s * dy,
      Y = -s * dx + c * dy;
    if (X < 0.3 || X > 4 || Math.abs(Y / X) > 0.75) continue;
    let hid = false;
    for (const b of lab.boxes) {
      if ((b.x === t.x && b.y === t.y) || b.h < 0.5) continue;
      for (let k = 0.02; k < 1; k += 0.02) {
        const x = cx + dx * k,
          y = cy + dy * k;
        if (Math.abs(x - b.x) < b.hx && Math.abs(y - b.y) < b.hy) hid = true;
      }
    }
    if (hid) continue;
    const [w, h] = Hs.SIZE[t.kind],
      u = 112 - (F * Y) / X,
      v = 80 - (F * (h / 2 - 0.35)) / X + 144 * 0.14,
      W = (F * w) / X,
      H = (F * h) / X / 2;
    out.push({ kind: t.kind, colour: t.colour, sure: 0.9, box: [u - W, v - H, u + W, v + H] });
  }
  return out;
}
export async function run(seed, text, limit = 300) {
  lab.start(set, seed);
  const E = lab.errands;
  E.order(text);
  let falls = 0,
    k = 0;
  for (; k < limit * 50 && (E.now || k < 5); k++) {
    lab.step();
    if (E.fresh) {
      E.fresh = false;
      if (k % 20 === 0) E.saw(eyes(), E.scan);
    }
    if (lab.trick === 'getup' && E.now?.do !== 'trick') falls++;
    if (!E.now) break;
  }
  return { E, falls, sec: k / 50, lab };
}

let bad = 0;
for (const [seed, text] of [
  [1, 'find the red ball, then come back and dance'],
  [105, 'do a backflip, find the red ball and stand on your back legs, then come home'],
  [4, 'walk 1 metre, turn around, wait 2 seconds and spin'],
]) {
  const { E, sec } = await run(seed, text),
    ok = !E.now && E.done.every((d) => d.ok);
  bad += !ok;
  console.log(ok ? 'ok  ' : 'FAIL', text, `(${sec.toFixed(0)} s)`);
}
const sorry = Hs.plan('find the pink elephant')[0].do === 'sorry';
console.log(sorry ? 'ok  ' : 'FAIL', 'says sorry to a pink elephant');
process.exit(bad || !sorry ? 1 : 0);
