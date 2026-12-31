// The browser's arm activities without a browser: pick up a cube, open a door.   node tests/browser_arm.mjs [runs] [brain] [shoves]
import { readFileSync } from 'fs';
const D = new URL('../docs/', import.meta.url).pathname,
  X = (f) => readFileSync(D + f, 'utf8');
const L = await import(D + 'lab-sim.js'),
  { default: load } = await import(D + 'mujoco.js'),
  mj = await load({ wasmBinary: readFileSync(D + 'mujoco.wasm') }),
  brains = {},
  lab = new L.Lab(mj, X('robot.xml'), X('robot-load.xml'), brains, {
    arm: X('robot-arm.xml'),
    door: X('robot-door.xml'),
  });
const n = +(process.argv[2] || 10),
  brain = process.argv[3] || 'laden',
  shoves = process.argv[4] === 'shoves';
brains[brain] = L.unpack((await import(D + `brains/${brain}.js`)).default);
let bad = 0;
for (const scene of ['pick', 'door']) {
  let ok = 0,
    first = 0,
    t = [],
    why = {};
  for (let i = 0; i < n; i++) {
    const q = L.test(lab, { scene, brain, world: { shoves } }, 100 + i);
    if (q.state === 'finished') {
      ok++;
      first += lab.arm.tries === 1;
      t.push(q.time);
    } else why[q.why] = (why[q.why] || 0) + 1;
  }
  t.sort((a, b) => a - b);
  console.log(
    scene,
    brain,
    shoves ? 'with shoves' : '',
    `${ok} of ${n}, ${first} at the first try, ${t[t.length >> 1]?.toFixed(1)} s`,
    JSON.stringify(why),
  );
  bad += ok < 0.9 * n;
}
process.exit(bad ? 1 : 0);
