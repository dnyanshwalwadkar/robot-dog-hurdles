// What the arm's two small cameras see, drawn the way the simulator drew it during training: plain colours, one lamp, one light at the camera.
import * as T from './three.module.js';
import { SIZE } from './hand.js';

const NEAR = 0.059, // as in training: nothing closer than this is drawn
  FLOOR = [0.68, 0.94, 0.57], // grass, in the range of floors it practised on
  LAMP = [0.272446, 0.317854, -0.908153];

export class Cameras {
  constructor(mj, model) {
    const m = model,
      r = (this.ren = new T.WebGLRenderer({ antialias: false, preserveDrawingBuffer: true }));
    r.setPixelRatio(1);
    r.setSize(SIZE, SIZE, false);
    r.outputColorSpace = T.LinearSRGBColorSpace; // numbers as they are, like the simulator
    r.shadowMap.enabled = true;
    r.shadowMap.type = T.PCFShadowMap;
    const sc = (this.scene = new T.Scene());
    sc.background = new T.Color().setRGB(0.95, 0.96, 0.97);
    sc.add(new T.AmbientLight(new T.Color(1, 1, 1), 0.35 * Math.PI));
    this.head = new T.DirectionalLight(new T.Color(1, 1, 1), 0.3 * Math.PI);
    this.lamp = new T.DirectionalLight(new T.Color(1, 1, 0.96), 0.75 * Math.PI);
    Object.assign(this.lamp.shadow.camera, {
      left: -1.3,
      right: 1.3,
      top: 1.3,
      bottom: -1.3,
      near: 1,
      far: 7,
    });
    this.lamp.shadow.mapSize.set(1024, 1024);
    this.lamp.shadow.bias = -0.002;
    this.lamp.castShadow = true;
    sc.add(this.head, this.head.target, this.lamp, this.lamp.target);
    const px = new Uint8Array([
        204, 209, 214, 255, 189, 195, 201, 255, 189, 195, 201, 255, 204, 209, 214, 255,
      ]),
      grid = new T.DataTexture(px, 2, 2);
    grid.wrapS = grid.wrapT = T.RepeatWrapping;
    grid.magFilter = T.LinearFilter;
    grid.repeat.set(20, 20);
    grid.needsUpdate = true;
    const floor = new T.Mesh(
      new T.PlaneGeometry(20, 20),
      new T.MeshLambertMaterial({ map: grid, color: new T.Color().setRGB(...FLOOR) }),
    );
    floor.receiveShadow = true;
    sc.add(floor);
    this.bodies = new Map();
    for (let i = 0; i < m.ngeom; i++) {
      const b = m.geom_bodyid[i],
        c = [0, 1, 2, 3].map((k) => m.geom_rgba[4 * i + k]),
        t = m.geom_type[i],
        [x, y, z] = [0, 1, 2].map((k) => m.geom_size[3 * i + k]);
      if (b < 14 || !c[3]) continue; // the arm, the cube and the box. Its own legs were never in the pictures
      let geo;
      if (t === 6) geo = new T.BoxGeometry(2 * x, 2 * y, 2 * z);
      else if (t === 5) geo = new T.CylinderGeometry(x, x, 2 * y, 24).rotateX(Math.PI / 2);
      else if (t === 3) geo = new T.CapsuleGeometry(x, 2 * y, 6, 16).rotateX(Math.PI / 2);
      else continue;
      const e = new T.Mesh(
        geo,
        new T.MeshLambertMaterial({ color: new T.Color().setRGB(c[0], c[1], c[2]) }),
      );
      e.position.set(...[0, 1, 2].map((k) => m.geom_pos[3 * i + k]));
      e.quaternion.set(...[1, 2, 3, 0].map((k) => m.geom_quat[4 * i + k]));
      e.castShadow = e.receiveShadow = true;
      if (!this.bodies.has(b)) {
        const g = new T.Group();
        sc.add(g);
        this.bodies.set(b, g);
      }
      this.bodies.get(b).add(e);
    }
    this.cams = ['chest', 'hand'].map((n) => {
      const id = mj.mj_name2id(m, 7, n),
        cam = new T.PerspectiveCamera(m.cam_fovy[id], 1, NEAR, 30);
      cam.matrixAutoUpdate = false;
      return { id, cam };
    });
    this.buffer = new Uint8Array(SIZE * SIZE * 4);
  }

  // two pictures, top row first
  look(data) {
    for (const [b, g] of this.bodies) {
      g.position.set(data.xpos[3 * b], data.xpos[3 * b + 1], data.xpos[3 * b + 2]);
      const q = data.xquat;
      g.quaternion.set(q[4 * b + 1], q[4 * b + 2], q[4 * b + 3], q[4 * b]);
    }
    const at = data.qpos;
    this.lamp.target.position.set(at[0], at[1], 0);
    this.lamp.position.set(at[0] - 4 * LAMP[0], at[1] - 4 * LAMP[1], -4 * LAMP[2]);
    return this.cams.map(({ id, cam }) => {
      const p = data.cam_xpos,
        R = data.cam_xmat,
        a = 9 * id,
        b = 3 * id;
      // prettier-ignore
      cam.matrix.set(R[a], R[a + 1], R[a + 2], p[b], R[a + 3], R[a + 4], R[a + 5], p[b + 1], R[a + 6], R[a + 7], R[a + 8], p[b + 2], 0, 0, 0, 1);
      cam.matrixWorldNeedsUpdate = true;
      this.head.position.set(p[b] + R[a + 2], p[b + 1] + R[a + 5], p[b + 2] + R[a + 8]);
      this.head.target.position.set(p[b], p[b + 1], p[b + 2]);
      this.ren.render(this.scene, cam);
      const gl = this.ren.getContext(),
        n = SIZE * 4,
        out = new Uint8ClampedArray(n * SIZE);
      gl.readPixels(0, 0, SIZE, SIZE, gl.RGBA, gl.UNSIGNED_BYTE, this.buffer);
      for (let y = 0; y < SIZE; y++)
        out.set(this.buffer.subarray((SIZE - 1 - y) * n, (SIZE - y) * n), y * n);
      return out;
    });
  }

  close() {
    this.ren.dispose();
    this.ren.forceContextLoss();
  }
}
