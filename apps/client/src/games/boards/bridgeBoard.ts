import * as THREE from "three";
import { darkMetal } from "../../three/materials.ts";
import { type BoardStage, type BoardState, boardKit, fitCamera, glide, makeCore } from "./board.ts";

// Pattern Bridge in 3D (design §10.1): glass tiles laid over a chasm between two cliffs, one per
// right answer; a miss sends a tile tumbling into the dark.

const STEP = 0.62;

export function makeBridgeBoard(o: { color: string; still: boolean }): BoardStage {
  const { scene, camera, keep, dispose } = boardKit(30);
  const glass = keep(
    new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(o.color),
      emissive: new THREE.Color(o.color),
      emissiveIntensity: 0.25,
      metalness: 0,
      roughness: 0.08,
      transmission: 0.55,
      thickness: 0.2,
      transparent: true,
      opacity: 0.85,
    }),
  );
  const broken = keep(
    new THREE.MeshStandardMaterial({ color: 0x3a0f0f, emissive: 0xff5a5a, emissiveIntensity: 0.9 }),
  );
  const tileGeo = keep(new THREE.BoxGeometry(STEP * 0.92, 0.08, 0.9));
  const cliffGeo = keep(new THREE.BoxGeometry(1.2, 1.4, 1.4));
  const chasm = new THREE.Mesh(
    keep(new THREE.PlaneGeometry(1, 1.6)),
    keep(new THREE.MeshBasicMaterial({ color: 0x020305 })),
  );
  chasm.rotation.x = -Math.PI / 2;
  chasm.position.y = -1.4;
  const left = new THREE.Mesh(cliffGeo, darkMetal());
  const right = new THREE.Mesh(cliffGeo, darkMetal());
  scene.add(chasm, left, right);
  const core = makeCore(o.color, keep);
  scene.add(core);
  const falling = new THREE.Mesh(tileGeo, broken);
  falling.name = "falling";
  falling.visible = false;
  scene.add(falling);

  let tiles: THREE.Mesh[] = [];
  let total = 0;
  let fitted = 0;
  let target = new THREE.Vector3();
  let fall = 0;

  const x = (k: number) => (k - (total - 1) / 2) * STEP;

  function build(n: number): void {
    for (const t of tiles) scene.remove(t);
    total = n;
    tiles = Array.from({ length: n }, (_, k) => {
      const t = new THREE.Mesh(tileGeo, glass);
      t.name = `tile-${k}`;
      t.position.set(x(k), -0.04, 0);
      t.visible = false;
      scene.add(t);
      return t;
    });
    const span = n * STEP;
    left.position.set(-span / 2 - 0.6, -0.7, 0);
    right.position.set(span / 2 + 0.6, -0.7, 0);
    chasm.scale.x = span;
    fitted = 0;
  }

  function show(s: BoardState): void {
    if (s.total !== total) build(s.total);
    tiles.forEach((t, k) => {
      t.visible = k < s.depth;
    });
    // The core stands on the last tile laid (or the near cliff before the first).
    target = new THREE.Vector3(s.depth === 0 ? x(0) - STEP * 1.2 : x(s.depth - 1), 0.32, 0);
    if (s.falling && !falling.visible) {
      fall = 0;
      falling.visible = true;
      falling.position.set(x(Math.min(s.depth, total - 1)), -0.04, 0);
      falling.rotation.set(0, 0, 0);
    }
    if (!s.falling) falling.visible = false;
    if (o.still) {
      core.position.copy(target);
      falling.visible = false;
    }
  }

  return {
    scene,
    camera,
    show,
    update(_t, dt) {
      if (camera.aspect !== fitted && total > 0) {
        fitted = camera.aspect;
        fitCamera(camera, total * STEP + 2.6, 2.2, 0.55);
      }
      let moving = glide(core, target, dt, o.still);
      if (falling.visible && !o.still) {
        fall += dt;
        falling.position.y -= dt * (1 + fall * 6);
        falling.rotation.z += dt * 2.4;
        falling.rotation.x += dt * 1.3;
        if (falling.position.y < -3) falling.visible = false;
        else moving = true;
      }
      return moving;
    },
    dispose,
  };
}
