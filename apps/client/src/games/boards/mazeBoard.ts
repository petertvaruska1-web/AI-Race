import * as THREE from "three";
import { darkMetal, metal } from "../../three/materials.ts";
import { type BoardStage, type BoardState, boardKit, fitCamera, glide, makeCore } from "./board.ts";

// Puzzle Maze in 3D (design §10.1): a snaking path of tiles the AI's core travels, a door per
// answer at each junction (the chosen one lit by its verdict), a mark per miss, a flag at the end.

const COLS = 5;
const STEP = 1.2;
const MOST_DOORS = 4;

export function makeMazeBoard(o: { color: string; still: boolean }): BoardStage {
  const { scene, camera, keep, dispose } = boardKit();
  const tileGeo = keep(new THREE.BoxGeometry(1, 0.16, 1));
  const cleared = keep(
    new THREE.MeshStandardMaterial({
      color: new THREE.Color(o.color),
      emissive: new THREE.Color(o.color),
      emissiveIntensity: 0.12,
      metalness: 0.6,
      roughness: 0.35,
    }),
  );
  const missMat = keep(
    new THREE.MeshStandardMaterial({ color: 0x220808, emissive: 0xff5a5a, emissiveIntensity: 1.6 }),
  );
  const missGeo = keep(new THREE.CylinderGeometry(0.07, 0.07, 0.05, 12));
  const doorLook = (name: string, emissive: number, intensity: number) => {
    const m = keep(
      new THREE.MeshStandardMaterial({
        color: 0x0c1015,
        emissive,
        emissiveIntensity: intensity,
        transparent: true,
        opacity: 0.85,
        side: THREE.DoubleSide,
      }),
    );
    m.name = name;
    return m;
  };
  const DOOR = {
    dark: doorLook("door-dark", 0x334050, 0.4),
    picked: doorLook("door-picked", 0xffb44d, 1.4),
    right: doorLook("door-right", 0x4ade80, 2),
    wrong: doorLook("door-wrong", 0xff5a5a, 2),
  };
  const post = keep(new THREE.BoxGeometry(0.04, 0.62, 0.04));
  const lintel = keep(new THREE.BoxGeometry(0.34, 0.05, 0.05));
  const panelGeo = keep(new THREE.PlaneGeometry(0.26, 0.56));

  const board = new THREE.Group();
  scene.add(board);
  const core = makeCore(o.color, keep);
  board.add(core);
  const doors = Array.from({ length: MOST_DOORS }, (_, i) => {
    const g = new THREE.Group();
    g.name = `door-${i}`;
    const l = new THREE.Mesh(post, metal());
    l.position.set(-0.15, 0.31, 0);
    const r = new THREE.Mesh(post, metal());
    r.position.set(0.15, 0.31, 0);
    const top = new THREE.Mesh(lintel, metal());
    top.position.y = 0.63;
    const panel = new THREE.Mesh(panelGeo, DOOR.dark);
    panel.name = `door-${i}-panel`;
    panel.position.y = 0.3;
    g.add(l, r, top, panel);
    g.visible = false;
    board.add(g);
    return g;
  });

  let tiles: THREE.Mesh[] = [];
  let marks: THREE.Object3D[] = [];
  let total = 0;
  let fitted = 0;
  let target = new THREE.Vector3();
  let current: BoardState | null = null;

  const at = (d: number): THREE.Vector3 => {
    const rows = Math.ceil(total / COLS);
    const row = Math.floor(d / COLS);
    const col = row % 2 === 0 ? d % COLS : COLS - 1 - (d % COLS);
    // The first row runs nearest the viewer; the path winds away from it.
    return new THREE.Vector3((col - (COLS - 1) / 2) * STEP, 0, ((rows - 1) / 2 - row) * STEP);
  };

  function build(n: number): void {
    for (const t of tiles) board.remove(t);
    total = n;
    tiles = Array.from({ length: n }, (_, d) => {
      const t = new THREE.Mesh(tileGeo, darkMetal());
      t.name = `tile-${d}`;
      t.position.copy(at(d));
      board.add(t);
      return t;
    });
    // The last tile is the finish: a flag on a pole.
    const flag = new THREE.Group();
    flag.name = "flag";
    const pole = new THREE.Mesh(keep(new THREE.CylinderGeometry(0.03, 0.03, 0.9, 8)), metal());
    pole.position.y = 0.45;
    const cloth = new THREE.Mesh(keep(new THREE.PlaneGeometry(0.36, 0.22)), DOOR.picked);
    cloth.position.set(0.19, 0.78, 0);
    flag.add(pole, cloth);
    flag.position.copy(at(n - 1)).add(new THREE.Vector3(0.32, 0, -0.32));
    tiles.push(flag as unknown as THREE.Mesh);
    board.add(flag);
    fitted = 0;
  }

  function show(s: BoardState): void {
    if (s.total !== total) build(s.total);
    current = s;
    const depth = Math.min(s.depth, total - 1);
    tiles.forEach((t, d) => {
      if (d < total) t.material = d < s.depth ? cleared : darkMetal();
    });
    for (const m of marks) board.remove(m);
    marks = [];
    s.misses.forEach((n, d) => {
      for (let k = 0; k < n; k++) {
        const m = new THREE.Mesh(missGeo, missMat);
        m.name = `miss-${d}-${k}`;
        m.position.copy(at(d)).add(new THREE.Vector3(-0.3 + k * 0.2, 0.1, 0.32));
        board.add(m);
        marks.push(m);
      }
    });
    target = at(depth).add(new THREE.Vector3(0, 0.42, 0));
    // The doors stand at the way to the next tile, side by side and facing the viewer.
    const here = at(depth);
    const ahead = depth + 1 < total ? at(depth + 1).sub(here) : new THREE.Vector3(0, 0, -STEP);
    const gate = here.clone().addScaledVector(ahead, 0.5);
    doors.forEach((g, i) => {
      g.visible = i < s.doors;
      g.position.set(gate.x + (i - (s.doors - 1) / 2) * 0.36, 0.08, gate.z - 0.2);
      const panel = g.getObjectByName(`door-${i}-panel`) as THREE.Mesh;
      panel.material =
        s.chosen !== i
          ? DOOR.dark
          : s.verdict === null
            ? DOOR.picked
            : s.verdict
              ? DOOR.right
              : DOOR.wrong;
    });
    if (o.still) core.position.copy(target);
  }

  return {
    scene,
    camera,
    show,
    update(_t, dt) {
      if (camera.aspect !== fitted && total > 0) {
        fitted = camera.aspect;
        fitCamera(camera, COLS * STEP, Math.ceil(total / COLS) * STEP + 1);
      }
      if (!current) return false;
      return glide(core, target, dt, o.still);
    },
    dispose,
  };
}
