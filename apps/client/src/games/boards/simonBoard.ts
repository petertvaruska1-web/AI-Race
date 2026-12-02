import * as THREE from "three";
import { darkMetal } from "../../three/materials.ts";
import { type BoardStage, type BoardState, boardKit, type CardLook, fitCamera } from "./board.ts";

// Simon Says in 3D (design §10.1): a board of command cards, one per command played. Each flips
// face up as its command is read and lights green or red at its verdict.

const PER_ROW = 8;
const W = 0.62;
const H = 0.86;
const GAP = 0.16;
const MOST = 16;

export function makeSimonBoard(o: { color: string; still: boolean }): BoardStage {
  const { scene, camera, keep, dispose } = boardKit(30);
  const cardGeo = keep(new THREE.BoxGeometry(W, H, 0.04));
  const lightGeo = keep(new THREE.BoxGeometry(W + 0.08, H + 0.08, 0.02));
  const back = keep(
    new THREE.MeshStandardMaterial({
      color: new THREE.Color(o.color).multiplyScalar(0.55),
      metalness: 0.4,
      roughness: 0.45,
    }),
  );
  const face = keep(new THREE.MeshStandardMaterial({ color: 0xe9e4d8, roughness: 0.6 }));
  const mark = keep(new THREE.MeshStandardMaterial({ color: 0x2a313b, roughness: 0.7 }));
  const lightLook = (name: string, emissive: number, intensity: number) => {
    const m = keep(
      new THREE.MeshStandardMaterial({ color: 0x0b0e12, emissive, emissiveIntensity: intensity }),
    );
    m.name = name;
    return m;
  };
  const LIGHT = {
    off: lightLook("card-off", 0x1e2530, 0.3),
    green: lightLook("card-green", 0x22d36b, 1.4),
    red: lightLook("card-red", 0xff3b3b, 1.4),
  };
  const lineGeo = keep(new THREE.BoxGeometry(W * 0.62, 0.05, 0.01));
  const board = new THREE.Mesh(keep(new THREE.BoxGeometry(1, 1, 0.08)), darkMetal());
  board.position.z = -0.12;
  scene.add(board);

  const cards = Array.from({ length: MOST }, (_, i) => {
    const g = new THREE.Group();
    g.name = `card-${i}`;
    // A card is a box with its face on the front (+z) side; turned half round, its back shows.
    const body = new THREE.Mesh(cardGeo, [back, back, back, back, face, back]);
    // The command's lines, as printed marks on the face.
    for (let k = 0; k < 3; k++) {
      const line = new THREE.Mesh(lineGeo, mark);
      line.position.set(k === 2 ? -0.06 : 0, 0.18 - k * 0.14, 0.026);
      line.scale.x = k === 2 ? 0.7 : 1;
      g.add(line);
    }
    const light = new THREE.Mesh(lightGeo, LIGHT.off);
    light.name = `card-${i}-light`;
    light.position.z = -0.04;
    g.add(body, light);
    g.rotation.y = Math.PI;
    g.visible = false;
    scene.add(g);
    return g;
  });
  const target = cards.map(() => Math.PI);
  let shown = 0;
  let fitted = 0;

  function show(s: BoardState): void {
    const looks: CardLook[] = s.cards ?? [];
    if (looks.length !== shown) fitted = 0;
    shown = Math.min(looks.length, MOST);
    const rows = Math.max(1, Math.ceil(shown / PER_ROW));
    cards.forEach((g, i) => {
      const look = looks[i];
      g.visible = i < shown;
      if (!look) return;
      const row = Math.floor(i / PER_ROW);
      const inRow = Math.min(PER_ROW, shown - row * PER_ROW);
      g.position.set(
        ((i % PER_ROW) - (inRow - 1) / 2) * (W + GAP),
        ((rows - 1) / 2 - row) * (H + GAP),
        0,
      );
      target[i] = look === "down" ? Math.PI : 0;
      if (o.still) g.rotation.y = target[i] ?? 0;
      (g.getObjectByName(`card-${i}-light`) as THREE.Mesh).material =
        look === "green" ? LIGHT.green : look === "red" ? LIGHT.red : LIGHT.off;
    });
    board.scale.set(Math.min(shown, PER_ROW) * (W + GAP) + 0.4, rows * (H + GAP) + 0.3, 1);
  }

  return {
    scene,
    camera,
    show,
    update(_t, dt) {
      if (camera.aspect !== fitted) {
        fitted = camera.aspect;
        const rows = Math.max(1, Math.ceil(shown / PER_ROW));
        fitCamera(
          camera,
          Math.max(4, Math.min(shown, PER_ROW)) * (W + GAP) + 0.6,
          rows * (H + GAP) + 0.4,
          0.12,
        );
      }
      if (o.still) return false;
      let moving = false;
      cards.forEach((g, i) => {
        const to = target[i] ?? Math.PI;
        const gap = to - g.rotation.y;
        if (Math.abs(gap) < 0.002) {
          g.rotation.y = to;
          return;
        }
        // A half turn takes about half a second.
        const step = Math.sign(gap) * Math.min(Math.abs(gap), dt * 6.5);
        g.rotation.y += step;
        moving = true;
      });
      return moving;
    },
    dispose,
  };
}
