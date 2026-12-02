import type { MilestoneId } from "@airace/protocol";
import * as THREE from "three";
import { drawPicture } from "../pictures/draw.ts";
import type { PictureId } from "../pictures/set.generated.ts";
import { MILESTONE_PICTURES } from "../surprises/milestonePictures.ts";
import type { Stage3D } from "../three/engine.ts";
import { darkMetal, glowing } from "../three/materials.ts";

// The trophy shelf in 3D (design §8.4): each earned milestone a small trophy on a lit metal
// shelf. Only earned trophies stand on it, never outlines of what is left (R5).

type Kind = "cup" | "star" | "plaque";

/** What each milestone is awarded as: a cup for the race, a star for the AI, a plaque for the books. */
const KIND: Record<MilestoneId, Kind> = {
  firstSentence: "star",
  firstFact: "star",
  firstProgram: "star",
  customers1k: "cup",
  customers100k: "cup",
  customers1m: "cup",
  numberOne: "cup",
  beatArch: "cup",
  firstPaying: "plaque",
  firstProfit: "plaque",
  dataCenter: "plaque",
  gradeA: "plaque",
};

const SPACING = 1.25;

export type TrophyStage = Stage3D & { setEarned(ids: MilestoneId[]): void };

/** Builds the shelf with a trophy for each of `earned`, in the order earned. */
export function makeTrophyStage(earned: MilestoneId[], o: { still: boolean }): TrophyStage {
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(28, 4, 0.1, 80);
  const made: { dispose(): void }[] = [];
  const keep = <T extends { dispose(): void }>(x: T): T => {
    made.push(x);
    return x;
  };

  const key = new THREE.DirectionalLight(0xfff4e0, 2.4);
  key.position.set(-2, 4, 6);
  const rim = new THREE.DirectionalLight(0x9fc4ff, 1.2);
  rim.position.set(3, 2, -4);
  scene.add(key, rim, new THREE.AmbientLight(0xffffff, 0.35));

  // Trophy metals: polished gold and silver, the plaques' enamel deep blue-black.
  const gold = keep(
    new THREE.MeshStandardMaterial({ color: 0xd9b45a, metalness: 1, roughness: 0.22 }),
  );
  const silver = keep(
    new THREE.MeshStandardMaterial({ color: 0xc9d0da, metalness: 1, roughness: 0.25 }),
  );
  const face = keep(
    new THREE.MeshStandardMaterial({ color: 0x141a26, metalness: 0.3, roughness: 0.35 }),
  );

  const shelf = new THREE.Group();
  shelf.name = "shelf";
  scene.add(shelf);
  const board = new THREE.Mesh(keep(new THREE.BoxGeometry(1, 0.12, 1.1)), darkMetal());
  board.name = "shelf-board";
  const strip = new THREE.Mesh(keep(new THREE.BoxGeometry(1, 0.03, 0.03)), glowing("#ffb44d", 2));
  strip.name = "shelf-light";
  shelf.add(board, strip);

  function cup(): THREE.Object3D {
    const profile = [
      [0.0, 0],
      [0.26, 0],
      [0.26, 0.05],
      [0.08, 0.1],
      [0.06, 0.32],
      [0.1, 0.38],
      [0.3, 0.52],
      [0.34, 0.8],
      [0.32, 0.82],
      [0.0, 0.6],
    ].map(([x, y]) => new THREE.Vector2(x, y));
    const body = new THREE.Mesh(keep(new THREE.LatheGeometry(profile, 32)), gold);
    const handle = keep(new THREE.TorusGeometry(0.12, 0.025, 8, 20, Math.PI));
    const g = new THREE.Group();
    g.add(body);
    for (const side of [-1, 1]) {
      const h = new THREE.Mesh(handle, gold);
      h.position.set(side * 0.33, 0.64, 0);
      h.rotation.z = side * (Math.PI / 2);
      g.add(h);
    }
    return g;
  }

  function star(): THREE.Object3D {
    const shape = new THREE.Shape();
    for (let i = 0; i < 10; i++) {
      const r = i % 2 === 0 ? 0.32 : 0.14;
      const a = (i / 10) * Math.PI * 2 + Math.PI / 2;
      if (i === 0) shape.moveTo(Math.cos(a) * r, Math.sin(a) * r);
      else shape.lineTo(Math.cos(a) * r, Math.sin(a) * r);
    }
    shape.closePath();
    const g = new THREE.Group();
    const body = new THREE.Mesh(
      keep(
        new THREE.ExtrudeGeometry(shape, {
          depth: 0.08,
          bevelEnabled: true,
          bevelThickness: 0.02,
          bevelSize: 0.02,
          bevelSegments: 2,
        }),
      ),
      silver,
    );
    body.position.set(0, 0.56, -0.04);
    const post = new THREE.Mesh(keep(new THREE.CylinderGeometry(0.03, 0.03, 0.26, 10)), silver);
    post.position.y = 0.17;
    const base = new THREE.Mesh(keep(new THREE.CylinderGeometry(0.17, 0.2, 0.06, 24)), silver);
    base.position.y = 0.03;
    g.add(body, post, base);
    return g;
  }

  function plaque(): THREE.Object3D {
    const g = new THREE.Group();
    const frame = new THREE.Mesh(keep(new THREE.BoxGeometry(0.5, 0.62, 0.06)), gold);
    frame.position.y = 0.36;
    frame.rotation.x = -0.12;
    const inner = new THREE.Mesh(keep(new THREE.BoxGeometry(0.4, 0.5, 0.02)), face);
    inner.position.set(0, 0.36, 0.035);
    inner.rotation.x = -0.12;
    const mark = new THREE.Mesh(keep(new THREE.CircleGeometry(0.09, 24)), glowing("#ffd27a", 1.6));
    mark.position.set(0, 0.4, 0.05);
    mark.rotation.x = -0.12;
    const foot = new THREE.Mesh(keep(new THREE.BoxGeometry(0.4, 0.06, 0.2)), gold);
    foot.position.y = 0.03;
    g.add(frame, inner, mark, foot);
    return g;
  }

  /** The milestone's picture engraved on a small gold plate, where a 2D canvas is available. */
  const plateGeo = keep(new THREE.PlaneGeometry(0.26, 0.26));
  function plate(id: MilestoneId): THREE.Mesh {
    const pic: PictureId = MILESTONE_PICTURES[id];
    const canvas = document.createElement("canvas");
    canvas.width = 128;
    canvas.height = 128;
    const ctx = canvas.getContext?.("2d");
    let texture: THREE.CanvasTexture | null = null;
    if (ctx) {
      ctx.fillStyle = "#8f7230";
      ctx.fillRect(0, 0, 128, 128);
      ctx.strokeStyle = "#5a4517";
      ctx.lineWidth = 6;
      ctx.strokeRect(3, 3, 122, 122);
      // Engraved: a light lower edge under the dark cut.
      drawPicture(ctx, pic, 16, 19, 96, "rgba(255,226,150,0.55)");
      drawPicture(ctx, pic, 16, 16, 96, "#1f1606");
      texture = keep(new THREE.CanvasTexture(canvas));
      texture.colorSpace = THREE.SRGBColorSpace;
    }
    const mat = keep(
      new THREE.MeshStandardMaterial({
        color: texture ? 0xffffff : 0xc9a54e,
        map: texture,
        metalness: 0.25,
        roughness: 0.55,
      }),
    );
    const m = new THREE.Mesh(plateGeo, mat);
    m.name = `plate-${id}`;
    return m;
  }

  const BUILD: Record<Kind, () => THREE.Object3D> = { cup, star, plaque };
  const standing = new Map<MilestoneId, THREE.Object3D>();
  let order: MilestoneId[] = [];
  let fitted = 0;

  /** Lays the trophies out along the shelf and fits the camera to them. */
  function layout(): void {
    fitted = camera.aspect;
    const n = Math.max(order.length, 3);
    const width = n * SPACING;
    board.scale.x = width + 0.4;
    board.position.y = -0.06;
    strip.scale.x = width + 0.4;
    strip.position.set(0, -0.04, 0.56);
    order.forEach((id, i) => {
      const t = standing.get(id);
      if (t) t.position.set((i - (order.length - 1) / 2) * SPACING, 0, 0);
    });
    // Fit the whole shelf with a little room, seen slightly from above.
    const half = width / 2 + 0.4;
    const fov = THREE.MathUtils.degToRad(camera.fov / 2);
    const distance = Math.max(half / (Math.tan(fov) * camera.aspect), 1.1 / Math.tan(fov)) + 0.4;
    camera.position.set(0, 1.05, distance);
    camera.lookAt(0, 0.5, 0);
  }

  function setEarned(ids: MilestoneId[]): void {
    for (const id of ids) {
      if (standing.has(id)) continue;
      const t = BUILD[KIND[id]]();
      t.name = `trophy-${id}`;
      // Its picture on a plate leaning against the trophy's foot.
      const p = plate(id);
      p.position.set(0, 0.15, 0.32);
      p.rotation.x = -0.3;
      t.add(p);
      standing.set(id, t);
      shelf.add(t);
    }
    order = ids.filter((id) => standing.has(id));
    layout();
  }
  setEarned(earned);

  return {
    scene,
    camera,
    update(t) {
      // The engine sets the view's shape before drawing: fit the shelf to it.
      if (camera.aspect !== fitted) layout();
      if (o.still) return false;
      let i = 0;
      for (const trophy of standing.values()) {
        trophy.rotation.y = Math.sin(t * 0.6 + i * 0.9) * 0.35;
        i++;
      }
      return true;
    },
    setEarned,
    dispose() {
      for (const m of made) m.dispose();
    },
  };
}
