import * as THREE from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { drawPicture } from "../../pictures/draw.ts";
import { type BoardStage, type BoardState, boardKit, type DieFace, fitCamera } from "./board.ts";

// Story Dice in 3D (design §10.1): three real dice, rolled for a hero, a situation and a word,
// each landing with its face up. The faces carry their words (pictures come with C63).

const ROLL_S = 1.3;
const KINDS = ["hero", "situation", "word"] as const;

/**
 * A die face: its picture engraved above its words on enamel, where a 2D canvas is available
 * (not in tests).
 */
function faceTexture(kind: string, face: DieFace, color: string): THREE.CanvasTexture | null {
  const words = face.words;
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext?.("2d");
  if (!ctx) return null;
  ctx.fillStyle = "#e9e4d8";
  ctx.fillRect(0, 0, 256, 256);
  ctx.strokeStyle = color;
  ctx.lineWidth = 10;
  ctx.strokeRect(14, 14, 228, 228);
  ctx.fillStyle = "#5b6470";
  ctx.font = "600 24px 'Barlow Semi Condensed', sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(kind, 128, 44);
  // The picture, engraved: a light lower edge under the dark cut.
  drawPicture(ctx, face.pic, 82, 54, 92, "rgba(255,255,255,0.9)");
  drawPicture(ctx, face.pic, 82, 51, 92, "#1d232c");
  ctx.fillStyle = "#151a21";
  ctx.font = "700 27px 'Barlow Semi Condensed', sans-serif";
  // Words wrap onto up to three lines.
  const lines: string[] = [];
  for (const w of words.split(" ")) {
    const lastLine = lines.at(-1);
    if (lastLine && ctx.measureText(`${lastLine} ${w}`).width < 220) {
      lines[lines.length - 1] = `${lastLine} ${w}`;
    } else lines.push(w);
  }
  // Every word shows: up to three lines under the picture.
  lines.slice(0, 3).forEach((l, i) => {
    ctx.fillText(l, 128, 176 + i * 27);
  });
  const t = new THREE.CanvasTexture(canvas);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

export function makeDiceBoard(o: { color: string; still: boolean }): BoardStage & {
  roll(faces: [DieFace, DieFace, DieFace | null]): void;
} {
  const { scene, camera, keep, dispose } = boardKit(30);
  const geo = keep(new RoundedBoxGeometry(1, 1, 1, 4, 0.14));
  const body = keep(
    new THREE.MeshPhysicalMaterial({
      color: 0xe9e4d8,
      roughness: 0.32,
      clearcoat: 0.8,
      clearcoatRoughness: 0.2,
    }),
  );
  const tray = new THREE.Mesh(
    keep(new THREE.BoxGeometry(4.6, 0.12, 1.9)),
    keep(new THREE.MeshStandardMaterial({ color: 0x1b2230, metalness: 0.2, roughness: 0.9 })),
  );
  tray.position.set(0, -0.56, -0.2);
  scene.add(tray);

  // Each die's front face (+z, the box's fifth face) shows its words, turned to the viewer.
  const tops = KINDS.map(() =>
    keep(new THREE.MeshPhysicalMaterial({ color: 0xe9e4d8, roughness: 0.32, clearcoat: 0.8 })),
  );
  const dice = KINDS.map((_, i) => {
    const die = new THREE.Mesh(geo, [body, body, body, body, tops[i] as THREE.Material, body]);
    die.name = `die-${i}`;
    die.position.x = (i - 1) * 1.45;
    scene.add(die);
    return die;
  });
  const textures: (THREE.Texture | null)[] = [null, null, null];

  let rolledAt: number | null = null;
  let rollKey: number | null = null;
  let clock = 0;
  let fitted = 0;
  const spins = [
    [5.1, 2.3, 3.7],
    [4.2, -3.1, 5.4],
    [6.3, 1.7, -4.1],
  ];

  function roll(faces: [DieFace, DieFace, DieFace | null]): void {
    faces.forEach((face, i) => {
      textures[i]?.dispose();
      const tex = faceTexture(
        KINDS[i] ?? "",
        face ?? { words: "no rule", pic: "dice-six-faces-five" },
        o.color,
      );
      textures[i] = tex;
      const top = tops[i] as THREE.MeshPhysicalMaterial;
      top.map = tex;
      top.needsUpdate = true;
    });
    rolledAt = o.still ? null : clock;
    for (const d of dice) {
      d.rotation.set(0, 0, 0);
      d.position.y = 0;
    }
  }

  function show(s: BoardState): void {
    if (!s.faces || s.roll === undefined || s.roll === rollKey) return;
    rollKey = s.roll;
    roll(s.faces);
  }

  return {
    scene,
    camera,
    show,
    roll,
    update(_t, dt) {
      clock += dt;
      if (camera.aspect !== fitted) {
        fitted = camera.aspect;
        fitCamera(camera, 4.6, 1.6, 0.3);
      }
      if (rolledAt === null) return false;
      const k = Math.min(1, (clock - rolledAt) / ROLL_S);
      const ease = 1 - (1 - k) ** 3;
      dice.forEach((d, i) => {
        const [x = 0, y = 0, z = 0] = spins[i] ?? [];
        const left = 1 - ease;
        d.rotation.set(x * left, y * left, z * left);
        d.position.y = Math.abs(Math.sin(k * Math.PI * 2.5)) * (1 - k) * 1.1;
      });
      if (k >= 1) {
        rolledAt = null;
        return false;
      }
      return true;
    },
    dispose() {
      for (const t of textures) t?.dispose();
      dispose();
    },
  };
}
