import * as THREE from "three";
import { metal } from "../../three/materials.ts";
import { type BoardStage, type BoardState, boardKit, fitCamera, type LampLook } from "./board.ts";

// The Quiz Show stage in 3D (design §10.1): a round stage with four answer lamps on posts,
// labelled A to D, and a prize ladder that lights rung by rung as the AI climbs it.

const LETTERS = ["A", "B", "C", "D"];

/** A letter plate's texture, where a 2D canvas is available (not in tests). */
function letterTexture(letter: string): THREE.CanvasTexture | null {
  const canvas = document.createElement("canvas");
  canvas.width = 64;
  canvas.height = 64;
  const ctx = canvas.getContext?.("2d");
  if (!ctx) return null;
  ctx.fillStyle = "#11161d";
  ctx.fillRect(0, 0, 64, 64);
  ctx.fillStyle = "#e7edf4";
  ctx.font = "700 40px 'Barlow Semi Condensed', sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(letter, 32, 35);
  return new THREE.CanvasTexture(canvas);
}

export function makeQuizBoard(o: { color: string; still: boolean }): BoardStage {
  const { scene, camera, keep, dispose } = boardKit(32);
  const look = (name: string, emissive: number, intensity: number, opacity = 1) => {
    const m = keep(
      new THREE.MeshStandardMaterial({
        color: 0x0b0e12,
        emissive,
        emissiveIntensity: intensity,
        transparent: opacity < 1,
        opacity,
      }),
    );
    m.name = name;
    return m;
  };
  const LAMP: Record<LampLook, THREE.MeshStandardMaterial> = {
    off: look("lamp-off", 0x3a4656, 0.5),
    chosen: look("lamp-chosen", 0xffa21f, 1.2),
    right: look("lamp-right", 0x22d36b, 1.3),
    wrong: look("lamp-wrong", 0xff3b3b, 1.3),
    struck: look("lamp-struck", 0x000000, 0, 0.35),
  };
  const RUNG = {
    won: look("rung-won", new THREE.Color(o.color).getHex(), 1.6),
    now: look("rung-now", 0xffb44d, 0.7),
    off: look("rung-off", 0x222a35, 0.4),
  };

  const floor = new THREE.Mesh(
    keep(new THREE.CylinderGeometry(2.1, 2.2, 0.18, 48)),
    keep(new THREE.MeshStandardMaterial({ color: 0x151a21, metalness: 0.7, roughness: 0.55 })),
  );
  floor.position.set(-0.6, -0.09, 0);
  const rim = new THREE.Mesh(
    keep(new THREE.TorusGeometry(2.13, 0.03, 8, 64)),
    look("stage-rim", new THREE.Color(o.color).getHex(), 1.1),
  );
  rim.rotation.x = Math.PI / 2;
  rim.position.set(-0.6, 0.01, 0);
  scene.add(floor, rim);

  const postGeo = keep(new THREE.CylinderGeometry(0.05, 0.07, 0.9, 12));
  const headGeo = keep(new THREE.SphereGeometry(0.22, 24, 12));
  const plateGeo = keep(new THREE.PlaneGeometry(0.3, 0.3));
  const posts = LETTERS.map((letter, i) => {
    const g = new THREE.Group();
    g.name = `lamp-post-${i}`;
    const post = new THREE.Mesh(postGeo, metal());
    post.position.y = 0.45;
    const head = new THREE.Mesh(headGeo, LAMP.off);
    head.name = `lamp-${i}`;
    head.position.y = 1.05;
    const texture = letterTexture(letter);
    const plate = new THREE.Mesh(
      plateGeo,
      keep(new THREE.MeshBasicMaterial({ color: texture ? 0xffffff : 0x11161d, map: texture })),
    );
    if (texture) keep(texture);
    plate.position.set(0, 0.42, 0.08);
    g.add(post, head, plate);
    g.position.set(-0.6 + (i - 1.5) * 0.95, 0, 0.3 - Math.abs(i - 1.5) * 0.25);
    scene.add(g);
    return g;
  });

  const rungGeo = keep(new THREE.BoxGeometry(0.62, 0.11, 0.1));
  const ladder = new THREE.Group();
  ladder.position.set(2.35, 0, -0.2);
  scene.add(ladder);
  let rungs: THREE.Mesh[] = [];
  let total = 0;
  let fitted = 0;
  let pulsing = false;

  function show(s: BoardState): void {
    if (s.total !== total) {
      for (const r of rungs) ladder.remove(r);
      total = s.total;
      rungs = Array.from({ length: total }, (_, k) => {
        const r = new THREE.Mesh(rungGeo, RUNG.off);
        r.name = `rung-${k}`;
        r.position.y = 0.1 + k * 0.17;
        ladder.add(r);
        return r;
      });
      fitted = 0;
    }
    rungs.forEach((r, k) => {
      r.material = k < s.depth ? RUNG.won : k === s.depth ? RUNG.now : RUNG.off;
    });
    const lamps = s.lamps ?? [];
    posts.forEach((g, i) => {
      g.visible = i < lamps.length;
      (g.getObjectByName(`lamp-${i}`) as THREE.Mesh).material = LAMP[lamps[i] ?? "off"];
    });
    pulsing = !o.still && lamps.includes("chosen");
    if (!pulsing) LAMP.chosen.emissiveIntensity = 1.2;
  }

  return {
    scene,
    camera,
    show,
    update(t) {
      if (camera.aspect !== fitted && total > 0) {
        fitted = camera.aspect;
        fitCamera(camera, 7.2, Math.max(2.8, total * 0.17), 0.36);
        camera.lookAt(0, 0.9, 0);
      }
      if (!pulsing) return false;
      LAMP.chosen.emissiveIntensity = 1 + Math.sin(t * 7) * 0.45;
      return true;
    },
    dispose,
  };
}
