import * as THREE from "three";
import type { PictureId } from "../../pictures/set.generated.ts";
import type { Stage3D } from "../../three/engine.ts";
import { glowing } from "../../three/materials.ts";

// What every challenge board shares (design §10.1): its lights and camera, the AI's travelling
// core, and the state a stage hands it. A board only draws what the stage says happened (R1).

/** A Story Dice face: its words and its picture. */
export type DieFace = { words: string; pic: PictureId };

export type LampLook = "off" | "chosen" | "right" | "wrong" | "struck";
export type CardLook = "down" | "up" | "green" | "red";

export type BoardState = {
  /** Right answers so far (settled: the board has moved for them). */
  depth: number;
  total: number;
  /** Misses per position. */
  misses: number[];
  /** Doors (or answers) standing at the current position. */
  doors: number;
  /** The AI's pick among them, once it answers. */
  chosen: number | null;
  /** Its verdict, once it is shown. */
  verdict: boolean | null;
  /** A tile is falling for a miss. */
  falling: boolean;
  lamps?: LampLook[];
  cards?: CardLook[];
  /** Story Dice: the hero, situation and word faces (null: no rule). */
  faces?: [DieFace, DieFace, DieFace | null];
  /** Story Dice: which roll this is; a new one rolls the dice again. */
  roll?: number;
};

export type BoardStage = Stage3D & { show(s: BoardState): void };

/** A scene with the bench's light, a camera, and a list of what to free on dispose. */
export function boardKit(fov = 34) {
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(fov, 2, 0.1, 120);
  const made: { dispose(): void }[] = [];
  const keep = <T extends { dispose(): void }>(x: T): T => {
    made.push(x);
    return x;
  };
  const key = new THREE.DirectionalLight(0xfff4e0, 2.2);
  key.position.set(-3, 8, 6);
  const rim = new THREE.DirectionalLight(0x9fc4ff, 1.1);
  rim.position.set(4, 3, -6);
  scene.add(key, rim, new THREE.AmbientLight(0xffffff, 0.4));
  const dispose = () => {
    for (const m of made) m.dispose();
  };
  return { scene, camera, keep, dispose };
}

/** The AI's core: a glowing sphere in its company's color, with a soft halo. */
export function makeCore(color: string, keep: <T extends { dispose(): void }>(x: T) => T) {
  const core = new THREE.Group();
  core.name = "core";
  const ball = new THREE.Mesh(keep(new THREE.SphereGeometry(0.2, 32, 16)), glowing(color, 2.2));
  const halo = new THREE.Mesh(
    keep(new THREE.SphereGeometry(0.32, 24, 12)),
    keep(
      new THREE.MeshBasicMaterial({
        color: new THREE.Color(color),
        transparent: true,
        opacity: 0.16,
        depthWrite: false,
      }),
    ),
  );
  const light = new THREE.PointLight(new THREE.Color(color), 3, 4);
  core.add(ball, halo, light);
  return core;
}

/** Moves `o` toward `to`; true while it is still on its way. Still boards land at once. */
export function glide(o: THREE.Object3D, to: THREE.Vector3, dt: number, still: boolean): boolean {
  if (still) {
    o.position.copy(to);
    return false;
  }
  const gap = o.position.distanceTo(to);
  if (gap < 0.005) {
    o.position.copy(to);
    return false;
  }
  o.position.lerp(to, Math.min(1, dt * 7));
  return true;
}

/** Points the camera at a board `width` wide and `depth` deep, seen from the front and above. */
export function fitCamera(
  camera: THREE.PerspectiveCamera,
  width: number,
  depth: number,
  tilt = 0.95,
): void {
  const fov = THREE.MathUtils.degToRad(camera.fov / 2);
  const across = width / 2 / (Math.tan(fov) * camera.aspect);
  const along = depth / 2 / Math.tan(fov);
  const d = Math.max(across, along) * 1.02 + 0.6;
  camera.position.set(0, Math.sin(tilt) * d, Math.cos(tilt) * d);
  camera.lookAt(0, 0, 0);
}
