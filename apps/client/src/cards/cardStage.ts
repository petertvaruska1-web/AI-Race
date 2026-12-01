import * as THREE from "three";
import type { Stage3D } from "../three/engine.ts";
import { darkMetal, glowing, metal } from "../three/materials.ts";

// A graphics card in 3D (design §8.4): a metal shroud with its fans, a backplate, gold contacts
// and an edge strip lit in the company's lamp color. Its fans turn while it works.

/** Three fans on a card with at least 10 GB of memory, two on a smaller one. */
export function fansFor(vramMb: number): 2 | 3 {
  return vramMb >= 10_240 ? 3 : 2;
}

export type CardStage = Stage3D & { setWorking(on: boolean): void };

const LENGTH = 2.6;
const HEIGHT = 1.05;

/** Builds a card with `fans` fans; `working` turns them and lights its edge. */
export function makeCardStage(o: {
  fans: 2 | 3;
  working: boolean;
  still: boolean;
  color: string;
}): CardStage {
  let working = o.working;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(26, 2, 0.1, 60);
  camera.position.set(0.9, 1.1, 5.6);
  camera.lookAt(0, 0, 0);
  const made: { dispose(): void }[] = [];
  const keep = <T extends { dispose(): void }>(x: T): T => {
    made.push(x);
    return x;
  };

  const key = new THREE.DirectionalLight(0xffffff, 2.2);
  key.position.set(-2, 3, 4);
  const rim = new THREE.DirectionalLight(0x9fc4ff, 1);
  rim.position.set(3, -1, -3);
  scene.add(key, rim, new THREE.AmbientLight(0xffffff, 0.3));

  const card = new THREE.Group();
  card.name = "card";
  card.rotation.set(-0.25, -0.35, 0);
  scene.add(card);

  const shroud = new THREE.Mesh(keep(new THREE.BoxGeometry(LENGTH, HEIGHT, 0.32)), darkMetal());
  const back = new THREE.Mesh(keep(new THREE.BoxGeometry(LENGTH, HEIGHT, 0.04)), metal());
  back.position.z = -0.19;
  const gold = keep(
    new THREE.MeshStandardMaterial({ color: 0xd9b45a, metalness: 1, roughness: 0.3 }),
  );
  const fingers = new THREE.Mesh(keep(new THREE.BoxGeometry(1.2, 0.12, 0.03)), gold);
  fingers.position.set(-0.3, -HEIGHT / 2 - 0.06, -0.12);
  const lit = glowing(o.color, 2);
  const dark = darkMetal();
  const strip = new THREE.Mesh(keep(new THREE.BoxGeometry(LENGTH - 0.3, 0.05, 0.02)), dark);
  strip.position.set(0, HEIGHT / 2 - 0.08, 0.17);
  card.add(shroud, back, fingers, strip);

  // Fans: a dark ring with seven blades each, set into the shroud.
  const ring = keep(new THREE.TorusGeometry(0.36, 0.035, 8, 32));
  const blade = keep(new THREE.BoxGeometry(0.06, 0.3, 0.015));
  const hub = keep(new THREE.CylinderGeometry(0.1, 0.1, 0.04, 20));
  const bladeMat = keep(
    new THREE.MeshStandardMaterial({ color: 0x2a2f37, metalness: 0.2, roughness: 0.6 }),
  );
  const gap = LENGTH / o.fans;
  const fans = Array.from({ length: o.fans }, (_, i) => {
    const x = -LENGTH / 2 + gap * (i + 0.5);
    const frame = new THREE.Mesh(ring, metal());
    frame.position.set(x, 0, 0.17);
    const fan = new THREE.Group();
    fan.name = `fan-${i}`;
    fan.position.set(x, 0, 0.18);
    const h = new THREE.Mesh(hub, metal());
    h.rotation.x = Math.PI / 2;
    fan.add(h);
    for (let k = 0; k < 7; k++) {
      const b = new THREE.Mesh(blade, bladeMat);
      b.position.set(
        Math.cos((k / 7) * Math.PI * 2) * 0.17,
        Math.sin((k / 7) * Math.PI * 2) * 0.17,
        0,
      );
      b.rotation.set(0.35, 0, (k / 7) * Math.PI * 2 - Math.PI / 2);
      fan.add(b);
    }
    card.add(frame, fan);
    return fan;
  });

  function setWorking(on: boolean): void {
    working = on;
    strip.material = on ? lit : dark;
  }
  setWorking(o.working);

  return {
    scene,
    camera,
    update(_t, dt) {
      if (o.still || !working) return false;
      for (const [i, fan] of fans.entries()) fan.rotation.z -= dt * (9 + i * 0.7);
      return true;
    },
    setWorking,
    dispose() {
      for (const m of made) m.dispose();
    },
  };
}
