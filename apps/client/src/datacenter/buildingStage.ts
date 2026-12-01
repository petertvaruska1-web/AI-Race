import * as THREE from "three";
import type { Stage3D } from "../three/engine.ts";
import { darkMetal, glowing, metal } from "../three/materials.ts";

// The data center in 3D (design §8.4): a building of glass and metal whose floors light up as it
// is built, their server racks glowing in the company's lamp color, scaffolding around the floors
// still to come.

const FLOOR_H = 0.46;
const WIDTH = 1.7;
const DEPTH = 1.1;

/** How far a data center is built on `day`: 0 when work starts, 1 from the day it opens. */
export function builtFraction(
  dc: { startDay: number; openDay: number; open: boolean },
  day: number,
): number {
  if (dc.open || day >= dc.openDay) return 1;
  const span = Math.max(1, dc.openDay - dc.startDay);
  return Math.max(0, Math.min(1, (day - dc.startDay) / span));
}

export type BuildingStage = Stage3D & { setBuilt(fraction: number): void };

/** Builds a data center of `floors` floors, `built` (0..1) of them lit. */
export function makeBuildingStage(o: {
  floors: number;
  built: number;
  still: boolean;
  color: string;
}): BuildingStage {
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 80);
  const made: { dispose(): void }[] = [];
  const keep = <T extends { dispose(): void }>(x: T): T => {
    made.push(x);
    return x;
  };

  const key = new THREE.DirectionalLight(0xffffff, 2);
  key.position.set(-3, 5, 4);
  const fill = new THREE.DirectionalLight(0x9fb8ff, 0.8);
  fill.position.set(4, 2, -3);
  scene.add(key, fill, new THREE.AmbientLight(0xffffff, 0.3));

  const building = new THREE.Group();
  building.name = "building";
  building.rotation.y = -0.55;
  scene.add(building);

  const glass = keep(
    new THREE.MeshStandardMaterial({ color: 0x17202c, metalness: 0.7, roughness: 0.18 }),
  );
  const lamp = glowing(o.color, 2.2);
  const off = darkMetal();

  const slab = new THREE.Mesh(keep(new THREE.BoxGeometry(WIDTH + 0.5, 0.1, DEPTH + 0.5)), metal());
  slab.position.y = -0.05;
  building.add(slab);

  const box = keep(new THREE.BoxGeometry(WIDTH, FLOOR_H - 0.04, DEPTH));
  const bandFront = keep(new THREE.BoxGeometry(WIDTH - 0.12, 0.16, 0.02));
  const bandSide = keep(new THREE.BoxGeometry(0.02, 0.16, DEPTH - 0.12));
  const pole = keep(new THREE.CylinderGeometry(0.012, 0.012, FLOOR_H, 5));
  const bar = keep(new THREE.CylinderGeometry(0.01, 0.01, WIDTH + 0.24, 5));

  const floors = Array.from({ length: o.floors }, (_, i) => {
    const floor = new THREE.Group();
    floor.name = `floor-${i}`;
    floor.position.y = i * FLOOR_H + FLOOR_H / 2;
    floor.add(new THREE.Mesh(box, glass));
    const front = new THREE.Mesh(bandFront, off);
    front.position.set(0, 0, DEPTH / 2 + 0.011);
    const side = new THREE.Mesh(bandSide, off);
    side.position.set(WIDTH / 2 + 0.011, 0, 0);
    const bands = [front, side];
    for (const b of bands) floor.add(b);

    // Scaffolding: four poles and a rail around a floor still to be built.
    const scaffold = new THREE.Group();
    scaffold.name = `scaffold-${i}`;
    for (const [x, z] of [
      [-1, -1],
      [1, -1],
      [-1, 1],
      [1, 1],
    ] as const) {
      const p = new THREE.Mesh(pole, metal());
      p.position.set((x * (WIDTH + 0.24)) / 2, 0, (z * (DEPTH + 0.24)) / 2);
      scaffold.add(p);
    }
    for (const z of [-1, 1]) {
      const r = new THREE.Mesh(bar, metal());
      r.rotation.z = Math.PI / 2;
      r.position.set(0, FLOOR_H / 2 - 0.02, (z * (DEPTH + 0.24)) / 2);
      scaffold.add(r);
    }
    floor.add(scaffold);
    building.add(floor);
    return { floor, bands, scaffold };
  });

  // The roof: cooling units and a beacon.
  const top = o.floors * FLOOR_H;
  const unit = keep(new THREE.BoxGeometry(0.34, 0.14, 0.34));
  for (const x of [-0.45, 0, 0.45]) {
    const u = new THREE.Mesh(unit, metal());
    u.position.set(x, top + 0.07, -0.15);
    building.add(u);
  }
  // Its own material: the beacon blinks, and the shared glowing materials must not.
  const beaconLight = keep(
    new THREE.MeshStandardMaterial({ color: 0x101010, emissive: 0xff5a4d, emissiveIntensity: 3 }),
  );
  const beacon = new THREE.Mesh(keep(new THREE.SphereGeometry(0.05, 12, 8)), beaconLight);
  beacon.position.set(0.6, top + 0.32, 0.3);
  const mast = new THREE.Mesh(keep(new THREE.CylinderGeometry(0.012, 0.012, 0.3, 5)), metal());
  mast.position.set(0.6, top + 0.15, 0.3);
  building.add(beacon, mast);

  function setBuilt(fraction: number): void {
    const count = Math.floor(fraction * o.floors + 1e-6);
    floors.forEach(({ floor, bands, scaffold }, i) => {
      const on = i < count;
      floor.userData.lit = on;
      for (const b of bands) b.material = on ? lamp : off;
      scaffold.visible = !on;
    });
    beacon.visible = count >= o.floors;
  }
  setBuilt(o.built);

  // Seen from a little above, the whole building with room around it.
  const height = top + 0.5;
  const fov = THREE.MathUtils.degToRad(camera.fov / 2);
  const distance = Math.max(height / 2 / Math.tan(fov), (WIDTH + 1) / 2 / Math.tan(fov)) + 1.6;
  camera.position.set(0, height * 0.62, distance);
  camera.lookAt(0, height * 0.42, 0);

  return {
    scene,
    camera,
    update(t) {
      if (o.still) return false;
      building.rotation.y = -0.55 + Math.sin(t * 0.25) * 0.12;
      beaconLight.emissiveIntensity = Math.sin(t * 4) > 0.6 ? 3 : 0.4;
      return true;
    },
    setBuilt,
    dispose() {
      for (const m of made) m.dispose();
    },
  };
}
