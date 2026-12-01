import type * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import { builtFraction, makeBuildingStage } from "../src/datacenter/buildingStage.ts";

const lit = (scene: THREE.Scene) =>
  [...Array(6).keys()].filter((i) => scene.getObjectByName(`floor-${i}`)?.userData.lit === true)
    .length;
const scaffolds = (scene: THREE.Scene) =>
  [...Array(6).keys()].filter((i) => scene.getObjectByName(`scaffold-${i}`)?.visible).length;

describe("the data center as a 3D building (§8.4)", () => {
  it("lights floors as the building is built", () => {
    const stage = makeBuildingStage({ floors: 6, built: 0.5, still: true, color: "#4f8cff" });
    expect(lit(stage.scene)).toBe(3);
    stage.setBuilt(1);
    expect(lit(stage.scene)).toBe(6);
    stage.dispose();
  });

  it("keeps scaffolding on unbuilt floors only", () => {
    const stage = makeBuildingStage({ floors: 6, built: 2 / 6, still: true, color: "#4f8cff" });
    expect(scaffolds(stage.scene)).toBe(4);
    stage.setBuilt(1);
    expect(scaffolds(stage.scene)).toBe(0);
    stage.dispose();
  });

  it("changes in place across game days", () => {
    const stage = makeBuildingStage({ floors: 6, built: 0.2, still: true, color: "#4f8cff" });
    const floor = stage.scene.getObjectByName("floor-0");
    stage.setBuilt(0.7);
    expect(stage.scene.getObjectByName("floor-0")).toBe(floor);
    stage.dispose();
  });

  it("says how far a data center is built on a game day", () => {
    const dc = { startDay: 10, openDay: 40, open: false };
    expect(builtFraction(dc, 10)).toBe(0);
    expect(builtFraction(dc, 25)).toBe(0.5);
    expect(builtFraction({ ...dc, open: true }, 30)).toBe(1);
    expect(builtFraction(dc, 99)).toBe(1);
  });

  it("frees the building", () => {
    const stage = makeBuildingStage({ floors: 6, built: 0.5, still: true, color: "#4f8cff" });
    const spies: ReturnType<typeof vi.spyOn>[] = [];
    stage.scene.traverse((o) => {
      const m = o as THREE.Mesh;
      if (m.isMesh) spies.push(vi.spyOn(m.geometry, "dispose"));
    });
    stage.dispose();
    for (const s of spies) expect(s).toHaveBeenCalled();
  });
});
