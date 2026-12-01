import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import { makeCoreStage } from "../src/core/coreStage.ts";
import { makeLookLayer, ORB_LOOKS } from "../src/core/looks.ts";
import { orbParams } from "../src/orb/params.ts";
import { SCORED } from "./orbInputs.ts";

const COLORS = { main: new THREE.Color("#3b82f6"), second: new THREE.Color("#f472b6") };

/** The farthest any vertex of the group reaches from the core's centre. */
function farthest(group: THREE.Object3D): number {
  group.updateMatrixWorld(true);
  let most = 0;
  const v = new THREE.Vector3();
  group.traverse((o) => {
    const geometry = (o as THREE.Mesh).geometry as THREE.BufferGeometry | undefined;
    const position = geometry?.getAttribute?.("position");
    if (!position) return;
    for (let i = 0; i < position.count; i++) {
      v.fromBufferAttribute(position, i).applyMatrix4(o.matrixWorld);
      most = Math.max(most, v.length());
    }
  });
  return most;
}

describe("orb styles worn by the 3D core (C65)", () => {
  it("builds each orb style as its own 3D layer in reach", () => {
    expect(ORB_LOOKS).toEqual([
      "orb:nebula",
      "orb:crystal",
      "orb:plasma",
      "orb:aurora",
      "orb:supernova",
    ]);
    for (const look of ORB_LOOKS) {
      const layer = makeLookLayer(look, COLORS, 4.5);
      expect(layer?.group.name).toBe(`look-${look.slice(4)}`);
      expect(layer?.group.children.length).toBeGreaterThan(0);
      expect(farthest(layer?.group ?? new THREE.Group())).toBeLessThanOrEqual(5.05);
      layer?.dispose();
    }
  });

  it("has no layer for the classic orb", () => {
    expect(makeLookLayer("orb:classic", COLORS, 3)).toBeNull();
    expect(makeLookLayer("orb:unknown", COLORS, 3)).toBeNull();
  });

  it("frees a layer's geometry and materials", () => {
    for (const look of ORB_LOOKS) {
      const layer = makeLookLayer(look, COLORS, 3);
      if (!layer) throw new Error(look);
      const spies: ReturnType<typeof vi.spyOn>[] = [];
      layer.group.traverse((o) => {
        const m = o as THREE.Mesh;
        // A sprite's plane is three.js's own, shared by every sprite: never freed by a layer.
        if (m.geometry && !(o instanceof THREE.Sprite)) spies.push(vi.spyOn(m.geometry, "dispose"));
        const materials = Array.isArray(m.material) ? m.material : m.material ? [m.material] : [];
        for (const mat of materials) spies.push(vi.spyOn(mat, "dispose"));
      });
      expect(spies.length).toBeGreaterThan(0);
      layer.dispose();
      for (const spy of spies) expect(spy).toHaveBeenCalled();
    }
  });

  it("switches the core's look without rebuilding an unchanged one", () => {
    const stage = makeCoreStage(orbParams(SCORED), { still: true });
    stage.setLook("orb:aurora");
    const aurora = stage.scene.getObjectByName("look-aurora");
    expect(aurora).toBeTruthy();
    stage.setLook("orb:aurora");
    expect(stage.scene.getObjectByName("look-aurora")).toBe(aurora);
    stage.setLook("orb:crystal");
    expect(stage.scene.getObjectByName("look-aurora")).toBeUndefined();
    expect(stage.scene.getObjectByName("look-crystal")).toBeTruthy();
    stage.setLook("orb:classic");
    expect(stage.scene.getObjectByName("look-crystal")).toBeUndefined();
    stage.dispose();
  });

  it("wears the look it was built with", () => {
    const stage = makeCoreStage(orbParams(SCORED), { still: true, look: "orb:plasma" });
    expect(stage.scene.getObjectByName("look-plasma")).toBeTruthy();
    stage.dispose();
  });
});
