import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import { makeTrophyStage } from "../src/trophies/trophyStage.ts";

const trophies = (scene: THREE.Scene) =>
  scene.children
    .flatMap((o) => (o.name === "shelf" ? o.children : []))
    .filter((o) => o.name.startsWith("trophy-"));

describe("trophies in 3D on a lit shelf", () => {
  it("puts one trophy on the shelf per earned milestone, and only those (R5)", () => {
    const stage = makeTrophyStage(["firstPaying", "numberOne", "firstFact"], { still: true });
    expect(trophies(stage.scene).map((t) => t.name)).toEqual([
      "trophy-firstPaying",
      "trophy-numberOne",
      "trophy-firstFact",
    ]);
    stage.dispose();
  });

  it("each trophy carries its milestone's picture on a plate (built without a canvas too)", () => {
    const stage = makeTrophyStage(["firstPaying", "gradeA"], { still: true });
    expect(stage.scene.getObjectByName("plate-firstPaying")).toBeTruthy();
    expect(stage.scene.getObjectByName("plate-gradeA")).toBeTruthy();
    stage.dispose();
  });

  it("adds a newly earned trophy without rebuilding the rest", () => {
    const stage = makeTrophyStage(["firstPaying"], { still: true });
    const first = stage.scene.getObjectByName("trophy-firstPaying");
    stage.setEarned(["firstPaying", "gradeA"]);
    expect(stage.scene.getObjectByName("trophy-firstPaying")).toBe(first);
    expect(stage.scene.getObjectByName("trophy-gradeA")).toBeTruthy();
    expect(trophies(stage.scene)).toHaveLength(2);
    stage.dispose();
  });

  it("holds twelve trophies in view", () => {
    const all = [
      "firstSentence",
      "firstFact",
      "firstProgram",
      "customers1k",
      "customers100k",
      "customers1m",
      "firstPaying",
      "firstProfit",
      "numberOne",
      "beatArch",
      "dataCenter",
      "gradeA",
    ] as const;
    const stage = makeTrophyStage([...all], { still: true });
    stage.scene.updateMatrixWorld(true);
    stage.camera.updateMatrixWorld(true);
    stage.camera.updateProjectionMatrix();
    for (const t of trophies(stage.scene)) {
      const p = new THREE.Vector3();
      t.getWorldPosition(p);
      const ndc = p.project(stage.camera);
      expect(Math.abs(ndc.x)).toBeLessThanOrEqual(1);
      expect(Math.abs(ndc.y)).toBeLessThanOrEqual(1);
    }
    stage.dispose();
  });

  it("frees the shelf", () => {
    const stage = makeTrophyStage(["firstPaying", "numberOne"], { still: true });
    const spies: ReturnType<typeof vi.spyOn>[] = [];
    stage.scene.traverse((o) => {
      const m = o as THREE.Mesh;
      if (m.isMesh) spies.push(vi.spyOn(m.geometry, "dispose"));
    });
    expect(spies.length).toBeGreaterThan(0);
    stage.dispose();
    for (const s of spies) expect(s).toHaveBeenCalled();
  });
});
