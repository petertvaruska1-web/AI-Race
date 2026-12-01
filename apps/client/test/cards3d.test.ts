import type * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import { fansFor, makeCardStage } from "../src/cards/cardStage.ts";

const fans = (scene: THREE.Scene) => {
  const out: THREE.Object3D[] = [];
  scene.traverse((o) => {
    if (o.name.startsWith("fan-")) out.push(o);
  });
  return out;
};

describe("graphics cards in 3D (§8.4)", () => {
  it("builds a card with its fans, three on a big card", () => {
    expect(fansFor(12_288)).toBe(3);
    expect(fansFor(6_144)).toBe(2);
    const stage = makeCardStage({ fans: 3, working: true, still: false, color: "#4f8cff" });
    expect(fans(stage.scene)).toHaveLength(3);
    stage.dispose();
  });

  it("turns its fans only while it works and the graphics aren't lighter", () => {
    const stage = makeCardStage({ fans: 2, working: true, still: false, color: "#4f8cff" });
    const fan = fans(stage.scene)[0] as THREE.Object3D;
    expect(stage.update(1, 0.1)).toBe(true);
    const turned = fan.rotation.z;
    expect(turned).not.toBe(0);
    stage.setWorking(false);
    expect(stage.update(1.1, 0.1)).toBe(false);
    expect(fan.rotation.z).toBe(turned);
    stage.dispose();
    const still = makeCardStage({ fans: 2, working: true, still: true, color: "#4f8cff" });
    expect(still.update(1, 0.1)).toBe(false);
    expect((fans(still.scene)[0] as THREE.Object3D).rotation.z).toBe(0);
    still.dispose();
  });

  it("frees the card", () => {
    const stage = makeCardStage({ fans: 3, working: true, still: false, color: "#4f8cff" });
    const spies: ReturnType<typeof vi.spyOn>[] = [];
    stage.scene.traverse((o) => {
      const m = o as THREE.Mesh;
      if (m.isMesh) spies.push(vi.spyOn(m.geometry, "dispose"));
    });
    stage.dispose();
    for (const s of spies) expect(s).toHaveBeenCalled();
  });
});
