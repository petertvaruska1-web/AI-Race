import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import type { BoardStage, BoardState } from "../src/games/boards/board.ts";
import { makeBridgeBoard } from "../src/games/boards/bridgeBoard.ts";
import { makeMazeBoard } from "../src/games/boards/mazeBoard.ts";

const color = "#4f8cff";
const state = (over: Partial<BoardState> = {}): BoardState => ({
  depth: 0,
  total: 10,
  misses: [],
  doors: 0,
  chosen: null,
  verdict: null,
  falling: false,
  ...over,
});
const named = (stage: BoardStage, prefix: string) => {
  const out: THREE.Object3D[] = [];
  stage.scene.traverse((o) => {
    if (o.name.startsWith(prefix)) out.push(o);
  });
  return out;
};
const one = (stage: BoardStage, name: string) => {
  const o = stage.scene.getObjectByName(name);
  if (!o) throw new Error(`no ${name}`);
  return o;
};
const settle = (stage: BoardStage) => {
  for (let i = 0; i < 400 && stage.update(i * 0.016, 0.016); i++);
};
const where = (o: THREE.Object3D) => o.getWorldPosition(new THREE.Vector3());

describe("challenge boards in 3D (§10.1)", () => {
  it("the maze lays out its path and puts the core on the deepest right answer", () => {
    const stage = makeMazeBoard({ color, still: false });
    stage.show(state({ depth: 3, total: 12 }));
    expect(named(stage, "tile-")).toHaveLength(12);
    settle(stage);
    const core = where(one(stage, "core"));
    const tile = where(one(stage, "tile-3"));
    expect(core.x).toBeCloseTo(tile.x, 1);
    expect(core.z).toBeCloseTo(tile.z, 1);
    stage.dispose();
  });

  it("marks each miss on its tile", () => {
    const stage = makeMazeBoard({ color, still: true });
    stage.show(state({ depth: 2, misses: [0, 2, 0] }));
    expect(named(stage, "miss-1-")).toHaveLength(2);
    expect(named(stage, "miss-0-")).toHaveLength(0);
    stage.dispose();
  });

  it("the chosen door lights only with a verdict", () => {
    const stage = makeMazeBoard({ color, still: true });
    stage.show(state({ depth: 1, doors: 3, chosen: 1, verdict: null }));
    expect(named(stage, "door-").filter((o) => o.visible && /^door-\d$/.test(o.name))).toHaveLength(
      3,
    );
    const panel = () => one(stage, "door-1-panel") as THREE.Mesh;
    expect((panel().material as THREE.Material).name).toBe("door-picked");
    expect((one(stage, "door-0-panel") as THREE.Mesh).material).toHaveProperty("name", "door-dark");
    stage.show(state({ depth: 1, doors: 3, chosen: 1, verdict: false }));
    expect((panel().material as THREE.Material).name).toBe("door-wrong");
    stage.show(state({ depth: 2, doors: 0 }));
    expect(named(stage, "door-").filter((o) => o.visible && /^door-\d$/.test(o.name))).toHaveLength(
      0,
    );
    stage.dispose();
  });

  it("the bridge has a tile per right answer and drops one for a miss", () => {
    const stage = makeBridgeBoard({ color, still: false });
    stage.show(state({ depth: 4, total: 12 }));
    expect(named(stage, "tile-").filter((o) => o.visible)).toHaveLength(4);
    stage.show(state({ depth: 4, total: 12, falling: true }));
    const falling = one(stage, "falling");
    expect(falling.visible).toBe(true);
    const y = falling.position.y;
    stage.update(1, 0.1);
    expect(falling.position.y).toBeLessThan(y);
    stage.dispose();
  });

  it("a still board never animates", () => {
    const stage = makeMazeBoard({ color, still: true });
    stage.show(state({ depth: 4 }));
    expect(stage.update(0, 0.016)).toBe(false);
    const core = where(one(stage, "core"));
    expect(core.x).toBeCloseTo(where(one(stage, "tile-4")).x, 3);
    const bridge = makeBridgeBoard({ color, still: true });
    bridge.show(state({ depth: 2, falling: true }));
    expect(bridge.update(0, 0.016)).toBe(false);
    stage.dispose();
    bridge.dispose();
  });

  it("frees the boards", () => {
    for (const make of [makeMazeBoard, makeBridgeBoard]) {
      const stage = make({ color, still: false });
      stage.show(state({ depth: 3, doors: 2, misses: [1] }));
      const spies: ReturnType<typeof vi.spyOn>[] = [];
      stage.scene.traverse((o) => {
        const m = o as THREE.Mesh;
        if (m.isMesh) spies.push(vi.spyOn(m.geometry, "dispose"));
      });
      stage.dispose();
      for (const s of spies) expect(s).toHaveBeenCalled();
    }
  });
});
