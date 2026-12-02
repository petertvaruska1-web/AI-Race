import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import type { BoardStage, BoardState } from "../src/games/boards/board.ts";
import { makeBridgeBoard } from "../src/games/boards/bridgeBoard.ts";
import { makeDiceBoard } from "../src/games/boards/diceBoard.ts";
import { makeMazeBoard } from "../src/games/boards/mazeBoard.ts";
import { makeQuizBoard } from "../src/games/boards/quizBoard.ts";
import { makeSimonBoard } from "../src/games/boards/simonBoard.ts";

const color = "#4f8cff";
const fox = { words: "a fox", pic: "fox-head" as const };
const lost = { words: "who loses the way home", pic: "compass" as const };
const key = { words: 'use "key"', pic: "key" as const };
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

  it("the quiz stage has four lamps, the chosen one lit by its verdict, struck ones dark", () => {
    const stage = makeQuizBoard({ color, still: true });
    stage.show(state({ total: 12, lamps: ["struck", "wrong", "right", "off"] }));
    const look = (i: number) =>
      ((one(stage, `lamp-${i}`) as THREE.Mesh).material as THREE.Material).name;
    expect(look(0)).toBe("lamp-struck");
    expect(look(1)).toBe("lamp-wrong");
    expect(look(2)).toBe("lamp-right");
    expect(look(3)).toBe("lamp-off");
    stage.show(state({ total: 12, lamps: ["off", "chosen"] }));
    expect(look(1)).toBe("lamp-chosen");
    expect(one(stage, "lamp-3").parent?.visible).toBe(false);
    stage.dispose();
  });

  it("the prize ladder lights up to the depth", () => {
    const stage = makeQuizBoard({ color, still: true });
    stage.show(state({ depth: 5, total: 12, lamps: [] }));
    const rungs = named(stage, "rung-");
    expect(rungs).toHaveLength(12);
    const lit = rungs.filter(
      (r) => ((r as THREE.Mesh).material as THREE.Material).name === "rung-won",
    );
    expect(lit).toHaveLength(5);
    expect(((one(stage, "rung-5") as THREE.Mesh).material as THREE.Material).name).toBe("rung-now");
    stage.dispose();
  });

  it("Story Dice: three dice, rolled to their faces", () => {
    const stage = makeDiceBoard({ color, still: false });
    stage.show(state({ faces: [fox, lost, key], roll: 0 }));
    expect(named(stage, "die-").filter((o) => /^die-\d$/.test(o.name))).toHaveLength(3);
    expect(stage.update(0, 0.016)).toBe(true);
    settle(stage);
    expect(stage.update(10, 0.016)).toBe(false);
    const die = one(stage, "die-0");
    expect(die.rotation.x).toBeCloseTo(0, 3);
    expect(die.rotation.z).toBeCloseTo(0, 3);
    stage.show(state({ faces: [fox, lost, key], roll: 0 }));
    expect(stage.update(11, 0.016)).toBe(false);
    stage.show(state({ faces: [fox, lost, null], roll: 1 }));
    expect(stage.update(12, 0.016)).toBe(true);
    stage.dispose();
  });

  it("Story Dice: a still board lands at once", () => {
    const stage = makeDiceBoard({ color, still: true });
    stage.show(state({ faces: [fox, lost, null], roll: 0 }));
    expect(stage.update(0, 0.016)).toBe(false);
    stage.dispose();
  });

  it("Simon Says: cards flip up and light by their verdict", () => {
    const stage = makeSimonBoard({ color, still: false });
    stage.show(state({ cards: ["green", "red", "up"] }));
    expect(
      named(stage, "card-").filter((o) => o.visible && /^card-\d+$/.test(o.name)),
    ).toHaveLength(3);
    const light = (i: number) =>
      ((one(stage, `card-${i}-light`) as THREE.Mesh).material as THREE.Material).name;
    expect(light(0)).toBe("card-green");
    expect(light(1)).toBe("card-red");
    expect(light(2)).toBe("card-off");
    expect(stage.update(0, 0.016)).toBe(true);
    settle(stage);
    expect(one(stage, "card-2").rotation.y).toBeCloseTo(0, 2);
    stage.show(state({ cards: ["green", "red", "up", "down"] }));
    settle(stage);
    expect(Math.abs(one(stage, "card-3").rotation.y)).toBeCloseTo(Math.PI, 2);
    stage.dispose();
  });

  it("Simon Says: a still board flips at once", () => {
    const stage = makeSimonBoard({ color, still: true });
    stage.show(state({ cards: ["up"] }));
    expect(stage.update(0, 0.016)).toBe(false);
    expect(one(stage, "card-0").rotation.y).toBeCloseTo(0, 5);
    stage.dispose();
  });

  it("frees the boards", () => {
    for (const make of [
      makeMazeBoard,
      makeBridgeBoard,
      makeQuizBoard,
      makeDiceBoard,
      makeSimonBoard,
    ]) {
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
