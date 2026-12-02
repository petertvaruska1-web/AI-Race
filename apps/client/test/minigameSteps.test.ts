import type { MinigameStep } from "@airace/protocol";
import { describe, expect, it } from "vitest";
import { withStep } from "../src/games/useMinigame.ts";

const step = (attempt: number, reply = "a"): MinigameStep => ({
  attempt,
  depth: attempt,
  retry: 0,
  itemId: "i",
  band: 0,
  typed: true,
  prompt: "Q",
  display: {},
  options: null,
  answerIndex: null,
  choice: null,
  sure: null,
  reply,
  points: null,
  ruleMet: null,
  correct: true,
  lives: 3,
});

describe("a run's steps as they stream", () => {
  it("keeps them in play order when a rerun sends an attempt again", () => {
    let steps = [0, 1, 2].map((i) => step(i));
    steps = withStep(steps, step(0, "again"));
    expect(steps.map((s) => s.attempt)).toEqual([0, 1, 2]);
    expect(steps[0]?.reply).toBe("again");
    steps = withStep(steps, step(3));
    expect(steps.map((s) => s.attempt)).toEqual([0, 1, 2, 3]);
  });
});
