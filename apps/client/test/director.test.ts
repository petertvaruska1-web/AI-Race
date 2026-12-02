import type { MinigameStep } from "@airace/protocol";
import { describe, expect, it } from "vitest";
import {
  answerText,
  mergeBeats,
  playhead,
  roundBeats,
  stepBeats,
  timelineMs,
  typedLength,
} from "../src/games/director.ts";

const step = (over: Partial<MinigameStep> = {}): MinigameStep => ({
  attempt: 0,
  depth: 0,
  retry: 0,
  itemId: "i",
  band: 0,
  typed: false,
  prompt: "What is H2O?",
  display: {},
  options: ["water", "salt", "air", "gold"],
  answerIndex: 0,
  choice: 0,
  sure: [0.6, 0.2, 0.1, 0.1],
  reply: null,
  points: null,
  ruleMet: null,
  correct: true,
  lives: 3,
  ...over,
});

describe("the challenge director (§10.1)", () => {
  it("a short multiple-choice step takes about five seconds", () => {
    const ms = timelineMs([stepBeats(step(), "quiz")]);
    expect(ms).toBeGreaterThanOrEqual(4500);
    expect(ms).toBeLessThanOrEqual(5500);
  });

  it("a twelve-step game takes about a minute", () => {
    const beats = Array.from({ length: 12 }, (_, i) => stepBeats(step({ attempt: i }), "bridge"));
    const ms = timelineMs(beats);
    expect(ms).toBeGreaterThanOrEqual(50_000);
    expect(ms).toBeLessThanOrEqual(70_000);
  });

  it("three typed stories take about a minute", () => {
    const story = (i: number) =>
      step({ attempt: i, options: null, choice: null, sure: null, reply: "x".repeat(300) });
    const ms = timelineMs([0, 1, 2].map((i) => stepBeats(story(i), "story")));
    expect(ms).toBeGreaterThanOrEqual(50_000);
    expect(ms).toBeLessThanOrEqual(75_000);
  });

  it("the playhead walks the beats in order", () => {
    const beats = [stepBeats(step(), "quiz"), stepBeats(step({ attempt: 1 }), "quiz")];
    expect(playhead(beats, 0)).toEqual({ index: 0, phase: "question", into: 0, ended: false });
    const mid = playhead(beats, 1200 + 1000 + 300);
    expect(mid.index).toBe(0);
    expect(mid.phase).toBe("answer");
    const total = timelineMs(beats);
    expect(playhead(beats, total)).toMatchObject({ index: 2, ended: true });
    expect(playhead(beats, total + 5000)).toMatchObject({ index: 2, ended: true });
    expect(playhead(beats, Number.POSITIVE_INFINITY)).toMatchObject({ ended: true });
    expect(playhead([], 0)).toMatchObject({ index: 0, ended: true });
  });

  it("an answer types out over its beat, never longer than it is", () => {
    const beats = [stepBeats(step(), "quiz"), stepBeats(step({ attempt: 1 }), "quiz")];
    const answerMs = beats[0]?.find((b) => b.phase === "answer")?.ms ?? 0;
    expect(typedLength("water", playhead(beats, 1000), 0)).toBe(0);
    expect(typedLength("water", playhead(beats, 2200 + answerMs / 2), 0)).toBe(3);
    expect(typedLength("water", playhead(beats, 2200 + answerMs + 10), 0)).toBe(5);
    expect(typedLength("water", playhead(beats, 2200 + answerMs / 2), 1)).toBe(0);
    expect(typedLength("water", playhead(beats, Number.POSITIVE_INFINITY), 1)).toBe(5);
  });

  it("the answer is the AI's own words or its own choice", () => {
    expect(answerText(step({ reply: "H two O" }))).toBe("H two O");
    expect(answerText(step({ choice: 2 }))).toBe("air");
    expect(answerText(step({ options: null, choice: null }))).toBe("");
  });

  it("a duel's step lasts as long as the slower side", () => {
    const short = stepBeats(step(), "quiz");
    const long = stepBeats(step({ reply: "y".repeat(70) }), "quiz");
    const extra = stepBeats(step({ attempt: 1 }), "quiz");
    const merged = mergeBeats([[short], [long, extra]]);
    expect(merged).toHaveLength(2);
    const answer = (b: typeof short) => b.find((x) => x.phase === "answer")?.ms;
    expect(answer(merged[0] ?? [])).toBe(answer(long));
    expect(merged[1]).toEqual(extra);
  });

  it("a battle round types the longer reply", () => {
    const beats = roundBeats("a".repeat(64), "b");
    expect(beats.find((b) => b.phase === "answer")?.ms).toBe(2000);
    expect(beats.map((b) => b.phase)).toEqual(["question", "answer", "verdict"]);
  });
});
