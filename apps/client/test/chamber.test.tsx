import type { MinigameStep } from "@airace/protocol";
import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ChallengeChamber } from "../src/games/Chamber.tsx";
import type { LiveRun } from "../src/games/useMinigame.ts";
import { usePlaybackStore } from "../src/store/playback.ts";
import { SCORES, trainedWorld, viewOf } from "./views.ts";

const quiz = (attempt: number, over: Partial<MinigameStep> = {}): MinigameStep => ({
  attempt,
  depth: attempt,
  retry: 0,
  itemId: `q-${attempt}`,
  band: 0,
  typed: false,
  prompt: "Question",
  display: {
    kind: "quiz",
    topic: "science",
    question: attempt === 0 ? "What is H2O?" : "What is NaCl?",
    shown: ["water", "salt"],
    struck: [],
  },
  options: ["water", "salt"],
  answerIndex: attempt === 0 ? 0 : 1,
  choice: attempt === 0 ? 0 : 1,
  sure: [0.7, 0.3],
  reply: null,
  points: null,
  ruleMet: null,
  correct: true,
  lives: 3,
  ...over,
});

const done = (a: MinigameStep[], b: MinigameStep[] | null = null): LiveRun => ({
  runId: "run-1",
  status: "done",
  steps: { a, b: b ?? [] },
  typing: {},
  result: {
    sides: {
      a: { steps: a, score: a.length, maxScore: 12 },
      ...(b ? { b: { steps: b, score: b.length, maxScore: 12 } } : {}),
    },
  } as LiveRun["result"],
  error: null,
});

const view = viewOf(trainedWorld(SCORES));
const chamber = (run: LiveRun, opponent: string | null = null) => (
  <ChallengeChamber
    view={view}
    game="quiz"
    difficulty="easy"
    run={run}
    opponent={opponent}
    best={null}
    onBack={() => {}}
  />
);
const pass = (ms: number) =>
  act(() => {
    vi.advanceTimersByTime(ms);
  });

beforeEach(() => {
  vi.useFakeTimers();
  usePlaybackStore.setState({ watching: [] });
});
afterEach(() => vi.useRealTimers());

describe("the challenge chamber (§10.1)", () => {
  it("holds a step back until its beats", () => {
    render(chamber(done([quiz(0), quiz(1)])));
    expect(screen.getByText("What is H2O?")).toBeTruthy();
    expect(screen.queryByText("Right!")).toBeNull();
    expect(screen.getByTestId("ai-answer").textContent).toBe("");
    pass(2000);
    expect(screen.getByTestId("ai-answer").textContent).toBe("");
    expect(screen.queryByText("Right!")).toBeNull();
    pass(850);
    expect(screen.getByTestId("ai-answer").textContent).toBe("water");
    expect(screen.getByText("Right!")).toBeTruthy();
    expect(screen.queryByTestId("result")).toBeNull();
    pass(7000);
    expect(screen.getByTestId("result")).toBeTruthy();
    expect(screen.getByTestId("score").textContent).toBe("2 of 12");
  });

  it("Skip to the result shows the end at once", () => {
    render(chamber(done([quiz(0), quiz(1)])));
    expect(screen.getByTestId("score").textContent).toBe("0 of 12");
    fireEvent.click(screen.getByRole("button", { name: "Skip to the result" }));
    expect(screen.getByTestId("result")).toBeTruthy();
    expect(screen.getByTestId("score").textContent).toBe("2 of 12");
    expect(screen.queryByRole("button", { name: "Skip to the result" })).toBeNull();
  });

  it("reads Leave until the result shows, then Play another", () => {
    render(chamber(done([quiz(0)])));
    expect(screen.getByRole("button", { name: "Leave" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Skip to the result" }));
    expect(screen.getByRole("button", { name: "Play another" })).toBeTruthy();
  });

  it("Faster is a toggle", () => {
    render(chamber(done([quiz(0)])));
    const faster = screen.getByRole("button", { name: "Faster" });
    expect(faster.getAttribute("aria-pressed")).toBe("false");
    fireEvent.click(faster);
    expect(faster.getAttribute("aria-pressed")).toBe("true");
  });

  it("says the AI is thinking while it hasn't sent the next step", () => {
    const run = { ...done([quiz(0)]), status: "running" as const, result: null };
    render(chamber(run));
    pass(6000);
    expect(screen.getByText("Your AI is thinking…")).toBeTruthy();
    expect(screen.queryByTestId("result")).toBeNull();
  });

  it("a duel's boards step together", () => {
    const mine = [quiz(0), quiz(1)];
    const theirs = [quiz(0, { correct: false, choice: 1, lives: 2 })];
    render(chamber(done(mine, theirs)));
    const yours = screen.getByRole("region", { name: "Your AI" });
    const rival = screen.getByRole("region", { name: "Their AI" });
    expect(within(yours).getByText("What is H2O?")).toBeTruthy();
    expect(within(rival).getByText("What is H2O?")).toBeTruthy();
    pass(5000);
    expect(within(yours).getByText("What is NaCl?")).toBeTruthy();
    expect(within(rival).getByText("What is H2O?")).toBeTruthy();
    expect(within(rival).queryByText("What is NaCl?")).toBeNull();
  });

  it("a live duel plays a step only once both AIs have sent it, and never replays one", () => {
    const live = (a: MinigameStep[], b: MinigameStep[]): LiveRun => ({
      ...done(a, b),
      status: "running",
      result: null,
    });
    const long = quiz(0, {
      reply: "Water, which is two hydrogens and one oxygen, as everyone knows.",
    });
    const { rerender } = render(chamber(live([quiz(0)], []), "rival-product"));
    // Both boards from the start of a duel, and nothing plays until both have answered.
    const yours = () => screen.getByRole("region", { name: "Your AI" });
    expect(screen.getByRole("region", { name: "Their AI" })).toBeTruthy();
    pass(6000);
    expect(within(yours()).queryByText("What is H2O?")).toBeNull();
    expect(screen.getByText("Your AI is thinking…")).toBeTruthy();
    rerender(chamber(live([quiz(0)], [long]), "rival-product"));
    pass(100);
    expect(within(yours()).getByText("What is H2O?")).toBeTruthy();
    pass(5500);
    expect(screen.getByTestId("score").textContent).toBe("1 of 12");
    // The next step from one side alone doesn't start it, nor undo the one played.
    rerender(chamber(live([quiz(0), quiz(1)], [long]), "rival-product"));
    pass(2000);
    expect(screen.getByTestId("score").textContent).toBe("1 of 12");
    expect(within(yours()).queryByText("What is NaCl?")).toBeNull();
  });
});
