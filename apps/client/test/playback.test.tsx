import type { MinigameStep, WorldView } from "@airace/protocol";
import { act, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Toasts } from "../src/components/Toasts.tsx";
import { type Beat, stepBeats } from "../src/games/director.ts";
import { usePlayback } from "../src/games/usePlayback.ts";
import { usePlaybackStore } from "../src/store/playback.ts";
import { rivalWorld, viewOf } from "./views.ts";

const step = (attempt: number): MinigameStep => ({
  attempt,
  depth: attempt,
  retry: 0,
  itemId: "i",
  band: 0,
  typed: false,
  prompt: "Q",
  display: {},
  options: ["water", "salt"],
  answerIndex: 0,
  choice: 0,
  sure: [0.7, 0.3],
  reply: null,
  points: null,
  ruleMet: null,
  correct: true,
  lives: 3,
});

let api: ReturnType<typeof usePlayback> | null = null;
function Probe(o: { id: string; beats: Beat[][]; live: boolean; active: boolean }) {
  api = usePlayback(o);
  return (
    <p data-testid="head">
      {`${api.head.index}:${api.head.phase}:${api.head.ended ? "end" : "on"}:${api.waiting ? "wait" : "go"}`}
    </p>
  );
}
const head = () => screen.getByTestId("head").textContent;
const beats = (n: number) => Array.from({ length: n }, (_, i) => stepBeats(step(i), "quiz"));
const pass = (ms: number) =>
  act(() => {
    vi.advanceTimersByTime(ms);
  });

beforeEach(() => {
  vi.useFakeTimers();
  usePlaybackStore.setState({ watching: [] });
});
afterEach(() => {
  vi.useRealTimers();
  api = null;
});

describe("challenge playback (§10.1)", () => {
  it("plays a step's beats on the tick, twice as fast with Faster", () => {
    render(<Probe id="r1" beats={beats(2)} live={false} active />);
    expect(head()).toBe("0:question:on:go");
    pass(1200);
    expect(head()).toBe("0:thinking:on:go");
    act(() => api?.setFaster(true));
    pass(550);
    expect(head()).toBe("0:answer:on:go");
    expect(api?.faster).toBe(true);
  });

  it("waits at the live edge while the AI is still playing", () => {
    const one = beats(1);
    const { rerender } = render(<Probe id="r1" beats={one} live active />);
    pass(6000);
    expect(head()).toBe("1:move:on:wait");
    rerender(<Probe id="r1" beats={beats(2)} live active />);
    pass(100);
    expect(head()).toBe("1:question:on:go");
  });

  it("Skip shows everything at once", () => {
    render(<Probe id="r1" beats={beats(3)} live={false} active />);
    act(() => api?.skip());
    expect(head()).toMatch(/^3:.*:end/);
    expect(api?.skipped).toBe(true);
    expect(usePlaybackStore.getState().watching).toEqual([]);
  });

  it("is watched while it plays, and not once it ends or the player leaves", () => {
    const { unmount } = render(<Probe id="r1" beats={beats(1)} live={false} active />);
    pass(100);
    expect(usePlaybackStore.getState().watching).toEqual(["r1"]);
    pass(6000);
    expect(head()).toMatch(/end/);
    expect(usePlaybackStore.getState().watching).toEqual([]);
    unmount();
    render(<Probe id="r2" beats={beats(2)} live={false} active />);
    pass(100);
    expect(usePlaybackStore.getState().watching).toEqual(["r2"]);
  });

  it("a run that had already ended shows at once and isn't watched", () => {
    render(<Probe id="r1" beats={beats(4)} live={false} active={false} />);
    expect(head()).toMatch(/^4:.*:end/);
    pass(500);
    expect(usePlaybackStore.getState().watching).toEqual([]);
  });

  it("holds battle slips while a challenge is watched, then lets them in", () => {
    const before = viewOf(rivalWorld());
    const company = before.me.company;
    const arch = before.companies.find((c) => c.rival?.archetype);
    if (!company || !arch) throw new Error("no company");
    const won: WorldView = {
      ...before,
      me: {
        ...before.me,
        company: {
          ...company,
          battles: [
            {
              id: "b9",
              day: 20,
              skill: "coding",
              rivalId: arch.id,
              mine: { productId: "p1", versionId: "v1", productName: "Spark" },
              theirs: { productId: "x", versionId: "y", productName: "Titan" },
              status: "done",
              rounds: [0, 1, 2].map((k) => ({
                prompt: "Q",
                expected: null,
                mine: { reply: "a", score: k < 2 ? 1 : 0 },
                theirs: { reply: "b", score: k < 2 ? 0 : 1 },
                votes: null,
              })),
              outcome: "win",
              pointsChange: 16,
              opponentKind: "rival",
              defending: false,
            },
          ],
        },
      },
    };
    const { rerender } = render(<Toasts view={before} />);
    act(() => usePlaybackStore.getState().watch("run-1"));
    rerender(<Toasts view={won} />);
    expect(screen.queryByText(/won the coding battle/)).toBeNull();
    act(() => usePlaybackStore.getState().unwatch("run-1"));
    expect(screen.getByText(/won the coding battle/)).toBeTruthy();
  });
});
