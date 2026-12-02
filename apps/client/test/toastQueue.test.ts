import { describe, expect, it } from "vitest";
import { slipTurn, trimSlips } from "../src/components/Toasts.tsx";

const slip = (id: string) => ({ id });

describe("the slip queue", () => {
  it("shows three at a time, the player's own results first", () => {
    const all = ["n1", "report-2027-05", "n2", "milestone-gradeA"].map(slip);
    const { visible } = slipTurn(all, new Map(), 0);
    expect(visible.map((s) => s.id)).toEqual(["report-2027-05", "milestone-gradeA", "n1"]);
  });

  it("lets each slip go seven seconds after it appeared, however many arrive behind it", () => {
    const all = ["a", "b", "c", "d", "e"].map(slip);
    const shownAt = new Map([
      ["a", 0],
      ["b", 0],
      ["c", 2000],
    ]);
    const turn = slipTurn(all, shownAt, 7000);
    expect(turn.expired).toEqual(["a", "b"]);
    expect(turn.nextIn).toBe(2000);
  });

  it("times a slip from the moment it is shown, not from when it arrived", () => {
    const all = ["a", "b", "c", "d"].map(slip);
    const turn = slipTurn(all, new Map(), 5000);
    expect(turn.expired).toEqual([]);
    expect(turn.nextIn).toBe(7000);
  });

  it("keeps the queue to twenty, dropping the least important", () => {
    const all = [
      ...Array.from({ length: 22 }, (_, i) => slip(`news-${i}`)),
      slip("report-a"),
      slip("report-b"),
      slip("report-c"),
    ];
    const kept = trimSlips(all).map((s) => s.id);
    expect(kept).toHaveLength(20);
    expect(kept).toContain("report-c");
    expect(kept).toContain("news-0");
    expect(kept).not.toContain("news-21");
  });
});
