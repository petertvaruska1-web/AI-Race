import type { WorldView } from "@airace/protocol";
import { BALANCE_TEST } from "@airace/sim";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { type GuideFacts, type GuideMark, guideStep } from "../src/guide/steps.ts";
import { guideKey, useGuide } from "../src/guide/store.ts";
import {
  apply,
  command,
  launchedWorld,
  runningWorld,
  ticks,
  trainedWorld,
  viewOf,
} from "./views.ts";

const BALANCE_TEST_PLAN = BALANCE_TEST.defaultPlan;

function facts(marks: GuideMark[] = [], noCard = false): GuideFacts {
  return { marks: new Set(marks), noCard };
}

const none = new Set<never>();

describe("the guide's steps follow what the player really does", () => {
  it("starts a new company at its reading list", () => {
    const step = guideStep(viewOf(runningWorld()), facts(), none);
    expect(step?.id).toBe("lab");
    expect(step?.tab).toBe("lab");
    expect(step?.target).toBe("reading");
    expect(step?.line).toMatch(/^Welcome!/);
  });

  it("moves to Start training once the player looked past the reading", () => {
    const step = guideStep(viewOf(runningWorld()), facts(["labNext"]), none);
    expect(step?.id).toBe("train");
    expect(step?.target).toBe("start-training");
  });

  it("asks for the computer first when none can train", () => {
    const step = guideStep(viewOf(runningWorld()), facts(["labNext"], true), none);
    expect(step?.id).toBe("train");
    expect(step?.target).toBe("connect-computer");
    expect(step?.tab).toBeNull();
    expect(step?.line).toMatch(/Connect your computer/);
  });

  it("watches the run while it trains, and says so when it failed", () => {
    const training = apply(
      runningWorld(),
      command("u1", { type: "startTraining", plan: BALANCE_TEST_PLAN }, "r1"),
    );
    const step = guideStep(viewOf(training), facts(), none);
    expect(step?.id).toBe("learning");
    expect(step?.line).toMatch(/^It's learning!/);

    const failed = apply(training, {
      kind: "system",
      event: { type: "trainingFailed", runId: "r1", reason: "The card went away." },
    });
    const after = guideStep(viewOf(failed), facts(), none);
    expect(after?.id).toBe("learning");
    expect(after?.target).toBe("start-training");
    expect(after?.line).toMatch(/try again/);
  });

  it("sends a new AI to the Playground, then to its scores, then to launch", () => {
    const view = viewOf(trainedWorld());
    expect(guideStep(view, facts(), none)?.id).toBe("chat");
    expect(guideStep(view, facts(["chatSent"]), none)?.id).toBe("scores");
    expect(guideStep(view, facts(["chatSent", "benchSeen"]), none)?.id).toBe("launch");
  });

  it("waits for launch day, then for the first customers", () => {
    const countdown = apply(
      trainedWorld({ language: 50 }),
      command(
        "u1",
        {
          type: "launchProduct",
          versionId: "v1",
          name: "Spark",
          plans: ["free"],
          countdownDays: 3,
        },
        "p1",
      ),
    );
    const step = guideStep(viewOf(countdown), facts(), none);
    expect(step?.id).toBe("customers");
    expect(step?.line).toMatch(/Launch day is coming/);
    const live = ticks(countdown, 4);
    const liveStep = guideStep(viewOf(live), facts(), none);
    if (liveStep) expect(liveStep.line).toMatch(/live/);
  });

  it("asks for nothing a returning player has already done", () => {
    // Launched with customers: chat and scores count as done even without their marks.
    const view = viewOf(launchedWorld(8));
    expect((view.me.company?.customers.total ?? 0) > 0).toBe(true);
    expect(guideStep(view, facts(), none)).toBeNull();
  });

  it("skips what the player skipped, and waits while a later step can't happen yet", () => {
    const view = viewOf(runningWorld());
    expect(guideStep(view, facts(), new Set(["lab"]))?.id).toBe("train");
    // Training skipped too: nothing to watch until a run exists.
    expect(guideStep(view, facts(), new Set(["lab", "train"]))).toBeNull();
  });

  it("says nothing before the company exists", () => {
    const view: WorldView = { ...viewOf(runningWorld()), me: { userId: "u9", company: null } };
    expect(guideStep(view, facts(), none)).toBeNull();
  });
});

describe("the guide remembers each player's progress", () => {
  beforeEach(() => {
    localStorage.clear();
    useGuide.getState().load("u1");
  });

  it("is on for a new player and keeps skips, marks and the switch", () => {
    const g = useGuide.getState();
    expect(g.saved.off).toBe(false);
    g.skip("w1", "lab");
    g.mark("w1", "chatSent");
    g.mark("w1", "chatSent");
    expect(useGuide.getState().saved.worlds.w1).toEqual({
      skipped: ["lab"],
      marks: ["chatSent"],
      finale: null,
    });
    g.skipAll();
    expect(useGuide.getState().saved.off).toBe(true);
    useGuide.getState().load("u1");
    expect(useGuide.getState().saved.off).toBe(true);
    expect(JSON.parse(localStorage.getItem(guideKey("u1")) ?? "{}").off).toBe(true);
  });

  it("starts again from the first unfinished step when switched back on", () => {
    const g = useGuide.getState();
    g.skip("w1", "lab");
    g.showFinale("w1");
    g.setOn(false);
    g.setOn(true);
    const saved = useGuide.getState().saved;
    expect(saved.off).toBe(false);
    expect(saved.worlds.w1?.skipped).toEqual([]);
    expect(saved.worlds.w1?.finale).toBeNull();
    // Marks are what the player did: they stay.
    g.mark("w1", "labNext");
    g.setOn(true);
    expect(useGuide.getState().saved.worlds.w1?.marks).toEqual(["labNext"]);
  });

  it("closing the last line turns the guide off", () => {
    const g = useGuide.getState();
    g.showFinale("w1");
    expect(useGuide.getState().saved.worlds.w1?.finale).toBe("show");
    g.closeFinale("w1");
    expect(useGuide.getState().saved.worlds.w1?.finale).toBe("closed");
    expect(useGuide.getState().saved.off).toBe(true);
  });

  it("keeps players apart", () => {
    useGuide.getState().skipAll();
    useGuide.getState().load("u2");
    expect(useGuide.getState().saved.off).toBe(false);
  });

  it("works without storage, for this visit", () => {
    const failing = {
      getItem: vi.fn(() => {
        throw new Error("blocked");
      }),
      setItem: vi.fn(() => {
        throw new Error("blocked");
      }),
    };
    vi.stubGlobal("localStorage", failing);
    try {
      useGuide.getState().load("u3");
      useGuide.getState().skip("w1", "lab");
      expect(useGuide.getState().saved.worlds.w1?.skipped).toEqual(["lab"]);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("ignores a damaged save", () => {
    localStorage.setItem(guideKey("u4"), "{not json");
    useGuide.getState().load("u4");
    expect(useGuide.getState().saved).toEqual({ off: false, worlds: {} });
  });
});
