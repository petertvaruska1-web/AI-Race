import type { WorldView } from "@airace/protocol";
import type { Tab } from "../route.ts";

// The tutorial (spec 2026-11-04 §7, decision C46): a guide that walks a new player from their
// first reading list to their first customers. Each step is done by what the player really does,
// so it never asks for something already done. Its lines are the game's own words: the AI's words
// appear only in chats and posts (R1).

export type GuideStepId = "lab" | "train" | "learning" | "chat" | "scores" | "launch" | "customers";

/** What the player did on screens the world doesn't record. */
export type GuideMark = "labNext" | "chatSent" | "benchSeen";

export type GuideFacts = {
  marks: ReadonlySet<GuideMark>;
  /** No computer can train for this player yet (the Lab's "Connect your computer"). */
  noCard: boolean;
};

export type GuideStep = {
  id: GuideStepId;
  line: string;
  /** The station the step's control is on; null when it is on every station (the top strip). */
  tab: Tab | null;
  /** The control to ring (its `data-guide`), or null for the whole station. */
  target: string | null;
};

type Rule = {
  id: GuideStepId;
  /** It can happen now; a step that can't waits silently (after a skip, say). */
  ready: boolean;
  done: boolean;
  step: () => GuideStep;
};

/** The step the player is on, or null when there is nothing to show now. */
export function guideStep(
  view: WorldView,
  facts: GuideFacts,
  skipped: ReadonlySet<GuideStepId>,
): GuideStep | null {
  const c = view.me.company;
  if (!c) return null;
  const hasRun = c.runs.length > 0;
  const hasVersion = c.versions.length > 0;
  const hasProduct = c.products.length > 0;
  const live = c.products.some((p) => p.status === "live");
  const training = c.runs.some((r) => r.status === "training" || r.status === "finalizing");

  const rules: Rule[] = [
    {
      id: "lab",
      ready: true,
      done: facts.marks.has("labNext") || hasRun,
      step: () => ({
        id: "lab",
        line: "Welcome! Your AI learns from what it reads. In the AI Lab, the mixing desk sets its reading: more Conversations helps it chat.",
        tab: "lab",
        target: "reading",
      }),
    },
    {
      id: "train",
      ready: true,
      done: hasRun,
      step: () =>
        facts.noCard
          ? {
              id: "train",
              line: "Your AI trains on your own computer. Press Connect your computer at the top, then Start training in the AI Lab.",
              tab: null,
              target: "connect-computer",
            }
          : {
              id: "train",
              line: "When the mix looks good, press Start training. The other steps can wait: your first AI is fine as it is.",
              tab: "lab",
              target: "start-training",
            },
    },
    {
      id: "learning",
      ready: hasRun,
      done: hasVersion,
      step: () =>
        training
          ? {
              id: "learning",
              line: "It's learning! The line falls as its guesses get better. Your AI is ready when the run finishes.",
              tab: "lab",
              target: "training",
            }
          : {
              id: "learning",
              line: "That run stopped before it finished. Press Start training to try again.",
              tab: "lab",
              target: "start-training",
            },
    },
    {
      id: "chat",
      ready: hasVersion,
      done: facts.marks.has("chatSent") || hasProduct,
      step: () => ({
        id: "chat",
        line: "It's ready! Say hello in the Playground. Every word it says is its own.",
        tab: "play",
        target: "chat-input",
      }),
    },
    {
      id: "scores",
      ready: hasVersion,
      done: facts.marks.has("benchSeen") || hasProduct,
      step: () => ({
        id: "scores",
        line: "Benchmarks show what your AI is good at. Every score is measured from its real answers.",
        tab: "bench",
        target: null,
      }),
    },
    {
      id: "launch",
      ready: hasVersion,
      done: hasProduct,
      step: () => ({
        id: "launch",
        line: "Launch your AI so customers can use it: give it a name and choose its plans.",
        tab: "company",
        target: "launch",
      }),
    },
    {
      id: "customers",
      ready: hasProduct,
      done: c.customers.total > 0,
      step: () => ({
        id: "customers",
        line: live
          ? "Your AI is live! Customers find it over the next days: watch them arrive here."
          : "Launch day is coming. Customers arrive once your AI is live.",
        tab: "company",
        target: "customers",
      }),
    },
  ];

  for (const r of rules) {
    if (r.done || skipped.has(r.id)) continue;
    return r.ready ? r.step() : null;
  }
  return null;
}

/** The last line, once the first customers arrive while the guide is watching. */
export const FINALE_LINE =
  "Customers are arriving, and their posts quote what your AI really told them. The rest is up to you. Good luck!";
