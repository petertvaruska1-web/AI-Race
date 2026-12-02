import type { GameId, MinigameStep } from "@airace/protocol";

// The challenge director (design §10.1, ADR 0011 §6): the worker plays at full speed; the client
// plays each step back in beats (the question, the AI thinking, its answer typing out, the
// verdict, the board moving), about five seconds a step. Answers are only delayed (R1).

export type Phase = "question" | "thinking" | "answer" | "verdict" | "move";
export type Beat = { phase: Phase; ms: number };

/** Where playback stands: the step being played, its beat and how far into it (0-1). */
export type Playhead = { index: number; phase: Phase; into: number; ended: boolean };

const CHARS_PER_SECOND = 32;

/** Stories read slower: a story is the game's whole show. */
const STORY_CHARS_PER_SECOND = 24;

const typing = (chars: number, min: number, max: number, rate = CHARS_PER_SECOND): number =>
  Math.min(max, Math.max(min, Math.round((chars / rate) * 1000)));

/** What the AI answered: its own words, or the option it chose. */
export function answerText(step: MinigameStep): string {
  if (step.reply !== null) return step.reply;
  if (step.options && step.choice !== null) return step.options[step.choice] ?? "";
  return "";
}

/** One step's beats. Story Dice spends its minute on three stories typed out. */
export function stepBeats(step: MinigameStep, game: GameId): Beat[] {
  const chars = answerText(step).length;
  if (game === "story") {
    return [
      { phase: "question", ms: 2500 },
      { phase: "thinking", ms: 1000 },
      { phase: "answer", ms: typing(chars, 2000, 16_000, STORY_CHARS_PER_SECOND) },
      { phase: "verdict", ms: 2000 },
      { phase: "move", ms: 500 },
    ];
  }
  return [
    { phase: "question", ms: 1200 },
    { phase: "thinking", ms: 1000 },
    { phase: "answer", ms: typing(chars, 600, 2500) },
    { phase: "verdict", ms: 1200 },
    { phase: "move", ms: 700 },
  ];
}

/** One battle round: the prompt, both replies typing side by side, then the verdicts. */
export function roundBeats(mine: string, theirs: string): Beat[] {
  return [
    { phase: "question", ms: 1500 },
    { phase: "answer", ms: typing(Math.max(mine.length, theirs.length), 1500, 8000) },
    { phase: "verdict", ms: 1500 },
  ];
}

/** A duel: both sides step together, each beat as long as the slower side's. */
export function mergeBeats(sides: Beat[][][]): Beat[][] {
  const n = Math.max(0, ...sides.map((s) => s.length));
  return Array.from({ length: n }, (_, k) => {
    const here = sides.map((s) => s[k]).filter((b): b is Beat[] => b !== undefined);
    const first = here[0] ?? [];
    return first.map((beat, i) => ({
      phase: beat.phase,
      ms: Math.max(...here.map((b) => b[i]?.ms ?? 0)),
    }));
  });
}

export function timelineMs(beats: Beat[][]): number {
  return beats.reduce((sum, step) => sum + step.reduce((a, b) => a + b.ms, 0), 0);
}

/** Where the playhead is at `clockMs` of playback. */
export function playhead(beats: Beat[][], clockMs: number): Playhead {
  let left = clockMs;
  for (let index = 0; index < beats.length; index++) {
    for (const beat of beats[index] ?? []) {
      if (left < beat.ms) return { index, phase: beat.phase, into: left / beat.ms, ended: false };
      left -= beat.ms;
    }
  }
  return { index: beats.length, phase: "move", into: 1, ended: true };
}

const ORDER: Phase[] = ["question", "thinking", "answer", "verdict", "move"];

/** How many characters of step `index`'s answer show at `head`. */
export function typedLength(text: string, head: Playhead, index: number): number {
  if (head.ended || index < head.index) return text.length;
  if (index > head.index) return 0;
  const at = ORDER.indexOf(head.phase);
  const answer = ORDER.indexOf("answer");
  if (at < answer) return 0;
  if (at > answer) return text.length;
  return Math.min(text.length, Math.ceil(head.into * text.length));
}
