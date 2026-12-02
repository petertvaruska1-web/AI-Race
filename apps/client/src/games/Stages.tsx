import {
  GAME_LIVES,
  GAME_STEPS,
  type GameId,
  type MinigameStep,
  STORY_MAX_POINTS,
} from "@airace/protocol";
import { AnimatePresence, motion } from "motion/react";
import { pathOf } from "../pictures/draw.ts";
import { Picture } from "../pictures/Picture.tsx";
import type { PictureId } from "../pictures/set.generated.ts";
import { Board3D } from "./boards/Board3D.tsx";
import type { BoardState, CardLook, LampLook } from "./boards/board.ts";
import { makeBridgeBoard } from "./boards/bridgeBoard.ts";
import { makeDiceBoard } from "./boards/diceBoard.ts";
import { makeMazeBoard } from "./boards/mazeBoard.ts";
import { makeQuizBoard } from "./boards/quizBoard.ts";
import { makeSimonBoard } from "./boards/simonBoard.ts";
import { answerText, type Phase } from "./director.ts";
import { DICE, PatternTerm, type Pic } from "./pictures.tsx";

// The game stages (playtest pack §4.2): each draws the steps the worker streamed, with the
// AI's own choice or words (R1). A stage never decides anything: it only shows what happened.

export type StageProps = {
  steps: MinigameStep[];
  /** What the AI is typing now, by attempt. */
  typing: Record<number, string>;
  /** The AI's color (its company's). */
  color: string;
  compact?: boolean;
  /** The current (last) step's beat while it plays back (§10.1); absent: everything settled. */
  phase?: Phase;
  /** Characters of the current step's answer shown so far. */
  typed?: number;
};

const ORDER: Phase[] = ["question", "thinking", "answer", "verdict", "move"];
/** Whether the current step has reached `from` (always, when nothing is playing back). */
export const reached = (phase: Phase | undefined, from: Phase): boolean =>
  phase === undefined || ORDER.indexOf(phase) >= ORDER.indexOf(from);
/** The steps the board has moved for: the current one only at its "move" beat. */
export function settled(steps: MinigameStep[], phase: Phase | undefined): MinigameStep[] {
  return reached(phase, "move") ? steps : steps.slice(0, -1);
}

const CHECK_WORDS: Record<string, string> = {
  one_word: "Answer in one word",
  yes_no: "Answer yes or no",
  list_n: "Give a list",
  repeat_word: "Repeat a word",
  starts_with: "Start with a given word",
  contains_any: "Mention the right thing",
  all_caps: "Answer in capital letters",
};

const last = <T,>(xs: T[]) => xs[xs.length - 1];
export const depthOf = (steps: MinigameStep[]) => steps.filter((s) => s.correct).length;

export function Lives({ steps }: { steps: MinigameStep[] }) {
  const left = last(steps)?.lives ?? GAME_LIVES;
  return (
    <span role="img" aria-label={`${left} lives left`} className="stage-lives">
      {Array.from({ length: GAME_LIVES }, (_, k) => (
        <Picture
          // biome-ignore lint/suspicious/noArrayIndexKey: one heart per life
          key={k}
          id="hearts"
          size={18}
          tone={k < left ? "lit" : "flat"}
          className={k < left ? "text-danger" : "opacity-25"}
        />
      ))}
    </span>
  );
}

/** How sure the AI was of each option, as bars (its own likelihoods; R1). */
function SureBars({
  step,
  color,
  labels,
  phase,
}: {
  step: MinigameStep;
  color: string;
  labels?: string[];
  phase?: Phase;
}) {
  if (!step.options || !step.sure) return null;
  // The gauges move to the AI's real sureness while it thinks (§10.1).
  const sure = (i: number) => (reached(phase, "thinking") ? (step.sure?.[i] ?? 0) : 0);
  const judged = reached(phase, "verdict");
  return (
    <ul className="stage-sures">
      {step.options.map((o, i) => {
        const chosen = step.choice === i && reached(phase, "answer");
        const right = step.answerIndex === i && judged;
        return (
          <li key={o} className="stage-sure">
            <span className={`truncate ${chosen ? "font-semibold" : "text-muted"}`}>
              {labels?.[i] ?? o}
              {right && <span className="ml-1 text-good">✓</span>}
            </span>
            <span className="stage-sure__bar">
              <motion.span
                className="block h-full rounded-full"
                style={{ backgroundColor: chosen ? color : "var(--muted)" }}
                initial={{ width: 0 }}
                animate={{ width: `${Math.round(100 * sure(i))}%` }}
              />
            </span>
            <span className="text-right text-xs text-muted">{Math.round(100 * sure(i))}%</span>
          </li>
        );
      })}
    </ul>
  );
}

/** The verdict lamp, lit at the step's verdict beat. */
function Verdict({ step, phase }: { step: MinigameStep; phase?: Phase }) {
  if (!reached(phase, "verdict")) return null;
  return (
    <motion.p
      initial={{ scale: 1.4, opacity: 0 }}
      animate={{ scale: 1, opacity: 1 }}
      className={`stage-verdict ${step.correct ? "text-good" : "text-danger"}`}
    >
      <span className="lamp" data-state={step.correct ? "ready" : "problem"} aria-hidden="true" />
      {step.correct ? "Right!" : "Not this time"}
    </motion.p>
  );
}

/**
 * The AI's answer, exactly as it wrote or chose it (R1), typing out at reading speed while the
 * step plays back: only how much of it shows is paced, never what it says.
 */
function Answer({
  step,
  typing,
  typed,
  phase,
}: {
  step: MinigameStep;
  typing: Record<number, string>;
  typed?: number;
  phase?: Phase;
}) {
  const full =
    step.reply === null && !step.options ? (typing[step.attempt] ?? "") : answerText(step);
  const text = typed === undefined ? full : full.slice(0, typed);
  const empty = text === "" && reached(phase, "verdict");
  return (
    <p className="stage-answer player-text">
      <span className="stage-answer__mark" aria-hidden="true">
        ›
      </span>
      <span data-testid="ai-answer">{text}</span>
      {empty && <span className="italic text-muted">(no answer)</span>}
    </p>
  );
}

/** The finish flag in a flat board drawing. */
function FlagMark({ x, y }: { x: number; y: number }) {
  return (
    <svg x={x} y={y} width={22} height={22} viewBox="0 0 512 512" aria-hidden="true">
      <path d={FLAG_PATH} fill="var(--display-ink)" />
    </svg>
  );
}
const FLAG_PATH = pathOf("checkered-flag");

// -- Puzzle Maze ------------------------------------------------------------------------------

const COLS = 5;
const CELL = 56;

function cellXY(d: number): { x: number; y: number } {
  const row = Math.floor(d / COLS);
  const col = row % 2 === 0 ? d % COLS : COLS - 1 - (d % COLS);
  return { x: col * CELL + CELL / 2, y: row * CELL + CELL / 2 };
}

/** The question the step asks, then its answers or the AI's own words, the gauges and verdict. */
function StepPanel({
  now,
  typing,
  color,
  compact,
  phase,
  typed,
  children,
}: {
  now: MinigameStep;
  typing: Record<number, string>;
  color: string;
  compact?: boolean;
  phase?: Phase;
  typed?: number;
  children?: React.ReactNode;
}) {
  return (
    <div className="display stage-step">
      {children}
      <Answer step={now} typing={typing} typed={typed} phase={phase} />
      {!compact && <SureBars step={now} color={color} phase={phase} />}
      <Verdict step={now} phase={phase} />
    </div>
  );
}

/** How an option's key looks: picked once the AI answers, right or wrong at the verdict. */
function optionState(step: MinigameStep, i: number, phase?: Phase): string {
  if (step.choice !== i || !reached(phase, "answer")) return "";
  if (!reached(phase, "verdict")) return "stage-option--picked";
  return step.correct ? "stage-option--right" : "stage-option--wrong";
}

export function MazeStage({ steps, typing, color, compact, phase, typed }: StageProps) {
  const total = GAME_STEPS.maze;
  const done = settled(steps, phase);
  const depth = depthOf(done);
  const rows = Math.ceil(total / COLS);
  const misses = (d: number) => done.filter((s) => s.depth === d && !s.correct).length;
  const now = last(steps);
  const orb = cellXY(Math.min(depth, total - 1));
  const board: BoardState = {
    depth,
    total,
    misses: Array.from({ length: total }, (_, d) => misses(d)),
    doors: now?.options && !reached(phase, "move") ? now.options.length : 0,
    chosen: now && reached(phase, "answer") ? now.choice : null,
    verdict: now && reached(phase, "verdict") ? now.correct : null,
    falling: false,
  };
  const drawing = (
    <svg
      viewBox={`0 0 ${COLS * CELL} ${rows * CELL}`}
      className={compact ? "stage-board w-full max-w-xs" : "stage-board w-full max-w-md"}
      role="img"
      aria-label={`Puzzle maze, depth ${depth} of ${total}`}
      data-depth={depth}
    >
      {Array.from({ length: total }, (_, d) => {
        const { x, y } = cellXY(d);
        const cleared = d < depth;
        return (
          // biome-ignore lint/suspicious/noArrayIndexKey: maze cells are fixed positions
          <g key={d}>
            <rect
              x={x - CELL / 2 + 4}
              y={y - CELL / 2 + 4}
              width={CELL - 8}
              height={CELL - 8}
              rx={10}
              fill={cleared ? color : "var(--surface-2)"}
              fillOpacity={cleared ? 0.35 : 1}
              stroke={d === depth ? color : "transparent"}
              strokeWidth={2}
            />
            {Array.from({ length: misses(d) }, (_, k) => (
              <text
                // biome-ignore lint/suspicious/noArrayIndexKey: one mark per miss
                key={k}
                x={x - CELL / 2 + 10 + k * 12}
                y={y + CELL / 2 - 8}
                fontSize={11}
                fill="var(--danger)"
              >
                ✗
              </text>
            ))}
          </g>
        );
      })}
      <FlagMark x={cellXY(total - 1).x - 11} y={cellXY(total - 1).y - 11} />
      <motion.circle
        r={12}
        fill={color}
        animate={{ cx: orb.x, cy: orb.y }}
        transition={{ type: "spring", stiffness: 120, damping: 14 }}
        style={{ filter: `drop-shadow(0 0 6px ${color})` }}
      />
    </svg>
  );
  return (
    <div className="stage">
      <Board3D
        make={({ still }) => makeMazeBoard({ color, still })}
        state={board}
        label={`Puzzle maze, depth ${depth} of ${total}`}
        fallback={drawing}
        compact={compact}
      />
      {now && (
        <StepPanel
          now={now}
          typing={typing}
          color={color}
          compact={compact}
          phase={phase}
          typed={typed}
        >
          <p className="stage-question player-text">{String(now.display.question ?? now.prompt)}</p>
          {now.options && (
            <div className="stage-options">
              {now.options.map((o, i) => (
                <span
                  key={o}
                  className={`stage-option stage-option--door ${optionState(now, i, phase)}`}
                >
                  <Picture id="door" size={16} /> {o}
                </span>
              ))}
            </div>
          )}
        </StepPanel>
      )}
    </div>
  );
}

// -- Pattern Bridge ---------------------------------------------------------------------------

export function BridgeStage({ steps, typing, color, compact, phase, typed }: StageProps) {
  const total = GAME_STEPS.bridge;
  const done = settled(steps, phase);
  const depth = depthOf(done);
  const now = last(steps);
  const fell = last(done);
  const terms = (now?.display.terms as Pic[] | undefined) ?? [];
  const options = (now?.display.options as Pic[] | undefined) ?? [];
  const W = 36;
  const board: BoardState = {
    depth,
    total,
    misses: [],
    doors: 0,
    chosen: null,
    verdict: null,
    falling: Boolean(fell && !fell.correct),
  };
  const drawing = (
    <svg
      viewBox={`0 0 ${(total + 2) * W} 120`}
      className={compact ? "stage-board w-full max-w-xs" : "stage-board w-full"}
      role="img"
      aria-label={`Pattern bridge, ${depth} tiles of ${total}`}
    >
      <defs>
        <linearGradient id="canyon" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="var(--surface-2)" />
          <stop offset="1" stopColor="#000" stopOpacity="0.6" />
        </linearGradient>
      </defs>
      <rect x={W} y={70} width={total * W} height={50} fill="url(#canyon)" />
      <rect x={0} y={60} width={W} height={60} fill="var(--surface-2)" />
      <rect x={(total + 1) * W} y={60} width={W} height={60} fill="var(--surface-2)" />
      <FlagMark x={(total + 1) * W + 6} y={34} />
      {Array.from({ length: depth }, (_, d) => (
        <motion.rect
          // biome-ignore lint/suspicious/noArrayIndexKey: one tile per cleared step
          key={d}
          data-testid="tile"
          x={W + d * W + 2}
          y={60}
          width={W - 4}
          height={12}
          rx={3}
          fill={color}
          initial={{ y: 20, opacity: 0 }}
          animate={{ y: 60, opacity: 1 }}
        />
      ))}
      <AnimatePresence>
        {fell && !fell.correct && (
          <motion.rect
            key={fell.attempt}
            data-testid="crumbled"
            x={W + depth * W + 2}
            width={W - 4}
            height={12}
            rx={3}
            fill="var(--danger)"
            initial={{ y: 60, opacity: 1, rotate: 0 }}
            animate={{ y: 120, opacity: 0, rotate: 25 }}
            transition={{ duration: 0.9 }}
          />
        )}
      </AnimatePresence>
      <motion.circle
        r={10}
        cy={48}
        fill={color}
        animate={{ cx: W / 2 + depth * W + (depth > 0 ? W / 2 : 0) }}
        transition={{ type: "spring", stiffness: 140, damping: 12 }}
        style={{ filter: `drop-shadow(0 0 6px ${color})` }}
      />
    </svg>
  );
  return (
    <div className="stage">
      <Board3D
        make={({ still }) => makeBridgeBoard({ color, still })}
        state={board}
        label={`Pattern bridge, ${depth} tiles of ${total}`}
        fallback={drawing}
        compact={compact}
      />
      {now && (
        <StepPanel
          now={now}
          typing={typing}
          color={color}
          compact={compact}
          phase={phase}
          typed={typed}
        >
          <p className="stage-question">What comes next?</p>
          <div className="stage-pattern">
            {terms.map((t, i) => (
              // biome-ignore lint/suspicious/noArrayIndexKey: pattern terms repeat
              <PatternTerm key={i} p={t} />
            ))}
            <span className="text-2xl text-muted">?</span>
          </div>
          {now.options && (
            <div className="stage-options">
              {options.map((o, i) => (
                <span
                  key={`${o.value}-${now.options?.[i]}`}
                  className={`stage-option stage-option--pic ${optionState(now, i, phase)}`}
                >
                  <PatternTerm p={o} size={36} />
                </span>
              ))}
            </div>
          )}
        </StepPanel>
      )}
    </div>
  );
}

// -- Quiz Show --------------------------------------------------------------------------------

const LETTERS = ["A", "B", "C", "D"];

export function QuizStage({ steps, typing, color, compact, phase, typed }: StageProps) {
  const total = GAME_STEPS.quiz;
  const depth = depthOf(settled(steps, phase));
  const now = last(steps);
  const shown = (now?.display.shown as string[] | undefined) ?? now?.options ?? [];
  const struck = new Set((now?.display.struck as string[] | undefined) ?? []);
  const judged = reached(phase, "verdict");
  const chosen =
    now?.choice !== null && now?.options && reached(phase, "answer")
      ? now.options[now.choice ?? -1]
      : null;
  const right =
    now?.options && now.answerIndex !== null
      ? now.options[now.answerIndex]
      : (now?.display.answer as string | undefined);
  const lamps: LampLook[] = now?.options
    ? shown.map((o) =>
        struck.has(o)
          ? "struck"
          : o === chosen
            ? judged
              ? now.correct
                ? "right"
                : "wrong"
              : "chosen"
            : o === right && judged
              ? "right"
              : "off",
      )
    : [];
  const ladder = (
    <ol aria-label="Prize ladder" className="stage-ladder">
      {Array.from({ length: total }, (_, k) => (
        <li
          // biome-ignore lint/suspicious/noArrayIndexKey: ladder rungs are fixed
          key={k}
          data-testid={k < depth ? "rung-won" : "rung"}
          className={`stage-rung ${k < depth ? "stage-rung--won" : k === depth ? "stage-rung--now" : ""}`}
          style={k < depth ? { backgroundColor: color } : {}}
        >
          {k + 1}
        </li>
      ))}
    </ol>
  );
  return (
    <div className="stage stage--quiz">
      <Board3D
        make={({ still }) => makeQuizBoard({ color, still })}
        state={{
          depth,
          total,
          misses: [],
          doors: 0,
          chosen: null,
          verdict: null,
          falling: false,
          lamps,
        }}
        label={`Quiz Show, ${depth} of ${total} rungs climbed`}
        fallback={ladder}
        compact={compact}
      />
      {now && (
        <StepPanel
          now={now}
          typing={typing}
          color={color}
          compact={compact}
          phase={phase}
          typed={typed}
        >
          <p className="stage-topic" style={{ color }}>
            {`Quiz Show: ${String(now.display.topic ?? "")}`}
          </p>
          <p className="stage-question player-text">{String(now.display.question ?? now.prompt)}</p>
          {now.options && (
            <div className="stage-options stage-options--grid">
              {shown.map((o, i) => (
                <motion.div
                  key={o}
                  data-testid={struck.has(o) ? "struck" : "answer"}
                  animate={o === chosen && judged ? { scale: [1, 1.05, 1] } : {}}
                  className={`stage-option ${
                    struck.has(o)
                      ? "stage-option--struck"
                      : o === chosen
                        ? judged
                          ? now.correct
                            ? "stage-option--right"
                            : "stage-option--wrong"
                          : "stage-option--picked"
                        : o === right && judged
                          ? "stage-option--answer"
                          : ""
                  }`}
                >
                  <span className="mr-2 font-bold text-muted">{LETTERS[i]}</span>
                  {o}
                </motion.div>
              ))}
            </div>
          )}
        </StepPanel>
      )}
    </div>
  );
}

// -- Story Dice -------------------------------------------------------------------------------

function Die({ pic, label, rolling }: { pic: PictureId; label: string; rolling: boolean }) {
  return (
    <motion.div
      className="stage-die"
      initial={rolling ? { rotate: -180, scale: 0.6 } : false}
      animate={{ rotate: 0, scale: 1 }}
      transition={{ type: "spring", stiffness: 160, damping: 12 }}
    >
      <Picture id={pic} size={34} tone="lit" />
      <span className="mt-1 text-[11px] leading-tight text-muted">{label}</span>
    </motion.div>
  );
}

export function StoryDiceStage({ steps, typing, color, compact, phase, typed }: StageProps) {
  const now = last(steps);
  // A story's points count once the audience has judged it.
  const counted = reached(phase, "verdict") ? steps : steps.slice(0, -1);
  const points = counted.reduce((a, s) => a + (s.points ?? 0), 0);
  return (
    <div className="stage stage--dice">
      <p className="stage-points">{`${Math.round(points)} of ${STORY_MAX_POINTS} audience points`}</p>
      {[...steps].reverse().map((s) => {
        const current = s === now;
        const at = current ? phase : undefined;
        const faces = (s.display.faces as (number | null)[] | undefined) ?? [];
        const hero = DICE.hero[faces[0] ?? 0];
        const situation = DICE.situation[faces[1] ?? 0];
        const word = faces[2] === null || faces[2] === undefined ? null : DICE.word[faces[2]];
        const judged = reached(at, "verdict");
        const audience = judged ? (s.audience ?? 0) : 0;
        const row = (
          <div className="stage-dice">
            {hero && <Die pic={hero.pic} label={hero.label} rolling={current} />}
            {situation && <Die pic={situation.pic} label={situation.label} rolling={current} />}
            {word ? (
              <Die pic={word.pic} label={`use "${word.label}"`} rolling={current} />
            ) : (
              <Die pic="dice-six-faces-five" label="no rule" rolling={false} />
            )}
          </div>
        );
        return (
          <div key={s.attempt} className="display stage-story">
            {current ? (
              <Board3D
                make={({ still }) => makeDiceBoard({ color, still })}
                state={{
                  depth: 0,
                  total: 3,
                  misses: [],
                  doors: 0,
                  chosen: null,
                  verdict: null,
                  falling: false,
                  faces: [
                    { words: hero?.label ?? "", pic: hero?.pic ?? "help" },
                    { words: situation?.label ?? "", pic: situation?.pic ?? "help" },
                    word ? { words: `use "${word.label}"`, pic: word.pic } : null,
                  ],
                  roll: s.attempt,
                }}
                label={`Story Dice: ${hero?.label ?? ""}, ${situation?.label ?? ""}, ${word ? `use "${word.label}"` : "no rule"}`}
                fallback={row}
                compact
              />
            ) : (
              row
            )}
            {!compact && (
              <Answer step={s} typing={typing} typed={current ? typed : undefined} phase={at} />
            )}
            <div className="stage-applause">
              <span className="stage-topic">Applause</span>
              <span className="stage-sure__bar flex-1">
                <motion.span
                  className="block h-full rounded-full"
                  style={{ backgroundColor: color }}
                  initial={{ width: 0 }}
                  animate={{ width: `${Math.round(100 * audience)}%` }}
                />
              </span>
              {judged && s.ruleMet !== null && (
                <span
                  data-testid="rule"
                  className={`stage-rule ${s.ruleMet ? "text-good" : "text-danger"}`}
                >
                  {s.ruleMet ? `used "${word?.label}" ✓` : `forgot "${word?.label}"`}
                </span>
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}

// -- Simon Says -------------------------------------------------------------------------------

export function SimonStage({ steps, typing, color, compact, phase, typed }: StageProps) {
  const now = last(steps);
  // Each command's card: face up as it is read, lit by its verdict.
  const cards: CardLook[] = steps.map((s) => {
    const judged = reached(s === now ? phase : undefined, "verdict");
    return judged ? (s.correct ? "green" : "red") : "up";
  });
  const right = cards.filter((c) => c === "green").length;
  return (
    <div className="stage">
      <Board3D
        make={({ still }) => makeSimonBoard({ color, still })}
        state={{
          depth: right,
          total: steps.length,
          misses: [],
          doors: 0,
          chosen: null,
          verdict: null,
          falling: false,
          cards,
        }}
        label={`Simon Says: ${right} of ${steps.length} commands done right`}
        fallback={
          <p className="stage-lamps">
            {cards.map((c, i) => (
              <span
                // biome-ignore lint/suspicious/noArrayIndexKey: one lamp per command, in order
                key={i}
                className="lamp"
                data-state={c === "green" ? "ready" : c === "red" ? "problem" : "wait"}
              />
            ))}
          </p>
        }
        compact
      />
      <ol className="stage stage--simon">
        <AnimatePresence initial={false}>
          {[...steps].reverse().map((s) => {
            const at = s === now ? phase : undefined;
            const judged = reached(at, "verdict");
            return (
              <motion.li
                key={s.attempt}
                data-testid={judged ? (s.correct ? "card-green" : "card-red") : "card-open"}
                initial={{ rotateX: 90, opacity: 0 }}
                animate={{ rotateX: 0, opacity: 1 }}
                className={`display stage-card ${judged ? (s.correct ? "stage-card--green" : "stage-card--red") : ""}`}
              >
                <p className="stage-topic">
                  {`Simon says: ${CHECK_WORDS[String(s.display.check)] ?? "Follow the instruction"}`}
                </p>
                <p className="stage-question player-text">
                  {String(s.display.instruction ?? s.prompt)}
                </p>
                {!compact && (
                  <Answer
                    step={s}
                    typing={typing}
                    typed={s === now ? typed : undefined}
                    phase={at}
                  />
                )}
                {judged && (
                  <p className={`stage-verdict ${s.correct ? "text-good" : "text-danger"}`}>
                    <span
                      className="lamp"
                      data-state={s.correct ? "ready" : "problem"}
                      aria-hidden="true"
                    />
                    {s.correct ? "Done right" : "Not quite"}
                  </p>
                )}
              </motion.li>
            );
          })}
        </AnimatePresence>
      </ol>
    </div>
  );
}

export const STAGES: Record<GameId, (p: StageProps) => React.ReactNode> = {
  maze: MazeStage,
  bridge: BridgeStage,
  quiz: QuizStage,
  story: StoryDiceStage,
  simon: SimonStage,
};
