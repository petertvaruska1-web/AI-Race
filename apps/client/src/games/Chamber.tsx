import {
  type Difficulty,
  GAME_NAMES,
  GAME_STEPS,
  type GameId,
  type MinigameStep,
  type WorldView,
} from "@airace/protocol";
import { motion } from "motion/react";
import { Lamp } from "../bench/Lamp.tsx";
import { Module } from "../bench/Module.tsx";
import { PushButton } from "../bench/PushButton.tsx";
import { Readout } from "../bench/Readout.tsx";
import { capitalize } from "../format.ts";
import { rivalAis } from "../rivals.ts";
import { useReadable } from "../theme/glass.ts";
import {
  answerText,
  type Beat,
  mergeBeats,
  type Playhead,
  stepBeats,
  typedLength,
} from "./director.ts";
import { depthOf, Lives, STAGES, settled } from "./Stages.tsx";
import type { LiveRun, Side } from "./useMinigame.ts";
import { usePlayback } from "./usePlayback.ts";

/**
 * The steps a side has played up to the playhead (the current one still playing its beats),
 * never past the `arrived` steps the playback has timed.
 */
export function playedSteps(
  steps: MinigameStep[],
  head: Playhead,
  arrived: number,
): MinigameStep[] {
  return head.ended ? steps : steps.slice(0, Math.min(head.index + 1, arrived));
}

/** Whether a side has played its last step: out of lives, at the end, or its three stories. */
function sideDone(steps: MinigameStep[], game: GameId): boolean {
  if (game === "story") return steps.length >= 3;
  const last = steps.at(-1);
  return last !== undefined && (last.lives === 0 || depthOf(steps) >= GAME_STEPS[game]);
}

function score(steps: MinigameStep[], game: GameId): number {
  return game === "story" ? steps.reduce((a, s) => a + (s.points ?? 0), 0) : depthOf(steps);
}

/**
 * The challenge chamber (design §10.1): the game's board in a display bay, the score, lives and
 * best in readouts, and a control row. The AI plays at full speed; the chamber plays each step
 * back at a watchable pace (Faster doubles it, Skip shows the end). The result shows when the
 * playback reaches it.
 */
export function ChallengeChamber({
  view,
  game,
  difficulty,
  run,
  opponent,
  best,
  onBack,
}: {
  view: WorldView;
  game: GameId;
  difficulty: Difficulty;
  run: LiveRun;
  /** The rival product a duel is against. */
  opponent: string | null;
  best: number | null;
  onBack: () => void;
}) {
  const Stage = STAGES[game];
  const readable = useReadable();
  const me = view.companies.find((c) => c.id === view.me.company?.id);
  const color = me?.palette.primary ?? "var(--brand)";
  const duel = opponent !== null || run.steps.b.length > 0 || Boolean(run.result?.sides.b);
  const sides: Side[] = duel ? ["a", "b"] : ["a"];
  const beatsOf = (side: Side): Beat[][] => run.steps[side].map((s) => stepBeats(s, game));
  const live = run.status === "running" || run.status === "starting";
  // In a live duel a step is timed only once both AIs still playing have sent it, so a slower
  // answer arriving later never re-times (and replays) a step already played.
  const playing = sides.filter((side) => !sideDone(run.steps[side], game));
  const arrived =
    live && duel && playing.length > 0
      ? Math.min(...playing.map((side) => run.steps[side].length))
      : Math.max(...sides.map((side) => run.steps[side].length));
  const beats = (duel ? mergeBeats([beatsOf("a"), beatsOf("b")]) : beatsOf("a")).slice(0, arrived);
  const play = usePlayback({ id: run.runId ?? "starting", beats, live, active: true });
  const { head } = play;

  /** What a side's stage draws: its steps so far, the current one's beat and typed answer. */
  const shown = (side: Side) => {
    const steps = playedSteps(run.steps[side], head, beats.length);
    const playing = !head.ended && head.index < beats.length && head.index < run.steps[side].length;
    const current = run.steps[side][head.index];
    return {
      steps,
      phase: playing ? head.phase : undefined,
      typed: playing && current ? typedLength(answerText(current), head, head.index) : undefined,
    };
  };
  const a = shown("a");
  const b = shown("b");
  const mine = score(settled(a.steps, a.phase), game);
  const theirs = score(settled(b.steps, b.phase), game);
  const max = game === "story" ? 39 : GAME_STEPS[game];
  const them = rivalAis(view).find((r) => r.productId === opponent);
  const rival = view.companies.find((c) => c.id === them?.companyId);
  const finished = run.status === "done" && head.ended;
  const status =
    run.status === "starting"
      ? "Getting your AI ready…"
      : run.status === "failed"
        ? "The game stopped."
        : play.waiting || (live && run.steps.a.length === 0)
          ? "Your AI is thinking…"
          : finished
            ? "Finished"
            : "Playing";
  const final = (side: Side) => score(run.steps[side], game);
  const typing = (side: Side) =>
    Object.fromEntries(
      Object.entries(run.typing)
        .filter(([k]) => k.startsWith(`${side}:`))
        .map(([k, v]) => [Number(k.split(":")[1]), v]),
    );

  return (
    <Module
      weight="heavy"
      label={`${GAME_NAMES[game]}: ${capitalize(difficulty)}`}
      className="chamber"
    >
      <div className="chamber__status">
        <Readout label="Score" value={`${Math.round(mine)} of ${max}`} testId="score" size="sm" />
        {game !== "story" && (
          <div className="readout">
            <span className="engrave">Lives</span>
            <div className="display readout__display">
              <Lives steps={settled(a.steps, a.phase)} />
            </div>
          </div>
        )}
        {best !== null && <Readout label="Your best" value={Math.round(best)} size="sm" />}
        <p className="chamber__lamp">
          <Lamp
            state={
              run.status === "failed"
                ? "problem"
                : finished
                  ? "ready"
                  : status === "Playing"
                    ? "on"
                    : "wait"
            }
            label={status}
          />
          <span>{status}</span>
        </p>
      </div>
      {run.error && (
        <p role="alert" className="chamber__error">
          {run.error}
        </p>
      )}
      {duel ? (
        <div className="chamber__duel">
          {sides.map((side) => {
            const at = side === "a" ? a : b;
            return (
              <section key={side} aria-label={side === "a" ? "Your AI" : "Their AI"}>
                <p
                  className="chamber__side"
                  style={{
                    color:
                      side === "a" ? color : rival ? readable(rival.palette.primary) : undefined,
                  }}
                >
                  {side === "a"
                    ? `${me?.name ?? "You"}: ${Math.round(mine)}`
                    : `${them ? `${them.companyName}'s ${them.productName}` : "Rival"}: ${Math.round(theirs)}`}
                </p>
                <Stage
                  steps={at.steps}
                  typing={typing(side)}
                  color={side === "a" ? color : (rival?.palette.primary ?? "#888")}
                  phase={at.phase}
                  typed={at.typed}
                  compact
                />
              </section>
            );
          })}
        </div>
      ) : (
        <Stage steps={a.steps} typing={typing("a")} color={color} phase={a.phase} typed={a.typed} />
      )}
      {finished && (
        <motion.div
          initial={{ scale: 1.2, opacity: 0 }}
          animate={{ scale: 1, opacity: 1 }}
          className="display chamber__result"
        >
          <span className="dotface dotface--md" data-testid="result">
            {duel
              ? final("a") > final("b")
                ? `You win the duel, ${Math.round(final("a"))}–${Math.round(final("b"))}!`
                : final("a") < final("b")
                  ? `They win, ${Math.round(final("b"))}–${Math.round(final("a"))}.`
                  : `A tie, ${Math.round(final("a"))}–${Math.round(final("b"))}.`
              : best !== null && final("a") >= best
                ? `New personal best: ${Math.round(final("a"))}!`
                : `Finished with ${Math.round(final("a"))} of ${max}.`}
          </span>
        </motion.div>
      )}
      <div className="chamber__keys">
        {!head.ended && !play.skipped && run.status !== "failed" && (
          <>
            <PushButton
              variant="secondary"
              aria-pressed={play.faster}
              onClick={() => play.setFaster(!play.faster)}
            >
              Faster
            </PushButton>
            <PushButton variant="secondary" onClick={play.skip}>
              Skip to the result
            </PushButton>
          </>
        )}
        <PushButton variant={finished ? "primary" : "secondary"} onClick={onBack}>
          {finished || run.status === "failed" ? "Play another" : "Leave"}
        </PushButton>
      </div>
    </Module>
  );
}
