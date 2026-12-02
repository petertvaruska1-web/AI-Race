import {
  DIFFICULTIES,
  type Difficulty,
  DUEL_GAMES,
  GAME_NAMES,
  GAMES,
  type GameId,
  type MinigameSettings,
  QUIZ_TOPICS,
  type QuizTopic,
  STORY_HEROES,
  STORY_SITUATIONS,
  STORY_WORDS,
  type WorldView,
} from "@airace/protocol";
import { formatMoney } from "@airace/sim";
import { useState } from "react";
import { Module } from "../bench/Module.tsx";
import { PushButton } from "../bench/PushButton.tsx";
import { RotarySelector } from "../bench/RotarySelector.tsx";
import { INPUT } from "../components/Field.tsx";
import { capitalize, dayLabel } from "../format.ts";
import { Picture } from "../pictures/Picture.tsx";
import type { PictureId } from "../pictures/set.generated.ts";
import { rivalAis } from "../rivals.ts";
import { useSocket } from "../store/session.ts";
import { ChallengeChamber } from "./Chamber.tsx";
import { DICE } from "./pictures.tsx";
import { useMinigame } from "./useMinigame.ts";

export const GAME_INFO: Record<GameId, { pic: PictureId; skill: string; blurb: string }> = {
  maze: {
    pic: "maze",
    skill: "Reasoning",
    blurb: "Your AI picks a door at every junction by solving a puzzle. Right goes deeper.",
  },
  bridge: {
    pic: "stone-bridge",
    skill: "Patterns",
    blurb: "Each tile is a 'what comes next'. A right answer holds; a wrong one crumbles.",
  },
  quiz: {
    pic: "microphone",
    skill: "Knowledge",
    blurb: "A game show: four answers, a prize ladder, and how sure your AI is of each.",
  },
  story: {
    pic: "dice-six-faces-five",
    skill: "Creativity and rules",
    blurb: "Roll a hero, a situation and a word it must use. The audience judges the story.",
  },
  simon: {
    pic: "talk",
    skill: "Following instructions",
    blurb: "Commands flip up one by one. Green for done right, red for not quite.",
  },
};

const DIFFICULTY_WORDS: Record<Difficulty, string> = {
  easy: "Easy: 2 choices",
  medium: "Medium: 3 choices",
  hard: "Hard: 4 choices, and it types late answers",
};

type Choice = { game: GameId; difficulty: Difficulty };

/** The Playground's games: pick one, set it up, watch your AI play it (playtest pack §4). */
export function Games({ view, versionId }: { view: WorldView; versionId: string }) {
  const { run, start, follow, reset, history, loadHistory } = useMinigame(view.world.id);
  const [choice, setChoice] = useState<Choice | null>(null);
  const [opponent, setOpponent] = useState<string | null>(null);
  if (run.status !== "idle" && choice) {
    return (
      <ChallengeChamber
        view={view}
        game={choice.game}
        difficulty={choice.difficulty}
        run={run}
        opponent={opponent}
        best={history.bests[`${choice.game}:${choice.difficulty}`] ?? null}
        onBack={() => {
          reset();
          setChoice(null);
        }}
      />
    );
  }
  if (choice) {
    return (
      <GameSetup
        view={view}
        game={choice.game}
        versionId={versionId}
        onBack={() => setChoice(null)}
        onDifficulty={(difficulty) => setChoice({ ...choice, difficulty })}
        onPractice={(o) => {
          setOpponent(o.opponent);
          void start(o);
        }}
        onShowcase={async () => {
          // The world plays a showcase; its run appears in the player's runs to follow.
          for (let k = 0; k < 20; k++) {
            const h = await loadHistory();
            const live = h?.runs.find((r) => r.showcase && r.status === "running");
            if (live) return follow(live.id);
            await new Promise((r) => setTimeout(r, 1000));
          }
        }}
      />
    );
  }
  // The challenge selector: one plate per game, its skill, how it plays and your bests.
  return (
    <div className="challenge-list">
      {GAMES.map((g) => (
        <Module key={g} weight="thin" label={GAME_NAMES[g]} className="challenge-plate">
          <Picture
            id={GAME_INFO[g].pic}
            size={40}
            tone="engraved"
            className="challenge-plate__pic"
          />
          <p className="challenge-plate__skill">{GAME_INFO[g].skill}</p>
          <p className="challenge-plate__blurb">{GAME_INFO[g].blurb}</p>
          <p className="challenge-plate__bests">
            {DIFFICULTIES.map((d) => {
              const best = history.bests[`${g}:${d}`];
              return best === undefined ? null : (
                <span key={d} data-testid={`best-${g}-${d}`}>
                  {`${capitalize(d)} best: ${Math.round(best)}`}
                </span>
              );
            })}
          </p>
          <PushButton
            className="challenge-plate__play"
            onClick={() => setChoice({ game: g, difficulty: "easy" })}
            aria-label={`Play ${GAME_NAMES[g]}`}
          >
            Play
          </PushButton>
        </Module>
      ))}
    </div>
  );
}

/** Story Dice settings: three rolls, each a hero, a situation and a word (or none). */
function DiceSetup({
  rolls,
  onChange,
}: {
  rolls: [number, number, number | null][];
  onChange: (r: [number, number, number | null][]) => void;
}) {
  const roll = () =>
    onChange(
      rolls.map(() => [
        Math.floor(Math.random() * STORY_HEROES.length),
        Math.floor(Math.random() * STORY_SITUATIONS.length),
        Math.random() < 0.8 ? Math.floor(Math.random() * STORY_WORDS.length) : null,
      ]),
    );
  return (
    <div className="space-y-2">
      <PushButton variant="secondary" onClick={roll}>
        <Picture id="dice-six-faces-five" size={18} /> Roll the dice
      </PushButton>
      {rolls.map((r, k) => (
        // biome-ignore lint/suspicious/noArrayIndexKey: three fixed story slots
        <div key={k} className="flex flex-wrap items-center gap-2 text-sm">
          <span className="w-16 text-muted">{`Story ${k + 1}`}</span>
          {(["hero", "situation", "word"] as const).map((die, i) => (
            <select
              key={die}
              aria-label={`Story ${k + 1} ${die}`}
              className={`${INPUT} w-auto`}
              value={r[i] ?? ""}
              onChange={(e) => {
                const next = rolls.map((x) => [...x]) as [number, number, number | null][];
                const v = e.target.value === "" ? null : Number(e.target.value);
                (next[k] as (number | null)[])[i] = v;
                onChange(next);
              }}
            >
              {die === "word" && <option value="">no rule</option>}
              {DICE[die].map((f, j) => (
                <option key={f.label} value={j}>
                  {f.label}
                </option>
              ))}
            </select>
          ))}
        </div>
      ))}
    </div>
  );
}

function GameSetup({
  view,
  game,
  versionId,
  onBack,
  onDifficulty,
  onPractice,
  onShowcase,
}: {
  view: WorldView;
  game: GameId;
  versionId: string;
  onBack: () => void;
  onDifficulty: (d: Difficulty) => void;
  onPractice: (o: {
    game: GameId;
    difficulty: Difficulty;
    settings: MinigameSettings;
    versionId: string;
    opponent: string | null;
  }) => void;
  onShowcase: () => Promise<void>;
}) {
  const socket = useSocket();
  const company = view.me.company;
  const [difficulty, setDifficulty] = useState<Difficulty>("easy");
  const [topic, setTopic] = useState<QuizTopic>("mixed");
  const [rolls, setRolls] = useState<[number, number, number | null][]>([
    [0, 0, 0],
    [3, 2, 4],
    [8, 10, null],
  ]);
  const [opponent, setOpponent] = useState<string>("");
  const [error, setError] = useState<string | null>(null);
  const rivals = rivalAis(view);
  const duel = (DUEL_GAMES as readonly string[]).includes(game);
  const settings: MinigameSettings =
    game === "quiz" ? { topic } : game === "story" ? { rolls } : {};
  const live = company?.products.find((p) => p.status === "live" && p.versionId === versionId);
  const shop = company?.shop.showcase;
  const lastShow = company?.showcases.at(-1);
  const nextDay = lastShow && shop ? lastShow.day + shop.cooldownDays : 0;
  const showcaseRunning = company?.showcases.some((x) => x.status === "running") ?? false;
  const showcaseReason = !live
    ? "Put this AI on sale to show it off."
    : showcaseRunning
      ? "Your last showcase is still going."
      : view.world.day < nextDay
        ? `The press saw you recently. Next on ${dayLabel(nextDay)}.`
        : null;
  return (
    <Module
      weight="heavy"
      label={GAME_NAMES[game]}
      hint={GAME_INFO[game].blurb}
      className="challenge-setup"
      actions={
        <PushButton variant="secondary" onClick={onBack}>
          All games
        </PushButton>
      }
    >
      <div className="challenge-setup__body">
        {game !== "story" && (
          <div>
            <RotarySelector
              legend="Difficulty"
              options={DIFFICULTIES.map((d) => ({ label: capitalize(d), value: d }))}
              value={difficulty}
              onChange={(d) => {
                setDifficulty(d);
                onDifficulty(d);
              }}
            />
            <p className="challenge-setup__note">
              {game === "simon"
                ? "Harder starts with harder commands. It gets harder as it goes either way."
                : `${DIFFICULTY_WORDS[difficulty]}. It gets harder as it goes.`}
            </p>
          </div>
        )}
        {game === "quiz" && (
          <label className="block text-sm">
            <span className="mb-1 block font-semibold">Topic</span>
            <select
              className={INPUT}
              value={topic}
              onChange={(e) => setTopic(e.target.value as QuizTopic)}
            >
              {QUIZ_TOPICS.map((t) => (
                <option key={t} value={t}>
                  {capitalize(t)}
                </option>
              ))}
            </select>
          </label>
        )}
        {game === "story" && <DiceSetup rolls={rolls} onChange={setRolls} />}
        {duel && rivals.length > 0 && (
          <label className="block text-sm">
            <span className="mb-1 block font-semibold">Against</span>
            <select
              className={INPUT}
              value={opponent}
              onChange={(e) => setOpponent(e.target.value)}
            >
              <option value="">Nobody: practice alone</option>
              {rivals.map((r) => (
                <option key={r.productId} value={r.productId}>
                  {`Duel ${r.companyName}'s ${r.productName}`}
                </option>
              ))}
            </select>
          </label>
        )}
        {error && (
          <p role="alert" className="text-sm text-danger">
            {error}
          </p>
        )}
        <div className="challenge-setup__keys">
          <PushButton
            onClick={() =>
              onPractice({ game, difficulty, settings, versionId, opponent: opponent || null })
            }
          >
            {opponent ? "Start the duel" : "Practice (free)"}
          </PushButton>
          {shop && !opponent && (
            <PushButton
              variant="secondary"
              disabled={showcaseReason !== null}
              title={showcaseReason ?? undefined}
              onClick={async () => {
                setError(null);
                const r = await socket.command(view.world.id, {
                  type: "startShowcase",
                  game,
                  difficulty,
                  versionId,
                  settings,
                });
                if (!r.ok) return setError(r.reason);
                await onShowcase();
              }}
            >
              {`Showcase live for the press (${formatMoney(shop.fee)})`}
            </PushButton>
          )}
        </div>
        {shop && !opponent && (
          <p className="challenge-setup__note">
            {showcaseReason ??
              "Practice is private. A showcase plays in front of the press: a great run wins fans, a bad one gets roasted."}
          </p>
        )}
      </div>
    </Module>
  );
}
