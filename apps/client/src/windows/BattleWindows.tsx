import { BATTLE_SKILLS, type BattleSkill, type BattleView, type WorldView } from "@airace/protocol";
import { getBalance } from "@airace/sim";
import { motion } from "motion/react";
import { useEffect, useRef, useState } from "react";
import { PushButton } from "../bench/PushButton.tsx";
import { Button } from "../components/Button.tsx";
import { INPUT } from "../components/Field.tsx";
import { dayLabel, formatMoney } from "../format.ts";
import { makerOnline } from "../friends.ts";
import { roundBeats, typedLength } from "../games/director.ts";
import { usePlayback } from "../games/usePlayback.ts";
import { rivalAis } from "../rivals.ts";
import { type CardView, useCards } from "../store/cards.ts";
import { useSocket } from "../store/session.ts";
import { useWindows } from "../store/windows.ts";
import { useReadable } from "../theme/glass.ts";
import { GoneWindow, WindowFrame, type WindowProps } from "./WindowFrame.tsx";

export const SKILL_NAMES: Record<BattleSkill, string> = {
  knowledge: "Knowledge",
  coding: "Coding",
  instruction: "Following instructions",
  pattern: "Patterns",
  creativity: "Creativity",
};

/** Why a skill can't be battled right now against `rivalProductId`, or null. */
function blocked(view: WorldView, rivalProductId: string, skill: BattleSkill): string | null {
  const b = getBalance(view.world.balance).economy.battles;
  const company = view.me.company;
  const rival = view.companies.find((c) => c.products.some((p) => p.id === rivalProductId));
  if (!company || !rival) return "Pick an AI to battle.";
  if (company.battles.some((x) => x.status === "running"))
    return "Your last battle is still going.";
  const last = company.battles.filter((x) => x.rivalId === rival.id).at(-1);
  if (last && view.world.day < last.day + b.cooldownDays) {
    return `You battled ${rival.name} recently. Try again on ${dayLabel(last.day + b.cooldownDays)}.`;
  }
  if (skill === "creativity") {
    const theirs = rival.products.find((p) => p.id === rivalProductId)?.version?.scores?.creativity;
    const mine = company.products
      .filter((p) => p.status === "live")
      .map((p) => company.versions.find((v) => v.id === p.versionId)?.scores?.creativity);
    if (typeof theirs !== "number" || !mine.some((m) => typeof m === "number")) {
      return "Creativity can't be judged on this computer yet.";
    }
  }
  return null;
}

type BattleTarget = {
  productId: string;
  companyName: string;
  productName: string;
  /** A friend's AI answers on its maker's computer (Fair off), which must be on. */
  online: boolean;
};

/** The AIs to battle: the rivals' and other players' AIs on sale (Stage 2). */
function battleTargets(view: WorldView, cards: CardView[] | null): BattleTarget[] {
  const rivals = rivalAis(view).map((r) => ({ ...r, online: true }));
  const players = view.companies
    .filter((c) => c.rival === null && c.id !== view.me.company?.id)
    .sort((a, b) => a.name.localeCompare(b.name))
    .flatMap((c) =>
      c.products
        .filter((p) => p.status === "live" && p.version)
        .map((p) => ({
          productId: p.id,
          companyName: c.name,
          productName: p.name,
          online: makerOnline(view, cards, c.ownerUserId),
        })),
    );
  return [...players, ...rivals];
}

/** Pick an AI on sale (a rival's or a friend's) and a skill, then start the battle (§10). */
export function NewBattleWindow({
  entry,
  view,
  rivalProductId,
}: WindowProps & { rivalProductId?: string }) {
  const socket = useSocket();
  const back = useWindows((s) => s.back);
  const cards = useCards((s) => s.cards);
  const targets = battleTargets(view, cards);
  const firstOpen = targets.find((t) => t.online)?.productId ?? "";
  const [target, setTarget] = useState(rivalProductId ?? firstOpen);
  const [skill, setSkill] = useState<BattleSkill>("knowledge");
  const [problem, setProblem] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  const fee = getBalance(view.world.balance).economy.battles.fee;
  const reason = target ? blocked(view, target, skill) : "Pick an AI to battle.";

  async function start() {
    setProblem(null);
    setSending(true);
    const res = await socket.command(view.world.id, {
      type: "startBattle",
      rivalProductId: target,
      skill,
    });
    setSending(false);
    if (res.ok) back();
    else setProblem(res.reason);
  }

  return (
    <WindowFrame
      entry={entry}
      title="Start a battle"
      subtitle={`Both AIs answer the same fresh questions. A battle costs ${formatMoney(fee)}.`}
    >
      {targets.length === 0 ? (
        <p className="text-sm text-muted">No one else has an AI on sale yet.</p>
      ) : (
        <div className="space-y-4">
          <label className="block text-sm">
            <span className="mb-1 block font-semibold">Against</span>
            <select className={INPUT} value={target} onChange={(e) => setTarget(e.target.value)}>
              {targets.map((t) => (
                <option key={t.productId} value={t.productId} disabled={!t.online}>
                  {`${t.companyName}'s ${t.productName}${t.online ? "" : " (computer off)"}`}
                </option>
              ))}
            </select>
          </label>
          <fieldset>
            <legend className="mb-1 text-sm font-semibold">Skill</legend>
            <div className="grid gap-2 sm:grid-cols-2">
              {BATTLE_SKILLS.map((k) => {
                const why = blocked(view, target, k);
                return (
                  <label
                    key={k}
                    className={`inset flex items-start gap-2 text-sm ${skill === k ? "inset--lit" : ""}`}
                  >
                    <input
                      type="radio"
                      name="skill"
                      checked={skill === k}
                      onChange={() => setSkill(k)}
                    />
                    <span>
                      {SKILL_NAMES[k]}
                      {why && <span className="block text-xs text-muted">{why}</span>}
                    </span>
                  </label>
                );
              })}
            </div>
          </fieldset>
          <Button disabled={sending || !target || reason !== null} onClick={() => void start()}>
            Start the battle
          </Button>
          {problem && (
            <p role="alert" className="text-sm text-danger">
              {problem}
            </p>
          )}
        </div>
      )}
    </WindowFrame>
  );
}

type Transcript = { mine: string; theirs: string }[];
type StreamData =
  | { kind: "text"; round: number; side: "mine" | "theirs"; text: string }
  | { kind: "done" }
  | { kind: "calledOff" };

function wins(b: BattleView): [number, number] {
  let w = 0;
  let l = 0;
  for (const r of b.rounds ?? []) {
    if (r.mine.score > r.theirs.score) w += 1;
    if (r.mine.score < r.theirs.score) l += 1;
  }
  return [w, l];
}

/** One battle: both AIs' replies side by side, streaming live, then the result. */
export function BattleWindow({ entry, view, battleId }: WindowProps & { battleId: string }) {
  const socket = useSocket();
  const battle = view.me.company?.battles.find((b) => b.id === battleId);
  const me = view.companies.find((c) => c.id === view.me.company?.id);
  const rival = view.companies.find((c) => c.id === battle?.rivalId);
  const running = battle?.status === "running";
  const [live, setLive] = useState<Transcript>([]);
  const worldId = view.world.id;
  const readable = useReadable();

  useEffect(() => {
    if (!running) return;
    let cancelled = false;
    socket
      .query<{ rounds: Transcript }>({ kind: "battle", worldId, battleId })
      .then((r) => {
        if (!cancelled) setLive((now) => (now.length > 0 ? now : r.rounds));
      })
      .catch(() => {});
    const off = socket.subscribe(`battle:${worldId}:${battleId}`, (raw) => {
      const data = raw as StreamData;
      if (data.kind !== "text") return;
      setLive((now) => {
        const next = now.map((r) => ({ ...r }));
        while (next.length <= data.round) next.push({ mine: "", theirs: "" });
        const round = next[data.round] as { mine: string; theirs: string };
        round[data.side] += data.text;
        return next;
      });
    });
    return () => {
      cancelled = true;
      off();
    };
  }, [socket, worldId, battleId, running]);

  const rounds = battle?.rounds
    ? battle.rounds.map((r, round) => ({
        round,
        prompt: r.prompt,
        expected: r.expected,
        mine: r.mine.reply,
        theirs: r.theirs.reply,
        scores: [r.mine.score, r.theirs.score] as const,
      }))
    : live.map((r, round) => ({
        round,
        prompt: null,
        expected: null,
        mine: r.mine,
        theirs: r.theirs,
        scores: null,
      }));
  // A battle watched while it runs (or again, on request) plays round by round (§10.1); one
  // opened after it ended shows at once.
  const [replays, setReplays] = useState(0);
  const watchedLive = useRef(running);
  const play = usePlayback({
    id: `battle-${battleId}-${replays}`,
    beats: rounds.map((r) => roundBeats(r.mine, r.theirs)),
    live: running,
    active: watchedLive.current || replays > 0,
  });
  const { head } = play;

  if (!battle || !me || !rival) return <GoneWindow entry={entry} />;
  const [w, l] = wins(battle);
  const outcome =
    battle.outcome && head.ended
      ? `${battle.outcome === "win" ? "Win" : battle.outcome === "loss" ? "Loss" : "Draw"} ${w}–${l}`
      : null;
  const judged = (i: number) =>
    head.ended || i < head.index || (i === head.index && head.phase === "verdict");
  // A round shows once there is something in it: its question, or its first words.
  const shown = rounds.filter(
    (r) =>
      (head.ended || r.round <= head.index) &&
      (r.prompt !== null ||
        judged(r.round) ||
        typedLength(r.mine, head, r.round) + typedLength(r.theirs, head, r.round) > 0),
  );
  const playing = !head.ended && !play.skipped;
  return (
    <WindowFrame
      entry={entry}
      title={`${SKILL_NAMES[battle.skill]} battle: ${battle.mine.productName} vs ${battle.theirs.productName}`}
      subtitle={`${dayLabel(battle.day)} · against ${rival.name}`}
      wide
    >
      {outcome && (
        <motion.p
          initial={{ scale: 1.6, opacity: 0, rotate: -8 }}
          animate={{ scale: 1, opacity: 1, rotate: -4 }}
          className="stamp-mark battle-stamp mb-4"
          data-tone={
            battle.outcome === "win" ? "good" : battle.outcome === "loss" ? "bad" : "plain"
          }
        >
          {outcome}
        </motion.p>
      )}
      {battle.pointsChange !== null && head.ended && (
        <p className="mb-4 text-sm font-semibold">
          {`${battle.pointsChange >= 0 ? "+" : ""}${battle.pointsChange} ranking points`}
        </p>
      )}
      {battle.status === "calledOff" && (
        <p className="mb-4 text-sm text-muted">
          This battle was called off, and the fee was refunded.
        </p>
      )}
      <div className="battle-keys">
        {playing && (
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
        {head.ended && battle.status === "done" && rounds.length > 0 && (
          <PushButton variant="secondary" onClick={() => setReplays((n) => n + 1)}>
            Watch it again
          </PushButton>
        )}
      </div>
      <div className="battle-sides">
        <p style={{ color: readable(me.palette.primary) }}>
          {`${me.name}'s ${battle.mine.productName}`}
        </p>
        <p style={{ color: readable(rival.palette.primary) }}>
          {`${rival.name}'s ${battle.theirs.productName}`}
        </p>
      </div>
      {running && (rounds.length === 0 || play.waiting) && (
        <p className="mt-3 text-sm text-muted">
          {rounds.length === 0 ? "Waiting for the first answers…" : "The AIs are answering…"}
        </p>
      )}
      <ol className="battle-rounds">
        {shown.map((r) => (
          <li key={r.round} className="display battle-round">
            {r.prompt && <p className="battle-round__prompt">{r.prompt}</p>}
            <div className="battle-round__sides">
              {(["mine", "theirs"] as const).map((side, i) => {
                const text = r[side].slice(0, typedLength(r[side], head, r.round));
                return (
                  <div key={side}>
                    <p data-testid={`round-${r.round}-${side}`} className="battle-round__reply">
                      {text ||
                        (r.scores && judged(r.round) && (
                          <span className="italic text-muted">(no answer)</span>
                        ))}
                    </p>
                    {r.scores && judged(r.round) && (
                      <>
                        <p className="battle-round__verdict">{verdict(r.scores[i] ?? 0)}</p>
                        <div className="battle-round__bar">
                          <motion.div
                            className="h-full rounded-full"
                            style={{
                              backgroundColor: readable(
                                i === 0 ? me.palette.primary : rival.palette.primary,
                              ),
                            }}
                            initial={{ width: 0 }}
                            animate={{ width: `${Math.round(100 * (r.scores[i] ?? 0))}%` }}
                          />
                        </div>
                      </>
                    )}
                  </div>
                );
              })}
            </div>
            {r.expected && judged(r.round) && (
              <p className="battle-round__expected">{`Right answer: ${r.expected.trim()}`}</p>
            )}
          </li>
        ))}
      </ol>
    </WindowFrame>
  );
}

/** A round's score in words: right (1), close (partly right) or a miss. */
function verdict(score: number): string {
  if (score >= 1) return "Right";
  return score > 0 ? `Close (${Math.round(100 * score)}%)` : "Miss";
}
