import { MILESTONE_NAMES, type NewsView, type WorldView } from "@airace/protocol";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useRef, useState } from "react";
import { monthName } from "../format.ts";
import { Picture } from "../pictures/Picture.tsx";
import type { PictureId } from "../pictures/set.generated.ts";
import { usePlaybackStore } from "../store/playback.ts";
import { useVotes } from "../store/votes.ts";
import { useWindows, type WindowSpec } from "../store/windows.ts";
import { MILESTONE_PICTURES } from "../surprises/milestonePictures.ts";

const SHOW_MS = 7000;
/** What a slip is about: the player's own results first, then the news (a busy month end). */
const FIRST = ["report-", "milestone-", "vote-", "proposal-", "battle-", "discovery-"];
const rank = (t: { id: string }) => {
  const k = FIRST.findIndex((p) => t.id.startsWith(p));
  return k < 0 ? FIRST.length : k;
};
/** The waiting slips in the order they print: by what they are about, then oldest first. */
function inTurn<T extends { id: string }>(all: T[]): T[] {
  return all
    .map((t, i) => ({ t, i }))
    .sort((a, b) => rank(a.t) - rank(b.t) || a.i - b.i)
    .map(({ t }) => t);
}

/** Slips printed at once; the rest wait their turn (up to QUEUE of them). */
const MOST = 3;
const QUEUE = 20;

/** The queue kept to QUEUE slips: the least important ones go first (by print order). */
export function trimSlips<T extends { id: string }>(all: T[]): T[] {
  if (all.length <= QUEUE) return all;
  const keep = new Set(
    inTurn(all)
      .slice(0, QUEUE)
      .map((t) => t.id),
  );
  return all.filter((t) => keep.has(t.id));
}

/**
 * Which slips show now, which have had their seven seconds (timed from when each was first shown,
 * so slips arriving behind never hold the ones in front), and how long until the next one goes.
 */
export function slipTurn<T extends { id: string }>(
  all: T[],
  shownAt: ReadonlyMap<string, number>,
  now: number,
): { visible: T[]; expired: string[]; nextIn: number | null } {
  const visible = inTurn(all).slice(0, MOST);
  const expired: string[] = [];
  let nextIn: number | null = null;
  for (const t of visible) {
    const left = (shownAt.get(t.id) ?? now) + SHOW_MS - now;
    if (left <= 0) expired.push(t.id);
    else nextIn = nextIn === null ? left : Math.min(nextIn, left);
  }
  return { visible, expired, nextIn };
}

type Toast = {
  id: string;
  label: string;
  headline: string;
  good: boolean;
  /** Milestones and top grades burst. */
  burst: boolean;
  opens: WindowSpec;
  /** News of how a challenge went: it waits while the player is watching one (§10.1). */
  spoiler?: boolean;
  /** A picture beside the headline (a milestone's). */
  pic?: PictureId;
};

/** News topics that tell how a challenge or battle went. */
const SPOILERS = new Set(["showcase", "ranking", "battle"]);

/** A news story about the player's company as a toast; milestones burst (bad viral news doesn't). */
function newsToast(n: NewsView): Toast {
  return {
    id: n.id,
    label: "News",
    headline: n.headline,
    good: n.sentiment >= 0,
    burst: n.sentiment > 0,
    opens: { kind: "customers" },
    spoiler: SPOILERS.has(n.topic),
  };
}

/** A rival's story that concerns the player; it opens that rival. */
function rivalToast(n: NewsView): Toast {
  return {
    id: n.id,
    label: n.topic === "trashTalk" ? "Rival" : "Rival launch",
    headline: n.headline,
    good: true,
    burst: false,
    opens: { kind: "rival", companyId: n.companyId ?? "" },
  };
}

const SPARKS = Array.from({ length: 14 }, (_, i) => {
  const a = (i / 14) * Math.PI * 2;
  const d = 34 + 18 * ((i * 7) % 3);
  return { id: i, x: Math.cos(a) * d, y: Math.sin(a) * d };
});

function Burst({ color }: { color: string }) {
  return (
    <span aria-hidden="true" className="pointer-events-none absolute top-1/2 left-6">
      {SPARKS.map((s) => (
        <motion.span
          key={s.id}
          className="absolute h-1.5 w-1.5 rounded-full"
          style={{ background: s.id % 2 ? color : "var(--brand-2)" }}
          initial={{ x: 0, y: 0, opacity: 1, scale: 1 }}
          animate={{ x: s.x, y: s.y, opacity: 0, scale: 0.4 }}
          transition={{ duration: 0.9, ease: "easeOut" }}
        />
      ))}
    </span>
  );
}

/**
 * News about the player's own company, and each new report card, pop up in
 * the corner as they happen (immersion design); good ones burst. A toast
 * opens what it is about.
 */
export function Toasts({ view }: { view: WorldView }) {
  const open = useWindows((s) => s.open);
  const mine = view.me.company?.id;
  const myName = view.companies.find((c) => c.id === mine)?.name ?? null;
  const archId = view.companies.find((c) => c.rival?.archetype)?.id ?? null;
  const reports = view.me.company?.reports;
  const battles = view.me.company?.battles;
  const milestones = view.me.company?.milestones;
  const discoveries = view.me.company?.discoveries;
  const proposals = view.me.company?.licenses.proposals;
  const seen = useRef<Set<string> | null>(null);
  const [toasts, setToasts] = useState<Toast[]>([]);
  const ballots = useVotes((s) => s.ballots);
  const votedOn = useRef(new Set<string>());
  // While a challenge plays back, how it went waits until it has been watched (§10.1).
  const watching = usePlaybackStore((s) => s.watching.length > 0);
  const watchingNow = useRef(watching);
  watchingNow.current = watching;
  const held = useRef<Toast[]>([]);
  useEffect(() => {
    if (watching || held.current.length === 0) return;
    const later = held.current;
    held.current = [];
    setToasts((t) => trimSlips([...t, ...later]));
  }, [watching]);

  // A friends' story battle opened to this player's vote (Stage 2).
  useEffect(() => {
    const fresh: Toast[] = Object.values(ballots)
      .filter((b) => b.closed === null && !votedOn.current.has(b.battleId))
      .map((b) => ({
        id: `vote-${b.battleId}`,
        label: "Vote",
        headline: "Vote on a story battle",
        good: true,
        burst: false,
        opens: { kind: "vote", battleId: b.battleId } as WindowSpec,
      }));
    for (const b of Object.values(ballots)) votedOn.current.add(b.battleId);
    if (fresh.length > 0) setToasts((t) => trimSlips([...t, ...fresh]));
  }, [ballots]);

  useEffect(() => {
    // Goals are gone (C67): an old world's goal news never prints as a slip.
    const news = view.feed.filter((f): f is NewsView => f.kind === "news" && f.topic !== "goal");
    const cards = reports ?? [];
    const fought = (battles ?? []).filter((b) => b.status === "done");
    const earned = milestones ?? [];
    const found = discoveries ?? [];
    const asks = (proposals ?? []).filter((p) => p.role === "licensor");
    const keys = [
      ...asks.map((p) => `proposal-${p.id}`),
      ...news.map((n) => n.id),
      ...cards.map((r) => `report-${r.month}`),
      ...fought.map((b) => `battle-${b.id}`),
      ...earned.map((m) => `milestone-${m.id}`),
      ...found.map((d) => `discovery-${d.id}`),
    ];
    if (seen.current === null) {
      // What was already there when the world opened is old news.
      seen.current = new Set(keys);
      return;
    }
    const known = seen.current;
    const fresh: Toast[] = [
      // Your own news (a battle's comes as its own toast below), the arch-rival's
      // launches, and trash-talk that names you.
      ...news
        .filter(
          (n) =>
            !known.has(n.id) &&
            ((n.companyId === mine && n.topic !== "battle") ||
              (n.companyId === archId && n.topic === "launch") ||
              (n.topic === "trashTalk" && myName !== null && n.headline.includes(myName))),
        )
        .map((n) => (n.companyId === mine ? newsToast(n) : rivalToast(n))),
      ...fought
        .filter((b) => !known.has(`battle-${b.id}`))
        .map((b) => {
          const rival = view.companies.find((c) => c.id === b.rivalId)?.name ?? "a rival";
          const w = (b.rounds ?? []).filter((r) => r.mine.score > r.theirs.score).length;
          const l = (b.rounds ?? []).filter((r) => r.mine.score < r.theirs.score).length;
          const verb = b.outcome === "win" ? "won" : b.outcome === "loss" ? "lost" : "drew";
          return {
            id: `battle-${b.id}`,
            label: "Battle",
            headline: `You ${verb} the ${b.skill} battle against ${rival}, ${w}–${l}`,
            good: b.outcome !== "loss",
            burst: b.outcome === "win",
            opens: { kind: "battle", battleId: b.id } as WindowSpec,
            spoiler: true,
          };
        }),
      ...earned
        .filter((m) => !known.has(`milestone-${m.id}`))
        .map((m) => ({
          id: `milestone-${m.id}`,
          label: "Milestone",
          headline: MILESTONE_NAMES[m.id],
          pic: MILESTONE_PICTURES[m.id],
          good: true,
          burst: true,
          opens: { kind: "milestones" } as WindowSpec,
        })),
      ...found
        .filter((d) => !known.has(`discovery-${d.id}`))
        .map((d) => ({
          id: `discovery-${d.id}`,
          label: "Discovery",
          headline: `Your AI has a surprise: ${d.title}`,
          good: d.kind !== "weakness" && d.kind !== "worse",
          burst: false,
          opens: { kind: "discovery", discoveryId: d.id } as WindowSpec,
        })),
      ...asks
        .filter((p) => !known.has(`proposal-${p.id}`))
        .map((p) => ({
          id: `proposal-${p.id}`,
          label: "License request",
          headline: `${p.otherName} asks to license ${p.aiName}`,
          good: true,
          burst: false,
          opens: { kind: "proposal", proposalId: p.id } as WindowSpec,
        })),
      ...cards
        .filter((r) => !known.has(`report-${r.month}`))
        .map((r) => ({
          id: `report-${r.month}`,
          label: "Report card",
          headline: `Your ${monthName(r.month)} report card: ${r.grade}`,
          good: r.grade !== "D" && r.grade !== "F",
          burst: r.grade === "A",
          opens: { kind: "report", month: r.month } as WindowSpec,
        })),
    ];
    for (const k of keys) known.add(k);
    const wait = watchingNow.current ? fresh.filter((t) => t.spoiler) : [];
    held.current.push(...wait);
    const now = fresh.filter((t) => !wait.includes(t));
    if (now.length > 0) setToasts((t) => trimSlips([...t, ...now]));
  }, [
    view.feed,
    view.companies,
    mine,
    myName,
    archId,
    reports,
    battles,
    milestones,
    discoveries,
    proposals,
  ]);

  // Each slip stays seven seconds from the moment it is shown; slips arriving behind it never
  // restart its clock (a busy month end would otherwise keep slips over the bench for minutes).
  const shownAt = useRef(new Map<string, number>());
  const [tick, setTick] = useState(0);
  // biome-ignore lint/correctness/useExhaustiveDependencies: tick re-checks the clock
  useEffect(() => {
    const now = Date.now();
    const { visible } = slipTurn(toasts, shownAt.current, now);
    for (const t of visible) if (!shownAt.current.has(t.id)) shownAt.current.set(t.id, now);
    const { expired, nextIn } = slipTurn(toasts, shownAt.current, now);
    if (expired.length > 0) {
      for (const id of expired) shownAt.current.delete(id);
      setToasts((all) => all.filter((x) => !expired.includes(x.id)));
      return;
    }
    if (nextIn === null) return;
    const timer = setTimeout(() => setTick((n) => n + 1), nextIn);
    return () => clearTimeout(timer);
  }, [toasts, tick]);

  return (
    <div className="pointer-events-none fixed top-[var(--slips-top,100px)] right-6 z-30 flex w-80 max-w-[calc(100vw-2rem)] flex-col gap-2.5">
      <AnimatePresence initial={false}>
        {slipTurn(toasts, shownAt.current, 0).visible.map((t) => (
          <motion.div
            key={t.id}
            role="status"
            layout
            initial={{ opacity: 0, y: -22, scaleY: 0.6 }}
            animate={{ opacity: 1, y: 0, scaleY: 1 }}
            exit={{ opacity: 0, y: -14 }}
            transition={{ type: "spring", stiffness: 380, damping: 32 }}
            className="slip pointer-events-auto relative"
          >
            {t.burst && <Burst color={t.good ? "var(--good)" : "var(--danger)"} />}
            <button
              type="button"
              onClick={(e) => {
                setToasts((all) => all.filter((x) => x.id !== t.id));
                open(t.opens, e.currentTarget);
              }}
              className="flex w-full items-start gap-3 px-4 pt-3.5 pb-3 text-left"
            >
              <span
                aria-hidden="true"
                className="lamp mt-1"
                data-state={t.good ? "ready" : "problem"}
              />
              <span>
                <span className="slip__label">{t.label}</span>
                <span className="player-text block font-semibold leading-snug">{t.headline}</span>
              </span>
              {t.pic && <Picture id={t.pic} size={30} className="slip__pic ml-auto" />}
            </button>
          </motion.div>
        ))}
      </AnimatePresence>
    </div>
  );
}
