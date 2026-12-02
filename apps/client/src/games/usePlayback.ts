import { useEffect, useRef, useState } from "react";
import { usePlaybackStore } from "../store/playback.ts";
import { markInteracting } from "../three/engine.ts";
import { type Beat, type Playhead, playhead, timelineMs } from "./director.ts";

/** Playback advances in game-time ticks: steady, and paused with the tab when it is hidden. */
const TICK_MS = 50;

/**
 * Plays a challenge back at a watchable pace (design §10.1). `live` while the AI is still
 * playing (the playhead waits at the last step it sent); `active` false for a run that had
 * already ended when it was opened, which shows at once. Faster doubles the pace; Skip shows
 * everything there is.
 */
export function usePlayback(o: { id: string; beats: Beat[][]; live: boolean; active: boolean }): {
  head: Playhead;
  faster: boolean;
  setFaster(on: boolean): void;
  skip(): void;
  skipped: boolean;
  waiting: boolean;
} {
  const [clock, setClock] = useState(0);
  const [faster, setFaster] = useState(false);
  const [skipped, setSkipped] = useState(false);
  const total = timelineMs(o.beats);
  const pace = useRef({ total, faster });
  pace.current = { total, faster };

  // A new run starts from its first step.
  // biome-ignore lint/correctness/useExhaustiveDependencies: the run's id is what resets it
  useEffect(() => {
    setClock(0);
    setSkipped(false);
  }, [o.id]);

  const shown = !o.active || skipped;
  const playing = !shown && (clock < total || o.live);

  useEffect(() => {
    if (!playing) return;
    const timer = setInterval(() => {
      const { total: end, faster: fast } = pace.current;
      setClock((c) => {
        if (c < end) markInteracting(200);
        return Math.min(end, c + TICK_MS * (fast ? 2 : 1));
      });
    }, TICK_MS);
    return () => clearInterval(timer);
  }, [playing]);

  const watch = usePlaybackStore((s) => s.watch);
  const unwatch = usePlaybackStore((s) => s.unwatch);
  useEffect(() => {
    if (!playing) return;
    watch(o.id);
    return () => unwatch(o.id);
  }, [playing, o.id, watch, unwatch]);

  const at = playhead(o.beats, shown ? Number.POSITIVE_INFINITY : clock);
  // While the AI is still playing, the end of what it sent is not the end of the game.
  const head = o.live && at.ended ? { ...at, ended: false } : at;
  return {
    head,
    faster,
    setFaster,
    skip: () => setSkipped(true),
    skipped,
    waiting: !shown && o.live && clock >= total,
  };
}
