import { create } from "zustand";
import type { GuideMark, GuideStepId } from "./steps.ts";

/** One world's progress: steps skipped, things done that the world doesn't record, the last line. */
export type GuideWorld = {
  skipped: GuideStepId[];
  marks: GuideMark[];
  /** "show" once the first customers arrived while the guide watched; "closed" after. */
  finale: "show" | "closed" | null;
};

export type GuideSaved = { off: boolean; worlds: Record<string, GuideWorld> };

const EMPTY: GuideSaved = { off: false, worlds: {} };
const NEW_WORLD: GuideWorld = { skipped: [], marks: [], finale: null };

/** Each player's guide is kept in the browser under their own key. */
export function guideKey(userId: string): string {
  return `airace.guide.${userId}`;
}

function read(userId: string): GuideSaved {
  try {
    const raw = localStorage.getItem(guideKey(userId));
    if (!raw) return EMPTY;
    const parsed = JSON.parse(raw) as Partial<GuideSaved>;
    return {
      off: parsed.off === true,
      worlds: typeof parsed.worlds === "object" && parsed.worlds ? parsed.worlds : {},
    };
  } catch {
    // Damaged or blocked storage: start fresh for this visit.
    return EMPTY;
  }
}

function write(userId: string | null, saved: GuideSaved): void {
  if (!userId) return;
  try {
    localStorage.setItem(guideKey(userId), JSON.stringify(saved));
  } catch {
    // A browser without storage keeps the guide for this visit only.
  }
}

type Guide = {
  userId: string | null;
  saved: GuideSaved;
  /** Reads the player's guide (on by default for a new player). */
  load(userId: string): void;
  skip(worldId: string, step: GuideStepId): void;
  mark(worldId: string, mark: GuideMark): void;
  /** "Skip the tutorial": the guide stays off until the player switches it on. */
  skipAll(): void;
  /** The Guide switch: on again starts over from the first unfinished step. */
  setOn(on: boolean): void;
  showFinale(worldId: string): void;
  closeFinale(worldId: string): void;
};

export const useGuide = create<Guide>((set, get) => {
  function update(change: (saved: GuideSaved) => GuideSaved): void {
    const saved = change(get().saved);
    set({ saved });
    write(get().userId, saved);
  }
  function inWorld(worldId: string, change: (w: GuideWorld) => GuideWorld): void {
    update((s) => ({
      ...s,
      worlds: { ...s.worlds, [worldId]: change(s.worlds[worldId] ?? NEW_WORLD) },
    }));
  }
  return {
    userId: null,
    saved: EMPTY,
    load(userId) {
      set({ userId, saved: read(userId) });
    },
    skip(worldId, step) {
      inWorld(worldId, (w) =>
        w.skipped.includes(step) ? w : { ...w, skipped: [...w.skipped, step] },
      );
    },
    mark(worldId, mark) {
      if (get().saved.worlds[worldId]?.marks.includes(mark)) return;
      inWorld(worldId, (w) => ({ ...w, marks: [...w.marks, mark] }));
    },
    skipAll() {
      update((s) => ({ ...s, off: true }));
    },
    setOn(on) {
      update((s) =>
        on
          ? {
              off: false,
              worlds: Object.fromEntries(
                Object.entries(s.worlds).map(([id, w]) => [
                  id,
                  { ...w, skipped: [], finale: null },
                ]),
              ),
            }
          : { ...s, off: true },
      );
    },
    showFinale(worldId) {
      inWorld(worldId, (w) => ({ ...w, finale: "show" }));
    },
    closeFinale(worldId) {
      inWorld(worldId, (w) => ({ ...w, finale: "closed" }));
      update((s) => ({ ...s, off: true }));
    },
  };
});
