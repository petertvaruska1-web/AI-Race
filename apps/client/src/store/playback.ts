import { create } from "zustand";

/**
 * What the player is watching right now (design §10.1): a challenge or battle playing back.
 * While anything is watched, the news about how it went waits, so it never spoils the ending.
 */
export const usePlaybackStore = create<{
  watching: string[];
  watch(id: string): void;
  unwatch(id: string): void;
}>((set) => ({
  watching: [],
  watch: (id) => set((s) => (s.watching.includes(id) ? s : { watching: [...s.watching, id] })),
  unwatch: (id) => set((s) => ({ watching: s.watching.filter((w) => w !== id) })),
}));
