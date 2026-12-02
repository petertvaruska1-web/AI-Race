import { STORY_HEROES, STORY_SITUATIONS, STORY_WORDS } from "@airace/protocol";
import { Picture } from "../pictures/Picture.tsx";
import type { PictureId } from "../pictures/set.generated.ts";

// How the games draw their content: pattern terms as discs, animals and tiles; Story Dice
// faces as pictures. The words the AI chose are always shown too (R1: nothing is hidden).

export const COLOR_HEX: Record<string, string> = {
  red: "#ef4444",
  blue: "#3b82f6",
  green: "#22c55e",
  yellow: "#eab308",
  pink: "#ec4899",
  purple: "#a855f7",
  orange: "#f97316",
  black: "#1f2937",
  white: "#f9fafb",
  brown: "#92400e",
  gray: "#9ca3af",
  gold: "#d4a017",
};

/** The pattern puzzles' animals as pictures of the set. */
export const ANIMAL_PICTURES: Record<string, PictureId> = {
  cat: "cat",
  dog: "sitting-dog",
  cow: "cow",
  pig: "pig",
  hen: "chicken",
  fox: "fox-head",
  frog: "frog",
  duck: "duck",
  bear: "bear-head",
  lion: "lion",
  fish: "tropical-fish",
  bird: "hummingbird",
};

const HERO_PICTURES: PictureId[] = [
  "fox-head",
  "vintage-robot",
  "lighthouse",
  "dragon-head",
  "sitting-dog",
  "mouse",
  "bear-head",
  "palette",
  "teapot",
  "magnifying-glass",
  "goat",
  "paper-boat",
  "snail",
  "bee",
  "floating-ghost",
  "raven",
  "person",
  "moon",
  "sperm-whale",
  "wizard-face",
];
const SITUATION_PICTURES: PictureId[] = [
  "compass",
  "hobbit-door",
  "big-wave",
  "umbrella",
  "three-friends",
  "whistle",
  "podium-winner",
  "treasure-map",
  "steam-locomotive",
  "house",
  "musical-notes",
  "snowflake-2",
  "falling-star",
  "beanstalk",
  "top-hat",
  "modern-city",
  "silence",
  "cake-slice",
  "rainbow-star",
  "night-sleep",
];
const WORD_PICTURES: PictureId[] = [
  "key",
  "treasure-map",
  "top-hat",
  "cake-slice",
  "flat-star",
  "sailboat",
  "love-song",
  "door",
  "pine-tree",
  "moon",
  "ringing-bell",
  "diamond-ring",
];

/** Story Dice faces: each its words and its picture. */
export const DICE = {
  hero: STORY_HEROES.map((label, i) => ({ label, pic: HERO_PICTURES[i] ?? "dice-six-faces-five" })),
  situation: STORY_SITUATIONS.map((label, i) => ({
    label,
    pic: SITUATION_PICTURES[i] ?? "dice-six-faces-five",
  })),
  word: STORY_WORDS.map((label, i) => ({ label, pic: WORD_PICTURES[i] ?? "dice-six-faces-five" })),
};

export type Pic = { kind: "color" | "animal" | "number" | "letter"; value: string };

/** One pattern term as a picture: a colored disc, an animal, or a number or letter tile. */
export function PatternTerm({ p, size = 44 }: { p: Pic; size?: number }) {
  if (p.kind === "color") {
    return (
      <span
        role="img"
        aria-label={p.value}
        title={p.value}
        className="pattern-disc"
        style={{ width: size, height: size, backgroundColor: COLOR_HEX[p.value] ?? "#888" }}
      />
    );
  }
  if (p.kind === "animal") {
    return (
      <span title={p.value} className="inline-flex">
        <Picture
          id={ANIMAL_PICTURES[p.value] ?? "help"}
          label={p.value}
          size={size * 0.9}
          tone="lit"
        />
      </span>
    );
  }
  return (
    <span
      className="inline-flex items-center justify-center rounded-lg bg-surface-2 font-display font-bold"
      style={{ minWidth: size, height: size, fontSize: size * 0.42, padding: "0 6px" }}
    >
      {p.value}
    </span>
  );
}
