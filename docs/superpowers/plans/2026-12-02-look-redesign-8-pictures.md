# Look redesign 8: pictures in the lab style (C63) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every emoji in the client is replaced by a picture from one open-licensed game picture set, engraved on the 3D dice, trophies and map pins, lit on the displays, flat at small sizes (C63, design §8.5).

**Architecture:** A development-time script (`apps/client/scripts/pictures.mjs`) copies the chosen pictures from the `@iconify-json/game-icons` package (a development dependency, never shipped) into a generated source file (`src/pictures/set.generated.ts`): each picture's game-icons id and SVG body, and the set's author and license. A `Picture` component draws one as inline SVG in `currentColor` (tones: flat, lit, engraved); `drawPicture` draws one on a 2D canvas (for 3D textures) from its paths. Each use maps its subject to a picture id where the subject is defined (dice faces, animals, milestones, games, sponsor kinds). The words that go with each picture stay as they are (R1, R7).

**Tech Stack:** React 19, TypeScript, three.js 0.187, Vitest + happy-dom; `@iconify-json/game-icons` (CC BY 3.0) as a devDependency.

**Spec:** `docs/superpowers/specs/2026-11-26-look-redesign-design.md` (§0 C63, §8.5, §2 anti-goals); ADR `docs/decisions/0011-look-redesign.md` §8.

## Global Constraints

- One set, one style: game-icons.net pictures only (ADR 0011 §8). No other icon set, no emoji left (a test guards it).
- A picture never replaces words the AI chose or the plain name of a thing: every picture keeps its label in text beside it or as its accessible name.
- Typographic marks are not emoji and stay: arrows (← →), ✓ ✕ ✗, ⌫, ▶ ❚❚.
- Credit: the client shows the set's credit (game-icons.net, CC BY 3.0, Lorc, Delapouite and other contributors) on the lab door; the generated file records each picture's id, the set's author and license.
- The package is a development dependency only; the generated file is committed; the client bundle never imports the package.

## Review Focus

1. A picture id typed in code that the set doesn't have: the type check must refuse it (ids are a union generated from the chosen list).
2. A canvas without a 2D context (tests, some headless browsers): 3D dice, trophies and pins still build, without the picture.
3. The generated file drifting from the script's list: a test rebuilds it from the package and compares.
4. Screen readers: a picture beside its words is hidden from them; a picture standing alone carries its name.
5. Light glass vs dark displays: pictures use `currentColor`, so they read on both.

---

### Task 1: The picture set, `Picture`, `drawPicture` and the credit

**Files:**
- Create: `apps/client/scripts/pictures.mjs`, `apps/client/src/pictures/set.generated.ts` (generated), `apps/client/src/pictures/Picture.tsx`, `apps/client/src/pictures/draw.ts`
- Modify: `apps/client/package.json` (devDependency `@iconify-json/game-icons`, script `"pictures": "node scripts/pictures.mjs"`), the lab door screen (`src/screens/Home.tsx`) for the credit line
- Test: `apps/client/test/pictures.test.tsx`

**Interfaces:**
- Produces:
  - `scripts/pictures.mjs`: `export const CHOSEN: string[]` (every game-icons id used), `export function buildPictures(icons: { icons: Record<string, { body: string }> }, ids: string[]): Record<string, { body: string }>`; run directly, it writes the generated file.
  - `set.generated.ts`: `export const PICTURES = {...} as const`, `export type PictureId = keyof typeof PICTURES`, `export const PICTURE_CREDIT = { set: "game-icons.net", authors: "Lorc, Delapouite and other contributors", license: "CC BY 3.0", url: "https://game-icons.net" }`.
  - `Picture({ id, size = 24, label, tone = "flat", className })`: inline `<svg viewBox="0 0 512 512">` with the body, `fill: currentColor`; with `label` it is `role="img"` named by it, without it `aria-hidden`. Tones: `flat`; `lit` (a glow in the current color, for displays); `engraved` (a dark inset and a light lower edge, for metal).
  - `drawPicture(ctx: CanvasRenderingContext2D, id: PictureId, x: number, y: number, size: number, color: string): void` — fills each path's `d` as a `Path2D`, scaled from 512.
- The chosen list (about 90 ids) covers: Story Dice heroes, situations and words; the pattern animals; the twelve milestone marks; the five game marks; the three sponsored-event marks; the stage marks (flag, door, die, heart, star); and the remaining marks (sparkles, thumb up, pencil, help).

- [ ] **Step 1: Failing tests** in `pictures.test.tsx`:
  - "the set has every chosen picture, copied as the package has it": `buildPictures(require icons.json, CHOSEN)` deep-equals `PICTURES` (bodies), and every `CHOSEN` id is a key.
  - "a picture with a label is named; one without is hidden from screen readers": `<Picture id="fox-head" label="a fox" />` → `getByRole("img", { name: "a fox" })`; without label → `svg[aria-hidden="true"]`.
  - "draws a picture on a canvas from its paths": a fake `ctx` with `fill` spy and `Path2D` stubbed → `fill` called at least once; scale set to `size / 512`.
  - "the lab door credits the pictures": render the lab door → text containing "game-icons.net" and "CC BY 3.0".
- [ ] **Step 2: Run** `npx vitest run --project @airace/client test/pictures.test.tsx` — Expected: FAIL.
- [ ] **Step 3: Implement**, run `npm run pictures -w @airace/client` to generate.
- [ ] **Step 4: Run the same** — Expected: PASS.
- [ ] **Step 5: Commit** `feat(client): one picture set in the lab style (game-icons.net, CC BY 3.0)`.

### Task 2: Story Dice and the pattern puzzles

**Files:**
- Modify: `apps/client/src/games/pictures.tsx` (`DICE` faces carry `pic: PictureId` instead of `emoji`; `ANIMAL_PICTURES` replaces `ANIMAL_EMOJI`; `Picture` of the patterns draws animals as pictures), `apps/client/src/games/Stages.tsx` (`Die`), `apps/client/src/games/Games.tsx` (dice setup options and "Roll the dice"), `apps/client/src/games/boards/diceBoard.ts` (each face engraves its picture above its words)
- Test: `apps/client/test/games.test.tsx`, `apps/client/test/boards.test.ts`

**Interfaces:**
- Produces: `DICE.hero[i].pic`, `DICE.situation[i].pic`, `DICE.word[i].pic` (`PictureId`); `ANIMAL_PICTURES: Record<string, PictureId>`; `BoardState.faces` becomes `[DieFace, DieFace, DieFace | null]` with `DieFace = { words: string; pic: PictureId }`.

- [ ] **Step 1: Failing tests:** every hero, situation and word has a picture of the set (`DICE.*.every(f => f.pic in PICTURES)`); every animal of the pattern puzzles (protocol's animal list) has one; the Story Dice stage shows the hero's picture named by its words (`getByRole("img", { name: "a fox" })`); a pattern animal renders as a picture named "cat"; the dice board builds and rolls with picture faces (no canvas: no texture, no throw).
- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement.** The dice setup's `<option>`s keep their words only (an option can't hold a picture).
- [ ] **Step 4: Run** games, boards, chamber tests — Expected: PASS.
- [ ] **Step 5: Commit** `feat(client): Story Dice and pattern puzzles drawn in pictures`.

### Task 3: Trophies in pictures

**Files:**
- Modify: `apps/client/src/surprises/Trophies.tsx` (`MILESTONE_PICTURES: Record<MilestoneId, PictureId>` replaces `MILESTONE_ICONS`), `apps/client/src/components/Toasts.tsx` (a milestone slip shows its picture beside the headline; the headline is the milestone's name), `apps/client/src/trophies/trophyStage.ts` (each trophy's base carries its picture engraved on a front plate)
- Test: `apps/client/test/surprises.test.tsx` (or the trophies test file), `apps/client/test/trophies3d.test.ts`

**Interfaces:**
- Produces: `MILESTONE_PICTURES`; `Toast.pic?: PictureId`; trophy plates named `plate-<milestoneId>`.

- [ ] **Step 1: Failing tests:** every milestone has a picture; the trophies list shows each earned milestone's picture (hidden from screen readers, its name in text); a milestone slip reads the milestone's name with no emoji; the 3D shelf gives each trophy a `plate-<id>` (built without a canvas too).
- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** `feat(client): trophies and milestone slips in pictures`.

### Task 4: Every other mark, and no emoji left

**Files:**
- Modify: `apps/client/src/games/Games.tsx` (`GAME_INFO.icon` → `pic`, shown on each selector plate), `apps/client/src/games/Stages.tsx` (the finish flag, the doors, the no-rule die, the lives as hearts), `apps/client/src/spending/Spending.tsx` (`SPONSOR_WORDS[kind].pic`; the rating stars), `apps/client/src/screens/Market.tsx`, `apps/client/src/map/TileMap.tsx`, `apps/client/src/map/mapStage.ts` (sponsor pins draw the picture), `apps/client/src/screens/Company.tsx` ("Customize your look"), `apps/client/src/surprises/Lessons.tsx` (the coaching keys)
- Test: `apps/client/test/noEmoji.test.ts`, plus the touched screens' tests

**Interfaces:**
- Consumes: Task 1.
- Produces: `MapMarks[region].sponsor` becomes a `PictureId`.

- [ ] **Step 1: Failing test** `noEmoji.test.ts` "the client has no emoji left": reads every `.ts`/`.tsx` under `apps/client/src` (except `pictures/set.generated.ts`) and finds no character in the emoji ranges (U+1F000–U+1FAFF, U+2600–U+27BF, U+2B50, U+2B55, U+FE0F) other than the typographic marks the Global Constraints keep (✓ ✕ ✗ ❚); its failure lists file:line.
- [ ] **Step 2: Run** — Expected: FAIL listing the remaining marks.
- [ ] **Step 3: Implement** each replacement; lives keep their accessible name ("N lives left").
- [ ] **Step 4: Run** the no-emoji test and the client suite — Expected: PASS.
- [ ] **Step 5: Commit** `feat(client): every remaining mark drawn from the picture set`.

### Task 5: Checks, screenshots, docs

- [ ] `npm run check`, `npm test`, `npm run e2e` (judge timeouts under load by a rerun).
- [ ] Screenshots of the dice, the trophies, the selector, a map pin (preview page or the check game).
- [ ] Final review (fresh reviewer), fixes, `docs/progress.md`, `docs/handoff/next-steps.md` (plan 9 the hunt), ledger copy, commit, push.
