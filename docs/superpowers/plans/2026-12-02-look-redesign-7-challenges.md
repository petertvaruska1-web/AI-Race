# Look redesign 7: challenges at a watchable pace — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every AI challenge (Playground games, duels, press showcases, Arena battles) plays back at about a minute in a challenge chamber with its board in 3D, "Faster" and "Skip to the result" (C59, design §10.1).

**Architecture:** The worker keeps playing at full speed. A pure client "director" (`games/director.ts`) turns the steps received so far into a timeline of beats (question, thinking, answer, verdict, move) and answers "where is the playhead at clock t". A hook (`games/usePlayback.ts`) advances that clock on a fixed tick, doubled by Faster, jumped to the end by Skip, held at the live edge while the AI is still playing. The chamber feeds the stages only the played part (the current step gated by phase: answer typed out as a prefix, verdict and board move only at their beats). Answers are only delayed, never changed (R1). Each game's board becomes a three.js stage with the existing SVG drawing as its no-WebGL fallback. A small store (`store/playback.ts`) says what is being watched, so battle and showcase slips wait until it is watched (§10.1).

**Tech Stack:** React 19, TypeScript, three.js 0.187 (shared engine `three/engine.ts`, `View3D`), zustand, Vitest + happy-dom, Playwright e2e.

**Spec:** `docs/superpowers/specs/2026-11-26-look-redesign-design.md` (§8.4 challenge boards, §10 Playground/Arena, §10.1, §11, §15); ADR `docs/decisions/0011-look-redesign.md` §6.

## Global Constraints

- R1: the AI's words and choices are shown exactly as received; pacing only delays them. A prefix of the reply while it types is a delay, not a change.
- R7 plain language; controls keep their names: "Practice (free)", "Start the duel", "Showcase live for the press (…)", "Leave", "Play another", "All games", "Play <game>".
- New control names, exactly: "Faster" (a toggle: `aria-pressed`), "Skip to the result".
- About five seconds a step, about a minute a game (§10.1); Story Dice spends its minute on three stories typed out; a battle plays round by round, both answers side by side.
- The result (test id `result`, and a battle's "Win 3–2" stamp and "+N ranking points") shows only when playback reaches the end or on Skip.
- §11: 60 frames while a challenge plays (`markInteracting`), reduced motion and "Lighter graphics" honored (still boards), nothing drawn while hidden; every 3D board has a working non-3D fallback.
- Bench parts only (`Module`, `Display`, `Readout`, `PushButton`, `RotarySelector`, `Lamp`, `NeedleGauge`); no tracked capitals inside displays or body text (§2 anti-goals); emoji are left for plan 8 (pictures, C63).
- Client-only plan: no protocol, sim, server or worker change.

## Review Focus

1. A run whose steps arrive slower than playback (a slow helper card): the playhead waits at the live edge with "Your AI is thinking…", then plays on when the next step comes; never shows a step before it arrived, never skips one.
2. Skip pressed while the AI is still playing: everything received shows at once, later steps show as they arrive unpaced, the result appears when the run is done.
3. A duel where one side runs out of lives early: both boards step together; the finished side stays still while the other plays on.
4. A battle window opened after the battle already ended (from the Arena list, days later): shown complete at once, no playback, no held slips; "Watch it again" replays it.
5. Leaving the chamber mid-playback (Leave, closing the window, switching station): the watch ends, held slips are released, no timer keeps running.

---

### Task 1: The director (pure pacing)

**Files:**
- Create: `apps/client/src/games/director.ts`
- Test: `apps/client/test/director.test.ts`

**Interfaces:**
- Produces:
  - `type Phase = "question" | "thinking" | "answer" | "verdict" | "move"`
  - `type Beat = { phase: Phase; ms: number }`
  - `answerText(step: MinigameStep): string` — `step.reply` if not null, else the chosen option (`options[choice]`), else `""`.
  - `stepBeats(step: MinigameStep, game: GameId): Beat[]`
  - `roundBeats(mine: string, theirs: string): Beat[]` (battles: question, answer, verdict)
  - `mergeBeats(sides: Beat[][][]): Beat[][]` — duels: step k lasts, phase by phase, the longest of the sides that have a step k.
  - `timelineMs(beats: Beat[][]): number`
  - `type Playhead = { index: number; phase: Phase; into: number; ended: boolean }` — `index` is the step being played (`= beats.length` and `ended` when the clock is at or past the end); `into` 0..1 within the phase.
  - `playhead(beats: Beat[][], clockMs: number): Playhead`
  - `typedLength(text: string, head: Playhead, index: number): number` — 0 before step `index`'s answer phase, `ceil(into × length)` during it, the full length after it.
- Values (§15 leaves the exact timings to the builder): question 1200 ms, thinking 1000 ms, answer at 32 characters a second (min 600 ms, max 2500 ms), verdict 1200 ms, move 700 ms. Story Dice: question (the dice roll) 2500 ms, thinking 1000 ms, answer at 32 chars/s (min 2000, max 14000 ms), verdict (the applause) 2000 ms, move 500 ms. A battle round: question 1500 ms, answer at 32 chars/s on the longer reply (min 1500, max 8000 ms), verdict 1500 ms.

- [ ] **Step 1: Write the failing tests** in `director.test.ts`:
  - "a short multiple-choice step takes about five seconds": a quiz step choosing `"water"` → `timelineMs([stepBeats(s, "quiz")])` between 4500 and 5500.
  - "a twelve-step game takes about a minute": 12 such steps → between 50 000 and 70 000.
  - "three typed stories take about a minute": three story steps with 300-character replies → between 50 000 and 75 000.
  - "the playhead walks the beats in order": with two steps, `playhead(b, 0)` → `{index:0, phase:"question", into:0}`; at 1200 + 1000 + 300 → index 0, phase `"answer"`; at the total → `{ended:true, index:2}`; past the total → still ended.
  - "an answer types out over its beat, never longer than it is": `typedLength("water", head-before-answer, 0)` = 0; halfway through the answer → 3; at verdict → 5; for step 1 while index is 0 → 0.
  - "the answer is the AI's own words or its own choice": reply wins; else `options[choice]`; else `""`.
  - "a duel's step lasts as long as the slower side": `mergeBeats([[shortStep], [longStep, extra]])` has 2 steps; step 0's answer beat is the long one's; step 1 comes from the only side that has it.
  - "a battle round types the longer reply": `roundBeats("a".repeat(64), "b")` answer beat = 2000 ms.
- [ ] **Step 2: Run** `npx vitest run --project @airace/client test/director.test.ts` — Expected: FAIL (module not found).
- [ ] **Step 3: Implement** `director.ts` with the values above.
- [ ] **Step 4: Run the same** — Expected: PASS.
- [ ] **Step 5: Commit** `feat(client): a director that paces a challenge to about a minute`.

### Task 2: Playback clock, the watch store and held slips

**Files:**
- Create: `apps/client/src/games/usePlayback.ts`, `apps/client/src/store/playback.ts`
- Modify: `apps/client/src/components/Toasts.tsx`
- Test: `apps/client/test/playback.test.tsx`

**Interfaces:**
- Consumes: Task 1 (`Beat`, `Playhead`, `playhead`, `timelineMs`).
- Produces:
  - `usePlayback(o: { id: string; beats: Beat[][]; live: boolean; active: boolean }): { head: Playhead; faster: boolean; setFaster(on: boolean): void; skip(): void; skipped: boolean; waiting: boolean }`
    - A `setInterval` of `TICK_MS = 50` adds `50 × (faster ? 2 : 1)` ms to the clock (game-time, not wall-clock: deterministic under fake timers), clamped to `timelineMs(beats)`; while `live` and the clock is at the end, `waiting` is true.
    - `skip()` sets `skipped`; then `head` is `playhead(beats, Infinity)` for every later render.
    - `active: false` (a run opened after it ended) → `head` is ended from the start, no timer, no watch.
    - While playing (active, not ended or still live, not skipped), registers `id` in the watch store and calls `markInteracting(200)` each tick; unregisters when it ends, is skipped and done, or unmounts.
  - `usePlaybackStore` (zustand): `{ watching: string[]; watch(id: string): void; unwatch(id: string): void }`.
  - Toasts: while `watching` is not empty, fresh slips whose id starts with `battle-`, and news slips of topics `showcase`, `ranking` and `battle`, are held back in order, and join the queue when `watching` empties.

- [ ] **Step 1: Write the failing tests** (`vi.useFakeTimers()`):
  - "plays a step's beats on the tick, twice as fast with Faster" — a probe component rendering `head.phase`; after 1200 ms → `thinking`; with Faster after 600 more ms → `answer`.
  - "waits at the live edge while the AI is still playing" — one step, `live: true`; after its whole length `waiting` is true and `ended` false; rerender with two steps → plays step 1.
  - "Skip shows everything at once" — after `skip()`, `head.ended`.
  - "a run that had already ended shows at once and isn't watched" — `active: false` → ended, `watching` empty.
  - "holds battle and showcase slips while a challenge is watched, then lets them in" — render `Toasts` with a view whose company gains a done battle while `usePlaybackStore.getState().watch("run-1")`; no "Battle" slip; `unwatch("run-1")` → the slip appears.
- [ ] **Step 2: Run** `npx vitest run --project @airace/client test/playback.test.tsx` — Expected: FAIL.
- [ ] **Step 3: Implement** the hook, the store and the hold in `Toasts.tsx` (a `held` ref; `trimSlips` and `slipTurn` unchanged).
- [ ] **Step 4: Run the same, then** `npx vitest run --project @airace/client test/toastQueue.test.ts` — Expected: PASS.
- [ ] **Step 5: Commit** `feat(client): challenge playback with Faster and Skip; battle news waits until watched`.

### Task 3: The challenge chamber and the challenge selector

**Files:**
- Create: `apps/client/src/games/Chamber.tsx`
- Modify: `apps/client/src/games/Games.tsx` (`PlayView` replaced by `ChallengeChamber`; the game list and `GameSetup` on bench parts), `apps/client/src/games/Stages.tsx` (`StageProps` gains `phase`), `apps/client/src/bench/bench.css`
- Test: `apps/client/test/games.test.tsx` (updated), `apps/client/test/chamber.test.tsx`
- Modify: `tests/e2e/solo.spec.ts` step 25

**Interfaces:**
- Consumes: Tasks 1–2.
- Produces:
  - `StageProps.phase?: Phase` and `StageProps.typed?: number` (characters of the current step's answer shown). Absent = everything settled (old callers and fallbacks).
  - `playedSteps(steps: MinigameStep[], head: Playhead): MinigameStep[]` in `Chamber.tsx` — the steps up to `head.index` (inclusive while not ended); each stage treats the last one as current and reads `phase`.
  - Phase rules in every stage: before `thinking` the sureness gauges stand at 0; the answer shows `answerText` cut to `typed`; the chosen answer is marked, the verdict lamp lit and the right answer shown only from `verdict`; depth, tiles, ladder, cards and lives count the current step only at `move` (a helper `settled(steps, phase)` in `Stages.tsx`).
  - `ChallengeChamber({ view, game, difficulty, run, opponent, best, onBack })` — the same props as `PlayView` had.

- [ ] **Step 1: Write the failing tests:**
  - `chamber.test.tsx` "holds a step back until its beats": render the chamber with a done run of two quiz steps; at 0 ms the first question shows and no `answer` is marked chosen; after 3 s the answer is typed in full and no verdict; after the verdict beat "Right!" shows; `result` is absent until the end, present after ~10 s.
  - "Skip to the result shows the end at once" — click it → `result` present; `score` reads the full score.
  - "Faster is a toggle" — `aria-pressed` false → true.
  - "a duel's boards step together" — side b with one step, side a with two: after step 0 both show it; at step 1 side b stays at its last step.
  - Update `games.test.tsx` "start a practice run…": after `done`, click "Skip to the result" before expecting `result`; the five stage tests pass with `phase` absent (settled).
- [ ] **Step 2: Run** `npx vitest run --project @airace/client test/chamber.test.tsx test/games.test.tsx` — Expected: FAIL.
- [ ] **Step 3: Implement:**
  - The chamber as a heavy `Module` named after the game and difficulty: a display bay (the board), a status row of `Readout`s — "Score" (`score` test id, "N of max"), "Lives" (hearts, not for Story Dice), "Your best" — a `Lamp` with "Your AI is thinking…" while `waiting` or starting, and a control row of `PushButton`s: "Faster" (secondary, `aria-pressed`), "Skip to the result" (secondary, hidden once ended), "Leave" / "Play another" (as today).
  - The step display under the board: the question, the answers, the AI's answer typing in a `Display`, sureness as bars, the verdict lamp; the result line (`result`) in the dot face when ended.
  - The game list as a challenge selector: five plates (thin `Module`) with name, skill, blurb, bests and the "Play <game>" key (aria-label unchanged); `GameSetup` in a `Module`: difficulty on a `RotarySelector` (its radios keep the names Easy/Medium/Hard), the quiz topic, the dice, the opponent, and the existing keys as `PushButton`s.
- [ ] **Step 4: Run the same, then the client suite** `npx vitest run --project @airace/client` — Expected: PASS.
- [ ] **Step 5: e2e step 25:** after "What comes next?" is visible, click "Faster", then expect `result` (180 s timeout unchanged). The e2e run itself happens in Task 9.
- [ ] **Step 6: Commit** `feat(client): the challenge chamber plays each game at a watchable pace`.

### Task 4: 3D boards for Puzzle Maze and Pattern Bridge

**Files:**
- Create: `apps/client/src/games/boards/board.ts` (shared lights, camera fit, the AI's travelling core), `apps/client/src/games/boards/mazeBoard.ts`, `apps/client/src/games/boards/bridgeBoard.ts`, `apps/client/src/games/boards/Board3D.tsx`
- Modify: `apps/client/src/games/Stages.tsx` (maze and bridge drawings become `Board3D` with today's SVG as `fallback`)
- Test: `apps/client/test/boards.test.ts`

**Interfaces:**
- Produces:
  - `type BoardStage = Stage3D & { show(s: BoardState): void }`
  - `type BoardState = { depth: number; total: number; misses: number[]; doors: number; chosen: number | null; verdict: boolean | null; falling: boolean }` (fields a board doesn't use are ignored).
  - `makeMazeBoard(o: { color: string; still: boolean }): BoardStage` — a tile path (5 columns, snaking like the SVG), the core (a glowing sphere in the company color) on tile `depth`, `doors` door frames at the current tile, the chosen door lit green or red once `verdict` is set, a dim mark per miss on its tile, a flag tile at the end. Object names: `tile-<n>`, `core`, `door-<n>`, `miss-<n>-<k>`.
  - `makeBridgeBoard(o)` — two cliff blocks over a dark chasm, one glass tile (`tile-<n>`, transmissive) per cleared step, the core above the last, and a falling, tumbling tile (`falling`) when `falling` is set.
  - `Board3D({ make, state, label, fallback, still })` — wraps `View3D`, calls `show(state)` + `markDirty` when `state` changes; a wrapper `div` carries `data-board` with the state summary (`depth N of M`).
  - The core glides between tiles (≈0.6 s ease) unless `still`; `update` returns true only while something moves.

- [ ] **Step 1: Write the failing tests** (`boards.test.ts`, three.js scene inspection as in `cards3d.test.ts`):
  - "the maze lays out its path and puts the core on the deepest right answer": `show({depth: 3, total: 12, …})` → 12 tiles; after `update` to settle, `core` position ≈ `tile-3`'s.
  - "the chosen door lights only with a verdict": `doors: 3, chosen: 1, verdict: null` → 3 doors, none lit; `verdict: false` → `door-1` uses the red light material.
  - "the bridge has a tile per right answer and drops one for a miss": `depth 4` → 4 tiles; `falling: true` → an object named `falling` that moves down on `update`.
  - "a still board never animates": `still: true` → `update` returns false and the core is already at its tile.
  - "frees the boards" — every mesh geometry's `dispose` called.
- [ ] **Step 2: Run** `npx vitest run --project @airace/client test/boards.test.ts` — Expected: FAIL.
- [ ] **Step 3: Implement** the boards and `Board3D`; the stages pass `settled` depth, the current step's door count/choice and verdict by phase.
- [ ] **Step 4: Run the same and** `test/games.test.tsx test/chamber.test.tsx` — Expected: PASS (happy-dom has no WebGL, so the SVG fallback carries the existing test ids).
- [ ] **Step 5: Commit** `feat(client): Puzzle Maze and Pattern Bridge boards in 3D`.

### Task 5: Quiz Show stage in 3D

**Files:**
- Create: `apps/client/src/games/boards/quizBoard.ts`
- Modify: `apps/client/src/games/Stages.tsx` (`QuizStage`: the ladder and lamps as `Board3D`, today's ladder list as fallback; the question and answers stay as text in a display)
- Test: `apps/client/test/boards.test.ts` (added cases)

**Interfaces:**
- Produces: `makeQuizBoard(o: { color: string; still: boolean }): BoardStage`, reading `BoardState` plus `lamps: ("off" | "chosen" | "right" | "wrong" | "struck")[]` (add to `BoardState`, optional). A stage floor, four answer lamps on posts labelled A–D (`lamp-<i>`), a prize ladder of `total` rungs (`rung-<n>`) lit in the company color up to `depth`, the current rung outlined.

- [ ] **Step 1: Failing tests:** "four lamps, the chosen one lit by its verdict, struck ones dark" (`lamps: ["struck","wrong","right","off"]` → `lamp-0` dark, `lamp-1` red, `lamp-2` green); "the ladder lights up to the depth" (`depth 5, total 12` → 5 lit rungs of 12).
- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement**; `QuizStage` maps the current step to `lamps` by phase (`chosen` while answering, `right`/`wrong` from verdict, the right answer `right` when it missed).
- [ ] **Step 4: Run** boards, games, chamber tests — Expected: PASS.
- [ ] **Step 5: Commit** `feat(client): the Quiz Show stage in 3D`.

### Task 6: Story Dice in 3D

**Files:**
- Create: `apps/client/src/games/boards/diceBoard.ts`
- Modify: `apps/client/src/games/Stages.tsx` (`StoryDiceStage`: the current story's three dice as `Board3D`, today's dice row as fallback; the story types out in a display; the applause as a `NeedleGauge`)
- Test: `apps/client/test/boards.test.ts` (added cases)

**Interfaces:**
- Produces: `makeDiceBoard(o: { color: string; still: boolean }): BoardStage & { roll(faces: [string, string, string | null]): void }` — three rounded dice (`die-0..2`) whose top face carries its label on a canvas texture (pictures come in plan 8); `roll` tumbles them (~1.2 s) and lands each with its label face up; a die with no rule shows "no rule". Without a 2D canvas context (tests), the label texture is skipped and the die still builds.

- [ ] **Step 1: Failing tests:** "three dice, rolled to their faces" (`roll(["a fox","lost","key"])` → 3 dice; after enough `update` they rest: `update` returns false); "a still board lands at once" (`still: true` → the first `update` after `roll` returns false).
- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement**; the stage rolls on the step's `question` beat, types its story on `answer`, moves the applause needle and shows the rule badge (`rule` test id) on `verdict`; earlier stories stay listed below, settled.
- [ ] **Step 4: Run** boards, games, chamber tests — Expected: PASS.
- [ ] **Step 5: Commit** `feat(client): Story Dice rolled in 3D`.

### Task 7: Simon Says in 3D

**Files:**
- Create: `apps/client/src/games/boards/simonBoard.ts`
- Modify: `apps/client/src/games/Stages.tsx` (`SimonStage`: a board of command cards as `Board3D`; the cards list stays as text below, as today, gated by phase)
- Test: `apps/client/test/boards.test.ts` (added cases)

**Interfaces:**
- Produces: `makeSimonBoard(o)` reading `BoardState` plus `cards: ("down" | "up" | "green" | "red")[]` (optional field). A board with one card slot per step played (`card-<n>`), each flipping face up (`up`, a 0.5 s turn) and lighting green or red at its verdict.

- [ ] **Step 1: Failing tests:** "cards flip up and light by their verdict" (`cards: ["green","red","up"]` → 3 cards, `card-0` green light, `card-1` red, `card-2` face up and unlit); "a still board flips at once".
- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** boards, games, chamber tests — Expected: PASS.
- [ ] **Step 5: Commit** `feat(client): Simon Says command cards in 3D`.

### Task 8: Arena battles paced in the chamber style

**Files:**
- Modify: `apps/client/src/windows/BattleWindows.tsx` (`BattleWindow`)
- Test: `apps/client/test/battles.test.tsx` (added cases)
- Modify: `tests/e2e/solo.spec.ts` step 21

**Interfaces:**
- Consumes: Tasks 1–2 (`roundBeats`, `usePlayback`, `typedLength`).
- Produces: `BattleWindow` plays round by round when the window opened while the battle was running (`active` = it was running at first render); both replies type out side by side in displays; each round's verdict ("Right", "Close (N%)", "Miss") and score bars only at its verdict beat; the outcome stamp and "+N ranking points" only when playback ends; "Faster" and "Skip to the result" while it plays; "Watch it again" (secondary) on an ended battle restarts playback with `active: true`. Test ids `round-<n>-mine|theirs` unchanged.

- [ ] **Step 1: Failing tests** (fake timers):
  - "a battle watched live plays round by round, the outcome last": open a running battle; stream two rounds of text, then the view turns done with scores; before the end no `Win`/`Loss` text; after Skip it shows.
  - "a battle opened after it ended shows at once" — no playback, outcome visible, `watching` empty.
  - "Watch it again replays it" — click it → the outcome hides until playback ends.
- [ ] **Step 2: Run** `npx vitest run --project @airace/client test/battles.test.tsx` — Expected: FAIL.
- [ ] **Step 3: Implement**, the window's body as displays on the bench (rounds as a list display; both sides' names in their readable colors as today).
- [ ] **Step 4: Run the same and the client suite** — Expected: PASS.
- [ ] **Step 5: e2e step 21:** after opening the battle dialog, click "Skip to the result" when visible (`.click({ timeout: 180_000 })`), then the outcome expectations as today.
- [ ] **Step 6: Commit** `feat(client): Arena battles play round by round`.

### Task 9: Whole-suite checks, docs

**Files:**
- Modify: `docs/progress.md`, `docs/handoff/next-steps.md`, `docs/handoff/sdd/ledger-look-redesign-7.md` (copy of the ledger)

- [ ] **Step 1: Run** `npm run check` — Expected: exit 0.
- [ ] **Step 2: Run** `npm test` — Expected: all workspaces pass.
- [ ] **Step 3: Run** `npm run e2e` with the check game stopped — Expected: 3 passed.
- [ ] **Step 4: Screenshots** of the chamber (each game, a duel) and a battle in the `check` game (`data-check/`, ports 8788/5175) for the owner.
- [ ] **Step 5: Docs:** a progress entry, next steps (plan 8 pictures, plan 9 the hunt), the ledger copy. Commit `docs: plan 7 of the look redesign`, push `m2-two-friends`.
