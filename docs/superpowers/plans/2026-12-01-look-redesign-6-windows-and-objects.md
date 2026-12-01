# Look Redesign Plan 6: Goals Gone, Windows and the 3D Objects — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. This plan runs inline (executing-plans), like plans 1–5.

**Goal:** Do four things:
- Remove goals and victories, as the owner decided (C67).
- Turn every window into a slide-out bench panel (spec §7.2).
- Give the overlays their bench form (§7.3): toasts, hazard plates and the world chat intercom.
- Build the remaining 3D objects (§8.4): trophies on a lit shelf, the data center building that lights floor by floor, and graphics cards with turning fans.

**Architecture:**
- **Goals:** the client stops offering and showing goals, and the server creates every new world with no goal. The game rules keep reading an old world's goal state, so saved games still load, but no screen shows it.
- **Windows:** all 30 kinds share `WindowFrame`, so its restyle reaches all of them. The shared helpers (`Section`, `GoneWindow`) and the legacy utility classes they use move to bench styles.
- **3D objects:** each is a stage on the shared engine (`three/engine.ts` with `View3D`), the same way the core, emblem and map are built. Each has a flat fallback without WebGL and is drawn still under lighter graphics or reduced motion.

**Tech Stack:** React 19, TypeScript, Tailwind 4 with `bench/bench.css` in `@layer components`, three.js 0.187 on the shared engine, motion, Vitest + happy-dom, Biome, Playwright e2e.

**Spec:** `docs/superpowers/specs/2026-11-26-look-redesign-design.md`: §0 (C67, added 2026-12-01), §7.2, §7.3 and §8.4. Project rules are in `CLAUDE.md`.

## Global Constraints

- **C67:**
  - No goal is offered when making a world, and none is shown.
  - No victory dialog.
  - Trophies stay, and still show only what was earned (R5).
  - An old world with a goal still loads.
- **Windows** keep their content, stacking, Back and Close, focus on open, and growing out of what was clicked (C30). The dialog name stays the title (the e2e finds dialogs by name).
- **3D objects** use the shared engine (one WebGL context). Each has a flat fallback without WebGL, is drawn still under lighter graphics or reduced motion, and frees everything it made on unmount.
- **e2e names to keep:** every window's dialog name, `Trophy shelf`, `Back`, `Close`, the toasts' text, `Bring in an investor` / the rescue buttons, and `World chat`. Drop the solo test's victory and goal steps; that change is the owner's (C67).
- The station layouts from plans 1–5 still fit 1440 × 900.
- Bench CSS can't override Tailwind utility classes. Change the components' own classes instead.

## Review Focus

- **An old saved world whose goal was set or already reached** opens with no goal panel, no victory dialog and no error. Test in Task 1.
- **Windows stacked three deep**, then Back and Close, by keyboard: focus moves into each new window and back to what opened it. Test in Task 2.
- **Many toasts at once** (a busy month end): at most a few slips show and the rest queue; none covers the top strip's controls. Test in Task 3.
- **Twelve trophies, and graphics cards in a rack:** the 3D shelf and racks hold them without overflowing, and their stages are freed when the window closes. Tests in Tasks 4 and 6.
- **A data center built over many days**, with the window open across game days: its floors light up in place, and the building isn't rebuilt every day. Test in Task 5.

---

### Task 1: Goals and victories gone (C67)

**Files:**
- Modify:
  - `apps/client/src/screens/Home.tsx` (no `GoalPicker`; `createWorld` sends no goal)
  - `apps/client/src/screens/Company.tsx` (no `GoalProgress`)
  - `apps/client/src/screens/World.tsx` (no `Victory`)
  - `apps/client/src/windows/WindowHost.tsx` and `apps/client/src/store/windows.ts` (the `goal` window kind goes)
  - `apps/client/src/net/api.ts` (`createWorld(name, fairMode?)`)
  - `apps/server/src/worlds/routes.ts` (new worlds always `NO_GOAL`; a `goal` in the request is ignored)
  - `tests/e2e/solo.spec.ts` (no goal on the new world, and no victory or goal-progress steps)
- Delete: `apps/client/src/surprises/Goals.tsx` and its tests, plus the goal-only parts of any other test.
- Test: `apps/client/test/home.test.tsx` (or the lobby/home test file), `apps/client/test/company.test.tsx`, `apps/server/test/worlds.test.ts` (or the routes test)

- [ ] **Step 1: Write the failing tests:**
  - "offers no goal when starting a world": the new-world bench has no goal selector, and `createWorld` is called with no goal.
  - "never shows a goal or a victory, even in a world that had one": a view of a world whose state has a reached goal shows no goal panel and no "You reached your goal" dialog.
  - Server: "starts every new world without a goal, whatever is asked": a request with a goal makes a world whose goal is none.
- [ ] **Step 2: Run** the tests. Expected: FAIL.
- [ ] **Step 3: Implement.** Remove the pieces above. Keep the rules' goal state and projection untouched, so old worlds load.
- [ ] **Step 4: Run** the client and server suites, and `npm run check`. Expected: PASS.
- [ ] **Step 5: Commit:** `feat: goals and victories are gone (the owner's C67)`.

### Task 2: Windows as slide-out bench panels (§7.2)

**Files:**
- Modify: `apps/client/src/windows/WindowFrame.tsx` (frame, `Section`, `GoneWindow`), `apps/client/src/windows/WindowHost.tsx` (the dimmed glass behind), `apps/client/src/bench/bench.css`
- Test: `apps/client/test/windows.test.tsx` (or the window-host test file)

**Interfaces:**
- Produces:
  - The frame: a heavy metal panel (`module module--heavy window-panel`) with four screws and an engraved title plate.
  - Back and Close are push buttons named `Back` and `Close`. `Section` headings are engraved labels (`engrave`).
  - It slides out from the right edge of the bench, over the dimmed glass. Opened from a clicked element, it still starts from that element (C30).
  - Width classes: `max-w-2xl`, or `max-w-4xl` when wide.

- [ ] **Step 1: Write the failing tests:**
  - "shows a window as a bench panel with its title plate and keys"
  - "steps back and closes by keyboard, three deep": Back, then Escape. Focus returns to the opener.
  - "dims the glass behind the windows"
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Restyle the frame and helpers.** Then look through each window kind in the check game and fix any content still in pre-bench classes, using bench parts.
- [ ] **Step 4: Run** the whole client suite. Expected: PASS.
- [ ] **Step 5: Commit:** `feat(client): windows slide out as bench panels`.

### Task 3: Toasts, hazard plates and the intercom (§7.3)

**Files:**
- Modify: `apps/client/src/components/Toasts.tsx`, `apps/client/src/components/AppShell.tsx` (the warnings that need the player), `apps/client/src/components/WorldChat.tsx`, `apps/client/src/bench/bench.css`
- Test: the toasts, app-shell and world-chat test files

**Interfaces:**
- **Toasts:** they print out of a slot under the top strip as paper slips, each with a lamp in its kind's color, and slide away.
  - At most 3 show; the rest wait their turn.
  - A slip never covers the top strip.
- **Hazard plates:** the rescue offer and the questions the servers left unanswered are plates under the top strip. Each has a blinking red lamp (still under reduced motion) and keeps its push buttons and their names.
- **World chat:** an intercom module that slides up from the station column, with a speaker grille, a display with the messages, a typing display and a `Send` push button. All names stay.

- [ ] **Step 1: Write the failing tests:**
  - "prints at most three slips and queues the rest"
  - "shows a warning as a hazard plate with its lamp and key"
  - "opens the intercom with its messages in a display"
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the client suite. Expected: PASS.
- [ ] **Step 5: Commit:** `feat(client): toasts as printed slips, warnings as hazard plates, the chat as an intercom`.

### Task 4: Trophies in 3D on a lit shelf (§8.4)

**Files:**
- Create: `apps/client/src/trophies/trophyStage.ts`, `apps/client/src/trophies/TrophyShelf3D.tsx`
- Modify: `apps/client/src/surprises/Trophies.tsx` (the shelf and the window use it)
- Test: `apps/client/test/trophies.test.ts(x)`

**Interfaces:**
- Produces:
  - `makeTrophyStage(earned: MilestoneId[], o: { still: boolean }): Stage3D & { setEarned(ids: MilestoneId[]): void }`.
  - One trophy per earned milestone: a metal cup, plaque or star by milestone kind, on a lit metal shelf.
  - The shelf holds up to 12 in one row, or two rows in the window.
  - `setEarned` adds only the new trophies.
- The flat fallback lists the names as today. The button `Trophy shelf` and the window keep their names, and each trophy keeps its milestone name and day as text.

- [ ] **Step 1: Write the failing tests:**
  - "puts one trophy on the shelf per earned milestone"
  - "adds a newly earned trophy without rebuilding the rest"
  - "frees the shelf"
  - "shows only earned trophies (R5)"
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** the procedural trophy models (lathe-turned cups, plaques, stars) in metal with lamp light.
- [ ] **Step 4: Run.** Expected: PASS. Check in the game.
- [ ] **Step 5: Commit:** `feat(client): trophies in 3D on a lit shelf`.

### Task 5: The data center as a 3D building (§8.4)

**Files:**
- Create: `apps/client/src/datacenter/buildingStage.ts`
- Modify: `apps/client/src/windows/DataCenterWindow.tsx`
- Test: `apps/client/test/datacenter.test.ts(x)`

**Interfaces:**
- Produces: `makeBuildingStage(o: { floors: number; built: number; still: boolean }): Stage3D & { setBuilt(fraction: number): void }`.
  - A building of `floors` floors: glass and metal, with server racks glowing behind the windows.
  - Floors up to `built × floors` are lit.
  - Scaffolding stands around the unbuilt floors.
  - `setBuilt` lights floors in place, with no rebuild.

- [ ] **Step 1: Write the failing tests:**
  - "lights floors as the building is built"
  - "keeps scaffolding on unbuilt floors only"
  - "changes in place across game days"
  - "frees the building"
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement**, and put the stage in the data center window above its existing readouts.
- [ ] **Step 4: Run.** Expected: PASS. Check in the game.
- [ ] **Step 5: Commit:** `feat(client): the data center as a 3D building that lights up floor by floor`.

### Task 6: Graphics cards in 3D with turning fans (§8.4)

**Files:**
- Create: `apps/client/src/cards/cardStage.ts`
- Modify: the computers and cards windows (`apps/client/src/components/Computers.tsx` and the window that lists cards)
- Test: `apps/client/test/cards3d.test.ts(x)`

**Interfaces:**
- Produces: `makeCardStage(o: { fans: 2 | 3; working: boolean; still: boolean; color: string }): Stage3D & { setWorking(on: boolean): void }`.
  - A graphics card with a shroud, fans, a backplate and a lit edge strip in the company's lamp color.
  - Its fans turn while it works.
- One stage per card in the cards window's rack. Each card keeps its name and readouts as text.

- [ ] **Step 1: Write the failing tests:**
  - "builds a card with its fans"
  - "turns its fans only while it works and the graphics aren't lighter"
  - "frees the card"
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS. Check in the game.
- [ ] **Step 5: Commit:** `feat(client): graphics cards in 3D with turning fans`.

### Task 7: The plan in the running game

- [ ] **Step 1:** In the check game, on a busy world and a fresh one, at 1440 × 900 and 1280 × 720, on dark and light glass, check:
  - the new world bench without a goal
  - windows stacked, Back and Close
  - a month end's toasts
  - the rescue plate (if reachable)
  - the intercom
  - the trophies, data center and cards windows

  Fix what is off, each fix with a test where one can see it.
- [ ] **Step 2:** Run `npm test` and `npm run check`, then `npm run e2e` with the check game stopped. If an e2e run is stopped, end its process tree.
- [ ] **Step 3:** A fresh whole-plan review (most capable model, this Review Focus). Fix Critical and Important findings with tests, and put the minors in the ledger.
- [ ] **Step 4:** Progress entry and next-steps note. Copy the ledger to `docs/handoff/sdd/ledger-look-redesign-6.md`. Commit and push.
- [ ] **Step 5:** Show the owner screenshots from the check game (a Playwright script, as for the Benchmarks), unless they ask to play.
