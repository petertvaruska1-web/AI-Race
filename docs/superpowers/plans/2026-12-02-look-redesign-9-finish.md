# Look redesign 9: the finish (focused) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The last generic pieces leave the game: the insides of windows and panels move onto bench parts, the all-capital labels go, the saved small problems a player would notice are fixed, and one screenshot pass of every screen catches what stands out.

**Owner decision (2026-12-02):** a focused plan 9 instead of the spec's full §12 loop: "lets go with the new, focused version". So §12's repeated multi-tool review becomes one screenshot pass; the remaining deferred minors that only a developer would notice stay in the ledgers.

**Architecture:** A few shared bench classes (an inset plate for a card inside a window, a field label, a small key, a stamp) replace the generic Tailwind card styling (`rounded-xl border …`, `rounded-full border …` pills, `uppercase tracking-wider` labels). A guard test fails if that styling comes back. Readouts use the existing `Readout`; stamps reuse the stamped report card's look.

**Tech Stack:** React 19, TypeScript, Tailwind 4 + `bench.css`, Vitest + happy-dom, Playwright for screenshots.

**Spec:** `docs/superpowers/specs/2026-11-26-look-redesign-design.md` §2 (anti-goals), §5, §12; ADR 0011.

## Global Constraints

- Every behaviour, control name and text stays (R7); only the look changes, except where a fix below says otherwise.
- Capitals only as engraving on a module's own name and on keys (§2); field labels are sentence case.
- No generic card kit: no `rounded-xl/2xl/lg/full` + `border` card styling, no `uppercase tracking` labels in `apps/client/src` (guarded).

## Review Focus

1. A window read on light glass: the inset plates and field labels keep strong contrast.
2. A pill that was a button (prompt cards, coaching keys) stays a keyboard-reachable button with the same name.
3. A stamp (battle outcome, report grade) keeps its text exactly (tests and e2e read it).
4. The feed cards (news, posts) keep opening their windows.
5. Removing a capital label never removes the words.

---

### Task 1: Bench parts for window contents, and the guard

**Files:** `apps/client/src/bench/bench.css`; test `apps/client/test/noGenericCards.test.ts`; windows `CampaignWindow`, `RescueWindow`, `ReportWindow`, `GroupWindow`, `AiWindow`, `DataCenterWindow`, `ProductWindow`, `RegionWindow`, `VoteWindow`, `BattleWindows`.

- Classes: `.inset` (a recessed plate: hairline, inner shadow, 6 px radius; `.inset--lit` when chosen), `.field-label` (13 px, weight 600, `--ink-2`, sentence case), `.push--small` (a small key), `.stamp-mark` (the stamped look of the report cards for outcomes and grades, tone by `data-tone="good|bad|plain"`).
- Guard test "no generic card styling left": scans `.tsx` under `src` for `rounded-(xl|2xl|lg|full)` together with `border` on one class string, and for `uppercase` with `tracking`; lists file:line.
- Steps: write the guard (FAIL listing ~47 spots) → convert the windows → the windows' tests and the client suite pass → commit `style(client): window contents on bench parts`.

### Task 2: Panels, feed cards and keys on bench parts

**Files:** `NewsCard`, `PostCard`, `SampleFeed`, `Computers`, `Cards`, `Company` (the drawer link), `Licensing`, `Spending`, `Discoveries`, `Interview` (prompt cards as small keys, the question bubble as a display line), `Lessons` (coaching keys as small keys), `DayChart` (tooltip as a display), `games/pictures.tsx` (the pattern's color disc as `.pattern-disc`).

- Steps: convert → the guard passes → the client suite passes → commit `style(client): panels, feed cards and keys on bench parts`.

### Task 3: The saved problems a player would notice

Each with a test that fails first:
1. A new company's Lab Train and Versions steps and the Playground show a bare line with no AI yet: a module that says what to do (train the first AI).
2. "Review what it knows" (the bench Slider) looks live when disabled: a disabled look.
3. The Benchmarks say "Not measured yet" for a company that released nothing: "Nothing released yet".
4. Long AI names are cut in the chat picker with no way to read them: a `title` with the full name.
5. The region window's map opens a second window of its own region: clicking the region shown does nothing.
6. The join page: Enter in the code display joins.
7. "Lighter graphics" switched on while a challenge board is on screen: the board goes still (Board3D follows the setting).
8. A live battle shows an empty round box during the question beat: the box appears once there is text.
9. Pattern animals have their name on hover again (`title`).
10. A finished run's "Play another" key reads "Leave" until the result shows.
11. Engraved pictures use the theme's engraving (`--engrave-shadow`, `--engrave-a`), matching engraved text on light glass.
- Commit `fix(client): the small things a player would notice`.

### Task 4: One screenshot pass

- With a Playwright script against the `check` game (ports 8788/5175), screenshot every station and the main windows on dark and light glass at 1440 × 900. Note what stands out as generic, broken or unreadable, fix it, screenshot again. Record the findings and fixes in the ledger.

### Task 5: Checks, review, docs

- `npm run check`, `npm test`, `npm run e2e`; a fresh reviewer; fixes; `docs/progress.md`, `docs/handoff/next-steps.md` (the redesign awaits the owner's approval in the running game, then the ultimate game document); ledger copy; push.
