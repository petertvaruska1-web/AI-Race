# Look Redesign Plan 5: The Owner's Additions (C64–C66) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. This plan runs inline (executing-plans), like plans 1–4.

**Goal:** Build the three things the owner added on 2026-11-28: the Benchmarks as one global graph of every company's AIs with company and category controls (C64), a graph of the investment fund growing or shrinking (C66), and the cosmetics redesigned as a showroom where orb styles are worn by the real 3D core (C65).

**Architecture:**
- **Game rules (`packages/sim`):** two pieces of recorded data, with no rule or balance change.
  - A product remembers it went on sale (`wentLive`), so the public view can list every AI a company ever released.
  - Each day's sample carries the fund's balance.
- **Protocol:** carries both pieces: `PublicCompany.record` and `DaySampleView.fund`.
- **Client:**
  - A pure function turns the view into graph series, drawn by an SVG score graph inside a dark display.
  - The fund module gets a trace scaled to its own range.
  - A look layer adds each orb style to the 3D core's scene. The Customize window becomes a showroom with live 3D previews.

**Tech Stack:** TypeScript, React 19, Tailwind 4 with `bench/bench.css` in `@layer components`, three.js 0.187, zod, Vitest + happy-dom, Biome, Playwright e2e.

**Spec:** `docs/superpowers/specs/2026-11-26-look-redesign-design.md`. The decisions are in §0 C64–C66 and Claude's reading of C64, §8.4 (Looks), §10 (Benchmarks and Money) and §13. Project rules are in `CLAUDE.md`.

## Global Constraints

- **R2 (opacity):** another company's AI appears on the graph only once it was released (on sale) or shared. A product retired during its countdown was never released. An unreleased, unshared AI never reaches another player.
- **R5:** scores are measurements; the graph draws measured scores only. An unscored AI has no point.
- **R7:** plain language. "Scores run from 0 to 100; 0 means no better than guessing." stays.
- **No balance change:** prices of looks, fund behaviour and rules stay as they are. Old saved worlds load (every new state field is optional).
- **Layout:** each station fits 1440 × 900 with no scrolling (`.station-bench` scrollHeight equals clientHeight). At 1280 × 720 the bench may scroll inside its frame.
- **Inside dark displays:** company colors go through `readableOn(color, "dark")` or `lampColor`. Bench CSS cannot override Tailwind utility classes (components layer), so give components their own props instead.
- **e2e names to keep:**
  - Benchmarks: test id `overall`, and eight `score-<category>` test ids for the shown AI.
  - Customize:
    - `Customize your look` (Company), the dialog named `/Customize/`
    - the `Logo motion` region with a button `/^Buy for/`, and the text `Wearing it` after buying
  - Money: test id `fund`, the labels `Amount`, `Invest` and `Withdraw`, and the `Investment fund` region.
- The owner's game and the check game share the files. Verify only in the check game (`check` launch entry, ports 8788/5175).

## Review Focus

- **An old saved world** (products retired before `wentLive` existed, day samples without a fund): the graph leaves those retired AIs out rather than guessing, and the fund trace says its history starts now. Tests in Tasks 1, 2 and 6.
- **A friend's shared but unreleased AI** appears on the graph (shared on purpose); their unshared, unreleased AIs never do. Test in Task 1.
- **A company with no measured AI** (just launched, still being scored) is in the company keys, marked "Not measured yet", with no line. Test in Task 3.
- **Many companies and many AIs** (8 companies, 20 AIs each): the keys scroll inside their display and the graph keeps one line per shown company. Test in Task 4.
- **Light glass and lighter graphics:** graph colors are lifted until they read on the dark display (Task 3). The orb looks are drawn still under lighter graphics or reduced motion (Task 7).

---

### Task 1: Every released or shared AI in the public view (C64 data)

**Files:**
- Modify: `packages/sim/src/state.ts` (ProductState), `packages/sim/src/products.ts` (`productsDay`, `retireProduct`), `packages/sim/src/project.ts` (`publicCompany`), `packages/protocol/src/view.ts` (`PublicCompany`)
- Test: `packages/sim/test/project.test.ts`, `packages/protocol/test/view.test.ts` (if the shared examples need the field)

**Interfaces:**
- Produces:
  - `ProductState.wentLive?: boolean`. It is set to `true` when a countdown turns live (`productsDay`), and when a live product is retired.
  - `PublicCompany.record: PublicVersion[]`: every version behind a product that is live, or retired with `wentLive`, plus every published version. Each version appears once, ordered by `createdDay` then id.

- [ ] **Step 1: Write the failing tests** in `packages/sim/test/project.test.ts`:
  - "lists every AI a company released or shared, once, in the order made": a company with a live product (v1), a product retired after going live (v2), a published version (v3) and a product retired during its countdown (v4). Another player's view of it has `record.map(v => v.label)` equal to `["v1","v2","v3"]`.
  - "keeps an unreleased AI out of the record": a countdown product's version is not in `record`.
  - "leaves out a product retired before the record existed": a retired product without `wentLive` is not in `record`.
- [ ] **Step 2: Run** `npx vitest run --project @airace/sim test/project.test.ts`. Expected: FAIL (`record` undefined).
- [ ] **Step 3: Implement.** Mark `wentLive` in `productsDay` and in `retireProduct` (when `status === "live"`). Add `record: z.array(PublicVersion)` with a doc comment ("Every AI it released or shared, in the order made (C64); never one still in its countdown (R2)"). Build it in `publicCompany` with the existing `publicVersion`. Update any protocol example or fixture that builds a `PublicCompany`.
- [ ] **Step 4: Run** `npx vitest run --project @airace/sim` and `npm run check`. Expected: PASS, and the types are clean across the workspaces.
- [ ] **Step 5: Commit:** `feat(sim): every released or shared AI in the public view, for the global graph`.

### Task 2: The fund's balance in each day's sample (C66 data)

**Files:**
- Modify: `packages/sim/src/state.ts` (DaySample), `packages/sim/src/history.ts`, `packages/sim/src/project.ts` (history mapping), `packages/protocol/src/view.ts` (DaySampleView)
- Test: `packages/sim/test/history.test.ts` (or the file that tests `historyDay`), `packages/sim/test/project.test.ts`

**Interfaces:**
- Produces:
  - `DaySample.fund?: number`
  - `DaySampleView.fund: number | null`: the fund's balance that day, or null for a day recorded before samples carried it.

- [ ] **Step 1: Write the failing tests:**
  - "records the fund's balance each day": invest 100,000, run a day, and the newest sample's `fund` is 100,000.
  - "shows days recorded before the fund was sampled as null": a history sample without `fund` projects to `fund: null`.
- [ ] **Step 2: Run** the sim tests. Expected: FAIL.
- [ ] **Step 3: Implement.** Add `fund: c.fund.balance` in `historyDay` and `fund: sample.fund ?? null` in the projection. Add `fund: z.number().int().nullable()` to `DaySampleView`, documented.
- [ ] **Step 4: Run** `npx vitest run --project @airace/sim` and `npm run check`. Expected: PASS.
- [ ] **Step 5: Commit:** `feat(sim): the fund's balance in each day's sample, for its graph`.

### Task 3: The graph's series (C64)

**Files:**
- Create: `apps/client/src/benchmarks.ts`
- Test: `apps/client/test/benchmarksGraph.test.ts`

**Interfaces:**
- Consumes: `PublicCompany.record` (Task 1), `VersionView` (your own, all of them).
- Produces:
  - `type GraphCategory = "overall" | BenchCategory` (BenchCategory from the protocol's `BENCH_CATEGORIES`)
  - `type GraphPoint = { day: number; value: number; label: string; versionId: string }`
  - `type GraphSeries = { companyId: string; name: string; color: string; mine: boolean; points: GraphPoint[] }`
  - `graphSeries(view: WorldView, category: GraphCategory): GraphSeries[]`:
    - your company first, then the others by name
    - your points from all your versions; others' from `record`
    - a version without a measured value for the category has no point
    - colors: yours `lampColor(palette)`, others `readableOn(primary, "dark")`

- [ ] **Step 1: Write the failing tests:**
  - "draws your AIs, released or not, and others' released ones"
  - "plots the chosen category's score, or the overall": the values equal `scores.coding` for `"coding"`.
  - "keeps a company with no measured AI, with no points": it is still in the series, with `points.length === 0`.
  - "lifts every company's color until it reads on the dark display": `contrastRatio(color, "#0b0e15") >= 3` for a deep palette.
  - "puts your company first": it has `mine: true`.
- [ ] **Step 2: Run** `npx vitest run test/benchmarksGraph.test.ts` (in `apps/client`). Expected: FAIL (module missing).
- [ ] **Step 3: Implement `graphSeries`** in `apps/client/src/benchmarks.ts`.
- [ ] **Step 4: Run** it. Expected: PASS.
- [ ] **Step 5: Commit:** `feat(client): the global graph's series from the public record`.

### Task 4: The score graph (C64)

**Files:**
- Create: `apps/client/src/components/charts/ScoreGraph.tsx`
- Modify: `apps/client/src/bench/bench.css`
- Test: `apps/client/test/scoreGraph.test.tsx`

**Interfaces:**
- Consumes: `GraphSeries` (Task 3), `dayLabel` from `format.ts`.
- Produces: `ScoreGraph({ series, today, label, onPick }: { series: GraphSeries[]; today: number; label: string; onPick?: (versionId: string) => void })`.
  - An SVG drawn in pixels from its measured width and height (fallback 800 × 460 where nothing can be measured).
  - Y runs 0–100, with lines at 25, 50 and 75. X runs from day 0 (or the first point) to `today`, with 4–6 date ticks.
  - Each series is a `polyline` (class `score-graph__line`, `data-company`) through its points by day, plus one `circle` per point. Each circle has a `<title>` "<company> · <AI> · <value> · <date>". Your own points are buttons that call `onPick`.
  - Hovering shows a readout of the nearest point.
  - A visually hidden table named "AIs on the graph" lists every point (company, AI, day, score) for screen readers and tests.

- [ ] **Step 1: Write the failing tests:**
  - "draws one line per company with points, through its AIs by day"
  - "lists every point in a table for screen readers"
  - "picks your own AI from its point": clicking calls `onPick("v2")`.
  - "holds eight companies of twenty AIs each": 8 lines and 160 table rows.
  - "draws nothing for an empty series but keeps the axes".
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** `ScoreGraph` and its CSS. Lines are 2 px with a soft glow in the line's own color (`filter: drop-shadow(0 0 4px <color>)` on the polyline, not `currentColor`). Your own line is 3 px. Gridlines are `rgb(255 255 255 / 0.08)` and axis text is `var(--ink-2)` at 11 px.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit:** `feat(client): the score graph: every company's AIs over time`.

### Task 5: The Benchmarks bench (C64)

**Files:**
- Modify: `apps/client/src/screens/Benchmarks.tsx`, `apps/client/src/bench/bench.css`
- Test: `apps/client/test/benchmarks.test.tsx`

**Interfaces:**
- Consumes: `graphSeries` (Task 3), `ScoreGraph` (Task 4), `RotarySelector`, `ToggleSwitch`, `Module`, `Display`, `PushButton`, `CATEGORIES` (kept, exported).
- Produces: the Benchmarks bench at 1440 × 900:
  - **Module "Every company's AIs" (heavy):**
    - A dials column with the `RotarySelector` "Graph shows" (Overall plus the eight categories).
    - Under it, the company keys: a `ToggleSwitch` per company named after it, with its line color as a lamp, all on by default. A company with no measured AI says "Not measured yet". The keys sit in `Display scroll` "Companies".
    - The `ScoreGraph` filling a dark display.
  - **Module "Your AI" (right column):**
    - Step keys `Previous version` / `Next version` around the label display.
    - The overall score in a large display (test id `overall`) with its change since the AI it grew from, and the personality words.
    - Eight category rows (test ids `score-<id>`) with value and change. The row for the graph's chosen category is lit.
    - The notes: "Scores run from 0 to 100; 0 means no better than guessing.", and "Scoring <label>… This takes a little while after training ends." while it is scored.
    - Clicking your own point on the graph shows that AI here.
  - Without an AI of your own, "Your AI" says "Scores appear once your first AI finishes training." The graph still shows the others.

- [ ] **Step 1: Write the failing tests:**
  - "shows every company's AIs on one graph"
  - "hides a company's AIs with its key"
  - "shows one category on the graph from the selector": the radio "Coding" makes the table's values coding scores, and the `score-coding` row is lit.
  - "picks your AI from the graph or the step keys"
  - "keeps the eight categories and the overall score for your AI": 8 `score-` test ids and `overall`.
  - "shows the others' AIs before your first AI".
  - Keep the existing tests: the eight categories with unmeasured ones said plainly, and still being scored.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Rebuild Benchmarks.** It drops `Panel` and the `INPUT` select.
- [ ] **Step 4: Run** the benchmarks, benchmarksGraph and scoreGraph tests. Expected: PASS.
- [ ] **Step 5: Commit:** `feat(client): the Benchmarks as one global graph of everyone's AIs (C64)`.

### Task 6: The fund's graph (C66)

**Files:**
- Modify: `apps/client/src/bench/Trace.tsx` (a `fit` option), `apps/client/src/spending/Spending.tsx` (`FundPanel`), `apps/client/src/bench/bench.css`
- Test: `apps/client/test/spending.test.tsx` (or `money.test.tsx`), `apps/client/test/trace.test.tsx` if one exists, else in `spending.test.tsx`

**Interfaces:**
- Consumes: `DaySampleView.fund` (Task 2), the month ledger's `investmentGains` / `investmentLosses`.
- Produces:
  - `Trace` gains `fit?: boolean`. With `fit`, the trace spans its values' own range with 10% headroom instead of starting from zero, so a growing fund visibly climbs.
  - `FundPanel` as a bench module named "Investment fund":
    - the balance in a readout (test id `fund`)
    - a trace display "The fund day by day" from the day samples that carry a fund
    - "This month: +$X" / "−$X" from the ledger's gains minus losses, in good or danger tone
    - the `Amount` field and `Invest` / `Withdraw` push buttons
    - the existing hint
  - With fewer than two sampled days: "The fund's history starts today."

- [ ] **Step 1: Write the failing tests:**
  - "draws the fund day by day, scaled to its own range": a trace named "The fund day by day" whose points span the height.
  - "says this month's gain or loss".
  - "says the history starts today without samples".
  - The existing Invest and Withdraw tests still pass.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the spending and money tests. Expected: PASS. In the check game: Money still fits 1440 × 900.
- [ ] **Step 5: Commit:** `feat(client): the investment fund's graph (C66)`.

### Task 7: Orb styles worn by the 3D core (C65)

**Files:**
- Create: `apps/client/src/core/looks.ts`
- Modify: `apps/client/src/core/coreStage.ts` (`setLook`), `apps/client/src/core/Core.tsx` (`look` prop), `apps/client/src/screens/Company.tsx` (wear the look on the core; `OrbFrame` gone), `apps/client/src/spending/Spending.tsx` (remove `OrbFrame`)
- Test: `apps/client/test/coreLooks.test.ts`, `apps/client/test/company.test.tsx`

**Interfaces:**
- Produces:
  - `makeLookLayer(look: string, colors: { main: THREE.Color; second: THREE.Color }, reach: number): LookLayer | null`. It returns null for `orb:classic` and unknown looks.
  - `type LookLayer = { group: THREE.Group; update(t: number): void; dispose(): void }`. The group is named `look-<name>`, and nothing reaches past `min(reach * 1.3, 5.05)` (the camera's fit, `MAX_REACH` 5.1).
  - `CoreStage.setLook(look: string): void` rebuilds the layer only when the look changes. `Core({ look?: string })`.
- The looks, each in the company's colors:
  - **nebula:** three large soft glow clouds drifting and breathing around the instrument.
  - **crystal:** fourteen faceted shards orbiting on a tilted ring, each turning and catching the key light.
  - **plasma:** a rim-glow shell (fresnel) around the core, pulsing hot every 2.2 s.
  - **aurora:** two ribbon bands with a main-to-second-color gradient fading at the edges, circling slowly on different tilts.
  - **supernova:** twenty-four thin rays bursting from the heart, flaring every 1.6 s.
- Still (reduced motion, lighter graphics): the layer is built and drawn once at a fixed phase; `update` isn't called.

- [ ] **Step 1: Write the failing tests:**
  - "builds each orb style as its own 3D layer in reach": for each of the five, the group has a name and its bounding sphere radius is at most `5.05`.
  - "has no layer for the classic orb".
  - "frees a layer's geometry and materials": dispose spies are called.
  - "switches the core's look without rebuilding an unchanged one".
  - Company: "wears the bought orb style on the core itself": the core stage receives `orb:aurora` (spy `makeCoreStage` through the `View3D` mock the core tests use, or assert `data-look` on the core's element).
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** the layers (additive blending for glows, `depthWrite: false`, shared glow texture), `setLook`, and the `Core` prop. Remove `OrbFrame` and its use.
- [ ] **Step 4: Run** the core, company and graphics tests. Expected: PASS. In the check game, buy and wear each style and look at it at 1440 × 900, including on light glass.
- [ ] **Step 5: Commit:** `feat(client): orb styles worn by the 3D core itself (C65)`.

### Task 8: The Customize showroom (C65)

**Files:**
- Modify: `apps/client/src/spending/Spending.tsx` (`CustomizeWindow`, `LOOK_NAMES`), `apps/client/src/bench/bench.css`
- Test: `apps/client/test/spending.test.tsx`

**Interfaces:**
- Consumes: `Core` with `look` (Task 7), `EmblemBadge` with `motion` (remounted by `key` on change), `company.shop.looks`, `company.looks`.
- Produces: the Customize window as a showroom of two modules.
  - **"Orb style"** (region):
    - a large live `Core` (size 240) wearing the look being tried on, showing your newest AI (or the spark)
    - a rack of six look cards (`li.look-card`). Each card has:
      - a "Try on" radio named after the look, in the group `Try on an orb style`
      - its name and hint
      - its price ("Free" or the money)
      - a lamp (lit when worn)
      - its own action push button: `Buy for $X`, `Wear it` or `Wearing it` (disabled)
  - **"Logo motion"** (region): the same layout with a large `EmblemBadge` (size 150) and four motion cards (group `Try on a logo motion`).
  - Trying a look changes only the preview. Buying or wearing sends the same commands as today. A refused command shows its reason in the window.

- [ ] **Step 1: Write the failing tests:**
  - "tries an orb style on the live core before buying": the core preview's look follows the radio, and no command is sent.
  - "buys the look being shown from its own card": sends `buyLook`.
  - "wears an owned look": sends `useLook`.
  - "marks the worn look".
  - The e2e path: in the `Logo motion` region, the first `/^Buy for/` button buys, then `Wearing it` shows.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Rebuild `CustomizeWindow`** with the showroom CSS: the cards are metal keys with a dark price display, and the preview stands in a recessed display with a soft spotlight.
- [ ] **Step 4: Run** the spending and company tests. Expected: PASS.
- [ ] **Step 5: Commit:** `feat(client): the Customize showroom: try every look on the real 3D core (C65)`.

### Task 9: The plan in the running game

- [ ] **Step 1:** In the check game, use a world with rivals and a trained, launched AI, plus a fresh one.
  - Benchmarks on dark and light glass at 1440 × 900 and 1280 × 720: the graph with rivals' lines, hiding a company, each category, picking your AI.
  - Money with the fund: invest, a day or two passing, the trace.
  - Customize: try each style, buy one, and see it on the Company core.
  - Fix what is off, each fix with its test where a test can see it.
- [ ] **Step 2:** Run `npm test` and `npm run check`, then `npm run e2e` in the background (about 11 minutes; the check game stopped while it runs). All pass.
- [ ] **Step 3:** A fresh whole-plan review (superpowers:requesting-code-review, the most capable model, this plan's Review Focus). Fix Critical and Important findings with tests, and put the minors in the ledger.
- [ ] **Step 4:** Progress entry and next-steps note. Copy the ledger to `docs/handoff/sdd/ledger-look-redesign-5.md`. Commit and push.
- [ ] **Step 5:** Show the owner plan 4's stations and plan 5's additions in their game.
