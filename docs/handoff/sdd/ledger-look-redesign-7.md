# SDD ledger — plan: /c/Users/petko/Desktop/AI Race/docs/superpowers/plans/2026-12-02-look-redesign-7-challenges.md

Pre-flight: Task 3 produces StageProps.phase/typed and playedSteps, consumed by Tasks 4-7 (boards read settled state by phase) — consistent. Tasks 5 and 7 extend BoardState with optional lamps/cards — consistent with Task 4's show(). Tasks 1-2 consumed by 3 and 8 — consistent.
Ruling: plan 7 covers challenges only; pictures (C63) move to plan 8 and the generic-design hunt to plan 9 — the challenge work alone is nine tasks — costs nothing if wrong (order only).
Task 1: Ruling: stories type at 24 characters a second (max 16 s), not 32 — a 300-character story at 32/s made three stories 46 s, short of the minute §10.1 asks — costs a slower Story Dice if stories run long (capped at 16 s each)
Task 1: complete (commits 5ee37e8..2cc0f48, tests: npx vitest run --project @airace/client →              at least ~8.86s faster with isolate: false — reuses workers across files instead of one per file)
Task 2: complete (commits 2cc0f48..c2a074f, tests: npx vitest run --project @airace/client →              at least ~10.25s faster with isolate: false — reuses workers across files instead of one per file)
Task 3: complete (commits c2a074f..b04e7b7, tests: npx vitest run --project @airace/client →              at least ~8.46s faster with isolate: false — reuses workers across files instead of one per file)
Task 3: Ruling: multiple-choice games also "type" the chosen option into an answer line (test id ai-answer), so every game has an answer that types out as §10.1 asks — costs a line of text per step if the owner finds it redundant
Task 3: Ruling: while the AI is still playing and the playhead waits, the chamber says "Your AI is thinking…" and does not show the live token stream (it would show the answer twice) — costs the old live-typing look during slow helpers
Task 4: complete (commits b04e7b7..92c4ff6, tests: npx vitest run --project @airace/client →              at least ~8.71s faster with isolate: false — reuses workers across files instead of one per file)
Task 5: complete (commits 92c4ff6..b3a5586, tests: npx vitest run --project @airace/client →              at least ~8.76s faster with isolate: false — reuses workers across files instead of one per file)
Task 5: Ruling: the quiz board shows in duels too (compact), and its no-WebGL fallback is the ladder laid out as a row in the bay — §10.1 asks for both boards in a duel — costs nothing visible on WebGL machines
Task 6: complete (commits b3a5586..408f543, tests: npx vitest run --project @airace/client →              at least ~8.67s faster with isolate: false — reuses workers across files instead of one per file)
Task 6: Ruling: the dice roll through the board state (faces + a roll number, a new number rolls again) as well as roll(); the stage can't reach the board imperatively through Board3D — costs nothing
Task 6: Ruling: the dice land with their words on the front face, turned to the viewer, not on top — the top face read at a steep angle in the screenshot — costs nothing
Task 6: Ruling: the stage's "Applause" label is plain text, not engraved capitals: it sits inside a display, where §2 counts capitals as generic — costs nothing
Task 7: complete (commits 408f543..fef2ce3, tests: npx vitest run --project @airace/client →              at least ~8.73s faster with isolate: false — reuses workers across files instead of one per file)
Task 7: Ruling: without WebGL the Simon board shows a lamp per command (green, red or amber) — the list below already carries every command — costs nothing
Task 8: complete (commits fef2ce3..47aacfb, tests: npx vitest run --project @airace/client →              at least ~8.61s faster with isolate: false — reuses workers across files instead of one per file)
Task 8: Ruling: the arena test "streams both replies of a running battle" now presses Skip before reading the streamed text — pacing holds the first round back 1.5 s; the test still checks the text arrives as text (R1) — costs nothing
Task 8: Ruling: e2e step 21 waits for either Skip or the outcome, and presses Skip if it is there — the battle may end before the window opens — costs nothing
Final review: opus subagent, verdict "ready to merge with fixes"; no critical.
Final: fixed live duels re-timing a played step when the slower side's answer arrived (boards jumped back) — chamber.test "a live duel plays a step only once both AIs have sent it, and never replays one" RED→GREEN
Final: fixed (re-graded Minor→Important: the wrong step plays as current) a rerun's repeated attempt landing at the end of the steps — minigameSteps.test "keeps them in play order" RED→GREEN
Final: fixed (with the duel fix) a live duel opening single-board, then switching layouts — covered by the live duel test (both regions from the start)
Final: minor (deferred): a live battle shows an empty round box for the 1.5 s question beat (no prompt while live)
Final: minor (deferred): slips stay held while the chamber stays open on a run that never reports done (released on leaving)
Final: minor (deferred): usePlayback resets on a new run id in an effect (one render with the old clock; harmless in today's flows)
Final: minor (deferred): Board3D reads "Lighter graphics" and the color at mount only
Final: minor (deferred): "Play another" shows before a finished run's playback reaches the result; Story Dice points count at the verdict, the Score readout at the move beat
Final: minor (deferred): no fake-timer test of a battle's round-by-round pacing (tests press Skip)
Task 9: fixed e2e solo failing at the practice Pattern Bridge (twice, reproducible): the tiny e2e AI finishes a game in under a second, the server doesn't replay a stream to a late subscriber, and the chamber's first 3D setup delayed the subscription past the run's end, so no step ever showed. After following a run, the client now reads it back from the history (now and once 3 s later) and takes its stored result if it already ended — games.test "catches a run that ended before its stream was followed" RED→GREEN. The race was older than plan 7 (the flat drawing was fast enough to win it).
Task 9: checks — npm run check clean; npm test 1083/1084 (server join.test clock test timed out under load with Roblox running; passes alone 7/7); e2e solo passed 3.0 min on final code; e2e friends 2/2 on both full runs; the last full e2e's solo timed out at the interview step (untouched) under the same load
