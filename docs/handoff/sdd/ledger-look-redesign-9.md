# SDD ledger — plan: /c/Users/petko/Desktop/AI Race/docs/superpowers/plans/2026-12-02-look-redesign-9-finish.md

Pre-flight: Task 1 produces the bench classes Task 2 uses; Tasks 3-4 independent.
Ruling: the owner chose a focused plan 9 (2026-12-02); §12's repeated multi-tool review becomes one screenshot pass, and the deferred minors only a developer would notice stay in the ledgers — costs some polish the full loop would have found
Tasks 1-2: complete (commits 9ff8c1a, 9ddcaa9); noGenericCards guard RED (47) -> GREEN; client suite 447/447
Task 3: complete — 11 fixes, finishFixes/join/chamber/battles tests RED→GREEN; client 456/456
Task 3: Ruling: the battle test's running battle had rounds: [] (a running battle's view has rounds null), which hid the live text entirely and let the empty-box check pass vacuously; the fixture now says null — costs nothing
Task 3: Ruling: a failed run's key reads "Play another" (as before), a run still playing back reads "Leave" — costs nothing
Task 4: screenshot pass (check game, a new player in Fund World, 8 stations + customize/campaign/region windows, dark glass and a forced light glass) — findings: (1) a chart of zeros repeated its axis numbers (0,0,0,1,1,1) — charts.test "never repeats an axis number" RED→GREEN; (2) "Of those willing" and "It costs" readouts stretched across their column — readout--fit. Every station and window otherwise reads as the bench; no generic cards or capital labels seen.
Task 4: Ruling: the light-glass shots were taken by forcing the page's glass attribute, which leaves company colors tuned for the dark glass (the game re-tunes them on a real light glass), so pale company names in those shots are not findings — costs missing a real light-glass color problem (light glass was checked in plans 1-5)
Final review: opus subagent, "ready to merge after fixes"; no critical; Review Focus 2-5 hold.
Final: fixed the day chart's de-duplicated ticks sat at the wrong heights ("1" at 0.5) — charts.test "puts each axis number at its own height" RED→GREEN (the axis now steps by whole numbers when finer steps would repeat a number)
Final: fixed the computer chip clipped its words at both ends with no ellipsis (truncate on a flex box) — cards.test chip label in a truncating span RED→GREEN; shell.test updated to the span
Final: fixed (re-graded Minor→Important: a generic bubble left in the very place this plan cleans) the interview's finished answers turned back into the old bordered bubble, which the guard missed (quotes inside a ternary) — noGenericCards guard now reads whole lines, RED (Interview.tsx:279, Cards.tsx:161 status dot) → GREEN; the dot became a bench lamp
Final: fixed (cheap, with the above) plates inside a dark display kept a fill on light glass (.display .inset), and a pressed quiet key kept its lamp fill on hover
Final: minor (deferred): the guard still misses class strings split over lines and rounded-md segmented keys (the DayChart range keys); borderless filled boxes remain (PostCard, Discoveries, Interview, pictures)
Final: minor (deferred): the region window's own region still announces "Open Pacific" and does nothing
Final: minor (deferred): prompt cards as quiet keys have no edge until hovered
Final: minor (deferred): Enter on the join page does nothing while the code is still being looked up
Final: minor (deferred): the news and post cards' overlay buttons keep a 12 px radius against the 6 px plate
Final: Ruling: window readouts keep their engraved labels (Readout's own engraving, a bench control), not sentence case — the plan's field-label rule is for form labels — costs nothing
Task 5: checks — npm run check clean; client 458/458 after the review fixes (npm test 1103/1105 before them, the two misses the new red tests); npm run e2e 3/3 before (5.9 min) and after (5.1 min) the review fixes
