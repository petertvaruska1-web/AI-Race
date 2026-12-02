# SDD ledger — plan: /c/Users/petko/Desktop/AI Race/docs/superpowers/plans/2026-12-02-look-redesign-8-pictures.md

Pre-flight: Task 1 produces PictureId/PICTURES/Picture/drawPicture, consumed by Tasks 2-4 — consistent. Task 2 changes BoardState.faces (diceBoard) — only Stages consumes it — consistent.
Ruling: the set has no per-picture author list (the iconify package carries only the set's author and license); the generated file records each picture's id with the set's credit (game-icons.net, Lorc, Delapouite and other contributors, CC BY 3.0), not a per-picture author as ADR 0011 §8 says — costs a less precise credit if a contributor asks for their name on a picture
Ruling: typographic marks (arrows, check and cross marks, the backspace and pause glyphs) are not emoji and stay — §8.5 lists emoji — costs nothing
Task 1: complete (commits 6708e90..288ae6b, tests: npx vitest run --project @airace/client →              at least ~9.37s faster with isolate: false — reuses workers across files instead of one per file)
Task 1: Ruling: the generated picture file is kept out of Biome (biome.json ignores *.generated.ts) so the script's own output is what is committed — costs nothing
Task 2: complete (commits 288ae6b..3eb0ac0, tests: npx vitest run --project @airace/client →              at least ~8.96s faster with isolate: false — reuses workers across files instead of one per file)
Task 2: Ruling: the pattern-term component was renamed PatternTerm (Picture now names the set's component); the dice setup's options keep their words only — an <option> can't hold a picture — costs nothing
Task 3: complete (commits 3eb0ac0..f86ea5e, tests: npx vitest run --project @airace/client →              at least ~10.62s faster with isolate: false — reuses workers across files instead of one per file)
Task 3: Ruling: MILESTONE_PICTURES lives in surprises/milestonePictures.ts (re-exported from Trophies.tsx) — trophyStage importing Trophies.tsx would be an import cycle — costs nothing; the engraved plate leans against each trophy's foot rather than being cut into the trophy itself — costs a less literal engraving
Task 4: complete (commits f86ea5e..0ec3c99, tests: npx vitest run --project @airace/client →              at least ~9.24s faster with isolate: false — reuses workers across files instead of one per file)
Task 4: Ruling: the coaching keys are now named "Good answer" and "Write a better answer" (their pictures are hidden from screen readers); the coaching test and e2e step use the new names — costs nothing
Final review: opus subagent, "ready to merge with fixes"; no critical; the five Review Focus points hold.
Final: fixed the credit lacked a link to the license terms (CC BY 3.0 §4a) and the client's LICENSES.md lacked the set — pictures.test "the lab door credits the pictures" (link to info.json's license URL) RED→GREEN; LICENSES.md row added
Final: minor (deferred): dice and animal pictures are paired by position/string, not keyed by the protocol's labels (a reordered list would pass silently)
Final: minor (deferred): engraved pictures use a fixed shadow, not the theme's --engrave-shadow (differs from engraved text on light glass)
Final: minor (deferred): dead .challenge-plate__pic color rule (loses to .picture--engraved)
Final: minor (deferred): pattern animals lost their hover title
Final: minor (deferred): the flat map's sponsor mark uses currentColor, not markColor; its aria-label sits inside an aria-hidden svg (older)
Final: minor (deferred): die-face comment says every word shows, but a fourth line would be cut (no label needs more than two today)
Final: minor (deferred): the generator drops an alias's transforms (no chosen id is an alias)
Final: minor (deferred): the emoji guard scans only .ts/.tsx under src and misses a few ranges (U+2B05-2B07, U+231B, U+23F0)
Final: minor (deferred): the generated set (117 KB of paths) lands in the entry chunk via PICTURE_CREDIT
Task 5: checks — npm run check clean; npm test 1092/1093 before the fix (the one failure the new credit-link test, RED as intended), the fix's tests green; npm run e2e 3/3 (5.2 min)
