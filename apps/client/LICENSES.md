# Third-party code, fonts and data in the web client

The client bundles these; each is used under its license (ADR `docs/decisions/0011-look-redesign.md`).

| What | Used for | License |
| --- | --- | --- |
| [three.js](https://threejs.org) | the 3D objects (the AI core, the emblem badge, the map) | MIT |
| [Barlow Semi Condensed](https://github.com/jpt/barlow) (via `@fontsource/barlow-semi-condensed`) | all text | SIL Open Font License 1.1 |
| [Doto](https://github.com/oliverlalan/Doto) (via `@fontsource/doto`) | the displays' dot-matrix readouts | SIL Open Font License 1.1 |
| [us-atlas](https://github.com/topojson/us-atlas) | the map's state outlines (`states-albers-10m.json`) | ISC; the boundaries come from the US Census Bureau's cartographic boundary files, which are in the public domain |
| [topojson-client](https://github.com/topojson/topojson-client) | reading the outlines and merging them into the game's nine regions | ISC |
| [game-icons.net](https://game-icons.net) pictures (Lorc, Delapouite and other contributors), copied at development time from `@iconify-json/game-icons` into `src/pictures/set.generated.ts` | every picture in the game: dice faces, animals, trophies, game and event marks (C63) | [CC BY 3.0](https://github.com/game-icons/icons/blob/master/license.txt), credited on the lab door |
