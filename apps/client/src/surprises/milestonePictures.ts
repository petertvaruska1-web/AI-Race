import type { MilestoneId } from "@airace/protocol";
import type { PictureId } from "../pictures/set.generated.ts";

/** Each milestone's picture (C63): engraved on its trophy, beside its name on lists and slips. */
export const MILESTONE_PICTURES: Record<MilestoneId, PictureId> = {
  firstSentence: "chat-bubble",
  firstFact: "open-book",
  firstProgram: "laptop",
  customers1k: "meeple-group",
  customers100k: "modern-city",
  customers1m: "globe",
  firstPaying: "wallet",
  firstProfit: "profit",
  numberOne: "sport-medal",
  beatArch: "crossed-swords",
  dataCenter: "server-rack",
  gradeA: "diploma",
};
