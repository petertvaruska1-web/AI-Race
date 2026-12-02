import type { BenchCategory, Palette, WorldView } from "@airace/protocol";
import { lampColor, readableOn } from "./theme/glass.ts";

/** What the global graph shows: the overall score or one category (C64). */
export type GraphCategory = "overall" | BenchCategory;

/** One AI on the graph: the day it was made and its measured value. */
export type GraphPoint = { day: number; value: number; label: string; versionId: string };

/** One company's line through its AIs, in a color that reads on the graph's dark display. */
export type GraphSeries = {
  companyId: string;
  name: string;
  color: string;
  mine: boolean;
  points: GraphPoint[];
  /** How many AIs it has out (made, for the player's own; released or shared, for others). */
  released: number;
};

type Measured = {
  id: string;
  label: string;
  createdDay: number;
  overall: number | null;
  scores: Record<string, number | null> | null;
};

/** An AI's measured value for the category; null when it has none (R5: no point is drawn). */
export function measuredValue(v: Measured, category: GraphCategory): number | null {
  if (category === "overall") return v.overall;
  return v.scores?.[category] ?? null;
}

const byCode = (a: string, b: string) => (a < b ? -1 : a > b ? 1 : 0);

function pointsOf(versions: Measured[], category: GraphCategory): GraphPoint[] {
  return versions
    .flatMap((v) => {
      const value = measuredValue(v, category);
      return value === null ? [] : [{ day: v.createdDay, value, label: v.label, versionId: v.id }];
    })
    .sort((a, b) => a.day - b.day || byCode(a.versionId, b.versionId));
}

/** Your line glows in your lamp color; others' colors are lifted until they read on dark (A3). */
function mineColor(p: Palette): string {
  return readableOn(lampColor(p), "dark");
}

/**
 * Every company's line for the global graph (C64): yours first, through all your AIs (released
 * or not), then the others by name, through every AI they released or shared (`record`, R2).
 */
export function graphSeries(view: WorldView, category: GraphCategory): GraphSeries[] {
  const myId = view.me.company?.id ?? null;
  const series: GraphSeries[] = [];
  const own = view.companies.find((c) => c.id === myId);
  if (own && view.me.company) {
    series.push({
      companyId: own.id,
      name: own.name,
      color: mineColor(own.palette),
      mine: true,
      points: pointsOf(view.me.company.versions, category),
      released: view.me.company.versions.length,
    });
  }
  const others = view.companies
    .filter((c) => c.id !== myId)
    .sort((a, b) => byCode(a.name, b.name) || byCode(a.id, b.id));
  for (const c of others) {
    series.push({
      companyId: c.id,
      name: c.name,
      color: readableOn(c.palette.primary, "dark"),
      mine: false,
      points: pointsOf(c.record, category),
      released: c.record.length,
    });
  }
  return series;
}
