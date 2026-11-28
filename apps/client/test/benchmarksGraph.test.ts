import type { WorldView } from "@airace/protocol";
import { contrastRatio } from "@airace/sim";
import { describe, expect, it } from "vitest";
import { graphSeries } from "../src/benchmarks.ts";
import { rivalWorld, viewOf } from "./views.ts";

/** A world with rivals on sale and your own AI, plus one of yours never released (v9). */
function world(): WorldView {
  const view = viewOf(rivalWorld());
  const company = view.me.company;
  const first = company?.versions[0];
  if (!company || !first) throw new Error("no version");
  company.versions.push({
    ...first,
    id: "v9",
    label: "v9",
    createdDay: first.createdDay + 5,
    overall: 70,
    scores: { ...first.scores, coding: 55 },
    published: false,
  });
  return view;
}

const others = (view: WorldView) => view.companies.filter((c) => c.id !== view.me.company?.id);

describe("the global graph's series (C64)", () => {
  it("draws your AIs, released or not, and others' released ones", () => {
    const view = world();
    const series = graphSeries(view, "overall");
    const mine = series.find((s) => s.mine);
    expect(mine?.points.map((p) => p.versionId)).toContain("v9");
    for (const c of others(view)) {
      const line = series.find((s) => s.companyId === c.id);
      const expected = c.record.filter((v) => v.overall !== null).map((v) => v.id);
      expect(line?.points.map((p) => p.versionId)).toEqual(expected);
    }
    expect(others(view).some((c) => c.record.length > 0)).toBe(true);
  });

  it("plots the chosen category's score, or the overall", () => {
    const view = world();
    const mine = graphSeries(view, "coding").find((s) => s.mine);
    const v9 = mine?.points.find((p) => p.versionId === "v9");
    expect(v9?.value).toBe(55);
    expect(
      graphSeries(view, "overall")
        .find((s) => s.mine)
        ?.points.at(-1)?.value,
    ).toBe(70);
  });

  it("keeps a company with no measured AI, with no points", () => {
    const view = world();
    const rival = others(view)[0];
    if (!rival) throw new Error("no rival");
    rival.record = [];
    const line = graphSeries(view, "overall").find((s) => s.companyId === rival.id);
    expect(line).toBeTruthy();
    expect(line?.points).toEqual([]);
  });

  it("lifts every company's color until it reads on the dark display", () => {
    const view = world();
    for (const c of view.companies) c.palette = { primary: "#1e3a8a", secondary: "#14532d" };
    for (const line of graphSeries(view, "overall")) {
      expect(contrastRatio(line.color, "#0b0e15")).toBeGreaterThanOrEqual(3);
    }
  });

  it("puts your company first, then the others by name", () => {
    const view = world();
    const series = graphSeries(view, "overall");
    expect(series[0]?.mine).toBe(true);
    const names = series.slice(1).map((s) => s.name);
    expect(names).toEqual([...names].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0)));
  });
});
