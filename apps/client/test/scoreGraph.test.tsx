import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { GraphSeries } from "../src/benchmarks.ts";
import { ScoreGraph } from "../src/components/charts/ScoreGraph.tsx";

const line = (id: string, mine: boolean, values: number[]): GraphSeries => ({
  companyId: id,
  name: `Company ${id}`,
  color: "#8fd3ff",
  mine,
  released: values.length,
  points: values.map((value, i) => ({
    day: 5 + i * 4,
    value,
    label: `v${i + 1}`,
    versionId: `${id}-v${i + 1}`,
  })),
});

describe("the score graph (C64)", () => {
  it("draws one line per company with points, through its AIs by day", () => {
    const { container } = render(
      <ScoreGraph
        series={[line("a", true, [20, 35, 50]), line("b", false, [10, 60])]}
        today={30}
        label="Overall"
      />,
    );
    const lines = container.querySelectorAll("polyline.score-graph__line");
    expect([...lines].map((l) => l.getAttribute("data-company"))).toEqual(["a", "b"]);
    expect(container.querySelectorAll("circle.score-graph__point")).toHaveLength(5);
    const [x1, x2] = (lines[0]?.getAttribute("points") ?? "")
      .split(" ")
      .map((p) => Number(p.split(",")[0]));
    expect(x2).toBeGreaterThan(x1 ?? 0);
  });

  it("carries each company's newest score on to today, dashed", () => {
    const { container } = render(
      <ScoreGraph series={[line("a", false, [40])]} today={30} label="Overall" />,
    );
    const tail = container.querySelector("line.score-graph__tail");
    expect(tail?.getAttribute("y1")).toBe(tail?.getAttribute("y2"));
    expect(Number(tail?.getAttribute("x2"))).toBeGreaterThan(Number(tail?.getAttribute("x1")));
  });

  it("lists every point in a table for screen readers", () => {
    render(<ScoreGraph series={[line("a", false, [20, 35])]} today={30} label="Overall" />);
    const table = screen.getByRole("table", { name: "AIs on the graph" });
    const rows = within(table).getAllByRole("row").slice(1);
    expect(rows).toHaveLength(2);
    expect(rows[1]?.textContent).toContain("Company a");
    expect(rows[1]?.textContent).toContain("35");
  });

  it("picks your own AI from its point", () => {
    const pick = vi.fn();
    render(
      <ScoreGraph series={[line("a", true, [20, 35])]} today={30} label="Overall" onPick={pick} />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Pick v2" }));
    expect(pick).toHaveBeenCalledWith("a-v2");
  });

  it("holds eight companies of twenty AIs each", () => {
    const many = Array.from({ length: 8 }, (_, i) =>
      line(
        `c${i}`,
        i === 0,
        Array.from({ length: 20 }, (_, k) => (k * 3 + i) % 100),
      ),
    );
    const { container } = render(<ScoreGraph series={many} today={100} label="Overall" />);
    expect(container.querySelectorAll("polyline.score-graph__line")).toHaveLength(8);
    const table = screen.getByRole("table", { name: "AIs on the graph" });
    expect(within(table).getAllByRole("row")).toHaveLength(161);
  });

  it("draws nothing for an empty series but keeps the axes", () => {
    const { container } = render(<ScoreGraph series={[]} today={12} label="Overall" />);
    expect(container.querySelectorAll("polyline")).toHaveLength(0);
    const graph = screen.getByRole("img", { name: "Overall" });
    expect(within(graph).getByText("100")).toBeTruthy();
    expect(within(graph).getByText("0")).toBeTruthy();
  });
});
