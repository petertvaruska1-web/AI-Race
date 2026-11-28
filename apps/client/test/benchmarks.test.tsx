import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { Benchmarks, CATEGORIES } from "../src/screens/Benchmarks.tsx";
import { rivalWorld, trainedWorld, viewOf } from "./views.ts";

const SCORES = {
  language: 41.5,
  reasoning: 12,
  pattern: 30,
  knowledge: 8,
  coding: 3,
  creativity: null,
  consistency: 55,
  instruction: 20,
};

describe("benchmarks", () => {
  it("shows all eight categories, with unmeasured ones said plainly", () => {
    render(<Benchmarks view={viewOf(trainedWorld(SCORES))} />);
    expect(CATEGORIES).toHaveLength(8);
    for (const c of CATEGORIES) {
      const card = within(screen.getByTestId(`score-${c.id}`));
      expect(card.getByText(c.name)).toBeTruthy();
    }
    expect(within(screen.getByTestId("score-creativity")).getByText("Not measured")).toBeTruthy();
    expect(within(screen.getByTestId("score-language")).getByText("42")).toBeTruthy();
    expect(screen.getByTestId("overall").textContent).toBe("30");
    expect(screen.getByText("curious")).toBeTruthy();
    expect(screen.getByText(/0 means no better than guessing/)).toBeTruthy();
  });

  it("shows every company's AIs on one graph", () => {
    const view = viewOf(rivalWorld());
    render(<Benchmarks view={view} />);
    const table = screen.getByRole("table", { name: "AIs on the graph" });
    const rival = view.companies.find((c) => c.rival && c.record.length > 0);
    if (!rival) throw new Error("no rival AI on the record");
    expect(within(table).getAllByText(rival.name).length).toBeGreaterThan(0);
    expect(screen.getByRole("img", { name: "Every company's AIs: Overall" })).toBeTruthy();
  });

  it("hides a company's AIs with its key", () => {
    const view = viewOf(rivalWorld());
    render(<Benchmarks view={view} />);
    const rival = view.companies.find((c) => c.rival && c.record.length > 0);
    if (!rival) throw new Error("no rival AI on the record");
    const key = screen.getByRole("switch", { name: rival.name }) as HTMLInputElement;
    expect(key.checked).toBe(true);
    fireEvent.click(key);
    expect(key.checked).toBe(false);
    const table = screen.getByRole("table", { name: "AIs on the graph" });
    expect(within(table).queryAllByText(rival.name)).toHaveLength(0);
  });

  it("shows one category on the graph from the selector", () => {
    render(<Benchmarks view={viewOf(rivalWorld())} />);
    const dial = screen.getByRole("radiogroup", { name: "Graph shows" });
    fireEvent.click(within(dial).getByRole("radio", { name: "Coding" }));
    expect(screen.getByRole("img", { name: "Every company's AIs: Coding" })).toBeTruthy();
    expect(screen.getByTestId("score-coding").getAttribute("data-lit")).toBe("true");
    expect(screen.getByTestId("score-language").getAttribute("data-lit")).toBe("false");
  });

  it("picks your AI from the graph or the step keys", () => {
    const view = viewOf(rivalWorld());
    const company = view.me.company;
    const first = company?.versions[0];
    if (!company || !first) throw new Error("no version");
    company.versions = [
      { ...first, overall: 20 },
      {
        ...first,
        id: "v2",
        label: "v2",
        parentId: first.id,
        overall: 33,
        createdDay: first.createdDay + 3,
      },
    ];
    render(<Benchmarks view={view} />);
    expect(screen.getByTestId("overall").textContent).toBe("33");
    fireEvent.click(screen.getByRole("button", { name: "Previous version" }));
    expect(screen.getByTestId("overall").textContent).toBe("20");
    fireEvent.click(screen.getByRole("button", { name: "Pick v2" }));
    expect(screen.getByTestId("overall").textContent).toBe("33");
    expect(
      (screen.getByRole("button", { name: "Next version" }) as HTMLButtonElement).disabled,
    ).toBe(true);
  });

  it("shows the others' AIs before your first AI", () => {
    const view = viewOf(rivalWorld());
    const company = view.me.company;
    if (!company) throw new Error("no company");
    company.versions = [];
    render(<Benchmarks view={view} />);
    expect(screen.getByText("Scores appear once your first AI finishes training.")).toBeTruthy();
    const table = screen.getByRole("table", { name: "AIs on the graph" });
    expect(within(table).getAllByRole("row").length).toBeGreaterThan(1);
  });

  it("says when a version is still being scored", () => {
    render(<Benchmarks view={viewOf(trainedWorld())} />);
    expect(screen.getByText(/Scoring v1/)).toBeTruthy();
  });
});
