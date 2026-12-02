import type { WorldView } from "@airace/protocol";
import { act, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppShell } from "../src/components/AppShell.tsx";
import { BENCH_LOOK_MS } from "../src/guide/Guide.tsx";
import { FINALE_LINE } from "../src/guide/steps.ts";
import { useGuide } from "../src/guide/store.ts";
import type { Tab } from "../src/route.ts";
import { useSession } from "../src/store/session.ts";
import { useWindows } from "../src/store/windows.ts";
import { liveGame } from "./mockSocket.ts";
import { apply, command, launchedWorld, runningWorld, trainedWorld, viewOf } from "./views.ts";

beforeEach(async () => {
  useSession.setState({ socket: (await liveGame()).socket });
  useWindows.getState().closeAll();
  localStorage.clear();
  useGuide.setState({ userId: null, saved: { off: false, worlds: {} } });
  location.hash = "";
  // happy-dom lays nothing out: give every element a box so the ring can find its control.
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockReturnValue({
    x: 100,
    y: 200,
    left: 100,
    top: 200,
    right: 220,
    bottom: 240,
    width: 120,
    height: 40,
    toJSON: () => ({}),
  } as DOMRect);
});
afterEach(() => {
  vi.restoreAllMocks();
  vi.useRealTimers();
});

function shell(view: WorldView, tab: Tab, bench: React.ReactNode = null) {
  return render(
    <AppShell view={view} tab={tab}>
      {bench}
    </AppShell>,
  );
}

const plate = () => screen.getByRole("region", { name: "Guide" });

describe("the Guide plate", () => {
  it("greets a new company with the game's own words and points to the AI Lab", async () => {
    shell(viewOf(runningWorld()), "company");
    const g = plate();
    expect(within(g).getByText(/^Welcome! Your AI learns from what it reads\./)).toBeTruthy();
    expect(within(g).getByRole("button", { name: "Skip this step" })).toBeTruthy();
    expect(within(g).getByRole("button", { name: "Skip the tutorial" })).toBeTruthy();
    // Away from the step's station: the station is ringed and one key goes there.
    expect(screen.getByTestId("guide-ring").getAttribute("data-target")).toBe("station-lab");
    await userEvent.click(within(g).getByRole("button", { name: "Go to AI Lab" }));
    expect(location.hash).toBe("#/w/w1/lab");
  });

  it("rings the control itself on its own station, and hides the ring under a window", () => {
    const view = viewOf(runningWorld());
    shell(view, "lab", <section data-guide="reading">desk</section>);
    expect(screen.queryByRole("button", { name: "Go to AI Lab" })).toBeNull();
    expect(screen.getByTestId("guide-ring").getAttribute("data-target")).toBe("reading");
    act(() => useWindows.getState().open({ kind: "money" }));
    expect(screen.queryByTestId("guide-ring")).toBeNull();
  });

  it("skips a step, skips the tutorial, and starts over from the Guide switch", async () => {
    shell(viewOf(runningWorld()), "lab");
    await userEvent.click(screen.getByRole("button", { name: "Skip this step" }));
    expect(
      within(plate()).getByText(/^When the mix looks good, press Start training\./),
    ).toBeTruthy();
    await userEvent.click(screen.getByRole("button", { name: "Skip the tutorial" }));
    expect(screen.queryByRole("region", { name: "Guide" })).toBeNull();
    const toggle = screen.getByRole("switch", { name: "Guide" }) as HTMLInputElement;
    expect(toggle.checked).toBe(false);
    await userEvent.click(toggle);
    expect(within(plate()).getByText(/^Welcome!/)).toBeTruthy();
  });

  it("moves on from the scores once the player has looked at the Benchmarks", () => {
    vi.useFakeTimers();
    useGuide.getState().load("u1");
    useGuide.getState().mark("w1", "chatSent");
    shell(viewOf(trainedWorld({ language: 50 })), "bench");
    expect(within(plate()).getByText(/^Benchmarks show what your AI is good at\./)).toBeTruthy();
    act(() => {
      vi.advanceTimersByTime(BENCH_LOOK_MS + 10);
    });
    expect(within(plate()).getByText(/^Launch your AI so customers can use it/)).toBeTruthy();
  });

  it("says its last line when the first customers arrive, then switches itself off", async () => {
    const countdown = apply(
      trainedWorld({ language: 50 }),
      command(
        "u1",
        {
          type: "launchProduct",
          versionId: "v1",
          name: "Spark",
          plans: ["free"],
          countdownDays: 3,
        },
        "p1",
      ),
    );
    const { rerender } = shell(viewOf(countdown), "company");
    expect(within(plate()).getByText(/^Launch day is coming\./)).toBeTruthy();
    const customers = viewOf(launchedWorld(8));
    rerender(
      <AppShell view={customers} tab="company">
        {null}
      </AppShell>,
    );
    expect(within(plate()).getByText(FINALE_LINE)).toBeTruthy();
    await userEvent.click(screen.getByRole("button", { name: "Close the guide" }));
    expect(screen.queryByRole("region", { name: "Guide" })).toBeNull();
    expect((screen.getByRole("switch", { name: "Guide" }) as HTMLInputElement).checked).toBe(false);
  });

  it("shows nothing in a world that is past every step", () => {
    shell(viewOf(launchedWorld(8)), "company");
    expect(screen.queryByRole("region", { name: "Guide" })).toBeNull();
    expect((screen.getByRole("switch", { name: "Guide" }) as HTMLInputElement).checked).toBe(true);
  });
});
