import { GoalSpec } from "@airace/protocol";
import { createWorld, projectView, type WorldState } from "@airace/sim";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Feed } from "../src/components/Feed.tsx";
import { Company } from "../src/screens/Company.tsx";
import { Home } from "../src/screens/Home.tsx";
import { useSession } from "../src/store/session.ts";
import { useWindows } from "../src/store/windows.ts";
import { liveGame } from "./mockSocket.ts";
import { apply, command, LOGO, PALETTE, ticks } from "./views.ts";

/** Answers `fetch` by path; records every request. */
function mockFetch(routes: Record<string, unknown>) {
  const calls: { path: string; body: unknown }[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (path: string, init?: RequestInit) => {
      calls.push({ path, body: init?.body ? JSON.parse(String(init.body)) : undefined });
      const data = routes[path];
      return new Response(JSON.stringify(data ?? { error: "not found" }), {
        status: data === undefined ? 404 : 200,
      });
    }),
  );
  return calls;
}

afterEach(() => vi.unstubAllGlobals());
beforeEach(() => {
  useWindows.getState().closeAll();
  try {
    localStorage.clear();
  } catch {
    // no storage in this environment
  }
});

const ME = { userId: "u1", displayName: "Ana", wsToken: "t" };

/** A running world with `spec` as its goal; c1 is the player's. */
function goalWorld(spec: unknown): WorldState {
  let s = createWorld({
    worldId: "w1",
    name: "Goals",
    hostUserId: "u1",
    hostName: "Ana",
    seed: 1,
    balance: "balance-test",
    inviteCode: "ABC234",
    goal: GoalSpec.parse(spec),
  });
  s = apply(
    s,
    command("u1", { type: "createCompany", name: "Acme", logo: LOGO, palette: PALETTE }, "c1"),
  );
  return apply(s, command("u1", { type: "startWorld" }));
}

describe("no goals or victories (the owner's C67)", () => {
  it("offers no goal when starting a world", async () => {
    const calls = mockFetch({
      "/api/worlds": { worlds: [], worldId: "w9" },
      "/api/setup": { trainingData: true, rivals: true },
    });
    render(<Home me={ME} />);
    await screen.findByText(/No worlds yet/);
    expect(screen.queryByText("No goal: play as long as you like")).toBeNull();
    expect(screen.queryByText("Reach 1,000,000 customers")).toBeNull();
    fireEvent.change(screen.getByLabelText("World name"), { target: { value: "Race" } });
    fireEvent.click(screen.getByRole("button", { name: "Start" }));
    await waitFor(() => expect(calls.at(-1)?.body).toEqual({ name: "Race" }));
  });

  it("never shows a goal or a victory, even in a world that had one", async () => {
    useSession.setState({ socket: (await liveGame()).socket });
    const s = ticks(
      goalWorld({ goal: { kind: "customers", target: 1_000 }, deadlineYears: null }),
      3,
    );
    s.goal.reachedDay = s.day;
    s.goal.reachedBy = "c1";
    render(<Company view={projectView(s, "u1")} />);
    expect(screen.queryByTestId("goal-progress")).toBeNull();
    expect(screen.queryByText(/reached your goal/)).toBeNull();
  });

  it("hides an old world's goal news from the feed", () => {
    const s = ticks(
      goalWorld({ goal: { kind: "customers", target: 1_000 }, deadlineYears: null }),
      3,
    );
    const view = projectView(s, "u1");
    view.feed.push({
      kind: "news",
      id: "goal-news",
      day: view.world.day,
      companyId: "c1",
      topic: "goal",
      headline: "Acme reaches its goal: Reach 1,000 customers",
      sentiment: 0,
    } as (typeof view.feed)[number]);
    render(<Feed items={view.feed} companyId="c1" companies={view.companies} />);
    expect(screen.queryByText(/reaches its goal/)).toBeNull();
  });
});
