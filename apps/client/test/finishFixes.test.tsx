import { act, fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import { Slider } from "../src/bench/Slider.tsx";
import { ChatLog } from "../src/components/ChatLog.tsx";
import { Board3D } from "../src/games/boards/Board3D.tsx";
import { makeMazeBoard } from "../src/games/boards/mazeBoard.ts";
import { PatternTerm } from "../src/games/pictures.tsx";
import { Benchmarks } from "../src/screens/Benchmarks.tsx";
import { TrainStep } from "../src/screens/lab/TrainStep.tsx";
import { VersionsStep } from "../src/screens/lab/VersionsStep.tsx";
import { Playground } from "../src/screens/Playground.tsx";
import { useGraphics } from "../src/store/graphics.ts";
import { useSession } from "../src/store/session.ts";
import { useWindows } from "../src/store/windows.ts";
import { WindowHost } from "../src/windows/WindowHost.tsx";
import { liveGame } from "./mockSocket.ts";
import { runningWorld, viewOf } from "./views.ts";

beforeEach(async () => {
  const game = await liveGame();
  useSession.setState({ socket: game.socket });
  useWindows.setState({ stack: [], seq: 0 });
  useGraphics.setState({ lighter: false, auto: false });
});

describe("the small things a player would notice (plan 9)", () => {
  it("a new company's Lab and Playground say what to do on a plate, not a bare line", () => {
    const view = viewOf(runningWorld());
    const { unmount } = render(<TrainStep view={view} />);
    expect(screen.getByText(/Nothing has trained yet/).closest(".module")).toBeTruthy();
    unmount();
    const versions = render(<VersionsStep view={view} onTrainFurther={() => {}} />);
    expect(screen.getByText(/No versions yet/).closest(".module")).toBeTruthy();
    versions.unmount();
    render(<Playground view={view} />);
    expect(screen.getByText(/Train your first AI/).closest(".module")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Open the AI Lab" })).toBeTruthy();
  });

  it("a disabled slider looks off", () => {
    const { container } = render(
      <Slider label="Review" value={0} min={0} max={50} onChange={() => {}} disabled />,
    );
    expect(container.querySelector("label")?.getAttribute("data-disabled")).toBe("true");
  });

  it("the Benchmarks say a company has nothing out yet, not that it is unmeasured", () => {
    render(<Benchmarks view={viewOf(runningWorld())} />);
    expect(screen.getByText("Nothing trained yet")).toBeTruthy();
    expect(screen.queryByText("Not measured yet")).toBeNull();
  });

  it("a long AI name in the chat can be read in full", () => {
    const who = "Acme Intelligence's Wonderful Long Name 7";
    render(<ChatLog messages={[{ role: "ai", text: "hello" }]} streaming={null} aiName={who} />);
    expect(screen.getByText(who).getAttribute("title")).toBe(who);
  });

  it("the region window's map doesn't open its own region again", () => {
    render(<WindowHost view={viewOf(runningWorld())} />);
    act(() => useWindows.getState().open({ kind: "region", region: "pacific" }));
    const own = screen.getAllByRole("button", { name: "Open Pacific" }).at(-1);
    if (own) fireEvent.click(own);
    expect(useWindows.getState().stack).toHaveLength(1);
  });

  it("a challenge board follows Lighter graphics while it is on screen", () => {
    const state = {
      depth: 0,
      total: 10,
      misses: [],
      doors: 0,
      chosen: null,
      verdict: null,
      falling: false,
    };
    const { container } = render(
      <Board3D
        make={({ still }) => makeMazeBoard({ color: "#4f8cff", still })}
        state={state}
        label="maze"
        fallback={null}
      />,
    );
    const bay = () => container.querySelector("[data-board]");
    expect(bay()?.getAttribute("data-still")).toBe("false");
    act(() => useGraphics.setState({ lighter: true }));
    expect(bay()?.getAttribute("data-still")).toBe("true");
  });

  it("a pattern animal tells its name on hover", () => {
    render(<PatternTerm p={{ kind: "animal", value: "lion" }} />);
    expect(screen.getByTitle("lion")).toBeTruthy();
  });
});
