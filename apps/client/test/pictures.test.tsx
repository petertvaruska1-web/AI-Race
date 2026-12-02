import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import INFO from "../../../node_modules/@iconify-json/game-icons/info.json";
// @ts-expect-error: a plain script (development only), without types
import { buildPictures, CHOSEN, loadSet } from "../scripts/pictures.mjs";
import { drawPicture } from "../src/pictures/draw.ts";
import { Picture } from "../src/pictures/Picture.tsx";
import { PICTURE_CREDIT, PICTURES } from "../src/pictures/set.generated.ts";
import { Welcome } from "../src/screens/Home.tsx";

afterEach(() => vi.unstubAllGlobals());

describe("the picture set (C63, design §8.5)", () => {
  it("has every chosen picture, copied as the package has it", () => {
    const built = buildPictures(loadSet(), CHOSEN as string[]);
    expect(Object.keys(PICTURES).sort()).toEqual([...new Set(CHOSEN as string[])].sort());
    for (const [id, p] of Object.entries(PICTURES)) expect(p.body).toBe(built[id].body);
    expect(PICTURE_CREDIT.license).toBe("CC BY 3.0");
  });

  it("a picture with a label is named; one without is hidden from screen readers", () => {
    const { container } = render(
      <>
        <Picture id="fox-head" label="a fox" />
        <Picture id="key" />
      </>,
    );
    expect(screen.getByRole("img", { name: "a fox" })).toBeTruthy();
    expect(container.querySelectorAll('svg[aria-hidden="true"]')).toHaveLength(1);
    expect(container.innerHTML).toContain('viewBox="0 0 512 512"');
  });

  it("draws a picture on a canvas from its paths", () => {
    const made: string[] = [];
    vi.stubGlobal(
      "Path2D",
      class {
        constructor(d: string) {
          made.push(d);
        }
      },
    );
    const ctx = {
      save: vi.fn(),
      restore: vi.fn(),
      translate: vi.fn(),
      scale: vi.fn(),
      fill: vi.fn(),
      fillStyle: "",
    };
    drawPicture(ctx as unknown as CanvasRenderingContext2D, "key", 10, 20, 64, "#123456");
    expect(made.length).toBeGreaterThan(0);
    expect(ctx.fill).toHaveBeenCalledTimes(made.length);
    expect(ctx.translate).toHaveBeenCalledWith(10, 20);
    expect(ctx.scale).toHaveBeenCalledWith(64 / 512, 64 / 512);
    expect(ctx.fillStyle).toBe("#123456");
  });

  it("the lab door credits the pictures", () => {
    render(<Welcome onSignedIn={() => {}} />);
    const credit = screen.getByText(/game-icons\.net/);
    expect(credit.closest("p")?.textContent).toContain("CC BY 3.0");
    // CC BY 3.0 asks for the license itself to travel with the work: a link to its terms.
    const terms = screen.getByRole("link", { name: "CC BY 3.0" });
    expect(terms.getAttribute("href")).toBe(INFO.license.url);
  });
});
