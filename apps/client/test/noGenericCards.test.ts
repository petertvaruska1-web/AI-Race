import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import { describe, expect, it } from "vitest";

const SRC = join(__dirname, "../src");
/**
 * A rounded, bordered box on one line: the generic card kit (design §2). The whole line is read,
 * so a class string with quotes inside (a ternary) is caught too.
 */
const CARD =
  /rounded-(xl|2xl|lg|full)\b.*\bborder(-border)?\b|\bborder(-border)?\b.*rounded-(xl|2xl|lg|full)\b/;
/** Tracked-out capitals as a label (§2: capitals only as engraving on a module and its keys). */
const CAPS = /\buppercase\b.*\btracking-|\btracking-.*\buppercase\b/;

function files(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) return files(path);
    return name.endsWith(".tsx") ? [path] : [];
  });
}

describe("bench parts, not the generic card kit (design §2)", () => {
  it("no rounded bordered cards or tracked capital labels are left", () => {
    const found: string[] = [];
    for (const path of files(SRC)) {
      readFileSync(path, "utf8")
        .split("\n")
        .forEach((line, i) => {
          if (CARD.test(line) || CAPS.test(line)) found.push(`${relative(SRC, path)}:${i + 1}`);
        });
    }
    expect(found).toEqual([]);
  });
});
