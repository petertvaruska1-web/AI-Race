import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import { describe, expect, it } from "vitest";

const SRC = join(__dirname, "../src");
/** Emoji (C63 replaces every one with a picture of the set); typographic marks stay. */
const EMOJI = /[\u{1F000}-\u{1FAFF}\u{2600}-\u{27BF}\u{2B50}\u{2B55}]/gu;
/** The emoji presentation selector, which turns a symbol into an emoji. */
const AS_EMOJI = "\u{FE0F}";
const KEPT = new Set(["✓", "✕", "✗", "❚"]);

function files(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) return files(path);
    return /\.(ts|tsx)$/.test(name) && !name.endsWith(".generated.ts") ? [path] : [];
  });
}

describe("pictures, not emoji (C63)", () => {
  it("the client has no emoji left", () => {
    const found: string[] = [];
    for (const path of files(SRC)) {
      readFileSync(path, "utf8")
        .split("\n")
        .forEach((line, i) => {
          const marks = (line.match(EMOJI) ?? []).filter((c) => !KEPT.has(c));
          if (line.includes(AS_EMOJI)) marks.push("U+FE0F");
          if (marks.length > 0) found.push(`${relative(SRC, path)}:${i + 1} ${marks.join(" ")}`);
        });
    }
    expect(found).toEqual([]);
  });
});
