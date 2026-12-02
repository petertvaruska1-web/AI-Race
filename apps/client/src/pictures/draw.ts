import { PICTURES, type PictureId } from "./set.generated.ts";

const paths = new Map<PictureId, string[]>();

/** A picture's path outlines, read once from its SVG body. */
function outlines(id: PictureId): string[] {
  let found = paths.get(id);
  if (!found) {
    found = [...PICTURES[id].body.matchAll(/\sd="([^"]+)"/g)].map((m) => m[1] ?? "");
    paths.set(id, found);
  }
  return found;
}

/** Draws a picture filled in `color` into a `size` square at (x, y) (3D textures: dice, plates). */
export function drawPicture(
  ctx: CanvasRenderingContext2D,
  id: PictureId,
  x: number,
  y: number,
  size: number,
  color: string,
): void {
  ctx.save();
  ctx.translate(x, y);
  ctx.scale(size / 512, size / 512);
  ctx.fillStyle = color;
  for (const d of outlines(id)) ctx.fill(new Path2D(d));
  ctx.restore();
}

/** A picture's outline as one SVG path (every picture of the set is a single path). */
export function pathOf(id: PictureId): string {
  return outlines(id).join(" ");
}
