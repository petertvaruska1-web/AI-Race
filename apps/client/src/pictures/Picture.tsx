import type { CSSProperties } from "react";
import { PICTURES, type PictureId } from "./set.generated.ts";

/**
 * One picture of the game's set (design §8.5), in the color of the text around it. "flat" for
 * small marks, "lit" on displays (it glows in its own color), "engraved" on metal plates. With a
 * `label` it stands for that thing; without one it sits beside its words and is hidden from
 * screen readers.
 */
export function Picture({
  id,
  size = 24,
  label,
  tone = "flat",
  className = "",
  style,
}: {
  id: PictureId;
  size?: number;
  label?: string;
  tone?: "flat" | "lit" | "engraved";
  className?: string;
  style?: CSSProperties;
}) {
  return (
    <svg
      viewBox="0 0 512 512"
      width={size}
      height={size}
      className={`picture picture--${tone} ${className}`}
      style={style}
      focusable="false"
      {...(label ? { role: "img", "aria-label": label } : { "aria-hidden": true })}
      // biome-ignore lint/security/noDangerouslySetInnerHtml: the set's own SVG paths, generated from the package
      dangerouslySetInnerHTML={{ __html: PICTURES[id].body }}
    />
  );
}
