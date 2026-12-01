import { useEffect, useRef } from "react";
import { reducedMotion } from "../motion.ts";
import { useGraphics } from "../store/graphics.ts";
import { View3D, type ViewHandle } from "../three/View3D.tsx";
import { type BuildingStage, makeBuildingStage } from "./buildingStage.ts";

/**
 * A data center as a 3D building, its floors lit as far as it is built (design §8.4). Without
 * WebGL nothing is drawn: the window says how far along it is in words.
 */
export function DataCenter3D({
  built,
  color,
  size,
  label,
}: {
  built: number;
  color: string;
  size: number;
  label: string;
}) {
  const lighter = useGraphics((s) => s.lighter);
  const still = reducedMotion() || lighter;
  const handle = useRef<ViewHandle | null>(null);
  const first = useRef({ built, still, color });

  useEffect(() => {
    const h = handle.current;
    if (!h) return;
    (h.stage as BuildingStage).setBuilt(built);
    h.markDirty();
  }, [built]);

  return (
    <span
      className="block shrink-0"
      data-built={built.toFixed(2)}
      style={{ width: size, height: size }}
    >
      <View3D
        make={() =>
          makeBuildingStage({
            floors: 6,
            built: first.current.built,
            still: first.current.still,
            color: first.current.color,
          })
        }
        label={label}
        className="block"
        style={{ width: size, height: size }}
        onReady={(h) => {
          handle.current = h;
        }}
        fallback={null}
      />
    </span>
  );
}
