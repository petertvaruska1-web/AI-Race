import type { MilestoneId } from "@airace/protocol";
import { useEffect, useRef } from "react";
import { reducedMotion } from "../motion.ts";
import { useGraphics } from "../store/graphics.ts";
import { View3D, type ViewHandle } from "../three/View3D.tsx";
import { makeTrophyStage, type TrophyStage } from "./trophyStage.ts";

/**
 * The earned trophies standing on a lit 3D shelf (design §8.4). Without WebGL nothing is drawn
 * here: the names listed beside it say the same.
 */
export function TrophyShelf3D({ earned, height }: { earned: MilestoneId[]; height: number }) {
  const lighter = useGraphics((s) => s.lighter);
  const still = reducedMotion() || lighter;
  const handle = useRef<ViewHandle | null>(null);
  const first = useRef({ earned, still });
  const key = earned.join(",");

  // biome-ignore lint/correctness/useExhaustiveDependencies: the earned list is compared by value (key)
  useEffect(() => {
    const h = handle.current;
    if (!h) return;
    (h.stage as TrophyStage).setEarned(earned);
    h.markDirty();
  }, [key]);

  return (
    <View3D
      make={() => makeTrophyStage(first.current.earned, { still: first.current.still })}
      label={`Trophy shelf: ${earned.length} earned`}
      className="block w-full"
      style={{ height }}
      onReady={(h) => {
        handle.current = h;
      }}
      fallback={null}
    />
  );
}
