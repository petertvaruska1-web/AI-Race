import { type ReactNode, useEffect, useRef } from "react";
import { reducedMotion } from "../../motion.ts";
import { useGraphics } from "../../store/graphics.ts";
import { View3D, type ViewHandle } from "../../three/View3D.tsx";
import type { BoardStage, BoardState } from "./board.ts";

/**
 * A challenge board in 3D in the chamber's display bay (design §10.1). The stage hands it what
 * happened so far; without WebGL the flat drawing (`fallback`) shows instead.
 */
export function Board3D({
  make,
  state,
  label,
  fallback,
  compact = false,
}: {
  make: (o: { still: boolean }) => BoardStage;
  state: BoardState;
  label: string;
  fallback: ReactNode;
  compact?: boolean;
}) {
  const lighter = useGraphics((s) => s.lighter);
  const still = reducedMotion() || lighter;
  const handle = useRef<ViewHandle | null>(null);
  const latest = useRef(state);
  latest.current = state;
  const first = useRef({ make });
  const key = JSON.stringify(state);

  // biome-ignore lint/correctness/useExhaustiveDependencies: the state's contents are the key
  useEffect(() => {
    const h = handle.current;
    if (!h) return;
    (h.stage as BoardStage).show(latest.current);
    h.markDirty();
  }, [key]);

  return (
    <div
      className={`display stage-bay ${compact ? "stage-bay--compact" : ""}`}
      data-board={`depth ${state.depth} of ${state.total}`}
      data-still={still}
    >
      <View3D
        // A change of "Lighter graphics" rebuilds the board still or moving.
        key={String(still)}
        make={() => {
          const stage = first.current.make({ still });
          stage.show(latest.current);
          return stage;
        }}
        label={label}
        className="stage-bay__canvas"
        onReady={(h) => {
          handle.current = h;
        }}
        fallback={fallback}
      />
    </div>
  );
}
