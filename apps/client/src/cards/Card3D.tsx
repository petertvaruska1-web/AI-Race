import { useEffect, useRef } from "react";
import { reducedMotion } from "../motion.ts";
import { useGraphics } from "../store/graphics.ts";
import { View3D, type ViewHandle } from "../three/View3D.tsx";
import { type CardStage, fansFor, makeCardStage } from "./cardStage.ts";

/**
 * A graphics card in 3D, its fans turning while it is connected (design §8.4). Without WebGL
 * nothing is drawn: the card's name and readouts beside it say the same.
 */
export function Card3D({
  vramMb,
  working,
  color,
  label,
}: {
  vramMb: number;
  working: boolean;
  color: string;
  label: string;
}) {
  const lighter = useGraphics((s) => s.lighter);
  const still = reducedMotion() || lighter;
  const fans = fansFor(vramMb);
  const handle = useRef<ViewHandle | null>(null);
  const first = useRef({ fans, working, still, color });

  useEffect(() => {
    const h = handle.current;
    if (!h) return;
    (h.stage as CardStage).setWorking(working);
    h.markDirty();
  }, [working]);

  return (
    <span className="card-3d" data-card={`${fans} fans, ${working ? "working" : "idle"}`}>
      <View3D
        make={() => makeCardStage(first.current)}
        label={label}
        className="block"
        style={{ width: 132, height: 66 }}
        onReady={(h) => {
          handle.current = h;
        }}
        fallback={null}
      />
    </span>
  );
}
