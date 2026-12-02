import type { WorldView } from "@airace/protocol";
import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { PushButton } from "../bench/PushButton.tsx";
import { ToggleSwitch } from "../bench/ToggleSwitch.tsx";
import { labLimit } from "../cards/Cards.tsx";
import { SCREENS } from "../components/SideNav.tsx";
import { go, type Tab } from "../route.ts";
import { useCards } from "../store/cards.ts";
import { useWindows } from "../store/windows.ts";
import { FINALE_LINE, guideStep } from "./steps.ts";
import { useGuide } from "./store.ts";

/** How long the player looks at the Benchmarks before the guide moves on. */
export const BENCH_LOOK_MS = 4000;

const stationName = (tab: Tab) => SCREENS.find((s) => s.id === tab)?.label ?? tab;

/**
 * The tutorial's guide (C46) as a plate under the top strip, beside the warnings: it speaks in
 * the game's own words, rings the control to use (or the station to open), and can always be
 * skipped or switched off. It takes its own row, so it never covers the bench.
 */
export function Guide({ view, tab }: { view: WorldView; tab: Tab }) {
  const userId = view.me.userId;
  const worldId = view.world.id;
  const load = useGuide((s) => s.load);
  const loaded = useGuide((s) => s.userId === userId);
  const saved = useGuide((s) => s.saved);
  const { skip, skipAll, mark, showFinale, closeFinale } = useGuide.getState();
  const cards = useCards((s) => s.cards);
  const limit = useCards((s) => s.limit);
  const windowOpen = useWindows((s) => s.stack.length > 0);

  useEffect(() => {
    if (!useGuide.getState().userId || useGuide.getState().userId !== userId) load(userId);
  }, [load, userId]);

  const world = saved.worlds[worldId];
  const step =
    loaded && !saved.off
      ? guideStep(
          view,
          { marks: new Set(world?.marks ?? []), noCard: labLimit(view, cards, limit).noCard },
          new Set(world?.skipped ?? []),
        )
      : null;
  const stepId = step?.id ?? null;

  // The first customers arrived while the guide watched: the last line.
  const shown = useRef<string | null>(null);
  const customers = view.me.company?.customers.total ?? 0;
  useEffect(() => {
    if (shown.current === "customers" && stepId === null && customers > 0) showFinale(worldId);
    shown.current = stepId;
  }, [stepId, customers, worldId, showFinale]);

  // The scores step is done once the player has looked at the Benchmarks for a moment.
  useEffect(() => {
    if (stepId !== "scores" || tab !== "bench") return;
    const t = window.setTimeout(() => mark(worldId, "benchSeen"), BENCH_LOOK_MS);
    return () => window.clearTimeout(t);
  }, [stepId, tab, worldId, mark]);

  const finale = loaded && !saved.off && world?.finale === "show";
  if (!step && !finale) return null;

  const away = step !== null && step.tab !== null && step.tab !== tab;
  const ring = step ? (away ? `station-${step.tab}` : step.target) : null;

  return (
    <section aria-label="Guide" className="guide module module--thin">
      <header className="guide__head">
        <span className="intercom-key__grille guide__grille" aria-hidden="true" />
        <h2 className="engrave guide__label">Guide</h2>
        <span className="lamp lamp--blink" data-state="on" aria-hidden="true" />
      </header>
      <p className="guide__line" aria-live="polite">
        {step ? step.line : FINALE_LINE}
      </p>
      <div className="guide__keys">
        {step && away && step.tab && (
          <PushButton
            className="push--small"
            onClick={() => go({ screen: "world", worldId, tab: step.tab as Tab })}
          >
            {`Go to ${stationName(step.tab)}`}
          </PushButton>
        )}
        {step ? (
          <>
            <PushButton
              variant="secondary"
              className="push--small"
              onClick={() => skip(worldId, step.id)}
            >
              Skip this step
            </PushButton>
            <PushButton variant="quiet" className="push--small" onClick={skipAll}>
              Skip the tutorial
            </PushButton>
          </>
        ) : (
          <PushButton className="push--small" onClick={() => closeFinale(worldId)}>
            Close the guide
          </PushButton>
        )}
      </div>
      {ring && !windowOpen && <GuideRing target={ring} stepKey={`${stepId}:${tab}`} />}
    </section>
  );
}

type Box = { left: number; top: number; width: number; height: number };

/**
 * A lit ring around the control the guide means, drawn over the bench without touching it. It
 * follows the control as the bench scrolls or the window changes size, and brings it into view
 * once per step.
 */
function GuideRing({ target, stepKey }: { target: string; stepKey: string }) {
  const [box, setBox] = useState<Box | null>(null);
  const scrolledFor = useRef<string | null>(null);
  useEffect(() => {
    let frame = 0;
    const measure = () => {
      const el = document.querySelector<HTMLElement>(`[data-guide="${target}"]`);
      const r = el?.getBoundingClientRect();
      const next = r && (r.width > 0 || r.height > 0) ? r : null;
      if (el && next && scrolledFor.current !== stepKey) {
        scrolledFor.current = stepKey;
        el.scrollIntoView?.({ block: "nearest", inline: "nearest" });
      }
      setBox((prev) => {
        if (!next) return null;
        const b = { left: next.left, top: next.top, width: next.width, height: next.height };
        return prev &&
          prev.left === b.left &&
          prev.top === b.top &&
          prev.width === b.width &&
          prev.height === b.height
          ? prev
          : b;
      });
    };
    const soon = () => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(measure);
    };
    measure();
    // Benches change as the world runs (a run starts, a key appears): look again now and then.
    const timer = window.setInterval(measure, 500);
    window.addEventListener("resize", soon);
    document.addEventListener("scroll", soon, true);
    return () => {
      cancelAnimationFrame(frame);
      window.clearInterval(timer);
      window.removeEventListener("resize", soon);
      document.removeEventListener("scroll", soon, true);
    };
  }, [target, stepKey]);
  if (!box) return null;
  const pad = 6;
  return createPortal(
    <div
      className="guide-ring"
      data-testid="guide-ring"
      data-target={target}
      aria-hidden="true"
      style={{
        left: box.left - pad,
        top: box.top - pad,
        width: box.width + pad * 2,
        height: box.height + pad * 2,
      }}
    />,
    document.body,
  );
}

/** The Guide switch at the foot of the station column: off hides it, on starts it over. */
export function GuideSwitch({ userId }: { userId: string }) {
  const loaded = useGuide((s) => s.userId === userId);
  const off = useGuide((s) => s.saved.off);
  const setOn = useGuide((s) => s.setOn);
  return <ToggleSwitch label="Guide" checked={loaded && !off} onChange={setOn} />;
}
