import type { Palette, RunView, WorldView } from "@airace/protocol";
import { motion } from "motion/react";
import { type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { Display } from "../../bench/Display.tsx";
import { Lamp, type LampState } from "../../bench/Lamp.tsx";
import { Module } from "../../bench/Module.tsx";
import { PushButton } from "../../bench/PushButton.tsx";
import { type Line, LineChart } from "../../components/LineChart.tsx";
import { type SampleEvent, SampleFeed } from "../../components/SampleFeed.tsx";
import { Core } from "../../core/Core.tsx";
import { percent } from "../../format.ts";
import { useSocket } from "../../store/session.ts";
import { lampColor, readableOn } from "../../theme/glass.ts";
import { mix } from "../../theme/palette.ts";

type TrainEvent =
  | { type: "progress"; step: number; total_steps: number; loss: number | null }
  | { type: "heldouteval"; step: number; losses: Record<string, number | null> }
  | ({ type: "sample" } & SampleEvent)
  | { type: string; step?: number };
type Telemetry = { runId: string; totalSteps: number; events: TrainEvent[] };
type StreamData =
  | { kind: "events"; from: number; events: TrainEvent[]; totalSteps: number }
  | { kind: "reset" };

const DATASET_NAMES: Record<string, string> = {
  web: "Web Crawl",
  books: "Books",
  educational: "Educational",
  conversations: "Conversations",
  code: "Code",
  reasoning: "Reasoning",
  facts: "Reference Facts",
  creative: "Creative Writing",
};

/**
 * Everything revealed so far about a run, kept current. The backlog comes from a
 * query, then the stream adds new events; `from` lets it drop events it already
 * has (a reload, a reconnect) and notice ones it missed (then it asks again).
 */
function useTelemetry(worldId: string, runId: string) {
  const socket = useSocket();
  const [events, setEvents] = useState<TrainEvent[]>([]);
  const [totalSteps, setTotalSteps] = useState(0);
  const held = useRef<TrainEvent[]>([]);

  useEffect(() => {
    let live = true;
    let off: (() => void) | null = null;
    held.current = [];
    setEvents([]);
    const load = () =>
      socket
        .query<Telemetry>({ kind: "runTelemetry", worldId, runId })
        .then((t) => {
          if (!live) return;
          held.current = t.events;
          setEvents(t.events);
          setTotalSteps(t.totalSteps);
        })
        .catch(() => {});
    void load().then(() => {
      if (!live) return;
      off = socket.subscribe(`training:${worldId}:${runId}`, (raw) => {
        const data = raw as StreamData;
        if (data.kind === "reset") {
          held.current = [];
          setEvents([]);
          void load();
          return;
        }
        const have = held.current.length;
        if (data.from > have) {
          void load(); // missed some: fetch everything revealed so far
          return;
        }
        const fresh = data.events.slice(have - data.from);
        if (fresh.length === 0) return;
        held.current = [...held.current, ...fresh];
        setEvents(held.current);
        setTotalSteps(data.totalSteps);
      });
    });
    return () => {
      live = false;
      off?.();
    };
  }, [socket, worldId, runId]);

  return { events, totalSteps };
}

/**
 * The scopes' trace colors: the company's lamp for how wrong, and its palette family from main to
 * second color for each kind of reading, each lifted until it reads on the dark display.
 */
export function scopeColors(
  palette: Palette | undefined,
  count: number,
): { loss: string; learning: string[] } {
  const primary = palette?.primary ?? "#8b93b8";
  const secondary = palette?.secondary ?? "#c2c8e0";
  return {
    loss: palette ? lampColor(palette) : primary,
    learning: Array.from({ length: count }, (_, i) =>
      readableOn(mix(secondary, primary, count > 1 ? i / (count - 1) : 0), "dark"),
    ),
  };
}

export function TrainStep({ view }: { view: WorldView }) {
  const company = view.me.company;
  const run = company?.runs.at(-1);
  if (!company || !run)
    return (
      <Module label="Training" weight="thin">
        <p className="module__hint">
          Nothing has trained yet. Plan a run in the first three steps.
        </p>
      </Module>
    );
  return <RunPanel view={view} run={run} />;
}

function RunPanel({ view, run }: { view: WorldView; run: RunView }) {
  const { events, totalSteps } = useTelemetry(view.world.id, run.id);
  const palette = view.companies.find((c) => c.id === view.me.company?.id)?.palette;
  const version = view.me.company?.versions.find((v) => v.id === run.versionId);

  const loss = useMemo(() => {
    const steps: number[] = [];
    const values: (number | null)[] = [];
    for (const e of events) {
      if (e.type === "progress" && "loss" in e) {
        steps.push(e.step ?? 0);
        values.push(e.loss);
      }
    }
    return {
      steps,
      lines: [{ label: "How wrong", values, color: scopeColors(palette, 0).loss }] as Line[],
    };
  }, [events, palette]);

  const learning = useMemo(() => {
    const evals = events.filter(
      (e): e is Extract<TrainEvent, { type: "heldouteval" }> => e.type === "heldouteval",
    );
    const names = [...new Set(evals.flatMap((e) => Object.keys(e.losses)))].sort();
    const colors = scopeColors(palette, names.length).learning;
    return {
      steps: evals.map((e) => e.step),
      lines: names.map((name, i) => ({
        label: DATASET_NAMES[name] ?? name,
        values: evals.map((e) => e.losses[name] ?? null),
        color: colors[i] ?? "#c2c8e0",
      })),
    };
  }, [events, palette]);

  const samples = events.filter(
    (e): e is Extract<TrainEvent, { type: "sample" }> => e.type === "sample",
  );

  // The orb shows the AI this run grows from (or the new one, once it is done),
  // drawing in its reading while it trains.
  const training = run.status === "training" || run.status === "finalizing";
  const versions = view.me.company?.versions ?? [];
  const base = version ?? versions.find((v) => v.id === run.plan.parentVersionId);
  const losses = (loss.lines[0]?.values ?? []).filter((v): v is number => v !== null);
  const first = losses[0];
  const latest = losses.at(-1);
  const lossDrop = first && latest !== undefined ? Math.max(0, (first - latest) / first) : 0;

  return (
    <div className="lab-train">
      <div className="lab-train__left">
        <Module
          label="Training chamber"
          aria-label="Training chamber"
          weight="heavy"
          className="lab-chamber"
        >
          {palette && (
            <div className="lab-chamber__core">
              <Core
                size={200}
                label={base ? `Your AI ${base.label}` : "Your new AI"}
                input={{
                  overall: base?.overall ?? null,
                  scores: base?.scores ?? null,
                  traits: base?.traits ?? null,
                  trainedTokens: base?.trainedTokens ?? 0,
                  palette,
                  training: training
                    ? { progress: run.progress, lossDrop, mix: run.plan.mix }
                    : null,
                }}
              />
            </div>
          )}
          <Status run={run} label={version?.label} />
          {training && (
            <div className="lab-chamber__time">
              <progress className="lab-gauge" aria-label="Game time" value={run.progress} max={1} />
              <p className="lab-note">
                {percent(run.progress)} of its {run.endDay - run.startDay} game days
              </p>
            </div>
          )}
        </Module>
        <Module
          label="What it says"
          aria-label="What it says"
          hint="Its own words while it trains, including your test question."
        >
          <Display scroll label="Its words" className="lab-says">
            <SampleFeed samples={samples} totalSteps={totalSteps} />
          </Display>
        </Module>
      </div>
      <div className="lab-train__charts" data-guide="training">
        <ChartPanel
          title="How wrong its guesses are"
          hint="It reads by guessing the next word. Falling means it is learning."
        >
          {(height) => (
            <LineChart
              testId="loss-chart"
              label="How wrong its guesses are"
              x={loss.steps}
              lines={loss.lines}
              height={height}
            />
          )}
        </ChartPanel>
        <ChartPanel
          title="What it's learning"
          hint="How well it guesses text it has never seen, for each kind of reading."
        >
          {(height) => (
            <LineChart
              testId="learning-chart"
              label="What it's learning"
              x={learning.steps}
              lines={learning.lines}
              height={height}
            />
          )}
        </ChartPanel>
      </div>
    </div>
  );
}

/** A chart's panel that expands to the full width and twice the height, and back. */
function ChartPanel({
  title,
  hint,
  children,
}: {
  title: string;
  hint: string;
  children: (height: number) => ReactNode;
}) {
  const [big, setBig] = useState(false);
  return (
    <motion.div layout transition={{ type: "spring", stiffness: 300, damping: 32 }}>
      <Module
        label={title}
        hint={hint}
        aria-label={title}
        data-expanded={big}
        actions={
          <PushButton
            variant="quiet"
            aria-label={`${big ? "Shrink" : "Expand"} ${title}`}
            title={big ? "Make it smaller" : "Make it bigger"}
            onClick={() => setBig(!big)}
          >
            {big ? "Shrink" : "Expand"}
          </PushButton>
        }
      >
        <div className="display lab-scope">{children(big ? 440 : 210)}</div>
      </Module>
    </motion.div>
  );
}

/** The run's stage, its lamp lit to match: on while training, amber waiting, green done, red failed. */
function Status({ run, label }: { run: RunView; label: string | undefined }) {
  const [state, name]: [LampState, string] =
    run.status === "failed"
      ? ["problem", "Failed"]
      : run.status === "completed"
        ? ["ready", "Done"]
        : run.status === "finalizing"
          ? ["wait", "Finishing up"]
          : !run.computeStarted
            ? ["wait", "Waiting for compute"]
            : ["on", "Training"];
  return (
    <div className="lab-status">
      <Lamp state={state} label={name} blink={state === "problem"} />
      <StatusText run={run} label={label} />
    </div>
  );
}

function StatusText({ run, label }: { run: RunView; label: string | undefined }) {
  if (run.status === "failed") {
    return (
      <div role="status">
        <p className="text-lg font-semibold text-danger">Failed</p>
        <p className="text-sm">{run.failure}</p>
        <p className="text-sm text-muted">Your cash was refunded.</p>
      </div>
    );
  }
  if (run.status === "completed") {
    return (
      <p role="status" className="text-lg font-semibold">
        Done: meet <span className="text-brand">{label}</span>
      </p>
    );
  }
  if (run.status === "finalizing") {
    return (
      <div role="status">
        <p className="text-lg font-semibold">Finishing up</p>
        <p className="text-sm text-muted">The lab computers are still working.</p>
      </div>
    );
  }
  if (!run.computeStarted) {
    return (
      <div role="status">
        <p className="text-lg font-semibold">Waiting for compute</p>
        <p className="text-sm text-muted">
          No lab computer is free yet; your run starts as soon as one is.
        </p>
      </div>
    );
  }
  return (
    <p role="status" className="text-lg font-semibold">
      Training
    </p>
  );
}
