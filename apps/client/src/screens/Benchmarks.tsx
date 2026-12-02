import type { VersionView, WorldView } from "@airace/protocol";
import { useState } from "react";
import { Display } from "../bench/Display.tsx";
import { Module } from "../bench/Module.tsx";
import { PushButton } from "../bench/PushButton.tsx";
import { RotarySelector } from "../bench/RotarySelector.tsx";
import { ToggleSwitch } from "../bench/ToggleSwitch.tsx";
import { type GraphCategory, graphSeries } from "../benchmarks.ts";
import { ScoreGraph } from "../components/charts/ScoreGraph.tsx";

/** The eight bench-v1 categories in plain words (R7). */
export const CATEGORIES: { id: string; name: string; what: string }[] = [
  { id: "language", name: "Language", what: "Writes sentences that read like real text." },
  { id: "reasoning", name: "Reasoning", what: "Works through simple problems step by step." },
  { id: "pattern", name: "Patterns", what: "Spots a pattern and continues it." },
  { id: "knowledge", name: "Knowledge", what: "Knows facts about the world." },
  { id: "coding", name: "Coding", what: "Writes small programs that work." },
  { id: "creativity", name: "Creativity", what: "Tells new stories instead of copying old ones." },
  { id: "consistency", name: "Consistency", what: "Gives the same answer when asked again." },
  { id: "instruction", name: "Following instructions", what: "Does what it is asked." },
];

const SHOWS: { value: GraphCategory; label: string }[] = [
  { value: "overall", label: "Overall" },
  ...CATEGORIES.map((c) => ({ value: c.id as GraphCategory, label: c.name })),
];

function Change({
  now,
  before,
}: {
  now: number | null | undefined;
  before: number | null | undefined;
}) {
  if (now == null || before == null) return null;
  const d = Math.round(now - before);
  if (d === 0) return <span className="scores-change">no change</span>;
  return (
    <span className={`scores-change ${d > 0 ? "scores-change--up" : "scores-change--down"}`}>
      {d > 0 ? `▲ ${d}` : `▼ ${-d}`}
    </span>
  );
}

/** Your chosen AI's measured scores, compared with the AI it grew from (R5: measurements only). */
function YourAi({
  versions,
  version,
  choose,
  category,
}: {
  versions: VersionView[];
  version: VersionView | undefined;
  choose: (id: string) => void;
  category: GraphCategory;
}) {
  if (!version) {
    return (
      <Module label="Your AI" className="scores-mine">
        <p className="scores-note">Scores appear once your first AI finishes training.</p>
      </Module>
    );
  }
  const parent = versions.find((v) => v.id === version.parentId);
  const at = versions.findIndex((v) => v.id === version.id);
  return (
    <Module label="Your AI" className="scores-mine">
      <div className="scores-picker">
        <PushButton
          variant="quiet"
          aria-label="Previous version"
          disabled={at <= 0}
          onClick={() => choose(versions[at - 1]?.id ?? version.id)}
        >
          ‹
        </PushButton>
        <span className="display scores-picker__label">
          <span className="dotface dotface--md">{version.label}</span>
        </span>
        <PushButton
          variant="quiet"
          aria-label="Next version"
          disabled={at >= versions.length - 1}
          onClick={() => choose(versions[at + 1]?.id ?? version.id)}
        >
          ›
        </PushButton>
      </div>
      {version.scores === null ? (
        <p className="scores-note">
          Scoring {version.label}… This takes a little while after training ends.
        </p>
      ) : (
        <>
          <div className="display scores-overall">
            <span className="scores-overall__name">Overall</span>
            <span className="dotface dotface--lg" data-testid="overall">
              {version.overall === null ? "–" : Math.round(version.overall)}
            </span>
            <Change now={version.overall} before={parent?.overall} />
          </div>
          {version.personalityWords.length > 0 && (
            <p className="scores-personality">
              Personality: <strong>{version.personalityWords.join(", ")}</strong>
            </p>
          )}
          {parent && (
            <p className="scores-note">Compared with {parent.label}, the AI it grew from.</p>
          )}
          <ul className="display display--scroll scores-list">
            {CATEGORIES.map((c) => {
              const score = version.scores?.[c.id];
              return (
                <li
                  key={c.id}
                  className="scores-row"
                  data-testid={`score-${c.id}`}
                  data-lit={category === c.id}
                >
                  <span className="scores-row__name">{c.name}</span>
                  <Change now={score} before={parent?.scores?.[c.id]} />
                  <span className="dotface dotface--xs">
                    {score == null ? "Not measured" : Math.round(score)}
                  </span>
                  <span className="scores-row__level" aria-hidden="true">
                    <span style={{ width: `${Math.max(0, Math.min(100, score ?? 0))}%` }} />
                  </span>
                  <span className="scores-row__what">{c.what}</span>
                </li>
              );
            })}
          </ul>
        </>
      )}
      <p className="scores-note">Scores run from 0 to 100; 0 means no better than guessing.</p>
    </Module>
  );
}

/**
 * The Benchmarks (C64): one global graph of every company's AIs over time, with a key per company
 * to show or hide its AIs and a selector for the overall score or one category; your chosen AI's
 * own scores beside it.
 */
export function Benchmarks({ view }: { view: WorldView }) {
  const versions = view.me.company?.versions ?? [];
  const [chosen, setChosen] = useState<string | null>(null);
  const [category, setCategory] = useState<GraphCategory>("overall");
  const [hidden, setHidden] = useState<ReadonlySet<string>>(new Set());
  const version = versions.find((v) => v.id === chosen) ?? versions.at(-1);
  const all = graphSeries(view, category);
  const shown = all.filter((s) => !hidden.has(s.companyId));
  const showing = SHOWS.find((s) => s.value === category)?.label ?? "Overall";
  const toggle = (id: string, on: boolean) =>
    setHidden((before) => {
      const next = new Set(before);
      if (on) next.delete(id);
      else next.add(id);
      return next;
    });

  return (
    <div className="scores-bench">
      <Module
        label="Every company's AIs"
        hint="Each line is a company: its AIs by the day each was made, at the score measured."
        weight="heavy"
        className="scores-world"
      >
        <div className="scores-world__body">
          <div className="scores-world__dials">
            <RotarySelector
              legend="Graph shows"
              options={SHOWS}
              value={category}
              onChange={setCategory}
              size={56}
            />
            <Display scroll label="Companies" className="scores-companies">
              <ul>
                {all.map((s) => (
                  <li key={s.companyId} className="scores-company">
                    <ToggleSwitch
                      label={<span style={{ color: s.color }}>{s.name}</span>}
                      checked={!hidden.has(s.companyId)}
                      onChange={(on) => toggle(s.companyId, on)}
                      hint={
                        s.released === 0
                          ? s.mine
                            ? "Nothing trained yet"
                            : "Nothing released yet"
                          : s.points.length === 0
                            ? "Not measured yet"
                            : s.mine
                              ? "Your company"
                              : undefined
                      }
                    />
                  </li>
                ))}
              </ul>
            </Display>
          </div>
          <div className="display scores-world__graph">
            <ScoreGraph
              series={shown}
              today={view.world.day}
              label={`Every company's AIs: ${showing}`}
              onPick={setChosen}
            />
          </div>
        </div>
      </Module>
      <YourAi versions={versions} version={version} choose={setChosen} category={category} />
    </div>
  );
}
