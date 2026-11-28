import { type PointerEvent, type RefObject, useEffect, useRef, useState } from "react";
import type { GraphPoint, GraphSeries } from "../../benchmarks.ts";
import { dayLabel } from "../../format.ts";

const PAD = { left: 34, right: 14, top: 12, bottom: 26 };
const FALLBACK = { w: 800, h: 460 };

/** The box's measured size, or a fallback where nothing can be measured (tests). */
function useSize(box: RefObject<HTMLDivElement | null>): { w: number; h: number } {
  const [size, setSize] = useState(FALLBACK);
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const measure = () =>
      setSize({ w: el.clientWidth || FALLBACK.w, h: el.clientHeight || FALLBACK.h });
    measure();
    if (typeof ResizeObserver !== "function") return;
    const watch = new ResizeObserver(measure);
    watch.observe(el);
    return () => watch.disconnect();
  }, [box]);
  return size;
}

type Hover = { series: GraphSeries; point: GraphPoint; x: number; y: number };

/**
 * Every company's AIs over time (C64): one line per company through its AIs by the day each was
 * made, at each AI's measured score (0–100). Your own points pick that AI. The points are listed
 * in a table for screen readers.
 */
export function ScoreGraph({
  series,
  today,
  label,
  onPick,
}: {
  series: GraphSeries[];
  today: number;
  label: string;
  onPick?: (versionId: string) => void;
}) {
  const box = useRef<HTMLDivElement>(null);
  const { w, h } = useSize(box);
  const [hover, setHover] = useState<Hover | null>(null);
  const days = series.flatMap((s) => s.points.map((p) => p.day));
  const first = days.length > 0 ? Math.min(...days) : 0;
  const x0 = Math.max(0, first - 2);
  const x1 = Math.max(today, ...days, x0 + 10) + 1;
  const plotW = Math.max(1, w - PAD.left - PAD.right);
  const plotH = Math.max(1, h - PAD.top - PAD.bottom);
  const x = (day: number) => PAD.left + ((day - x0) / (x1 - x0)) * plotW;
  const y = (value: number) => PAD.top + (1 - value / 100) * plotH;
  const xTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => Math.round(x0 + f * (x1 - x0)));

  const near = (e: PointerEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    let best: Hover | null = null;
    let bestD = 36 * 36;
    for (const s of series) {
      for (const p of s.points) {
        const d = (x(p.day) - px) ** 2 + (y(p.value) - py) ** 2;
        if (d < bestD) {
          bestD = d;
          best = { series: s, point: p, x: x(p.day), y: y(p.value) };
        }
      }
    }
    setHover(best);
  };

  return (
    <div ref={box} className="score-graph">
      <svg
        width={w}
        height={h}
        role="img"
        aria-label={label}
        className="score-graph__svg"
        onPointerMove={near}
        onPointerLeave={() => setHover(null)}
      >
        {[0, 25, 50, 75, 100].map((v) => (
          <g key={v}>
            <line
              className="score-graph__grid"
              x1={PAD.left}
              x2={PAD.left + plotW}
              y1={y(v)}
              y2={y(v)}
            />
            <text className="score-graph__tick" x={PAD.left - 8} y={y(v) + 4} textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        {xTicks.map((d) => (
          <text key={d} className="score-graph__tick" x={x(d)} y={h - 8} textAnchor="middle">
            {dayLabel(Math.max(1, d))}
          </text>
        ))}
        {series.map((s) => (
          <g key={s.companyId} data-company={s.companyId} style={{ color: s.color }}>
            {s.points.length > 0 && (s.points.at(-1)?.day ?? today) < today && (
              // Its newest AI holds its level until the next: a dashed tail to today.
              <line
                className="score-graph__tail"
                x1={x(s.points.at(-1)?.day ?? 0)}
                x2={x(today)}
                y1={y(s.points.at(-1)?.value ?? 0)}
                y2={y(s.points.at(-1)?.value ?? 0)}
                style={{ stroke: s.color }}
              />
            )}
            {s.points.length > 1 && (
              <polyline
                className={`score-graph__line ${s.mine ? "score-graph__line--mine" : ""}`}
                data-company={s.companyId}
                points={s.points.map((p) => `${x(p.day)},${y(p.value)}`).join(" ")}
                style={{ stroke: s.color, filter: `drop-shadow(0 0 4px ${s.color})` }}
              />
            )}
            {s.points.map((p) => {
              const title = `${s.name} · ${p.label} · ${Math.round(p.value)} · ${dayLabel(p.day)}`;
              return s.mine && onPick ? (
                // biome-ignore lint/a11y/useSemanticElements: a point on the graph picks your AI
                <circle
                  key={p.versionId}
                  role="button"
                  tabIndex={0}
                  aria-label={`Pick ${p.label}`}
                  className="score-graph__point score-graph__point--mine"
                  cx={x(p.day)}
                  cy={y(p.value)}
                  r={5}
                  style={{ fill: s.color }}
                  onClick={() => onPick(p.versionId)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      onPick(p.versionId);
                    }
                  }}
                >
                  <title>{title}</title>
                </circle>
              ) : (
                <circle
                  key={p.versionId}
                  className="score-graph__point"
                  cx={x(p.day)}
                  cy={y(p.value)}
                  r={s.mine ? 5 : 4}
                  style={{ fill: s.color }}
                >
                  <title>{title}</title>
                </circle>
              );
            })}
          </g>
        ))}
        {hover && (
          <circle
            className="score-graph__ring"
            cx={hover.x}
            cy={hover.y}
            r={9}
            style={{ stroke: hover.series.color }}
          />
        )}
      </svg>
      {hover && (
        <div
          className="score-graph__readout"
          style={{
            left: Math.min(hover.x + 14, w - 220),
            top: Math.max(4, hover.y - 54),
          }}
        >
          <span className="score-graph__readout-name" style={{ color: hover.series.color }}>
            {hover.series.name}
          </span>
          <span>
            {hover.point.label} · {dayLabel(hover.point.day)}
          </span>
          <span className="dotface dotface--xs">{Math.round(hover.point.value)}</span>
        </div>
      )}
      {/* A table ignores the hidden box's 1 px size, so the box holds it (keeps the bench whole). */}
      <div className="sr-only">
        <table aria-label="AIs on the graph">
          <thead>
            <tr>
              <th>Company</th>
              <th>AI</th>
              <th>Day made</th>
              <th>Score</th>
            </tr>
          </thead>
          <tbody>
            {series.flatMap((s) =>
              s.points.map((p) => (
                <tr key={`${s.companyId}-${p.versionId}`}>
                  <td>{s.name}</td>
                  <td>{p.label}</td>
                  <td>{dayLabel(p.day)}</td>
                  <td>{Math.round(p.value)}</td>
                </tr>
              )),
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
