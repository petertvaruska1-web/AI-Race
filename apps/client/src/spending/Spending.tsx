import {
  APP_KINDS,
  APP_NAMES,
  type AppKind,
  type Command,
  DATASET_IDS,
  DATASET_TITLES,
  type DatasetId,
  REGION_IDS,
  REGION_NAMES,
  type RegionId,
  SPONSOR_KINDS,
  type SponsorKind,
  type TrainingPlan,
  type WorldView,
} from "@airace/protocol";
import { formatMoney } from "@airace/sim";
import { motion } from "motion/react";
import { type ReactNode, useId, useState } from "react";
import { Display } from "../bench/Display.tsx";
import { Lamp } from "../bench/Lamp.tsx";
import { Module } from "../bench/Module.tsx";
import { PushButton } from "../bench/PushButton.tsx";
import { Readout } from "../bench/Readout.tsx";
import { Slider } from "../bench/Slider.tsx";
import { ToggleSwitch } from "../bench/ToggleSwitch.tsx";
import { Trace } from "../bench/Trace.tsx";
import { Button } from "../components/Button.tsx";
import { INPUT } from "../components/Field.tsx";
import { Panel } from "../components/Panel.tsx";
import { Core } from "../core/Core.tsx";
import { EmblemBadge } from "../emblem/EmblemBadge.tsx";
import { dayLabel, formatCount } from "../format.ts";
import { GROUPS } from "../groups.ts";
import { Picture } from "../pictures/Picture.tsx";
import type { PictureId } from "../pictures/set.generated.ts";
import { usePlan } from "../store/plan.ts";
import { useSocket } from "../store/session.ts";
import type { OpenWindow } from "../store/windows.ts";
import { useWindows } from "../store/windows.ts";
import { WindowFrame } from "../windows/WindowFrame.tsx";

// The playtest pack's things to buy (§5). Every price comes from the world (`me.company.shop`).

function useCommand(view: WorldView) {
  const socket = useSocket();
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const run = async (cmd: Command) => {
    setBusy(true);
    setError(null);
    const r = await socket.command(view.world.id, cmd);
    setBusy(false);
    if (!r.ok) setError(r.reason);
    return r.ok;
  };
  return { run, error, busy };
}

function Problem({ error }: { error: string | null }) {
  return error ? (
    <p role="alert" className="mt-2 text-sm text-danger">
      {error}
    </p>
  ) : null;
}

// -- Looks ------------------------------------------------------------------------------------

export const LOOK_NAMES: Record<string, { name: string; hint: string }> = {
  "orb:classic": { name: "Classic", hint: "The orb as it was born." },
  "orb:nebula": { name: "Nebula", hint: "A soft cloud of color drifts around it." },
  "orb:crystal": { name: "Crystal", hint: "A faceted ring catches the light." },
  "orb:plasma": { name: "Plasma", hint: "It breathes with a hot, bright glow." },
  "orb:aurora": { name: "Aurora", hint: "Northern lights circle it, slowly." },
  "orb:supernova": { name: "Supernova", hint: "Rays burst from it: impossible to miss." },
  "logo:still": { name: "Still", hint: "Your logo, standing still." },
  "logo:pulse": { name: "Pulse", hint: "Your logo beats like a heart." },
  "logo:shimmer": { name: "Shimmer", hint: "Light sweeps across it." },
  "logo:orbit": { name: "Orbit", hint: "A spark circles your logo." },
};

/** How a logo moves when its company bought a motion. */
export function LogoMotion({ motion: m, children }: { motion?: string; children: ReactNode }) {
  if (m === "logo:pulse") {
    return (
      <motion.span
        className="inline-block"
        animate={{ scale: [1, 1.08, 1] }}
        transition={{ duration: 1.4, repeat: Infinity }}
      >
        {children}
      </motion.span>
    );
  }
  if (m === "logo:shimmer") {
    return (
      <motion.span
        className="inline-block"
        animate={{ filter: ["brightness(1)", "brightness(1.6)", "brightness(1)"] }}
        transition={{ duration: 2.4, repeat: Infinity }}
      >
        {children}
      </motion.span>
    );
  }
  if (m === "logo:orbit") {
    return (
      <span className="relative inline-block">
        {children}
        <motion.span
          aria-hidden
          className="pointer-events-none absolute inset-0"
          animate={{ rotate: 360 }}
          transition={{ duration: 3, repeat: Infinity, ease: "linear" }}
        >
          <span className="absolute -top-1 left-1/2 h-2 w-2 -translate-x-1/2 rounded-full bg-white shadow-[0_0_8px_#fff]" />
        </motion.span>
      </span>
    );
  }
  return <>{children}</>;
}

type Look = { id: string; price: number };

/**
 * One side of the showroom (C65): a live 3D preview wearing the look being tried on, and a rack
 * of look cards, each with its own buy or wear key. Trying a look changes only the preview.
 */
function Showroom({
  title,
  legend,
  looks,
  owned,
  worn,
  busy,
  run,
  preview,
}: {
  title: string;
  legend: string;
  looks: Look[];
  owned: string[];
  worn: string;
  busy: boolean;
  run: (cmd: Command) => Promise<boolean>;
  preview: (look: string) => ReactNode;
}) {
  const [trying, setTrying] = useState(worn);
  const name = useId();
  return (
    <Module label={title} aria-label={title} className="showroom__module">
      <div className="display showroom__stage">{preview(trying)}</div>
      <div role="radiogroup" aria-label={legend} className="showroom__rack">
        {looks.map((l) => {
          const has = owned.includes(l.id);
          const wearing = worn === l.id;
          const info = LOOK_NAMES[l.id] ?? { name: l.id, hint: "" };
          return (
            <div key={l.id} className="look-card" data-worn={wearing} data-trying={trying === l.id}>
              <label className="look-card__try">
                <input
                  type="radio"
                  name={name}
                  className="sr-only"
                  value={l.id}
                  aria-label={info.name}
                  checked={trying === l.id}
                  onChange={() => setTrying(l.id)}
                />
                <Lamp
                  state={wearing ? "on" : has ? "ready" : "off"}
                  label={wearing ? "Worn" : has ? "Owned" : "Not owned"}
                />
                <span className="look-card__words">
                  <span className="look-card__name">{info.name}</span>
                  <span className="look-card__hint">{info.hint}</span>
                </span>
              </label>
              <div className="look-card__foot">
                <span className="display look-card__price">
                  <span className="dotface dotface--xs">
                    {l.price === 0 ? "Free" : formatMoney(l.price)}
                  </span>
                </span>
                <PushButton
                  variant={wearing ? "quiet" : has ? "secondary" : "primary"}
                  disabled={busy || wearing}
                  onClick={() =>
                    void run(
                      has ? { type: "useLook", lookId: l.id } : { type: "buyLook", lookId: l.id },
                    )
                  }
                >
                  {wearing ? "Wearing it" : has ? "Wear it" : `Buy for ${formatMoney(l.price)}`}
                </PushButton>
              </div>
            </div>
          );
        })}
      </div>
    </Module>
  );
}

export function CustomizeWindow({ entry, view }: { entry: OpenWindow; view: WorldView }) {
  const company = view.me.company;
  const { run, error, busy } = useCommand(view);
  if (!company) return null;
  const pub = view.companies.find((c) => c.id === company.id);
  if (!pub) return null;
  const latest = company.versions.at(-1);
  const group = (prefix: string) => company.shop.looks.filter((l) => l.id.startsWith(prefix));
  return (
    <WindowFrame
      entry={entry}
      title="Customize"
      subtitle="Looks change only how you look, never how your AI scores. Try one on before you buy."
      wide
    >
      <div className="showroom">
        <Showroom
          title="Orb style"
          legend="Try on an orb style"
          looks={group("orb:")}
          owned={company.looks.owned}
          worn={company.looks.orb}
          busy={busy}
          run={run}
          preview={(look) => (
            <Core
              size={240}
              look={look}
              label={latest ? `Your AI ${latest.label} wearing it` : "Your spark wearing it"}
              input={{
                overall: latest?.overall ?? null,
                scores: latest?.scores ?? null,
                traits: latest?.traits ?? null,
                trainedTokens: latest?.trainedTokens ?? 0,
                palette: pub.palette,
                training: null,
              }}
            />
          )}
        />
        <Showroom
          title="Logo motion"
          legend="Try on a logo motion"
          looks={group("logo:")}
          owned={company.looks.owned}
          worn={company.looks.logo}
          busy={busy}
          run={run}
          preview={(motion) => (
            <span className="block" data-badge-motion={motion} key={motion}>
              <EmblemBadge
                logo={pub.logo}
                palette={pub.palette}
                size={170}
                motion={motion}
                label={`${pub.name}'s emblem`}
              />
            </span>
          )}
        />
      </div>
      <Problem error={error} />
    </WindowFrame>
  );
}

// -- Partner apps -----------------------------------------------------------------------------

const APP_HINTS: Record<AppKind, string> = {
  homework: "Helps students with their questions. Lives on your AI's knowledge.",
  stories: "Bedtime stories for families. Lives on your AI's creativity.",
  code: "A coding sidekick for developers. Lives on your AI's coding.",
  puzzles: "Pattern puzzles for students. Lives on your AI's patterns.",
  office: "Writes and follows instructions for offices. Lives on how well it follows instructions.",
};

/** A rating as five stars, lit up to it. */
function Stars({ n }: { n: number }) {
  return (
    <>
      {[0, 1, 2, 3, 4].map((k) => (
        <Picture
          key={k}
          id="flat-star"
          size={14}
          className={k < Math.round(n) ? "text-yellow-400" : "opacity-30"}
        />
      ))}
    </>
  );
}

export function AppsPanel({ view }: { view: WorldView }) {
  const open = useWindows((s) => s.open);
  const apps = view.me.company?.apps ?? [];
  const live = apps.filter((a) => a.status === "live");
  return (
    <Panel
      title="Partner apps"
      aria-label="Partner apps"
      hint="Small apps built on your AI. They grow with your AI's real skill, and their reviews quote it."
      actions={
        <Button onClick={(e) => open({ kind: "fundApp" }, e.currentTarget)}>Fund an app</Button>
      }
    >
      {live.length === 0 ? (
        <p className="text-sm text-muted">No apps yet. Bet on the skill your AI is best at.</p>
      ) : (
        <ul className="space-y-3">
          {live.map((a) => (
            <li key={a.id} className="rounded-xl border border-border p-3">
              <div className="flex items-center justify-between">
                <p className="font-semibold">{APP_NAMES[a.kind]}</p>
                <p role="img" className="text-sm text-yellow-400" aria-label={`${a.rating} stars`}>
                  <Stars n={a.rating} />
                </p>
              </div>
              <p className="text-xs text-muted">{`${formatCount(a.users)} users · runs on ${a.productName}`}</p>
              {a.reviews.at(-1) && (
                <blockquote className="player-text mt-2 border-l-2 border-border pl-2 text-sm">
                  {a.reviews.at(-1)?.reply}
                </blockquote>
              )}
            </li>
          ))}
        </ul>
      )}
    </Panel>
  );
}

export function FundAppWindow({ entry, view }: { entry: OpenWindow; view: WorldView }) {
  const company = view.me.company;
  const { run, error, busy } = useCommand(view);
  const back = useWindows((s) => s.back);
  const products = company?.products.filter((p) => p.status === "live") ?? [];
  const [productId, setProductId] = useState(products[0]?.id ?? "");
  if (!company) return null;
  const running = new Set(company.apps.filter((a) => a.status === "live").map((a) => a.kind));
  return (
    <WindowFrame
      entry={entry}
      title="Fund a partner app"
      subtitle="Users come as your AI's measured skill and the app's stars allow."
      wide
    >
      {products.length === 0 ? (
        <p className="text-sm text-muted">Put an AI on sale first: apps are built on it.</p>
      ) : (
        <>
          <label className="mb-4 block text-sm">
            <span className="mb-1 block font-semibold">Built on</span>
            <select
              className={INPUT}
              value={productId}
              onChange={(e) => setProductId(e.target.value)}
            >
              {products.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
          </label>
          <ul className="grid gap-2 sm:grid-cols-2">
            {APP_KINDS.map((kind) => {
              const k = company.shop.apps.find((x) => x.kind === kind);
              if (!k) return null;
              return (
                <li key={kind} className="rounded-xl border border-border p-3">
                  <p className="font-semibold">{APP_NAMES[kind]}</p>
                  <p className="text-xs text-muted">{APP_HINTS[kind]}</p>
                  <p className="mt-1 text-xs">{`For ${GROUPS[k.group].many.toLowerCase()} · ${formatMoney(k.setup)} to set up, ${formatMoney(k.upkeep)} a month`}</p>
                  <Button
                    className="mt-2"
                    disabled={busy || running.has(kind)}
                    onClick={async () => {
                      if (await run({ type: "fundApp", kind, productId })) back();
                    }}
                  >
                    {running.has(kind) ? "Running" : `Fund it`}
                  </Button>
                </li>
              );
            })}
          </ul>
        </>
      )}
      <Problem error={error} />
    </WindowFrame>
  );
}

// -- Sponsorships -----------------------------------------------------------------------------

export const SPONSOR_WORDS: Record<SponsorKind, { name: string; pic: PictureId }> = {
  stadium: { name: "A stadium", pic: "arena" },
  conference: { name: "A tech conference", pic: "video-conference" },
  festival: { name: "An arts festival", pic: "theater" },
};

export function SponsorPanel({ view }: { view: WorldView }) {
  const open = useWindows((s) => s.open);
  const running = (view.me.company?.sponsorships ?? []).filter((x) => view.world.day < x.endDay);
  return (
    <Module
      label="Sponsorships"
      aria-label="Sponsorships"
      hint="Your name on a big event, every day it runs."
      className="market-side__module"
    >
      {running.length === 0 ? (
        <p className="m-0 text-sm text-muted">No sponsorships running.</p>
      ) : (
        <Display scroll label="Running sponsorships" className="market-list">
          <ul className="m-0 list-none space-y-2 p-0 text-sm">
            {running.map((x) => (
              <li key={x.id}>
                <Picture id={SPONSOR_WORDS[x.kind].pic} size={16} tone="lit" />{" "}
                {`${SPONSOR_WORDS[x.kind].name} in the ${REGION_NAMES[x.region]} · until ${dayLabel(x.endDay)}`}
              </li>
            ))}
          </ul>
        </Display>
      )}
      <PushButton
        className="market-side__action"
        onClick={(e) => open({ kind: "sponsor" }, e.currentTarget)}
      >
        Sponsor an event
      </PushButton>
    </Module>
  );
}

export function SponsorWindow({ entry, view }: { entry: OpenWindow; view: WorldView }) {
  const company = view.me.company;
  const { run, error, busy } = useCommand(view);
  const back = useWindows((s) => s.back);
  const [region, setRegion] = useState<RegionId>("pacific");
  if (!company) return null;
  return (
    <WindowFrame entry={entry} title="Sponsor an event" wide>
      <label className="mb-4 block text-sm">
        <span className="mb-1 block font-semibold">Where</span>
        <select
          aria-label="Where"
          className={INPUT}
          value={region}
          onChange={(e) => setRegion(e.target.value as RegionId)}
        >
          {REGION_IDS.map((r) => (
            <option key={r} value={r}>
              {REGION_NAMES[r]}
            </option>
          ))}
        </select>
      </label>
      <ul className="grid gap-2 sm:grid-cols-3">
        {SPONSOR_KINDS.map((kind) => {
          const k = company.shop.sponsorships.find((x) => x.kind === kind);
          if (!k) return null;
          return (
            <li key={kind} className="rounded-xl border border-border p-3">
              <Picture id={SPONSOR_WORDS[kind].pic} size={34} tone="engraved" />
              <p className="font-semibold">{SPONSOR_WORDS[kind].name}</p>
              <p className="text-xs text-muted">{`Reaches ${k.groups.map((g) => GROUPS[g].many.toLowerCase()).join(" and ")} for ${k.days} days`}</p>
              <Button
                className="mt-2"
                disabled={busy}
                onClick={async () => {
                  if (await run({ type: "sponsor", region, kind })) back();
                }}
              >
                {`Sponsor for ${formatMoney(k.price)}`}
              </Button>
            </li>
          );
        })}
      </ul>
      <Problem error={error} />
    </WindowFrame>
  );
}

// -- The investment fund ----------------------------------------------------------------------

export function FundPanel({ view }: { view: WorldView }) {
  const company = view.me.company;
  const { run, error, busy } = useCommand(view);
  const [amount, setAmount] = useState(100_000);
  if (!company) return null;
  // The fund day by day (C66): days recorded before the fund was kept have no value.
  const sampled = Object.entries(company.history)
    .map(([day, sample]) => [Number(day), sample.fund] as const)
    .filter((e): e is readonly [number, number] => e[1] !== null)
    .sort((a, b) => a[0] - b[0])
    .map(([, fund]) => fund);
  // From the first day money was in it: a long run of zeros would flatten its growth to a step.
  const first = sampled.findIndex((fund) => fund > 0);
  const values = first < 0 ? sampled : sampled.slice(first);
  // A month's result is booked as that month closes, so it shows in the last closed month.
  const month = company.ledger.months.at(-1);
  const net = (month?.income.investmentGains ?? 0) - (month?.costs.investmentLosses ?? 0);
  const netText = net > 0 ? `+${formatMoney(net)}` : net < 0 ? `−${formatMoney(-net)}` : "$0";
  return (
    <Module
      label="Investment fund"
      aria-label="Investment fund"
      className="money-fund"
      hint="Park spare cash: it usually grows a little each month, and sometimes dips. A shortfall at a month's end is covered from it."
    >
      <div className="money-fund__top">
        <Readout
          label="In the fund"
          value={formatMoney(company.fund.balance)}
          testId="fund"
          size="sm"
        />
        <Readout
          label="Last month"
          value={netText}
          size="sm"
          tone={net > 0 ? "good" : net < 0 ? "danger" : "plain"}
        />
      </div>
      {values.length < 2 ? (
        <p className="money-note">The fund's history starts today.</p>
      ) : (
        <Display className="money-fund__trace">
          <Trace values={values} label="The fund day by day" fit />
        </Display>
      )}
      <div className="money-fund__controls">
        <input
          type="number"
          aria-label="Amount"
          min={1}
          step={10_000}
          className="display-input money-fund__amount"
          value={amount}
          onChange={(e) => setAmount(Math.max(1, Math.round(Number(e.target.value) || 0)))}
        />
        <PushButton disabled={busy} onClick={() => void run({ type: "invest", amount })}>
          Invest
        </PushButton>
        <PushButton
          variant="secondary"
          disabled={busy || company.fund.balance <= 0}
          onClick={() => void run({ type: "withdraw", amount })}
        >
          Withdraw
        </PushButton>
      </div>
      <Problem error={error} />
    </Module>
  );
}

// -- Training extras --------------------------------------------------------------------------

/** Tutoring packs and Learn from customers, in the AI Lab's design step. */
export function TrainingExtras({ plan, loved }: { plan: TrainingPlan; loved: number }) {
  const update = usePlan((s) => s.update);
  const packs = plan.tutoring?.packs ?? 0;
  return (
    <Module
      label="Extra practice"
      hint="Paid extras that change what your AI really reads."
      className="lab-extras"
    >
      <p className="lab-extras__title">Tutoring packs</p>
      <p className="lab-note">
        Each pack adds 10% more reading from one dataset, on top of the length.
      </p>
      <div className="lab-extras__row">
        <select
          aria-label="Tutoring dataset"
          className="display-input lab-extras__select"
          value={plan.tutoring?.dataset ?? "code"}
          onChange={(e) =>
            update({
              tutoring: packs > 0 ? { dataset: e.target.value as DatasetId, packs } : null,
            })
          }
        >
          {DATASET_IDS.map((d) => (
            <option key={d} value={d}>
              {DATASET_TITLES[d]}
            </option>
          ))}
        </select>
        <Slider
          label="Tutoring packs"
          value={packs}
          min={0}
          max={5}
          step={1}
          showLabel={false}
          onChange={(n) =>
            update({
              tutoring: n > 0 ? { dataset: plan.tutoring?.dataset ?? "code", packs: n } : null,
            })
          }
        />
        <span className="display lab-extras__count">
          <span className="dotface dotface--xs">
            {packs === 0 ? "None" : `${packs} pack${packs > 1 ? "s" : ""}`}
          </span>
        </span>
      </div>
      <ToggleSwitch
        label="Learn from customers"
        checked={plan.learnFromCustomers}
        disabled={loved < 10}
        onChange={(on) => update({ learnFromCustomers: on })}
        hint={
          loved < 10
            ? `Customers have loved ${loved} of your AI's answers. It needs 10 to learn from them.`
            : `Read the ${loved} conversations customers loved most, as 5% of the run.`
        }
        className="lab-extras__learn"
      />
    </Module>
  );
}
