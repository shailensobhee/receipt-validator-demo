/* The current request's numbers in four boxes (decision latency, LLM time, total model time, LLM tokens generated,
 * from the streamed events); then, on a local Qwen fleet, routed with D3 against everything on the large model (time,
 * tokens, dollars and inference hours per million requests, and where the Router sent them) for the last image or the
 * current Play all; then this visitor's totals from GET /api/stats. */
import { motion, useReducedMotion } from "motion/react";
import { AnimatedCounter } from "./components/arc/animated-counter/animated-counter";
import { motionTokens } from "./components/arc/lib/motion-tokens";
import type { CompareInfo, Stats as StatsT } from "./api";
import type { Run, Tally } from "./run";
import { problemLabel } from "./format";
import styles from "./Stats.module.css";

function Bar({ value, max, tone }: { value: number; max: number; tone: "accent" | "muted" }) {
  const reduce = useReducedMotion();
  return (
    <span className={styles.bar} data-tone={tone}>
      <motion.span className={styles.barFill} initial={false}
        animate={{ scaleX: max > 0 ? Math.min(1, value / max) : 0 }}
        transition={reduce ? { duration: 0 } : motionTokens.spring.smooth} />
    </span>
  );
}

const n = (v: number) => v.toLocaleString("en-US");

/** A duration split into a number and its unit, so the unit can sit smaller beside it. */
function dur(v: number): [string, string] {
  return v < 1000 ? [String(Math.round(v)), "ms"] : [(v / 1000).toFixed(v < 10000 ? 2 : 1), "s"];
}

interface Tile { key: string; label: string; value: [string, string] | null; note: string }

/** Four numbers for the current request: D3's time, the LLM's time and generated tokens, and all model time together. */
function tiles(run: Run): Tile[] {
  const { d3, message, extract, active, stopped, error } = run;
  const done = !active || !!error || stopped;
  const llm: { name: string; ms: number; out: number | null | undefined }[] = [];
  if (extract) llm.push({ name: extract.routed?.model ?? extract.model, ms: extract.ms, out: extract.completion_tokens });
  if (message && !message.fallback) llm.push({ name: message.routed?.model ?? message.model, ms: message.ms, out: message.completion_tokens });
  const llmMs = llm.reduce((a, r) => a + r.ms, 0);
  const outs = llm.map((r) => r.out).filter((v): v is number => v != null);
  const llmNote = llm.length ? llm.map((r) => r.name).join(" and ") : done ? "No LLM ran" : "Waiting";
  const total = (d3?.ms ?? 0) + llmMs;
  return [
    { key: "d3", label: "Decision latency", value: d3 ? dur(d3.ms) : null, note: d3 ? "D3, one call for every check" : done ? "D3 did not answer" : "Waiting" },
    { key: "llm", label: "LLM execution time", value: llm.length ? dur(llmMs) : done && d3 ? ["0", "ms"] : null, note: llmNote },
    { key: "total", label: "Total inference time", value: d3 ? dur(total) : null, note: "All model calls, end to end" },
    { key: "tokens", label: "LLM tokens generated", value: outs.length ? [n(outs.reduce((a, v) => a + v, 0)), "tokens"] : done && d3 && !llm.length ? ["0", "tokens"] : null,
      note: "Written by the LLM, reasoning included; D3 writes none" },
  ];
}

function ModelStats({ run }: { run: Run | null }) {
  return (
    <section className={styles.gpu} aria-labelledby="models-title">
      <h2 id="models-title" className={styles.h3}>This request</h2>
      {!run ? <p className={styles.note}>Run an image to see its decision and LLM times and the tokens the LLM wrote.</p> : (
        <dl className={styles.tiles}>
          {tiles(run).map((t) => (
            <div key={t.key} className={styles.tile}>
              <dt>{t.label}</dt>
              <dd className={styles.value}>{t.value ? <>{t.value[0]}<span className={styles.unit}>{t.value[1]}</span></> : "–"}</dd>
              <dd className={styles.note}>{t.note}</dd>
            </div>
          ))}
        </dl>
      )}
    </section>
  );
}


/** The fleet's models by the name the Router reports (x-vsr-selected-model), smallest first. */
const FLEET: [string, string, "small" | "medium" | "large"][] = [
  ["qwen-small", "Qwen3.5-4B", "small"], ["qwen-medium", "Qwen3.5-9B", "medium"], ["qwen-large", "Qwen3.8-27B", "large"],
];
const label = (m?: string | null) => FLEET.find(([k]) => k === m)?.[1] ?? m ?? "?";

const sec = (ms: number) => `${(ms / 1000).toFixed(ms < 1000 ? 2 : 1)} s`;
/** Whole numbers from 100 up, two decimals below (so $0.43 per million still reads). */
const dec = (v: number) => (Math.abs(v) >= 100 ? 0 : 2);
const plain = (v: number, decimals = dec(v)) =>
  v.toLocaleString("en-US", { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
type Num = { value: number; prefix?: string; suffix?: string; decimals?: number };
const Counter = ({ n }: { n: Num }) => (
  <AnimatedCounter value={Math.abs(n.value)} prefix={n.prefix} suffix={n.suffix} decimals={n.decimals ?? dec(n.value)} />
);
const word = (d: number, less: string, more: string) => (d < 0 ? more : less);
const pct = (d: number, base: number) => (base > 0 ? ` (${Math.round(Math.abs(d / base) * 100)}%)` : "");
const sum = <T,>(xs: T[], f: (x: T) => number) => xs.reduce((a, x) => a + f(x), 0);

/** One comparison box: the saving as the headline, then routed with D3 against everything on the large model as two
 * bars. Every box uses it, so they read the same way. */
function Compare({ id, title, headline, caption, same, routed, all, allLabel, note }: {
  id: string; title: string; headline: Num | null; caption: string; same: string;
  routed: Num | null; all: Num | null; allLabel: string; note: string;
}) {
  const max = Math.max(routed?.value ?? 0, all?.value ?? 0);
  const zero = headline != null && Math.abs(headline.value) < 0.5 / 10 ** (headline.decimals ?? dec(headline.value));
  return (
    <section className={styles.gpu} aria-labelledby={id}>
      <h3 id={id} className={styles.h3}>{title}</h3>
      <div className={styles.saved}>
        <span className={styles.savedNum}>{!headline ? "\u2013" : zero ? "No difference" : <Counter n={headline} />}</span>
        {headline && <span className={styles.savedText}>{zero ? same : caption}</span>}
      </div>
      <dl className={styles.compare}>
        <div className={styles.row}>
          <dt>Routed with D3</dt>
          <dd><span className={styles.sec}>{routed ? <Counter n={routed} /> : "\u2013"}</span></dd>
          <Bar value={routed?.value ?? 0} max={max} tone="accent" />
        </div>
        <div className={styles.row}>
          <dt>Everything on {allLabel}</dt>
          <dd><span className={styles.sec}>{all ? <Counter n={all} /> : "\u2013"}</span></dd>
          <Bar value={all?.value ?? 0} max={max} tone="muted" />
        </div>
      </dl>
      <p className={styles.note}>{note}</p>
    </section>
  );
}

const TIMED = " Each model call is timed end to end through the Router.";

function describe(t: Tally | null, routed: number, all: number, pending: number, big: string, badShare: number | null) {
  const n = t?.items.length ?? 0;
  if (!t || (n === 0 && t.mode === "image")) {
    return { heading: "Routed vs everything on the biggest model", note: `Run an image to compare: routed with D3 against sending it straight to ${big}.` };
  }
  if (t.mode === "playall") {
    const note = (pending ? `${pending} ${pending === 1 ? "image is" : "images are"} still being timed on ${big} and not counted yet. ` : "")
      + `Images the Router kept off ${big} (rejected, or read by a smaller Qwen) count ${big}'s measured time on that image; images it sent to ${big} count the same read on both sides.` + TIMED
      + (badShare == null ? "" : ` The saving depends on how many uploads are bad; this demo set is about ${Math.round(badShare * 100)}% bad.`);
    return { heading: `Routed vs everything on ${big}: ${n} of ${t.total ?? n} requests in this Play all`, note };
  }
  const c = t.items[0];
  const same = c.route !== "reject" && c.model === "qwen-large";
  const note = c.all_large_ms == null ? `Measuring how long ${big} takes on this image...`
    : c.route === "reject" ? `D3 and the ${label(c.model)} retake message took ${sec(routed)}; no receipt read. Sending it straight to ${big} takes ${sec(all)} on this image (measured).${TIMED}`
    : same ? `The Router sent this image to ${big}, so it was read the same way on both paths; D3 added ${sec(Math.max(0, routed - all))} to check it first.${TIMED}`
    : `D3 rated it ${c.tier === "small" ? "easy" : "fairly easy"} to read, so ${label(c.model)} read it: ${sec(routed)} with D3. ${big} takes ${sec(all)} on this image (measured).${TIMED}`;
  return { heading: `Routed vs everything on ${big}: this request`, note };
}

function Tokens({ tally, big }: { tally: Tally | null; big: string }) {
  const items = (tally?.items ?? []).filter((x) => x.all_large_ms != null && x.routed_tokens != null && x.all_large_tokens != null);
  const these = tally?.mode === "playall" ? "these images" : "this image";
  // D3 is not an LLM: it reads the image (input tokens) and writes none, and its cost is in the inference time.
  const tok = items.length ? sum(items, (x) => (x.routed_tokens ?? 0) - (x.d3_tokens ?? 0)) : null;
  const tokBig = items.length ? sum(items, (x) => x.all_large_tokens ?? 0) : null;
  const tokD3 = sum(items, (x) => x.d3_tokens ?? 0);
  const d = tok != null && tokBig != null ? tokBig - tok : null;
  return (
    <Compare id="tok-title" title="LLM tokens" allLabel={big}
      headline={d == null ? null : { value: d, decimals: 0 }}
      caption={d == null ? "" : `${word(d, "fewer", "more")} Qwen tokens for ${these}${pct(d, tokBig ?? 0)}`}
      same={tally?.mode === "image" ? `Same tokens on both paths: ${big} read this image either way` : "Same tokens on both paths"}
      routed={tok == null ? null : { value: tok, decimals: 0 }} all={tokBig == null ? null : { value: tokBig, decimals: 0 }}
      note={tok == null ? "Run an image to compare." : `The Qwen models' prompt plus completion tokens. Smaller Qwens see the same image at the same size, so most of the saving is in time, not tokens. D3 also read ${plain(tokD3, 0)} image tokens and wrote none; its cost is in the inference time.`} />
  );
}

function Costs({ tally, info }: { tally: Tally | null; info: CompareInfo }) {
  const items = (tally?.items ?? []).filter((x) => x.all_large_ms != null);
  const n = items.length;
  const big = info.large_label;
  const these = tally?.mode === "playall" ? "these images" : "this image";
  const h = n ? sum(items, (x) => x.routed_ms) / n * 1000 / 3600 : null;
  const hBig = n ? sum(items, (x) => x.all_large_ms ?? 0) / n * 1000 / 3600 : null;
  const rate = info.gpu_price?.usd_per_hour;
  const usd = h != null && rate != null ? h * rate : null;
  const usdBig = hBig != null && rate != null ? hBig * rate : null;
  const dH = h != null && hBig != null ? hBig - h : null;
  const dUsd = usd != null && usdBig != null ? usdBig - usd : null;
  const hours = (v: number): Num => ({ value: v, decimals: 1, suffix: "\u00a0h" });
  const dollars = (v: number): Num => ({ value: v, prefix: "$" });
  const bound = "Measured one request at a time; a busy server runs many requests together on the GPU, so the real cost per request is lower (this is an upper bound).";
  return (
    <>
      <Compare id="usd-title" title="Dollars per million requests like this" allLabel={big}
        headline={dUsd == null ? null : dollars(dUsd)}
        caption={dUsd == null ? "" : `${word(dUsd, "saved", "extra")} per million requests like ${these}${pct(dUsd, usdBig ?? 0)}`}
        same="About the same cost on both paths"
        routed={usd == null ? null : dollars(usd)} all={usdBig == null ? null : dollars(usdBig)}
        note={rate == null ? "No GPU price set." : h == null ? "Run an image to compare." : `Inference hours at $${plain(rate, 2)} per GPU hour (${info.gpu_price.source}, checked ${info.gpu_price.checked}). ${bound}`} />
      <Compare id="hours-title" title="Inference hours per million requests like this" allLabel={big}
        headline={dH == null ? null : hours(dH)}
        caption={dH == null ? "" : `inference hours ${word(dH, "saved", "extra")} per million requests like ${these}${pct(dH, hBig ?? 0)}`}
        same="About the same inference hours on both paths"
        routed={h == null ? null : hours(h)} all={hBig == null ? null : hours(hBig)}
        note={h == null ? "Run an image to compare." : `Inference time per request times 1 million, on the one ${info.gpu || "GPU"} serving D3 and all three Qwen models. ${bound}`} />
    </>
  );
}

/** Where the Router sent the requests in the comparison: how many each Qwen handled (rejections included, since the
 * small model writes their message). Without the Router all of them go to the large model. */
function Routing({ tally, big }: { tally: Tally | null; big: string }) {
  const items = tally?.items ?? [];
  if (!items.length) return null;
  const count = (m: string) => items.filter((x) => x.model === m).length;
  const rejected = items.filter((x) => x.route === "reject").length;
  const parts = FLEET.map(([m, name]) => {
    const c = count(m) - (m === "qwen-small" ? rejected : 0);
    return `${c} read by ${name}`;
  });
  return (
    <section className={styles.gpu} aria-labelledby="route-title">
      <h3 id="route-title" className={styles.h3}>Where the Router sent {tally?.mode === "image" ? "this request" : "these requests"}</h3>
      <dl className={styles.compare}>
        {FLEET.map(([m, name, tone]) => (
          <div key={m} className={styles.row} data-model={tone}>
            <dt>{name}</dt>
            <dd><span className={styles.sec}>{count(m)}</span></dd>
            <Bar value={count(m)} max={items.length} tone={tone === "large" ? "muted" : "accent"} />
          </div>
        ))}
      </dl>
      <p className={styles.note}>
        {`${parts.join(", ")}, ${rejected} rejected with a ${label("qwen-small")} retake message. Without the Router, all ${items.length} go to ${big}.`}
      </p>
    </section>
  );
}

function Comparison({ tally, info, badShare }: { tally: Tally | null; info: CompareInfo; badShare: number | null }) {
  const big = info.large_label;
  const counted = (tally?.items ?? []).filter((x) => x.all_large_ms != null);
  const pending = (tally?.items.length ?? 0) - counted.length;
  const routed = sum(counted, (x) => x.routed_ms) / 1000;
  const all = sum(counted, (x) => x.all_large_ms ?? 0) / 1000;
  // Signed: an image the large model reads anyway costs a little more routed (D3 runs first), and the page says so.
  const diffPct = all > 0 ? Math.round(((all - routed) / all) * 100) : 0;
  const { heading, note } = describe(tally, routed * 1000, all * 1000, pending, big, badShare);
  const empty = counted.length === 0;
  const target = tally?.mode === "image" ? "this image" : "the same images";
  return (
    <>
      {info.warning && <p className={styles.warning} role="status">{info.warning}</p>}
      <h2 className={styles.heading}>{heading}</h2>
      <Compare id="time-title" title="Inference time" allLabel={big}
        headline={empty ? null : { value: diffPct, suffix: "%", decimals: 0 }}
        caption={`${diffPct < 0 ? "more" : "less"} inference time than sending ${target} straight to ${big}`}
        same={`About the same inference time as sending ${target} straight to ${big}`}
        routed={empty ? null : { value: routed, decimals: 1, suffix: "\u00a0s" }} all={empty ? null : { value: all, decimals: 1, suffix: "\u00a0s" }}
        note={note} />
      <Routing tally={tally} big={big} />
      <Tokens tally={tally} big={big} />
      <Costs tally={tally} info={info} />
    </>
  );
}

export function Stats({ stats, run, tally, compare, badShare }: {
  stats: StatsT | null; run: Run | null; tally?: Tally | null; compare?: CompareInfo | null; badShare?: number | null;
}) {
  const s = stats;
  const problems = Object.entries(s?.by_problem ?? {}).filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1]);
  const maxProblem = Math.max(1, ...problems.map(([, v]) => v));
  const multi = problems.reduce((a, [, v]) => a + v, 0) > (s?.rejected ?? 0);
  return (
    <div className={styles.root}>
      <ModelStats run={run} />
      {compare?.enabled && <Comparison tally={tally ?? null} info={compare} badShare={badShare ?? null} />}

      <section aria-labelledby="problems-title" className={styles.problems}>
        <h2 id="problems-title" className={styles.h3}>Your uploads this session</h2>
        <dl className={styles.counts} aria-label="Totals">
          {([["Uploads", s?.uploads], ["Extracted", s?.extracted], ["Review", s?.needs_review], ["Rejected", s?.rejected]] as const).map(([label, v], i) => (
            <div key={label} className={styles.count} data-kind={i}>
              <dd className="num">{v ?? 0}</dd>
              <dt>{label}</dt>
            </div>
          ))}
        </dl>
        <h3 className={styles.h3}>Rejections by problem</h3>
        {multi && <p className={styles.note}>One rejection can count under more than one problem.</p>}
        {problems.length === 0 ? <p className="muted">None yet</p> : (
          <ul className={styles.problemList}>
            {problems.map(([k, v]) => (
              <li key={k}>
                <span>{problemLabel(k)}</span>
                <Bar value={v} max={maxProblem} tone="muted" />
                <span className="num">{v}</span>
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}
