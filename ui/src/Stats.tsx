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
export const FLEET: [string, string, "small" | "medium" | "large"][] = [
  ["qwen-small", "Qwen3.5-4B", "small"], ["qwen-medium", "Qwen3.5-9B", "medium"], ["qwen-large", "Qwen3.8-27B", "large"],
];
const sum = <T,>(xs: T[], f: (x: T) => number) => xs.reduce((a, x) => a + f(x), 0);
const fmt = (v: number, d: number) => v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });

/** Routed with D3 against everything on the large model, as one compact table: time, tokens, dollars and GPU hours per
 * million requests, the saving in each row, and where the Router sent the requests. The method sits in a tooltip. */
function Comparison({ tally, info }: { tally: Tally | null; info: CompareInfo }) {
  const big = info.large_label;
  const items = tally?.items ?? [];
  const counted = items.filter((x) => x.all_large_ms != null);
  const pending = items.length - counted.length;
  const n = counted.length;
  const rate = info.gpu_price?.usd_per_hour ?? null;
  const ms = sum(counted, (x) => x.routed_ms), msBig = sum(counted, (x) => x.all_large_ms ?? 0);
  const tok = sum(counted, (x) => (x.routed_tokens ?? 0) - (x.d3_tokens ?? 0)), tokBig = sum(counted, (x) => x.all_large_tokens ?? 0);
  const h = n ? ms / n / 3600 * 1000 : 0, hBig = n ? msBig / n / 3600 * 1000 : 0;  // GPU hours per million requests
  type Row = { k: string; routed: string; all: string; a: number; b: number };
  const rows: Row[] = [
    { k: "Inference time", routed: `${fmt(ms / 1000, 1)} s`, all: `${fmt(msBig / 1000, 1)} s`, a: ms, b: msBig },
    { k: "Qwen tokens (in + out)", routed: fmt(tok, 0), all: fmt(tokBig, 0), a: tok, b: tokBig },
    ...(rate != null ? [{ k: "$ / 1M requests", routed: `$${fmt(h * rate, 0)}`, all: `$${fmt(hBig * rate, 0)}`, a: h, b: hBig }] : []),
    { k: "GPU-h / 1M requests", routed: fmt(h, 0), all: fmt(hBig, 0), a: h, b: hBig },
  ];
  const timeSaved = msBig > 0 ? Math.round((1 - ms / msBig) * 100) : 0;
  const count = (m: string) => items.filter((x) => x.model === m).length;
  const rejected = items.filter((x) => x.route === "reject").length;
  const scope = tally?.mode === "playall" ? `${items.length} of ${tally.total ?? items.length} images` : "this image";
  const how = `Routed = D3 + the Qwen the Router picked; ${big} = its measured time and tokens on the same image, `
    + `one request at a time on ${info.gpu || "this GPU"}${rate != null ? `, at $${fmt(rate, 2)}/GPU-h` : ""}. `
    + "Tokens: the Qwen models' prompt + completion (D3 writes none). A busy server batches requests, so real costs are lower.";
  return (
    <section className={styles.gpu} aria-labelledby="cmp-title">
      {info.warning && <p className={styles.warning} role="status">{info.warning}</p>}
      <div className={styles.cmpHead}>
        <h2 id="cmp-title" className={styles.h3} title={how}>Routed vs all on {big}</h2>
        <span className={styles.scope}>{scope}{pending ? `, ${pending} timing` : ""}</span>
      </div>
      {n === 0 ? <p className={styles.note}>{items.length ? `Timing ${big} on this image...` : "Run an image or Play all to compare."}</p> : (
        <>
          <div className={styles.hero}>
            <AnimatedCounter value={Math.abs(timeSaved)} suffix="%" decimals={0} />
            <span>{timeSaved >= 0 ? "less" : "more"} inference time</span>
          </div>
          <table className={styles.cmp}>
            <thead><tr><th /><th>Routed</th><th>All {big.replace("Qwen", "")}</th><th>Saved</th></tr></thead>
            <tbody>
              {rows.map((r) => {
                const p = r.b > 0 ? Math.round((1 - r.a / r.b) * 100) : 0;
                return (
                  <tr key={r.k}>
                    <th scope="row">{r.k}</th>
                    <td className={styles.routedCell}>{r.routed}</td>
                    <td>{r.all}</td>
                    <td data-sign={p > 0 ? "pos" : p < 0 ? "neg" : "zero"}>{p > 0 ? `\u2212${p}%` : p < 0 ? `+${-p}%` : "0%"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </>
      )}
      {items.length > 0 && (
        <div className={styles.mix} aria-label="Where the Router sent the requests">
          {FLEET.map(([m, name, tone]) => (
            <span key={m} className={styles.mixItem} data-tone={tone}>
              <b>{count(m)}</b> {name.replace("Qwen", "")}{m === "qwen-small" && rejected ? <i> ({rejected} retake)</i> : null}
            </span>
          ))}
        </div>
      )}
    </section>
  );
}

export function Stats({ stats, run, tally, compare }: {
  stats: StatsT | null; run: Run | null; tally?: Tally | null; compare?: CompareInfo | null; badShare?: number | null;
}) {
  const s = stats;
  const problems = Object.entries(s?.by_problem ?? {}).filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1]);
  const maxProblem = Math.max(1, ...problems.map(([, v]) => v));
  const multi = problems.reduce((a, [, v]) => a + v, 0) > (s?.rejected ?? 0);
  return (
    <div className={styles.root}>
      <ModelStats run={run} />
      {compare?.enabled && <Comparison tally={tally ?? null} info={compare} />}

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
