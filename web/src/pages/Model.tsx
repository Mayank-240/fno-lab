import { ReactNode, useEffect, useMemo, useState } from "react";
import { Chart, Legend, lineOption, OptionFn } from "../components/Chart";
import { Empty, ErrorBox, Loading, Metric, Skeleton } from "../components/ui";
import { fdate, inr, num, pct, signClass } from "../lib";
import "./model.css";

// ------------------------------------------------------------------ payload types (fnolab/ml/suggest.py, routes_ml.py)
type Status = "candidate" | "loses_less" | "no_evidence";
type Oos = {
  days: number; taken: number; take_all_total: number; filtered_total: number; uplift: number; uplift_ci90: [number, number] | null;
  permutation_p: number | null; auc: number | null; folds_positive: number; folds: number;
  take_all_sharpe_annual: number | null; filtered_sharpe_annual: number | null; deflated_sharpe: number | null;
};
type History = {
  days: number; net_pnl: number; net_pnl_today_costs: number; sharpe_annual: number | null; hit_rate: number | null;
  worst_day: number | null; max_drawdown: number | null; costs: number | null; gross: number | null;
};
type Item = {
  key: string; label: string; describe: string; family: string; defined_risk: boolean; status: Status; status_text: string;
  verdict: string; verdict_reasons: string[]; reading: "take" | "skip" | "none"; prob: number | null; threshold: number | null;
  kind?: "model" | "rule"; hindsight?: boolean; rule_reading?: { reading: string; forecast: number; implied: number; ratio: number | null; median: number | null } | null;
  oos: Oos; history: History;
};
type Vol = {
  scores: { days: number; r2_log_vs_random_walk: number | null; r2_log_vs_mean_22d: number | null };
  oos_days: number;
  next: { forecast: number | null; after_session: string; last_realised: number | null; unit: string } | null;
};
type Suggestions = {
  ready: boolean; why?: string; for_session: string; for_session_note?: string; data_through: string; headline: string; readable: boolean; missing_inputs: string[];
  items: Item[]; volatility: Vol | null; trials: { total: number; by_family: Record<string, number> }; trained_at: string;
  slice: { start: string; end: string }; holdout_from: string; feature_labels: Record<string, string>; sessions_newer_than_features: number;
  caveats: string[];
};
type TrialRow = { id: number; logged_at: string; kind: string; family: string; name: string; start: string; end: string; sharpe_daily: number | null; verdict: string | null };
type Feature = { key: string; label: string; known: "prev_close" | "entry"; describe: string; used: boolean };
type Overview = {
  underlying: string; entry_time: string;
  slices: { development: [string, string]; model: [string, string]; holdout_from: string };
  quality: { sessions: number; usable: number; excluded: { date: string; reason: string }[]; since_holdout: { sessions: number; usable: number } };
  trials: { total: number; by_family: Record<string, number>; rows: TrialRow[] };
  features: Feature[]; templates: { key: string; label: string }[]; trained: boolean;
};
type Fold = { fold: number; start: string; end: string; days: number; taken: number; take_all_total: number; filtered_total: number; uplift: number };
type Calib = { lo: number; hi: number; days: number; mean_score: number; hit_rate: number; mean_pnl: number };
type Detail = {
  key: string; label: string; status: Status;
  history: Record<string, number | null>;
  evaluation: {
    days: number; days_taken: number; verdict: string; verdict_reasons: string[];
    take_all: { total: number }; filtered: { total: number };
    permutation: { p: number; null_mean_uplift: number } | null; uplift: number; uplift_vs_null: number | null;
    folds: Fold[]; calibration: Calib[]; predictions: { date: string; pnl: number | null; taken: boolean }[];
    model: { coef_per_sd: Record<string, number> } | null;
  };
  deflated_filtered: { dsr: number | null; trials: number } | null;
  feature_labels: Record<string, string>;
};

// ------------------------------------------------------------------ fetching that keeps the status code
// lib's useFetch keeps only the message; a 409 here means "not built / not trained yet", which is shown as a notice, not an error.
type Got<T> = { data?: T; error?: string; status?: number; loading: boolean };
function useApi<T>(path: string | null): Got<T> {
  const [s, setS] = useState<Got<T>>({ loading: !!path });
  useEffect(() => {
    if (!path) { setS({ loading: false }); return; }
    let live = true;
    setS({ loading: true });
    fetch(`/api${path}`).then(async (r) => {
      if (r.status === 401) { window.location.assign("/login"); return; }
      if (r.ok) { const data = await r.json(); if (live) setS({ data, loading: false, status: r.status }); return; }
      let msg = `${r.status} ${r.statusText}`;
      try { const j = await r.json(); if (j?.detail) msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch { /* not json */ }
      if (live) setS({ error: msg, status: r.status, loading: false });
    }, (e) => live && setS({ error: String(e?.message ?? e), loading: false }));
    return () => { live = false; };
  }, [path]);
  return s;
}

// ------------------------------------------------------------------ formatting
const fin = (x: unknown): x is number => typeof x === "number" && Number.isFinite(x);
/** ₹ with an explicit plus for gains. */
const sinr = (x: unknown) => (fin(x) && x > 0 ? "+" : "") + inr(x);
/** A 0–1 probability as a percentage; very small or very large ones are not printed as 0.0% or 100.0%. */
function prob(x: unknown, d = 1): string {
  if (!fin(x)) return "–";
  if (x < 0.001) return "under 0.1%";
  if (x > 0.999) return "over 99.9%";
  return pct(x * 100, d);
}
const Money = ({ x }: { x: unknown }) => <span className={signClass(x)}>{sinr(x)}</span>;

const STATUS: Record<Status, { word: string; cls: string }> = {
  candidate: { word: "Candidate", cls: "good" },
  loses_less: { word: "Loses less", cls: "watch" },
  no_evidence: { word: "No evidence", cls: "info" },
};
const FAMILY: Record<string, string> = {
  short_premium: "Short premium", long_premium: "Long premium", put_credit_spread: "Put credit spread", vol_forecast: "Volatility forecast",
};
const famName = (f: string) => FAMILY[f] ?? f.replace(/_/g, " ");
/** The filter's own verdict, in words that cannot be mistaken for the template's status. */
const VERDICT: Record<string, string> = {
  supported: "Filter passed its own checks",
  weak: "Filter weak",
  "no evidence": "Filter: no evidence",
};
const DSR_BAR = 0.95; // fnolab/ml/suggest.py

const StatusPill = ({ s }: { s: Status }) => <span className={`badge ml-pill ${STATUS[s].cls}`}><i />{STATUS[s].word}</span>;

// ------------------------------------------------------------------ one template
function Evidence({ it }: { it: Item }) {
  const o = it.oos;
  const ci = o.uplift_ci90;
  return (
    <dl className="ml-ev">
      <div><dt>Out-of-sample days</dt><dd>{num(o.days, 0)}<span className="small">filter took {num(o.taken, 0)}</span></dd></div>
      <div><dt>Total, taking every day</dt><dd><Money x={o.take_all_total} /></dd></div>
      <div><dt>Total, only the filter's days</dt><dd><Money x={o.filtered_total} /></dd></div>
      <div><dt>Difference made by the filter</dt>
        <dd>{sinr(o.uplift)}{ci && <span className="small">90% range {sinr(ci[0])} to {sinr(ci[1])}</span>}</dd></div>
      <div><dt>Chance a random skip of the same number of days does as well</dt><dd>{prob(o.permutation_p)}</dd></div>
      <div><dt>Periods where the filter helped</dt><dd>{num(o.folds_positive, 0)} of {num(o.folds, 0)}</dd></div>
      <div><dt>Sharpe ratio, annualised, filter's days</dt>
        <dd>{num(o.filtered_sharpe_annual, 2)}<span className="small">every day: {num(o.take_all_sharpe_annual, 2)}</span></dd></div>
      <div><dt>Deflated Sharpe, as a probability</dt><dd>{prob(o.deflated_sharpe)}<span className="small">needs {pct(DSR_BAR * 100, 0)}</span></dd></div>
    </dl>
  );
}

function Reading({ it, forSession }: { it: Item; forSession: string }) {
  const when = fdate(forSession);
  if (it.kind === "rule") {
    const r = it.rule_reading;
    if (!r || r.reading === "none" || !fin(r.ratio) || !fin(r.median)) return <div className="ml-reading">No reading for {when}: the rule's inputs are missing.</div>;
    return (
      <div className={`ml-reading${it.status === "candidate" ? " strong" : ""}`}>
        Rule reading for {when}: <b>{r.reading}</b>{" "}
        (<span className="num">forecast volatility {num(r.forecast, 1)}% is {num(r.ratio, 2)} of India VIX {num(r.implied, 1)}; the past year's middle value is {num(r.median, 2)}</span>).
        {it.status !== "candidate" && <>{" "}This rule <b>failed its test</b>, so the reading is shown for completeness only and is not a reason to trade.</>}
      </div>
    );
  }
  if (it.reading === "none" || !fin(it.prob) || !fin(it.threshold)) {
    return <div className="ml-reading">No reading for {when}: too many of the model's inputs are missing.</div>;
  }
  const vs = <span className="num">{prob(it.prob)} against the usual {prob(it.threshold)}</span>;
  if (it.status === "candidate") {
    return (
      <div className="ml-reading strong">
        Filter reading for <b>{when}</b>: <span className="word">{it.reading}</span>
        <div className="small">Chance of a winning day by the model {vs} share of winning days. A backtest result, not advice: forward-test it on paper first.</div>
      </div>
    );
  }
  return (
    <div className="ml-reading">
      Filter reading for {when}: <b>{it.reading}</b> ({vs} share of winning days).
      {" "}This filter has <b>no demonstrated value</b>, so the reading is shown for completeness only and is not a reason to trade.
    </div>
  );
}

function TemplateRow({ it, rank, forSession }: { it: Item; rank: number; forSession: string }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="ml-item">
      <div className="ml-item-head">
        <span className="ml-rank">{rank}.</span>
        <span className="ml-name">{it.label}</span>
        {it.hindsight && <span className="badge" title="Chosen after seeing the opposite rule fail">Hindsight idea</span>}
        <StatusPill s={it.status} />
        {it.defined_risk && <span className="ml-tag" title="The most it can lose is capped by the bought options">Defined risk</span>}
      </div>
      <p className="ml-describe">{it.describe}</p>
      <p className="ml-status">{it.status_text}</p>
      <Evidence it={it} />
      <Reading it={it} forSession={forSession} />
      <button className="btn ghost ml-toggle" aria-expanded={open} aria-controls={`ml-detail-${it.key}`} onClick={() => setOpen(!open)}>
        <span className="chev" aria-hidden>›</span><span className="txt">{open ? "Hide the evidence" : "Show the evidence: day by day, by period, the model's inputs"}</span>
      </button>
      {open && <div id={`ml-detail-${it.key}`}><TemplateDetail it={it} /></div>}
    </div>
  );
}

function TemplateDetail({ it }: { it: Item }) {
  const d = useApi<Detail>(`/ml/template/${encodeURIComponent(it.key)}`);
  const ev = d.data?.evaluation;
  const rows = useMemo(() => {
    let all = 0, filt = 0;
    return (ev?.predictions ?? []).map((p) => {
      const x = fin(p.pnl) ? p.pnl : 0;
      all += x;
      if (p.taken) filt += x;
      return { date: p.date, all, filt };
    });
  }, [ev]);
  const chart = useMemo<OptionFn | null>(() => rows.length
    ? lineOption(rows, "date", [{ key: "filt", name: "Only the filter's days", slot: 1 }, { key: "all", name: "Every day", slot: 2 }], { zero: true, yFmt: (v) => inr(v) })
    : null, [rows]);

  if (d.loading) return <div className="ml-detail"><Loading what="Loading the evidence" shape="chart" /></div>;
  if (d.error) return <div className="ml-detail">{d.status === 409 ? <Empty icon="flask" title="Not available yet">{d.error}</Empty> : <ErrorBox error={d.error} />}</div>;
  if (!d.data || !ev) return null;
  const labels = d.data.feature_labels ?? {};
  const coefs = Object.entries(ev.model?.coef_per_sd ?? {}).filter(([, v]) => fin(v)).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  const cmax = Math.max(1e-9, ...coefs.map(([, v]) => Math.abs(v)));
  const dsr = d.data.deflated_filtered?.dsr;
  const filtOk = ev.filtered.total > 0;
  const dsrOk = fin(dsr) && dsr >= DSR_BAR;
  const verdictOk = ev.verdict === "supported";
  const h = d.data.history ?? {};
  const first = ev.predictions[0]?.date, last = ev.predictions[ev.predictions.length - 1]?.date;

  return (
    <div className="ml-detail appear">
      <section>
        <h3>Why it is {it.status === "candidate" ? "a candidate" : "not a candidate"}</h3>
        <ul className="ml-checks">
          <li>
            <span className={`badge ${verdictOk ? "good" : "info"}`}><i />{verdictOk ? "Passed" : "Not passed"}</span>
            <div>The filter beat skipping days at random: chance below 5%, 90% range above zero, helped in at least two-thirds of the periods.
              {ev.verdict_reasons.length > 0 && <ul>{ev.verdict_reasons.map((r) => <li key={r}>{r}</li>)}</ul>}
            </div>
          </li>
          <li>
            <span className={`badge ${filtOk ? "good" : "info"}`}><i />{filtOk ? "Passed" : "Not passed"}</span>
            <div>Taking only the filter's days made money after costs: <Money x={ev.filtered.total} /> over {num(ev.days, 0)} out-of-sample days.</div>
          </li>
          <li>
            <span className={`badge ${dsrOk ? "good" : "info"}`}><i />{dsrOk ? "Passed" : "Not passed"}</span>
            <div>Deflated Sharpe of at least {pct(DSR_BAR * 100, 0)}: it is {prob(dsr)}{d.data.deflated_filtered?.trials ? `, allowing for ${num(d.data.deflated_filtered.trials, 0)} trials` : ""}.</div>
          </li>
        </ul>
        {ev.permutation && fin(ev.permutation.null_mean_uplift) && (
          <p className="ml-note">
            Skipping the same number of days at random would have changed the total by {sinr(ev.permutation.null_mean_uplift)} on average;
            the filter's difference was {sinr(ev.uplift)}, so its own contribution beyond chance skipping was {sinr(ev.uplift_vs_null)}.
          </p>
        )}
      </section>

      <section>
        <h3>Running total, out of sample</h3>
        <Legend items={[{ name: "Only the filter's days", slot: 1 }, { name: "Every day", slot: 2 }]} />
        {chart && <Chart option={chart} height={260} label={`Cumulative profit and loss of ${it.label} from ${fdate(first)} to ${fdate(last)}, taking every day against taking only the filter's days`} />}
        <p className="ml-note">{fdate(first)} to {fdate(last)}, after costs, one lot as sized on each day. Each period's model was fitted only on days before it.</p>
      </section>

      <section>
        <h3>By period</h3>
        <div className="table-wrap">
          <table>
            <thead><tr>
              <th>From</th><th>To</th><th className="r">Days</th><th className="r">Taken</th>
              <th className="r">Every day</th><th className="r">Filter's days</th><th className="r">Difference</th>
            </tr></thead>
            <tbody>
              {ev.folds.map((f) => (
                <tr key={f.fold}>
                  <td>{fdate(f.start)}</td><td>{fdate(f.end)}</td>
                  <td className="r">{num(f.days, 0)}</td><td className="r">{num(f.taken, 0)}</td>
                  <td className="r"><Money x={f.take_all_total} /></td><td className="r"><Money x={f.filtered_total} /></td>
                  <td className="r">{sinr(f.uplift)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section>
        <h3>What moved the model</h3>
        <p className="ml-note" style={{ marginTop: 0, marginBottom: 8 }}>
          Weight per one standard deviation of each input, from the model fitted on all the development days. Positive means higher values made the model more
          willing to take the trade; negative, less willing. Weights describe the fit, not cause and effect.
        </p>
        {coefs.length ? (
          <div className="ml-coefs" role="list">
            {coefs.map(([k, v]) => (
              <div className="ml-coef" role="listitem" key={k} aria-label={`${labels[k] ?? k}: ${num(v, 2)}`}>
                <span className="lbl" title={labels[k] ?? k}>{labels[k] ?? k}</span>
                <span className="track" aria-hidden><span className={`bar ${v >= 0 ? "pos" : "neg"}`} style={{ width: `${(Math.abs(v) / cmax) * 50}%` }} /></span>
                <span className="val">{v > 0 ? "+" : ""}{num(v, 2)}</span>
              </div>
            ))}
          </div>
        ) : <div className="muted">This is a fixed rule written down in advance, not a fitted model, so it has no weights.</div>}
      </section>

      {ev.calibration?.length > 0 && (
        <section>
          <h3>Did higher scores mean better days?</h3>
          <div className="table-wrap">
            <table>
              <thead><tr>
                <th className="r">Model's score</th><th className="r">Days</th><th className="r">Average score</th><th className="r">Winning days</th><th className="r">Average day</th>
              </tr></thead>
              <tbody>
                {ev.calibration.map((c, i) => (
                  <tr key={i}>
                    <td className="r">{pct(c.lo * 100, 0)} to {pct(c.hi * 100, 0)}</td><td className="r">{num(c.days, 0)}</td>
                    <td className="r">{pct(c.mean_score * 100, 1)}</td><td className="r">{pct(c.hit_rate * 100, 1)}</td>
                    <td className="r"><Money x={c.mean_pnl} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="ml-note">Out-of-sample days in ten equal groups by the model's score. A useful score would show winning days and the average day rising down the table.</p>
        </section>
      )}

      <section>
        <h3>The template on its own, every day</h3>
        <dl className="ml-ev">
          <div><dt>Days traded</dt><dd>{num(h.days, 0)}</dd></div>
          <div><dt>Net result, charges of the day</dt><dd><Money x={h.net_pnl} /></dd></div>
          <div><dt>Net result at today's costs</dt><dd><Money x={h.net_pnl_today_costs} /></dd></div>
          <div><dt>Before costs</dt><dd><Money x={h.gross} /></dd></div>
          <div><dt>Costs paid</dt><dd>{inr(h.costs)}</dd></div>
          <div><dt>Sharpe ratio, annualised</dt><dd>{num(h.sharpe_annual, 2)}</dd></div>
          <div><dt>Winning days</dt><dd>{fin(h.hit_rate) ? pct(h.hit_rate * 100, 1) : "–"}</dd></div>
          <div><dt>Worst day</dt><dd><Money x={h.worst_day} /></dd></div>
          <div><dt>Deepest fall from a peak</dt><dd><Money x={h.max_drawdown} /></dd></div>
        </dl>
        <p className="ml-note">Every development day the template could be traded, 2018 to 2025, with no filter.</p>
      </section>
    </div>
  );
}

// ------------------------------------------------------------------ volatility forecast
function VolCard({ v, forSession }: { v: Vol; forSession: string }) {
  const n = v.next;
  const better = (x: number | null) => (fin(x) ? `${pct(x * 100, 0)} better` : "–");
  return (
    <div className="card ml-vol">
      <div className="card-head"><h2>Volatility forecast</h2><span className="hint">NIFTY realised volatility, annualised</span></div>
      <div className="metrics">
        <Metric label="Forecast" value={fin(n?.forecast) ? pct(n!.forecast, 1) : "–"} sub={`for ${fdate(forSession)}`} />
        <Metric label="Last session" value={fin(n?.last_realised) ? pct(n!.last_realised, 1) : "–"} sub={`realised on ${fdate(n?.after_session)}`} />
        <Metric label="Versus “yesterday repeats”" value={better(v.scores.r2_log_vs_random_walk)} sub="smaller squared error" />
        <Metric label="Versus 22-session average" value={better(v.scores.r2_log_vs_mean_22d)} sub="smaller squared error" />
      </div>
      <p className="muted small" style={{ margin: 0 }}>
        Scored out of sample on {num(v.scores.days, 0)} days: the forecast's squared error (on a log scale) was {better(v.scores.r2_log_vs_random_walk).replace(" better", "")} smaller
        than assuming yesterday's volatility repeats, and {better(v.scores.r2_log_vs_mean_22d).replace(" better", "")} smaller than assuming the last 22 sessions' average.
        It forecasts how much the index will move, not which way, and is not used by the take/skip filters above.
      </p>
    </div>
  );
}

// ------------------------------------------------------------------ how it is kept honest
function Honest({ o, caveats }: { o: Overview | undefined; caveats: string[] }) {
  const names = useMemo(() => Object.fromEntries((o?.templates ?? []).map((t) => [t.key, t.label])), [o]);
  const trialName = (r: TrialRow) => {
    const m = r.name.match(/^(\w+) take\/skip filter$/);
    if (m && names[m[1]]) return `${names[m[1]]}: take/skip filter`;
    return names[r.name] ?? r.name;
  };
  return (
    <div className="card ml-honest">
      <h2>How this is kept honest</h2>
      {!o ? <Skeleton rows={4} /> : (
        <>
          <div className="kv">
            <div><span>Trials logged</span><b>{num(o.trials.total, 0)}</b></div>
            <div><span>Locked away from</span><b>{fdate(o.slices.holdout_from)}</b></div>
            <div><span>Usable sessions, {o.slices.development[0].slice(0, 4)} to {o.slices.development[1].slice(0, 4)}</span><b>{num(o.quality.usable, 0)} of {num(o.quality.sessions, 0)}</b></div>
            <div><span>Model trained on</span><b>{fdate(o.slices.model[0])} to {fdate(o.slices.model[1])}</b></div>
          </div>

          <div className="ml-sub">
            <h3>Every trial counts</h3>
            <p className="muted">Each template backtested and each model fitted is logged as a trial, including the ones that failed. The more things are tried, the
              more likely one looks good by luck; the deflated Sharpe ratio is marked down for that.</p>
            <div className="ml-families">
              {Object.entries(o.trials.by_family).map(([f, n]) => <span key={f}>{famName(f)}: <b>{num(n, 0)}</b></span>)}
            </div>
            <details className="sig-details">
              <summary><b>The trial log</b> <span className="muted">({num(o.trials.rows.length, 0)} rows)</span></summary>
              <div className="table-wrap">
                <table className="ml-wide">
                  <thead><tr><th className="r">#</th><th>What</th><th>Kind</th><th>Family</th><th>Data</th><th className="r">Daily Sharpe</th><th>Filter verdict</th></tr></thead>
                  <tbody>
                    {o.trials.rows.map((r) => (
                      <tr key={r.id}>
                        <td className="r">{r.id}</td>
                        <td className="wrap">{trialName(r)}</td>
                        <td>{r.kind === "template" ? "Template" : r.kind === "model" ? "Model" : r.kind}</td>
                        <td>{famName(r.family)}</td>
                        <td>{fdate(r.start)} to {fdate(r.end)}</td>
                        <td className="r">{num(r.sharpe_daily, 3)}</td>
                        <td>{r.verdict ? (VERDICT[r.verdict] ?? r.verdict) : "–"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="ml-note">“Filter passed its own checks” is the filter's verdict against random skipping; the template's status above also asks for a profit after costs and a high enough deflated Sharpe.</p>
            </details>
          </div>

          <div className="ml-sub">
            <h3>The locked-away year</h3>
            <p className="muted">Sessions from {fdate(o.slices.holdout_from)} on ({num(o.quality.since_holdout.sessions, 0)} so far, {num(o.quality.since_holdout.usable, 0)} usable) are not used for
              fitting, choosing or scoring anything here. They are kept for one final check of one finalist, if a candidate ever appears.</p>
          </div>

          <div className="ml-sub">
            <h3>Sessions left out</h3>
            {o.quality.excluded.length ? (
              <ul className="ml-excluded">{o.quality.excluded.map((x) => <li key={x.date}><span className="num">{fdate(x.date)}</span>: {x.reason}</li>)}</ul>
            ) : <p className="muted">None.</p>}
          </div>

          <div className="ml-sub">
            <h3>The inputs</h3>
            <p className="muted">Inputs known at entry that come from the market (the opening gap, the first five minutes, the straddle's price) are not used, because the app has no live
              feed to read them at 09:20. The calendar ones, days to expiry and whether it is expiry day, are known in advance and are used.</p>
            <div className="table-wrap">
              <table className="ml-wide">
                <thead><tr><th>Input</th><th>Known</th><th>Used</th><th>What it is</th></tr></thead>
                <tbody>
                  {o.features.map((f) => (
                    <tr key={f.key}>
                      <td>{f.label}</td>
                      <td>{f.known === "prev_close" ? "Previous close" : f.known === "entry" ? "At entry" : f.known}</td>
                      <td>{f.used ? "Yes" : <span className="muted">No</span>}</td>
                      <td className="wrap muted small">{f.describe}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
      {caveats.length > 0 && (
        <div className="ml-sub">
          <h3>Caveats</h3>
          <ul className="sig-caveats">{caveats.map((c) => <li key={c}>{c}</li>)}</ul>
        </div>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ second round (fnolab/ml/holds.py, replicate.py, paper.py, rescore.py, volfc.py)
type Window = { days: number; net: number; sharpe_annual: number | null; worst_day: number | null; max_drawdown: number | null };
type Hold = {
  label: string; describe: string; family: string; defined_risk: boolean; candidate: boolean;
  headline: Window; early: Window; march_2020: { net: number; worst_day: number | null } | null;
  net_at_double_costs: number | null; deflated: { dsr: number | null; trials: number } | null;
  positions: number; win_rate: number | null; worst_position: number | null; by_year: Record<string, number>;
  equity: { date: string; pnl: number | null }[];
};
type Holds = { entries: Record<string, Hold>; window: { start: string; end: string; headline_start: string }; trials: number };
type ReplEntry = { days: number; net: number; sharpe_annual: number | null; worst_day: number | null; costs: number | null; warnings: string[] };
type Replication = { underlying: string; start: string; end: string; entries: Record<string, ReplEntry> };
type PaperFlag = "too_early" | "within_range" | "below_range";
type PaperEntry = { label: string; sessions: number; net: number; flag: PaperFlag; expected: { p5: number | null; p50: number | null; p95: number | null } | null; unusable_sessions: number };
type Paper = { start: string; updated_at: string; sessions: number; min_sessions: number; entries: Record<string, PaperEntry> };
type CostBlock = {
  days: number; gross_before_slippage: number; charges: number; slippage: number;
  net_flat: Record<string, number>; breakeven_slippage_pct: number | null; loses_at_zero_slippage: boolean;
};
type MarginBlock = { days: number; infeasible_share_stored: number | null; infeasible_share_without_addon: number | null; median_margin: number | null; max_margin: number | null };
type RescoreTemplate = {
  label: string; family: string; costs: Record<string, CostBlock>; margin?: Record<string, MarginBlock | string | unknown>;
  early?: { worst_days: { d: string; pnl: number; points_per_unit: number; lot: number }[] };
};
type Pctl = { p1: number; p5: number; p50: number; p95: number; mean?: number; prob_loss?: number };
type Crash = { ref_lot: number; reps: number; crash_prob: number; crash_days: { d: string }[]; without: { annual_pnl: Pctl; max_drawdown: Pctl }; with: { annual_pnl: Pctl; max_drawdown: Pctl } };
type RsEntry = { days: number; net: number; sharpe_annual: number | null; hindsight: boolean };
type Rescore = {
  constants: { FLAT_SLIP_PCT: number; MARGIN_CAP: number; GATE_MAX_INFEASIBLE: number; CRASH_PROB: number; CRASH_DAYS: number; OOS_START: string };
  oos: [string, string]; slice: [string, string];
  templates: Record<string, RescoreTemplate>; crash: Record<string, Crash>; entries: Record<string, RsEntry>;
  familywise: { n_days: number; spa: { p_consistent: number }; stepm: Record<string, { significant: string[] }> } | null;
  deflated: { n_variants: Record<string, number>; top: Record<string, { sharpe_annual: number; dsr: Record<string, number> }> } | null;
  gate: { intraday_strangle_survives: boolean; oos_net_at_2x: number; fails_cost: boolean; fails_margin: boolean; infeasible_share: number; infeasible_share_oos_info: number | null };
  findings: string[];
};
type VolCand = { label: string; pct_vs_H0_qlike: number; pct_vs_H0_mse_log: number; dm_qlike: { p: number }; dm_mse_log: { p: number }; in_mcs: boolean };
type VolModels = {
  window: { start: string; end: string; days: number }; candidates: Record<string, VolCand>;
  mcs: { included: string[]; alpha: number }; best: { name: string; upgrade_established: boolean };
};
type Calibration = { ready: boolean; days?: number; needed?: number; verdict: string; assumed_pct?: number; breakeven_pct?: number | null;
  measured_pct?: number; stress_pct?: number; net_at_measured?: number; net_at_stress?: number; net_at_assumed?: number };
type Research = { holds: Holds | null; replication: Replication | null; paper: Paper | null; rescore: Rescore | null; volatility_models: VolModels | null; calibration?: Calibration | null };

function CalibrationPart({ c }: { c: Calibration }) {
  if (!c.ready) {
    return (
      <p className="ml-note">
        No reading yet: {num(c.days ?? 0, 0)} of {num(c.needed ?? 10, 0)} recorded days. The short strangle made money at the {num(c.assumed_pct ?? 0.5, 1)}% slippage
        per side the backtest assumed and breaks even near {num(c.breakeven_pct ?? 0, 1)}%. Once the quote recorder has run on {num(c.needed ?? 10, 0)} trading days,
        this replaces the assumption with half the quoted bid/ask spread actually seen at 09:20 and 15:15, and re-reads the result.
      </p>
    );
  }
  return (
    <div>
      <p className="ml-note">
        Measured from {num(c.days ?? 0, 0)} recorded days: <b>{num(c.measured_pct ?? 0, 2)}%</b> per side (half the usual quoted spread), and {num(c.stress_pct ?? 0, 2)}% on
        a wide-spread day, against {num(c.assumed_pct ?? 0.5, 1)}% assumed and a break-even near {num(c.breakeven_pct ?? 0, 1)}%. Verdict: <b>{c.verdict}</b>.
      </p>
      <dl className="ml-evidence">
        <div><dt>Net at the assumed slippage</dt><dd className={signClass(c.net_at_assumed ?? 0)}>{inr(c.net_at_assumed ?? 0)}</dd></div>
        <div><dt>Net at the measured slippage</dt><dd className={signClass(c.net_at_measured ?? 0)}>{inr(c.net_at_measured ?? 0)}</dd></div>
        <div><dt>Net on wide-spread days</dt><dd className={signClass(c.net_at_stress ?? 0)}>{inr(c.net_at_stress ?? 0)}</dd></div>
      </dl>
      <p className="ml-note">Quotes recorded now are applied to 2021–2025 trades, which assumes spreads then were no wider. A backtest reading, not advice.</p>
    </div>
  );
}

/** A collapsible part. Its body mounts only when opened, so charts are drawn at their real width. */
function Fold({ id, title, hint, children }: { id: string; title: string; hint?: ReactNode; children: ReactNode }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="ml-fold">
      <button className="ml-fold-head" aria-expanded={open} aria-controls={`ml-fold-${id}`} onClick={() => setOpen(!open)}>
        <span className="chev" aria-hidden>›</span>
        <span className="t">{title}</span>
        {hint && <span className="h">{hint}</span>}
      </button>
      {open && <div id={`ml-fold-${id}`} className="ml-fold-body appear">{children}</div>}
    </div>
  );
}

const NotBuilt = ({ what }: { what: string }) => <p className="muted ml-none">{what} has not been built yet.</p>;
const Pass = ({ ok, yes = "Passed", no = "Not passed" }: { ok: boolean; yes?: string; no?: string }) =>
  <span className={`badge ${ok ? "good" : "info"}`}><i />{ok ? yes : no}</span>;
const years = (a: string, b: string) => `${fdate(a)} to ${fdate(b)}`;
const yesNo = (p: number | null | undefined) => (fin(p) ? (p < 0.05 ? "Yes" : "No") : "–");

/** "short_strangle:take_all" → "Short strangle 1% OTM 09:20, every day". */
function seriesName(key: string, names: Record<string, string>): string {
  const [base, how] = key.split(":");
  const n = names[base] ?? base.replace(/_/g, " ");
  if (base.includes("__vol_rule")) return n;
  return how === "take_all" ? `${n}, every day` : how === "filtered" ? `${n}, filter's days` : n;
}

// ---- the stricter re-check
function RescorePart({ r, names }: { r: Rescore; names: Record<string, string> }) {
  const g = r.gate;
  const st = r.templates.short_strangle;
  const so = st?.costs?.oos;
  const slip = r.constants.FLAT_SLIP_PCT;
  const cap = r.constants.MARGIN_CAP;
  const margin = (k: string) => (st?.margin?.[k] as MarginBlock | undefined);
  const lastYear = Object.keys(st?.costs ?? {}).filter((k) => /^\d{4}$/.test(k)).sort().pop();
  const worst = st?.early?.worst_days ?? [];
  const fw = r.familywise;
  const sig5 = fw?.stepm?.["0.05"]?.significant ?? [];
  const sig10 = fw?.stepm?.["0.1"]?.significant ?? [];
  const dfl = r.deflated;
  const nKeys = ["raw_registry_count", "effective", "families"].filter((k) => dfl?.n_variants?.[k] != null);
  const nWord: Record<string, string> = { raw_registry_count: "every trial", effective: "allowing for overlap", families: "one per family" };
  const tag = (k: string) => (r.entries[k]?.hindsight ? <span className="badge" title="Chosen after seeing the opposite rule fail">Hindsight idea</span> : null);
  return (
    <>
      <div className={`ml-gate ${g.intraday_strangle_survives ? "ok" : ""}`}>
        <div className="ml-gate-head">
          <Pass ok={g.intraday_strangle_survives} />
          <b>Does the intraday short strangle survive doubled costs?</b>
        </div>
        <p>
          A test written down before this round was run: the strangle had to stay above zero out of sample with every charge and all slippage doubled, and its
          estimated margin could exceed {inr(cap)} on no more than {pct(r.constants.GATE_MAX_INFEASIBLE * 100, 0)} of days.
          {g.intraday_strangle_survives ? " It passed both." : g.fails_cost && !g.fails_margin ? " It failed on costs and passed on margin." : g.fails_margin && !g.fails_cost ? " It failed on margin and passed on costs." : " It failed both."}
        </p>
        {so && (
          <dl className="ml-ev">
            <div><dt>Out of sample, at the modelled costs</dt><dd><Money x={so.net_flat["1x"]} /></dd></div>
            <div><dt>With costs doubled</dt><dd><Money x={g.oos_net_at_2x} /></dd></div>
            <div><dt>Slippage that would wipe out the profit</dt><dd>{fin(so.breakeven_slippage_pct) ? pct(so.breakeven_slippage_pct, 1) : "–"} per side<span className="small">{pct(slip, 1)} assumed</span></dd></div>
            <div><dt>Days its margin would exceed {inr(cap)}</dt><dd>{prob(g.infeasible_share)}<span className="small">2018 to 2025</span></dd></div>
          </dl>
        )}
      </div>

      <section className="ml-sec">
        <h3>Net result as costs rise, out of sample</h3>
        <div className="table-wrap">
          <table>
            <thead><tr><th>Template</th><th className="r">Modelled costs</th><th className="r">Double</th><th className="r">Triple</th><th className="r">Break-even slippage</th></tr></thead>
            <tbody>
              {Object.entries(r.templates).map(([k, t]) => {
                const c = t.costs?.oos;
                return (
                  <tr key={k}>
                    <td>{t.label}</td>
                    <td className="r"><Money x={c?.net_flat?.["1x"]} /></td>
                    <td className="r"><Money x={c?.net_flat?.["2x"]} /></td>
                    <td className="r"><Money x={c?.net_flat?.["3x"]} /></td>
                    <td className="r">{c?.loses_at_zero_slippage ? <span className="muted">loses with none</span> : fin(c?.breakeven_slippage_pct) ? pct(c!.breakeven_slippage_pct, 2) : "–"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="ml-note">
          {r.oos ? years(r.oos[0], r.oos[1]) : "Out of sample"}, one lot, every day, no filter. “Double” and “triple” multiply every charge and all slippage.
          Break-even slippage is the price slip per side at which the template would make nothing; {pct(slip, 1)} is assumed throughout.
        </p>
      </section>

      {so && (
        <section className="ml-sec">
          <h3>Where the strangle's money went</h3>
          <dl className="ml-ev">
            <div><dt>Before charges and slippage</dt><dd><Money x={so.gross_before_slippage} /></dd></div>
            <div><dt>Charges</dt><dd>{inr(-so.charges)}</dd></div>
            <div><dt>Slippage, {pct(slip, 1)} per side</dt><dd>{inr(-so.slippage)}</dd></div>
            <div><dt>Left after both</dt><dd><Money x={so.net_flat["1x"]} /></dd></div>
          </dl>
          <p className="ml-note">
            Charges and slippage took {pct(((so.charges + so.slippage) / so.gross_before_slippage) * 100, 0)} of what the trade earned before costs, over {num(so.days, 0)} out-of-sample days.
            {margin("full") && <> The approximate margin estimate is above {inr(cap)} on {prob(margin("full")!.infeasible_share_stored)} of traded days from 2018 to 2025
              {margin("oos") && <> and {prob(margin("oos")!.infeasible_share_stored)} out of sample</>}
              {lastYear && margin(lastYear) && <>, but on {prob(margin(lastYear)!.infeasible_share_stored)} of {lastYear} days, almost all from the expiry-day add-on ({prob(margin(lastYear)!.infeasible_share_without_addon)} without it)</>}.</>}
          </p>
        </section>
      )}

      {worst.length > 0 && (
        <section className="ml-sec">
          <h3>The strangle's worst days</h3>
          <div className="table-wrap ml-short">
            <table>
              <thead><tr><th>Day</th><th className="r">Result</th><th className="r">Points per unit</th><th className="r">Lot</th></tr></thead>
              <tbody>
                {worst.map((w) => (
                  <tr key={w.d}><td>{fdate(w.d)}</td><td className="r"><Money x={w.pnl} /></td><td className="r">{num(w.points_per_unit, 1)}</td><td className="r">{num(w.lot, 0)}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="ml-note">The {num(worst.length, 0)} worst days anywhere in {r.slice ? years(r.slice[0], r.slice[1]) : "the data"}, one lot as sized on the day.</p>
        </section>
      )}

      {Object.keys(r.crash ?? {}).length > 0 && (
        <section className="ml-sec">
          <h3>A year with a crash in it</h3>
          <div className="table-wrap">
            <table>
              <thead><tr>
                <th>Template</th><th>Crash added</th><th className="r">Middle year</th><th className="r">1 year in 20</th><th className="r">1 year in 100</th>
                <th className="r">Chance of a losing year</th><th className="r">Deep fall, 1 in 20</th>
              </tr></thead>
              <tbody>
                {Object.entries(r.crash).flatMap(([k, c]) => (["without", "with"] as const).map((w) => (
                  <tr key={`${k}-${w}`}>
                    <td>{w === "without" ? (names[k] ?? r.templates[k]?.label ?? k) : ""}</td>
                    <td>{w === "with" ? "Yes" : "No"}</td>
                    <td className="r"><Money x={c[w].annual_pnl.p50} /></td>
                    <td className="r"><Money x={c[w].annual_pnl.p5} /></td>
                    <td className="r"><Money x={c[w].annual_pnl.p1} /></td>
                    <td className="r">{prob(c[w].annual_pnl.prob_loss)}</td>
                    <td className="r"><Money x={c[w].max_drawdown.p5} /></td>
                  </tr>
                )))}
              </tbody>
            </table>
          </div>
          <p className="ml-note">
            {num(Object.values(r.crash)[0].reps, 0)} simulated years built by resampling the out-of-sample days at a lot of {num(Object.values(r.crash)[0].ref_lot, 0)}.
            “Crash added”: in {pct(r.constants.CRASH_PROB * 100, 0)} of the years, the template's {num(r.constants.CRASH_DAYS, 0)} worst days of 2020 arrive together.
            “1 year in 20” is the 5th percentile; “deep fall” is the largest drop from a peak that one year in twenty is worse than.
          </p>
        </section>
      )}

      {fw && (
        <section className="ml-sec">
          <h3>Testing all the series together</h3>
          <p className="ml-p">
            When {num(Object.keys(r.entries).length, 0)} series are tested at once, one is likely to look good by chance. A joint test that allows for this
            (chance {prob(fw.spa?.p_consistent)} that the best of them is no better than zero) says at least one is positive. Series that stay significant on their own:
          </p>
          <ul className="ml-list-plain">
            <li><b>At 5%:</b> {sig5.length ? sig5.map((k, i) => <span key={k}>{i > 0 && "; "}{seriesName(k, names)} {tag(k)}</span>) : "none"}</li>
            <li><b>At 10%:</b> {sig10.length ? sig10.map((k, i) => <span key={k}>{i > 0 && "; "}{seriesName(k, names)} {tag(k)}</span>) : "none"}</li>
          </ul>
          <p className="ml-note">These use the modelled costs. At doubled costs the strangle loses money, so the significance does not carry over.</p>
          <details className="sig-details ml-inner">
            <summary><b>All {num(Object.keys(r.entries).length, 0)} series</b></summary>
            <div className="table-wrap">
              <table>
                <thead><tr><th>Series</th><th className="r">Net</th><th className="r">Sharpe, annualised</th><th>Significant</th></tr></thead>
                <tbody>
                  {Object.entries(r.entries).map(([k, e]) => (
                    <tr key={k}>
                      <td className="wrap">{seriesName(k, names)} {tag(k)}</td>
                      <td className="r"><Money x={e.net} /></td>
                      <td className="r">{num(e.sharpe_annual, 2)}</td>
                      <td>{sig5.includes(k) ? "At 5%" : sig10.includes(k) ? "At 10%" : <span className="muted">No</span>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        </section>
      )}

      {dfl && Object.keys(dfl.top ?? {}).length > 0 && (
        <section className="ml-sec">
          <h3>Deflated Sharpe of the best three</h3>
          <p className="ml-p">How likely the result is more than the best of N lucky tries; N counted three ways. 95% is needed.</p>
          <div className="table-wrap">
            <table>
              <thead><tr>
                <th>Series</th><th className="r">Sharpe, annualised</th>
                {nKeys.map((k) => <th key={k} className="r">N = {num(dfl.n_variants[k], k === "effective" ? 1 : 0)}<span className="ml-th-sub">{nWord[k]}</span></th>)}
              </tr></thead>
              <tbody>
                {Object.entries(dfl.top).map(([k, t]) => (
                  <tr key={k}>
                    <td className="wrap">{seriesName(k, names)} {tag(k)}</td>
                    <td className="r">{num(t.sharpe_annual, 2)}</td>
                    {nKeys.map((n) => <td key={n} className="r">{prob(t.dsr?.[`${n}|var_all`])}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="ml-note">Uses the spread of results across all trials; using only the short-premium trials gives lower figures.</p>
        </section>
      )}

      {r.findings?.length > 0 && (
        <section className="ml-sec">
          <h3>Findings, as written by the check</h3>
          <ul className="ml-findings">{r.findings.map((f) => <li key={f}>{f}</li>)}</ul>
        </section>
      )}
    </>
  );
}

// ---- multi-day trades
function HoldsPart({ h }: { h: Holds }) {
  const entries = Object.entries(h.entries);
  const start = h.window.headline_start;
  const rows = useMemo(() => {
    const keys = entries.map(([k]) => k);
    const first = entries[0]?.[1].equity ?? [];
    const sums: Record<string, number> = Object.fromEntries(keys.map((k) => [k, 0]));
    const at: Record<string, Map<string, number | null>> = Object.fromEntries(entries.map(([k, e]) => [k, new Map(e.equity.map((p) => [p.date, p.pnl]))]));
    return first.map((p) => {
      const row: Record<string, string | number> = { date: p.date };
      for (const k of keys) { const x = at[k].get(p.date); if (fin(x)) sums[k] += x; row[k] = sums[k]; }
      return row;
    });
  }, [h]); // eslint-disable-line react-hooks/exhaustive-deps
  const series = entries.map(([k, e], i) => ({ key: k, name: e.label, slot: i + 1 }));
  const chart = useMemo<OptionFn | null>(() => {
    if (!rows.length) return null;
    const make = lineOption(rows, "date", series, { zero: true, yFmt: (v) => inr(v), vline: rows.some((r) => r.date === start) ? { x: start, label: "Headline window" } : undefined });
    // room above the plot for the marker's label
    return (t) => { const o = make(t); return { ...o, grid: { ...o.grid, top: 28 } }; };
  }, [rows]); // eslint-disable-line react-hooks/exhaustive-deps
  const yrs = Array.from(new Set(entries.flatMap(([, e]) => Object.keys(e.by_year ?? {})))).sort();

  return (
    <>
      <p className="ml-p">
        Written down in advance and run once, {years(h.window.start, h.window.end)}. Published work finds option sellers are paid mostly for holding overnight, and a
        structure held for the week pays far fewer charges than one opened and closed every day. To count as a candidate a trade needed a profit in the headline window
        ({years(start, h.window.end)}), a profit with costs doubled, and a deflated Sharpe of at least {pct(DSR_BAR * 100, 0)}.
      </p>

      <section className="ml-sec">
        <h3>Running total</h3>
        <Legend items={series} />
        {chart && <Chart option={chart} height={260} label={`Cumulative profit and loss of the three multi-day trades from ${fdate(h.window.start)} to ${fdate(h.window.end)}; the headline window starts ${fdate(start)}`} />}
        <p className="ml-note">After costs, one lot. The dashed line marks {fdate(start)}, where the headline window starts; the part before it includes March 2020.</p>
      </section>

      <div className="ml-list">
        {entries.map(([k, e]) => (
          <div className="ml-item" key={k}>
            <div className="ml-item-head">
              <span className="ml-name">{e.label}</span>
              <Pass ok={e.candidate} yes="Candidate" no="Not a candidate" />
              {e.defined_risk ? <span className="ml-tag" title="The most it can lose is capped by the bought options">Defined risk</span>
                : <span className="ml-tag" title="Nothing caps the loss">Unlimited risk</span>}
            </div>
            <p className="ml-describe">{e.describe}</p>
            {k === "overnight_strangle" && (
              <p className="ml-status">
                It earned <Money x={e.early?.net} /> from {fdate(h.window.start)} to just before {fdate(start)}, the period the published study covered,
                and <Money x={e.headline?.net} /> over the {num(e.headline?.days, 0)} sessions since. Its worst night lost {inr(Math.abs(e.worst_position ?? 0))} on one lot, and nothing caps the loss.
              </p>
            )}
            <dl className="ml-ev">
              <div><dt>Net, headline window</dt><dd><Money x={e.headline?.net} /><span className="small">{num(e.headline?.days, 0)} sessions</span></dd></div>
              <div><dt>Net with costs doubled</dt><dd><Money x={e.net_at_double_costs} /></dd></div>
              <div><dt>Sharpe ratio, annualised</dt><dd>{num(e.headline?.sharpe_annual, 2)}</dd></div>
              <div><dt>Deflated Sharpe, as a probability</dt><dd>{prob(e.deflated?.dsr)}<span className="small">needs {pct(DSR_BAR * 100, 0)}{e.deflated?.trials ? `, ${num(e.deflated.trials, 0)} trials` : ""}</span></dd></div>
              <div><dt>Worst day</dt><dd><Money x={e.headline?.worst_day} /></dd></div>
              <div><dt>Deepest fall from a peak</dt><dd><Money x={e.headline?.max_drawdown} /></dd></div>
              <div><dt>Before the headline window</dt><dd><Money x={e.early?.net} /><span className="small">from {fdate(h.window.start)}</span></dd></div>
              <div><dt>March 2020</dt><dd><Money x={e.march_2020?.net} />{fin(e.march_2020?.worst_day) && <span className="small">worst day {inr(e.march_2020!.worst_day)}</span>}</dd></div>
              <div><dt>Positions</dt><dd>{num(e.positions, 0)}<span className="small">{fin(e.win_rate) ? `${pct(e.win_rate * 100, 0)} won` : ""}</span></dd></div>
              <div><dt>Worst single position</dt><dd><Money x={e.worst_position} /></dd></div>
            </dl>
          </div>
        ))}
      </div>

      {yrs.length > 0 && (
        <section className="ml-sec">
          <h3>By year</h3>
          <div className="table-wrap">
            <table>
              <thead><tr><th>Trade</th>{yrs.map((y) => <th key={y} className="r">{y}</th>)}</tr></thead>
              <tbody>
                {entries.map(([k, e]) => (
                  <tr key={k}><td>{e.label}</td>{yrs.map((y) => <td key={y} className="r"><Money x={e.by_year?.[y]} /></td>)}</tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="ml-note">{yrs[0]} starts on {fdate(h.window.start)}, when weekly options began.</p>
        </section>
      )}
    </>
  );
}

// ---- the same entries on SENSEX
const REPL_NAME: Record<string, string> = { short_strangle: "Short strangle 1% OTM 09:20, every day", put_spread_hold: "Put credit spread held to expiry" };
function ReplicationPart({ r }: { r: Replication }) {
  return (
    <>
      <p className="ml-p">
        The two entries that made money on NIFTY's unseen days, run unchanged on {r.underlying}, changing only the index. {r.underlying} minute data starts in mid-2025,
        so this covers {years(r.start, r.end)}.
      </p>
      <div className="table-wrap">
        <table>
          <thead><tr><th>Entry</th><th className="r">Sessions</th><th className="r">Net</th><th className="r">Sharpe, annualised</th><th className="r">Worst day</th><th className="r">Costs paid</th></tr></thead>
          <tbody>
            {Object.entries(r.entries).map(([k, e]) => (
              <tr key={k}>
                <td>{REPL_NAME[k] ?? k.replace(/_/g, " ")}</td>
                <td className="r">{num(e.days, 0)}</td>
                <td className="r"><Money x={e.net} /></td>
                <td className="r">{num(e.sharpe_annual, 2)}</td>
                <td className="r"><Money x={e.worst_day} /></td>
                <td className="r">{inr(e.costs)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="ml-note">
        <b>Far too short to decide anything:</b> over half a year, an annualised Sharpe ratio is uncertain by about 1.4 either way. Only a strongly negative result could have changed the picture.
      </p>
      {Object.entries(r.entries).some(([, e]) => e.warnings?.length) && (
        <ul className="ml-findings">
          {Object.entries(r.entries).flatMap(([k, e]) => (e.warnings ?? []).map((w) => <li key={`${k}-${w}`}>{REPL_NAME[k] ?? k}: {w}.</li>))}
        </ul>
      )}
    </>
  );
}

// ---- paper forward test
const FLAG: Record<PaperFlag, { word: string; gloss: string; cls: string }> = {
  too_early: { word: "Too early", gloss: "fewer sessions than needed to compare", cls: "info" },
  within_range: { word: "Within range", gloss: "inside what the backtest's own days would produce", cls: "info" },
  below_range: { word: "Below range", gloss: "worse than 95% of what the backtest's days would produce", cls: "watch" },
};
function PaperPart({ p }: { p: Paper }) {
  const begun = p.sessions > 0 || (!!p.updated_at && p.start <= p.updated_at.slice(0, 10));
  return (
    <>
      <p className="ml-p">
        Three entries frozen on 24 Dec 2026 and followed on new sessions only, one lot, the usual fills and charges. It {begun ? "started" : "starts"} on <b>{fdate(p.start)}</b> and
        updates with the daily data refresh; {num(p.sessions, 0)} {p.sessions === 1 ? "session" : "sessions"} so far, {num(p.min_sessions, 0)} needed before any comparison.
      </p>
      <div className="table-wrap">
        <table>
          <thead><tr><th>Entry</th><th className="r">Sessions</th><th className="r">Net</th><th>Flag</th><th className="r">Expected range so far</th></tr></thead>
          <tbody>
            {Object.entries(p.entries).map(([k, e]) => {
              const f = FLAG[e.flag];
              const x = e.expected;
              return (
                <tr key={k}>
                  <td className="wrap">{e.label}</td>
                  <td className="r">{num(e.sessions, 0)}</td>
                  <td className="r"><Money x={e.net} /></td>
                  <td>{f ? <span className={`badge ${f.cls}`}><i />{f.word}</span> : e.flag}</td>
                  <td className="r">{x && fin(x.p5) && fin(x.p95) ? `${sinr(x.p5)} to ${sinr(x.p95)}` : <span className="muted">not yet</span>}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <ul className="ml-findings">
        {(Object.keys(FLAG) as PaperFlag[]).map((k) => <li key={k}><b>{FLAG[k].word}</b>: {FLAG[k].gloss}.</li>)}
      </ul>
      <p className="ml-note">
        A forward test can show that an edge is absent, or that costs were understated; it cannot confirm one in under two to three years. There is no “confirmed” flag.
        Last updated {fdate(p.updated_at?.slice(0, 10))}.
      </p>
    </>
  );
}

// ---- volatility forecast upgrades
const VOL_PLAIN: Record<string, string> = {
  H0: "The current model, refitted every 22 sessions",
  H1: "The same model, refitted daily on the last three years",
  H2: "Adds India VIX at the previous close",
  H3: "Adds how much the index moved overnight",
  H4: "Splits each day's movement into up-moves and down-moves",
  H5: "Trusts noisy days less",
  H6: "Measures movement from 5-minute prices instead of 1-minute",
  C1: "An even blend of the five upgrades above it (H1 to H5)",
};
function VolModelsPart({ v }: { v: VolModels }) {
  const c = v.candidates;
  const keys = Object.keys(c);
  const singles = keys.filter((k) => k !== "H0" && k !== "C1");
  const top = singles.slice().sort((a, b) => (c[b].pct_vs_H0_mse_log ?? -Infinity) - (c[a].pct_vs_H0_mse_log ?? -Infinity))[0];
  const allIn = v.mcs?.included?.length === keys.length;
  const clear = (k: string, m: "qlike" | "mse_log") => (c[k][`pct_vs_H0_${m}`] ?? 0) > 0 && fin(c[k][`dm_${m}`]?.p) && c[k][`dm_${m}`].p < 0.05;
  const clearLog = singles.filter((k) => clear(k, "mse_log"));
  const clearMain = singles.filter((k) => clear(k, "qlike"));
  const best = v.best;
  const lower = (x: number | null | undefined) => (fin(x) ? (x >= 0 ? `${pct(x, 1)} lower` : `${pct(-x, 1)} higher`) : "–");
  return (
    <>
      <p className="ml-p">
        Upgrades to the forecast of how much NIFTY will move in the next session (not which way), each scored on {num(v.window.days, 0)} days from {years(v.window.start, v.window.end)} against
        the current model. Forecast accuracy only: no profit or loss is involved, and the page's forecast card below still uses the current model.
      </p>
      <div className="table-wrap">
        <table>
          <thead><tr>
            <th>Model</th><th>What it adds</th>
            <th className="r">Error vs now<span className="ml-th-sub">main measure</span></th><th>Distinguishable</th>
            <th className="r">Error vs now<span className="ml-th-sub">log scale</span></th><th>Distinguishable</th>
          </tr></thead>
          <tbody>
            {keys.map((k) => {
              const m = c[k];
              const isNow = k === "H0";
              return (
                <tr key={k}>
                  <td>{k}</td>
                  <td className="wrap">{VOL_PLAIN[k] ?? m.label}</td>
                  <td className="r">{isNow ? "–" : lower(m.pct_vs_H0_qlike)}</td>
                  <td>{isNow ? "" : <>{yesNo(m.dm_qlike?.p)} <span className="muted small">({prob(m.dm_qlike?.p)})</span></>}</td>
                  <td className="r">{isNow ? "–" : lower(m.pct_vs_H0_mse_log)}</td>
                  <td>{isNow ? "" : <>{yesNo(m.dm_mse_log?.p)} <span className="muted small">({prob(m.dm_mse_log?.p)})</span></>}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="ml-note">
        The main measure (QLIKE on variance) is the one fixed in advance to choose; the log-scale error is a second view. “Distinguishable” means a test against the
        current model gives a chance below 5% that the difference is luck (the chance is in brackets).
      </p>
      <p className="ml-p ml-conclusion">
        {allIn
          ? <>The upgrades are not established: the test that asks which models could be the best keeps all {num(keys.length, 0)}, the current one included, so none can be separated from it. </>
          : <>The test that asks which models could be the best keeps {num(v.mcs?.included?.length ?? 0, 0)} of {num(keys.length, 0)}{v.mcs?.included?.includes("H0") ? ", the current one included" : ", and the current one is not among them"}. </>}
        {top && c[top].pct_vs_H0_mse_log > 0 && <>{VOL_PLAIN[top] ? `${top} (${VOL_PLAIN[top].charAt(0).toLowerCase()}${VOL_PLAIN[top].slice(1)})` : top} is the one that looks real: the largest single gain
          ({lower(c[top].pct_vs_H0_mse_log)} on the log scale){clearLog.length === 1 && clearLog[0] === top ? ", and the only single upgrade clearly better on that scale" : ""}. </>}
        {clearMain.length === 0 ? "No single upgrade can be told apart from the current model on the main measure. " : `Single upgrades clearly better on the main measure: ${clearMain.join(", ")}. `}
        {best?.upgrade_established && <>One exception: the selection rule fixed in advance does flag {best.name === "C1" ? "the even blend (C1), which contains the India VIX model," : best.name}{" "}
          because it beats the current model on the main measure.</>}
      </p>
    </>
  );
}

function ResearchSection({ names }: { names: Record<string, string> }) {
  const g = useApi<Research>("/ml/research");
  const d = g.data;
  const rs = d?.rescore, hs = d?.holds;
  const holdList = hs ? Object.entries(hs.entries) : [];
  const anyCandidate = holdList.some(([, e]) => e.candidate) || !!rs?.gate?.intraday_strangle_survives;
  const survivors = holdList.filter(([, e]) => fin(e.net_at_double_costs) && e.net_at_double_costs > 0);
  const strangle = rs?.templates?.short_strangle?.costs?.oos?.net_flat;

  return (
    <div className="card ml-research">
      <div className="card-head"><h2>Second round: tougher checks and longer holds</h2><span className="hint">Backtest results, not advice</span></div>
      {g.loading && <Skeleton rows={3} />}
      {g.error && <p className="muted ml-none">The second-round results could not be read{g.status === 404 ? "" : `: ${g.error}`}.</p>}
      {d && (
        <>
          <div className="ml-summary">
            {(rs || hs) ? (
              <p>
                <b>{anyCandidate ? "Something passed; read the checks below." : "Nothing passed."}</b>{" "}
                {rs && strangle && <>The intraday short strangle, the only entry that made money on unseen days, {rs.gate.intraday_strangle_survives ? "survives" : "does not survive"} doubled
                  costs: <Money x={strangle["1x"]} /> out of sample at the modelled costs, <Money x={rs.gate.oos_net_at_2x} /> with them doubled. </>}
                {survivors.length > 0 && <>The {survivors.map(([, e]) => e.label.charAt(0).toLowerCase() + e.label.slice(1)).join(" and the ")} {survivors.length === 1 ? "is the only entry" : "are the only entries"} still positive at doubled costs
                  ({survivors.map(([k, e]) => <Money key={k} x={e.net_at_double_costs} />)}), but far from clearing the luck threshold: deflated
                  Sharpe {survivors.map(([, e]) => prob(e.deflated?.dsr)).join(", ")} against {pct(DSR_BAR * 100, 0)} needed.</>}
              </p>
            ) : <p className="muted">The second round has not been built yet.</p>}
          </div>

          <div className="ml-folds">
            <Fold id="rescore" title="A stricter look at the first round"
              hint={rs ? <>Doubled-cost test: {rs.gate.fails_cost ? "not passed" : "passed"}</> : "not built"}>
              {rs ? <RescorePart r={rs} names={names} /> : <NotBuilt what="The re-check" />}
            </Fold>
            <Fold id="holds" title="Three multi-day trades, written down in advance"
              hint={hs ? `${holdList.filter(([, e]) => e.candidate).length} of ${holdList.length} candidates` : "not built"}>
              {hs ? <HoldsPart h={hs} /> : <NotBuilt what="The multi-day test" />}
            </Fold>
            <Fold id="replication" title={`The same two entries on ${d.replication?.underlying ?? "another index"}`}
              hint={d.replication ? `${num(Math.max(0, ...Object.values(d.replication.entries).map((e) => e.days)), 0)} sessions, too few to judge` : "not built"}>
              {d.replication ? <ReplicationPart r={d.replication} /> : <NotBuilt what="The replication" />}
            </Fold>
            <Fold id="paper" title="Paper forward test"
              hint={d.paper ? `${num(d.paper.sessions, 0)} sessions so far` : "not built"}>
              {d.paper ? <PaperPart p={d.paper} /> : <NotBuilt what="The paper forward test" />}
            </Fold>
            <Fold id="calibration" title="Measured slippage from recorded quotes"
              hint={d.calibration?.ready ? d.calibration.verdict : `${num(d.calibration?.days ?? 0, 0)} of ${num(d.calibration?.needed ?? 10, 0)} days recorded`}>
              {d.calibration ? <CalibrationPart c={d.calibration} /> : <NotBuilt what="The slippage reading" />}
            </Fold>
            <Fold id="volfc" title="Volatility forecast upgrades"
              hint={d.volatility_models ? `${num(Object.keys(d.volatility_models.candidates).length, 0)} models compared` : "not built"}>
              {d.volatility_models ? <VolModelsPart v={d.volatility_models} /> : <NotBuilt what="The forecast comparison" />}
            </Fold>
          </div>
        </>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ page
export default function Model() {
  const s = useApi<Suggestions>("/ml/suggestions");
  const ov = useApi<Overview>("/ml/overview");
  const d = s.data;
  const notReady = s.status === 409 ? s.error : d && !d.ready ? (d.why ?? "The models have not been trained yet.") : null;

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Strategy model</h1>
          <div className="sub">Six fixed NIFTY option trades, entered at 09:20 and closed by 15:15, each with a fitted filter that says take or skip from what was known at the previous close, plus two fixed volatility rules on the short strangle.</div>
        </div>
      </div>
      {s.loading && <Loading what="Loading the model's results" shape="page" />}
      {s.error && s.status !== 409 && <ErrorBox error={s.error} />}
      {notReady && <div className="card"><Empty icon="flask" title="No model results yet">{notReady}</Empty></div>}
      {d?.ready && (
        <div className="stack">
          <div className="card ml-finding appear">
            <p className="ml-headline">{d.headline}</p>
            <div className="ml-when">Reading for <b>{fdate(d.for_session)}</b>, from data through <b>{fdate(d.data_through)}</b>. {d.for_session_note}</div>
            {!d.readable && (
              <div className="banner warning"><div><b>Too many inputs are missing for a reading.</b> Missing: {d.missing_inputs.join(", ")}.</div></div>
            )}
            {d.readable && d.missing_inputs.length > 0 && (
              <p className="muted small" style={{ margin: "6px 0 0" }}>Filled in from history because they are missing: {d.missing_inputs.join(", ")}.</p>
            )}
            {d.sessions_newer_than_features > 0 && (
              <p className="muted small" style={{ margin: "6px 0 0" }}>
                {num(d.sessions_newer_than_features, 0)} newer {d.sessions_newer_than_features === 1 ? "session has" : "sessions have"} data that the model's inputs have not caught up with yet.
              </p>
            )}
          </div>

          <div className="card">
            <div className="card-head"><h2>Templates and rules tested</h2><span className="hint">Best status first</span></div>
            <p className="muted">
              Each filter was tested out of sample (days the model had not seen): fitted on earlier days, then scored on the next period, {num(d.items[0]?.oos.folds ?? 0, 0)} times over.
              Most of these trades lose on most days, so skipping almost any days cuts the loss; that is why the rupee difference alone proves nothing, and the
              chance figure (how often skipping the same number of days at random does as well) decides whether the filter did anything. Deflated Sharpe (allows for the
              number of things tried) is the chance the result is better than the luckiest of that many tries.
            </p>
            {d.items.length ? (
              <div className="ml-list">
                {d.items.map((it, i) => <TemplateRow key={it.key} it={it} rank={i + 1} forSession={d.for_session} />)}
              </div>
            ) : <div className="empty">No templates were trained.</div>}
          </div>

          <ResearchSection names={Object.fromEntries(d.items.map((it) => [it.key, it.label]))} />

          {d.volatility && <VolCard v={d.volatility} forSession={d.for_session} />}

          {ov.error && <ErrorBox error={ov.error} />}
          {!ov.error && <Honest o={ov.data} caveats={d.caveats ?? []} />}
        </div>
      )}
    </>
  );
}
