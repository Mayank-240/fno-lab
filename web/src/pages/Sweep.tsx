import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";
import { Chart, heatmapOption, lineOption, signedBarOption } from "../components/Chart";
import { DataTable, Empty, ErrorBox, Field, Findings, JobProgress, Loading, Metric, Tabs } from "../components/ui";
import { api, celebrate, fdate, heat, inr, num, useFetch, useJob } from "../lib";
import "./backtesting.css";

const BUILDER_PARAMS: Record<string, string> = {
  "legs.*.sl_pct": "Stop-loss % (all legs)", "legs.*.target_pct": "Target % (all legs)", "legs.*.strike.value": "Strike value (all legs)",
  "entry.time": "Entry time", "exit.time": "Exit time", "overall.sl_rupees": "Overall stop-loss (₹)",
  "overall.target_rupees": "Overall target (₹)", slippage_pct: "Slippage %",
};
// what the daily-bar engine reads (fnolab/backtest/eod_engine.py)
const EOD_PARAMS: Record<string, string> = {
  "legs.*.sl_pct": "Stop-loss % (all legs)", "legs.*.target_pct": "Target % (all legs)", "legs.*.trail_pct": "Trailing stop % (all legs)",
  "legs.*.strike.value": "Strike value (all legs)", "entry.dte": "Enter at days to expiry", "exit.dte": "Exit at days to expiry",
  "overall.sl_rupees": "Overall stop-loss (₹)", "overall.target_rupees": "Overall target (₹)", slippage_pct: "Slippage %",
};
const LABELS: Record<string, string> = { ...BUILDER_PARAMS, ...EOD_PARAMS };
const METRICS: Record<string, string> = {
  net_pnl: "Net P&L (₹)", return_over_max_drawdown: "Yearly P&L / max drawdown", max_drawdown: "Max drawdown (₹)",
  win_rate_pct: "Win rate %", profit_factor: "Profit factor", sharpe_daily: "Sharpe (daily)",
};
const RUPEES = new Set(["net_pnl", "max_drawdown"]);
/** Whole numbers while a count of things counts up. */
const whole = (x: number | null | undefined) => num(x == null ? x : Math.round(x), 0);
const pct0 = (x: number | null | undefined) => num(x, 0, "%");
// Fixed shading scales for the results table (full colour at this size): P&L / drawdown 3, Sharpe 2, profit factor 1 above or below break-even (1.0).
const RATIO_SCALE = 3, SHARPE_SCALE = 2, PF_SCALE = 1;

function parseValues(text: string, path: string): (string | number)[] {
  const parts = text.split(",").map((s) => s.trim()).filter(Boolean);
  if (path.endsWith(".time")) {
    if (parts.some((p) => !/^\d{2}:\d{2}$/.test(p))) throw new Error("Times must look like 09:20, separated by commas.");
    return parts;
  }
  const nums = parts.map(Number);
  if (nums.some(Number.isNaN)) throw new Error("Values must be numbers separated by commas.");
  return nums;
}

// A sweep the user started on this page; its result gets one sweep of light when it arrives. Module level so a remount on navigation cannot lose it.
let justRan: string | null = null;

export default function Sweep() {
  const { id } = useParams();
  const [q] = useSearchParams();
  const from = q.get("from");
  const nav = useNavigate();
  const [metric, setMetric] = useState("net_pnl");
  const sweep = useFetch(id ? `/sweeps/${id}?metric=${metric}` : null);
  const source = useFetch(!id && from ? `/results/${from}` : null);
  const spec = sweep.data?.spec ?? source.data?.spec;

  const params = useMemo(() => {
    if (!spec) return {};
    if (spec.data === "eod") return EOD_PARAMS;
    if (!spec.python) return BUILDER_PARAMS;
    return Object.fromEntries(Object.entries(spec.params ?? {}).filter(([, v]) => typeof v === "number").map(([k]) => [`params.${k}`, `Parameter: ${k}`]));
  }, [spec]);
  const [p1, setP1] = useState(""), [v1, setV1] = useState("");
  const [p2, setP2] = useState(""), [v2, setV2] = useState("");
  const [jobId, setJobId] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [tab, setTab] = useState("Sweep");
  const [wf, setWf] = useState({ train: 12, test: 3, metric: "net_pnl" });
  const [cvOpt, setCvOpt] = useState({ groups: 10, embargo: 0 });
  const cv = useFetch(id && tab === "Cross-validation" ? `/sweeps/${id}/cpcv?groups=${cvOpt.groups}&embargo=${cvOpt.embargo}` : null);
  const cvChart = useMemo(() => cv.data?.result && signedBarOption(cv.data.result.path_values.map((_: number, i: number) => `Path ${i + 1}`), cv.data.result.path_values, "Unseen-block P&L", inr), [cv.data]);
  const walk = useFetch(id && tab === "Walk-forward" ? `/sweeps/${id}/walkforward?train=${wf.train}&test=${wf.test}&metric=${wf.metric}` : null);
  const kept = useFetch(!id && !from ? "/sweeps" : null);
  const wfChart = useMemo(() => walk.data?.equity && lineOption(walk.data.equity, "date", [{ key: "equity", name: "Out-of-sample P&L" }], { yFmt: inr, zero: true }), [walk.data]);
  async function toggleKeep() { await api.post(`/sweeps/${id}/keep?keep=${!sweep.data.kept}`); sweep.reload(); }

  useEffect(() => { // prefill from a loaded sweep, else sensible defaults
    const keys = Object.keys(params);
    if (!keys.length) return;
    if (sweep.data) {
      const [a, b] = sweep.data.keys;
      setP1(a); setV1(sweep.data.grid[a].join(","));
      setP2(b ?? ""); setV2(b ? sweep.data.grid[b].join(",") : "");
    } else if (!p1 || !(p1 in params)) {
      setP1(keys[0]); setV1(keys[0].endsWith("sl_pct") ? "15,20,25,30,40,50" : spec?.python ? String(spec.params[keys[0].slice(7)]) : "");
    }
  }, [params, sweep.data?.id]); // eslint-disable-line

  const resultRef = useRef<HTMLDivElement>(null), tabsRef = useRef<HTMLDivElement>(null);
  const job = useJob(jobId, (j) => {
    setJobId(null);
    if (j.status === "done") { justRan = j.id; nav(`/sweep/${j.id}`); }
    else setErr(j.error ?? "The sweep failed.");
  });

  let grid: Record<string, (string | number)[]> = {}, gridError: string | null = null;
  try {
    if (p1) grid[p1] = parseValues(v1, p1);
    if (p2 && v2.trim()) grid[p2] = parseValues(v2, p2);
  } catch (e: any) { gridError = e.message; }
  const count = Object.values(grid).reduce((n, v) => n * v.length, 1) * (Object.keys(grid).length ? 1 : 0);

  async function run() {
    setErr(null);
    try { const r = await api.post("/sweeps", { spec, grid }); setJobId(r.job_id); } catch (e: any) { setErr(e.message); }
  }

  const s = sweep.data;
  useEffect(() => {
    if (s && justRan && s.id === justRan) { justRan = null; celebrate(resultRef.current ?? tabsRef.current); }
  }, [s]);
  // rupee shading scale: the largest |net P&L| in this sweep's table, computed once per sweep
  const pnlScale = useMemo(() => Math.max(0, ...(s?.rows ?? []).map((r: any) => Math.abs(r.net_pnl)).filter((x: number) => Number.isFinite(x))), [s]);
  const fmt = RUPEES.has(metric) ? (v: number) => inr(v) : (v: number) => num(v, 2);
  const chart = useMemo(() => {
    if (!s) return null;
    const [a, b] = s.keys;
    if (b) {
      const xs = s.grid[a], ys = s.grid[b];
      const z = ys.map((y: any) => xs.map((x: any) => s.rows.find((r: any) => String(r[a]) === String(x) && String(r[b]) === String(y))?.[metric] ?? null));
      const short = RUPEES.has(metric) ? (v: number) => num(v / 1000, 0) + "k" : (v: number) => num(v, 2);
      return heatmapOption(xs, ys, z, { fmt: (v) => (xs.length > 8 ? short(v) : fmt(v)), xName: LABELS[a] ?? a, yName: LABELS[b] ?? b });
    }
    return signedBarOption(s.rows.map((r: any) => String(r[a])), s.rows.map((r: any) => r[metric]), METRICS[metric], fmt);
  }, [s, metric]); // eslint-disable-line

  if (!id && !from) {
    return (
      <>
        <div className="page-head"><div><h1>Parameter sweep</h1><div className="sub">Vary one or two settings of a strategy and see how the result changes.</div></div></div>
        <div className="card">
          <Empty icon="flask" title="Start a sweep from a backtest" action={<Link className="btn primary" to="/backtest">Go to Backtest</Link>}>
            A sweep starts from a backtest. Run one, then choose <b>Sweep parameters</b> on its result.
          </Empty>
        </div>
        {kept.data?.length > 0 && (
          <div className="card flush" style={{ marginTop: 14 }}>
            <div className="card-head" style={{ padding: "14px 18px 0" }}><h2>Kept sweeps</h2></div>
            <DataTable rows={kept.data} cols={[
              { key: "name", label: "Strategy", render: (r: any) => <Link to={`/sweep/${r.id}`}>{r.name}</Link> },
              { key: "underlying", label: "Underlying" }, { key: "start", label: "From", render: (r: any) => fdate(r.start) }, { key: "end", label: "To", render: (r: any) => fdate(r.end) },
              { key: "grid", label: "Swept", render: (r: any) => Object.entries(r.grid).map(([k, v]: any) => `${LABELS[k] ?? k}: ${v.join(", ")}`).join(" · ") },
            ]} />
          </div>
        )}
      </>
    );
  }
  if (sweep.error || source.error) return <ErrorBox error={(sweep.error || source.error)!} />;
  if (!spec) return <Loading shape="page" />;
  const label = (k: string) => (params as any)[k] ?? k;

  return (
    <>
      <div className="page-head">
        <div><h1>Parameter sweep</h1><div className="sub">{spec.name} · {spec.underlying} · {fdate(spec.start)} to {fdate(spec.end)}</div></div>
      </div>
      <div className="stack">
        <div className="card">
          <div className="form-grid" style={{ gridTemplateColumns: "minmax(200px,1fr) 2fr" }}>
            <Field label="First parameter"><select value={p1} onChange={(e) => { setP1(e.target.value); setV1(""); }}>{Object.entries(params).map(([k, v]) => <option key={k} value={k}>{v as string}</option>)}</select></Field>
            <Field label="Values, comma separated"><input value={v1} placeholder={p1.endsWith(".time") ? "09:20,09:30,10:00" : "15,20,25,30"} onChange={(e) => setV1(e.target.value)} /></Field>
            <Field label="Second parameter (optional)"><select value={p2} onChange={(e) => { setP2(e.target.value); setV2(""); }}><option value="">None</option>{Object.entries(params).filter(([k]) => k !== p1).map(([k, v]) => <option key={k} value={k}>{v as string}</option>)}</select></Field>
            <Field label="Values, comma separated"><input value={v2} disabled={!p2} placeholder={p2.endsWith(".time") ? "09:20,09:30,10:00" : ""} onChange={(e) => setV2(e.target.value)} /></Field>
          </div>
          <div className="row" style={{ marginTop: 14 }}>
            <button className="btn primary" disabled={!!jobId || !!gridError || count === 0} onClick={run}>{jobId ? "Running…" : `Run ${count || ""} backtests`}</button>
            <span className="muted small">{gridError ?? "Runs in parallel. The more settings you try, the more the best one is flattered by chance."}</span>
          </div>
        </div>
        {err && <ErrorBox error={err} />}
        <JobProgress job={job} label="Running sweep" />
        {id && sweep.loading && !s && <Loading what="Loading sweep" shape="chart" />}
        {s && !jobId && (
          <div className="row" ref={tabsRef}>
            <div style={{ flex: 1 }}><Tabs tabs={["Sweep", "Walk-forward", "Cross-validation"]} value={tab} onChange={setTab} /></div>
            <button className="btn" style={{ marginBottom: 16 }} onClick={toggleKeep} title="Unkept sweeps are removed once 60 newer jobs exist">{s.kept ? "Kept ✓ (click to release)" : "Keep this sweep"}</button>
          </div>
        )}
        {s && !jobId && tab === "Walk-forward" && (
          <>
            <div className="card">
              <p className="muted">For each step: pick the setting that did best on the training months, then score that setting on the months that follow, which it has never seen. The stitched result is what tuning would really have earned.</p>
              <div className="form-grid">
                <Field label="Training window (months)"><input type="number" min={1} max={60} value={wf.train} onChange={(e) => setWf({ ...wf, train: Math.max(1, +e.target.value) })} /></Field>
                <Field label="Test window (months)"><input type="number" min={1} max={24} value={wf.test} onChange={(e) => setWf({ ...wf, test: Math.max(1, +e.target.value) })} /></Field>
                <Field label="Choose the training winner by"><select value={wf.metric} onChange={(e) => setWf({ ...wf, metric: e.target.value })}><option value="net_pnl">Net P&L</option><option value="pnl_over_drawdown">P&L over drawdown</option><option value="sharpe">Sharpe</option></select></Field>
              </div>
            </div>
            {walk.error && <ErrorBox error={walk.error} />}
            {walk.loading && !walk.data && <Loading what="Walking forward" shape="page" />}
            {walk.data && (
              <div className="stack stagger">
                {walk.data.windows.length > 0 && (
                  <div className="metrics">
                    <Metric label="Out-of-sample net P&L" n={walk.data.oos_net_pnl} fmt={inr} sub={`${walk.data.oos_days} unseen sessions`} />
                    <Metric label="Out-of-sample max drawdown" n={walk.data.oos_max_drawdown} fmt={inr} />
                    <Metric label="Kept out of sample" n={walk.data.efficiency != null ? walk.data.efficiency * 100 : null} fmt={pct0} sub="of training profit per day" />
                    <Metric label="Steps" n={walk.data.windows.length} fmt={whole} />
                  </div>
                )}
                <div className="card"><h2>What walk-forward says</h2><Findings items={walk.data.findings} /></div>
                {wfChart && <div className="card"><h3>Out-of-sample cumulative net P&L (₹)</h3><Chart option={wfChart} height={280} label="Cumulative profit and loss on unseen test windows" /></div>}
                {walk.data.windows.length > 0 && (
                  <div className="card flush">
                    <DataTable rows={walk.data.windows} cols={[
                      { key: "train_from", label: "Trained on", render: (r: any) => `${fdate(r.train_from)} – ${fdate(r.train_to)}` },
                      { key: "chosen", label: "Chosen setting", render: (r: any) => Object.entries(r.chosen).map(([k, v]) => `${label(k)}: ${v}`).join(" · ") },
                      { key: "train_pnl_per_day", label: "Training ₹/day", align: "r", render: (r: any) => inr(r.train_pnl_per_day) },
                      { key: "test_from", label: "Tested on", render: (r: any) => `${fdate(r.test_from)} – ${fdate(r.test_to)}` },
                      { key: "test_pnl_per_day", label: "Test ₹/day", align: "r", render: (r: any) => inr(r.test_pnl_per_day) },
                      { key: "test_pnl", label: "Test P&L", align: "r", render: (r: any) => inr(r.test_pnl) },
                      { key: "best_setting_in_test", label: "Best possible in test", align: "r", render: (r: any) => inr(r.best_setting_in_test) },
                    ]} />
                  </div>
                )}
                <p className="muted small">Windows are cut from one full-period run per setting. That is exact for intraday strategies; a positional trade open across a window edge is split between the two windows.</p>
              </div>
            )}
          </>
        )}
        {s && !jobId && tab === "Cross-validation" && (
          <>
            <div className="card">
              <p className="muted">The sessions are cut into blocks. For every pair of blocks, the best setting is chosen on all the other sessions and scored on that pair, which it never saw. Because each block is tested several times, the results join up into several full-length histories ("paths"), each made only of unseen results. Walk-forward gives one such history; this gives several.</p>
              <div className="form-grid" style={{ maxWidth: 560 }}>
                <Field label="Blocks" hint="4 to 16. More blocks means more splits but shorter test periods"><input type="number" min={4} max={16} value={cvOpt.groups} onChange={(e) => setCvOpt({ ...cvOpt, groups: Math.min(16, Math.max(4, +e.target.value || 10)) })} /></Field>
                <Field label="Embargo (sessions)" hint="Sessions dropped from training on each side of a test block. Only matters for strategies that hold overnight; intraday daily P&L has nothing else to purge"><input type="number" min={0} max={10} value={cvOpt.embargo} onChange={(e) => setCvOpt({ ...cvOpt, embargo: Math.min(10, Math.max(0, +e.target.value || 0)) })} /></Field>
              </div>
            </div>
            {cv.error && <ErrorBox error={cv.error} />}
            {cv.loading && !cv.data && <Loading what="Cross-validating" shape="page" />}
            {cv.data && (
              <div className="stack stagger">
                {cv.data.result && (
                  <div className="metrics">
                    <Metric label="Paths that lose" n={cv.data.result.path_loss_share * 100} fmt={pct0} sub={`of ${cv.data.result.paths} full-length paths`} />
                    <Metric label="Splits that lose" n={cv.data.result.split_loss_share * 100} fmt={pct0} sub={`of ${cv.data.result.splits} splits`} />
                    <Metric label="Median path" n={cv.data.result.path_pnl.median} fmt={inr} sub={`${inr(cv.data.result.path_pnl.min)} to ${inr(cv.data.result.path_pnl.max)}`} />
                    <Metric label="Best setting, tuned on everything" n={cv.data.result.in_sample_best_total} fmt={inr} sub="the figure a plain sweep shows" />
                  </div>
                )}
                <div className="card"><h2>What cross-validation says</h2><Findings items={cv.data.findings} /></div>
                {cvChart && <div className="card"><h3>Net P&L of each unseen-data path (₹)</h3><Chart option={cvChart} height={240} label="Net profit and loss of each cross-validation path" />
                  <p className="muted small">Each bar is a whole-period result stitched from blocks the chosen setting was not tuned on. On intraday strategies there are no overlapping trades to purge; set an embargo for strategies that hold overnight.</p></div>}
              </div>
            )}
          </>
        )}
        {s && !jobId && tab === "Sweep" && (
          <div className="stack stagger" key={s.id}>
            <div className="card" ref={resultRef}>
              <div className="card-head">
                <h2>{METRICS[metric]}{s.keys[1] ? ` by ${label(s.keys[0]).toLowerCase()} and ${label(s.keys[1]).toLowerCase()}` : ` by ${label(s.keys[0]).toLowerCase()}`}</h2>
                <select style={{ width: 240 }} aria-label="Measure" value={metric} onChange={(e) => setMetric(e.target.value)}>{Object.entries(METRICS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select>
              </div>
              {chart && <Chart option={chart} height={s.keys[1] ? Math.max(240, 46 * s.grid[s.keys[1]].length + 70) : 280} label={`${METRICS[metric]} for each setting`} />}
              {s.keys[1] && <div className="muted small">Blue is above zero, red below; grey is near zero.</div>}
            </div>
            <div className="card"><h2>What the sweep says</h2><Findings items={s.findings} /></div>
            <div className="card flush">
              <DataTable rows={s.rows} initialSort={{ key: metric, dir: -1 }} cols={[
                ...s.keys.map((k: string) => ({ key: k, label: label(k), align: "r" as const })),
                { key: "net_pnl", label: "Net P&L", align: "r" as const, render: (r: any) => inr(r.net_pnl), cellStyle: (r: any) => heat(r.net_pnl, pnlScale) },
                { key: "max_drawdown", label: "Max drawdown", align: "r" as const, render: (r: any) => inr(r.max_drawdown) },
                { key: "return_over_max_drawdown", label: "P&L / drawdown", align: "r" as const, render: (r: any) => num(r.return_over_max_drawdown, 2), cellStyle: (r: any) => heat(r.return_over_max_drawdown, RATIO_SCALE) },
                { key: "win_rate_pct", label: "Win rate %", align: "r" as const, render: (r: any) => num(r.win_rate_pct, 1) },
                { key: "profit_factor", label: "Profit factor", align: "r" as const, render: (r: any) => num(r.profit_factor, 2), cellStyle: (r: any) => heat(typeof r.profit_factor === "number" ? r.profit_factor - 1 : null, PF_SCALE) },
                { key: "sharpe_daily", label: "Sharpe", align: "r" as const, render: (r: any) => num(r.sharpe_daily, 2), cellStyle: (r: any) => heat(r.sharpe_daily, SHARPE_SCALE) },
                { key: "trades", label: "Trades", align: "r" as const },
              ]} />
            </div>
          </div>
        )}
      </div>
    </>
  );
}
