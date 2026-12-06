import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { Chart, lineOption } from "../components/Chart";
import { CountUp, Empty, ErrorBox, Findings, JobProgress, Loading } from "../components/ui";
import { api, fdate, inr, num, pct, useFetch, useJob } from "../lib";
import "./backtesting.css";

/** Whole numbers while a count of things counts up. */
const whole = (x: any) => num(typeof x === "number" ? Math.round(x) : x, 0);

function Card({ f, onChange }: { f: any; onChange: () => void }) {
  const [jobId, setJobId] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [open, setOpen] = useState(false);
  const detail = useFetch(open ? `/forward/${f.id}` : null, [f.data_through]);
  const job = useJob(jobId, (j) => { setJobId(null); if (j.status === "error") setErr(j.error ?? "Update failed."); onChange(); });
  const chart = useMemo(() => detail.data?.equity?.length > 1 && lineOption(detail.data.equity, "date", [{ key: "equity", name: "Forward P&L" }], { yFmt: inr, zero: true }), [detail.data]);
  const row = (label: string, k: string, fmt: (v: any) => string) => (
    <tr><td>{label}</td><td className="r"><CountUp n={f.baseline[k]} fmt={fmt} /></td><td className="r"><CountUp n={f.forward[k]} fmt={fmt} /></td></tr>
  );
  async function update() { setErr(null); try { setJobId((await api.post(`/forward/${f.id}/update`)).job_id); } catch (e: any) { setErr(e.message); } }
  async function remove() { if (window.confirm(`Stop tracking "${f.name}"?`)) { await api.del(`/forward/${f.id}`); onChange(); } }
  return (
    <div className="card">
      <div className="card-head">
        <div><h2 style={{ marginBottom: 2 }}>{f.name}</h2>
          <span className="muted small">{f.underlying} · committed {fdate(f.started)} · data through {fdate(f.data_through)}{f.behind ? " · newer sessions are available" : ""}</span></div>
        <div className="row">
          <button className={`btn ${f.behind ? "primary" : ""}`} disabled={!!jobId} onClick={update}>{jobId ? "Updating…" : "Update to latest data"}</button>
          <button className="btn" onClick={() => setOpen(!open)}>{open ? "Hide chart" : "Show chart"}</button>
          <button className="btn ghost danger" onClick={remove}>Remove</button>
        </div>
      </div>
      {err && <ErrorBox error={err} />}
      <JobProgress job={job} label="Re-running through the latest session" />
      <div className="grid cols-2">
        <table>
          <thead><tr><th /><th className="r">Backtest (before)</th><th className="r">Forward (after)</th></tr></thead>
          <tbody>
            {row("Sessions", "sessions", whole)}
            {row("Net P&L", "net_pnl", inr)}
            {row("Per day", "pnl_per_day", inr)}
            {row("Trades", "trades", whole)}
            {row("Win rate", "win_rate_pct", (v) => pct(v))}
            {row("Worst day", "worst_day", inr)}
            {row("Max drawdown", "max_drawdown", inr)}
          </tbody>
        </table>
        <Findings items={f.findings} />
      </div>
      {open && (detail.loading && !detail.data ? <div style={{ marginTop: 12 }}><Loading what="Loading forward sessions" shape="chart" /></div> : chart ? <div style={{ marginTop: 12 }}><h3>Cumulative net P&L since the commit date (₹)</h3><Chart option={chart} height={240} label="Forward cumulative profit and loss" /></div>
        : <p className="muted" style={{ marginTop: 12 }}>No forward sessions to chart yet.</p>)}
    </div>
  );
}

export default function Forward() {
  const list = useFetch("/forward");
  return (
    <>
      <div className="page-head"><div><h1>Forward tests</h1>
        <div className="sub">Paper trading: follow a strategy on data that arrived after you committed to it, and compare with its backtest. No orders are placed.</div></div></div>
      {list.error && <ErrorBox error={list.error} />}
      {list.loading && !list.data && <Loading what="Loading forward tests" shape="table" />}
      {list.data?.length === 0 && (
        <div className="card">
          <Empty icon="play" title="Nothing is being tracked" action={<Link className="btn primary" to="/backtest">Go to Backtest</Link>}>
            Open a backtest result and choose <b>Track forward</b> to follow it on data that arrives after you commit to it.
          </Empty>
        </div>
      )}
      <div className="stack stagger">
        {list.data?.map((f: any) => <Card key={f.id} f={f} onChange={list.reload} />)}
        {list.data?.length > 0 && <p className="muted small">The forward period only grows when the minute archive is updated (Overview → refresh). Simulated fills use the same rules as the backtest, so this measures whether the edge persists, not your execution; the Journal measures that.</p>}
      </div>
    </>
  );
}
