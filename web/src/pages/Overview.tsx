import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { DataTable, ErrorBox, JobProgress, Loading } from "../components/ui";
import { api, fdate, useFetch, useJob } from "../lib";

const COLS = [
  { key: "Dataset", label: "Dataset" },
  { key: "From", label: "From", render: (r: any) => fdate(r.From) },
  { key: "To", label: "To", render: (r: any) => fdate(r.To) },
  { key: "Sessions", label: "Sessions", align: "r" as const, render: (r: any) => (r.Sessions ?? 0).toLocaleString("en-IN") },
];
const LINKS = [
  ["/backtest", "Backtest a strategy", "Multi-leg option strategies on 1-minute data, with costs and slippage."],
  ["/sweep", "Sweep parameters", "Vary one or two settings and see whether the edge sits on a plateau."],
  ["/runs", "Compare saved runs", "Keep results and overlay their equity curves."],
  ["/stocks", "Analyse a stock", "Trend, risk against the Nifty 50, and the futures and options picture."],
  ["/portfolio", "Review a portfolio", "Concentration, sector mix, correlation, drawdown and F&O payoff."],
  ["/reference", "Data and rules", "Charges, lot sizes and gaps in the minute data."],
];

/** One-click refresh: rebuild the minute cache, then download new NSE daily files. */
function useRefresh(onDone: () => void) {
  const [jobId, setJobId] = useState<string | null>(null);
  const [log, setLog] = useState("");
  const [note, setNote] = useState<{ ok: boolean; text: string } | null>(null);
  const load = () => api.get("/refresh").then((r) => { setLog(r.log ?? ""); return r; });
  useEffect(() => { // pick up a refresh that is already running (another tab, or before a reload)
    load().then((r) => { if (r.job?.status === "running") setJobId(r.job.id); }, () => {});
  }, []); // eslint-disable-line
  useEffect(() => {
    if (!jobId) return;
    const t = setInterval(() => load().catch(() => {}), 2000);
    return () => clearInterval(t);
  }, [jobId]); // eslint-disable-line
  const job = useJob(jobId, (j) => {
    setJobId(null);
    load().catch(() => {}); // also makes the server drop its cached data
    setNote(j.status === "done" ? { ok: true, text: "Data refreshed." } : { ok: false, text: j.error ?? "The refresh failed." });
    onDone();
  });
  const start = async () => {
    setNote(null);
    try { const r = await api.post("/refresh"); setLog(""); setJobId(r.job_id); } catch (e: any) { setNote({ ok: false, text: e.message }); }
  };
  return { running: !!jobId, job, log, note, start };
}

export default function Overview() {
  const { data: s, error, loading, reload } = useFetch("/status");
  const refresh = useRefresh(reload);
  return (
    <>
      <div className="page-head">
        <div>
          <h1>Overview</h1>
          <div className="sub">F&O backtesting on your minute archive; stock and portfolio analysis on NSE daily data.</div>
        </div>
        <button className="btn primary" disabled={refresh.running} onClick={refresh.start}
                title="Rebuilds the minute cache from your archive, then downloads new NSE daily files. It does not fetch new minute data: marketdata_service does that.">
          {refresh.running ? "Refreshing…" : "Refresh data"}
        </button>
      </div>
      {(refresh.running || refresh.note) && (
        <div className="stack" style={{ marginBottom: 16 }}>
          <JobProgress job={refresh.job} label="Refreshing data" />
          {refresh.note && <div className={`banner ${refresh.note.ok ? "info" : "critical"}`}><div>{refresh.note.text}</div></div>}
          {refresh.log && <pre style={{ maxHeight: 180 }}>{refresh.log}</pre>}
        </div>
      )}
      {error && <ErrorBox error={error} />}
      {loading && <Loading />}
      {s && (
        <div className="stack">
          {s.archive_last_day == null && (
            <div className="banner critical"><div><b>The minute cache is empty.</b> Run <code>uv run fnolab cache</code> in the project folder.</div></div>
          )}
          {s.archive_lag_sessions > 1 && (
            <div className="banner critical">
              <div>
                <b>Minute archive is {s.archive_lag_sessions} sessions behind</b> (ends {fdate(s.archive_last_day)}). Weekly options
                that expired in the gap can no longer be fetched from Kite. In <code>~/Desktop/marketdata_service</code> run{" "}
                <code>./md login</code> and <code>./md update</code>, then <code>uv run fnolab cache</code> here.
              </div>
            </div>
          )}
          {!s.have_eod && (
            <div className="banner warning"><div><b>No NSE daily data.</b> Run <code>uv run fnolab eod</code> to enable stock and portfolio analysis.</div></div>
          )}
          <div className="linkcards">
            {LINKS.map(([to, t, d]) => (
              <Link key={to} to={to} className="card linkcard"><div className="t">{t}</div><div className="d">{d}</div></Link>
            ))}
          </div>
          <div className="grid cols-2">
            <div className="card flush">
              <div className="card-head" style={{ padding: "14px 18px 0" }}><h2>Minute data</h2><span className="hint">from your archive, used by the backtester</span></div>
              <DataTable rows={s.minute} cols={COLS} />
            </div>
            <div className="card flush">
              <div className="card-head" style={{ padding: "14px 18px 0" }}><h2>Daily data</h2><span className="hint">from NSE, used for stocks, portfolio and lot sizes</span></div>
              <DataTable rows={s.eod} cols={COLS} />
            </div>
          </div>
          <div className="muted small">
            Archive <code>{s.archive_dir}</code> (read-only) · cache and downloads <code>{s.data_dir}</code> · refresh with{" "}
            <code>uv run fnolab cache</code> and <code>uv run fnolab eod</code>
          </div>
        </div>
      )}
    </>
  );
}
