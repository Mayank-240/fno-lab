import { ReactNode, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { CountUp, DataTable, ErrorBox, Flash, JobProgress, Loading, Spark } from "../components/ui";
import { api, fdate, inr, signClass, signed, useFetch, useJob } from "../lib";
import "./overview.css";

const COLS = [
  { key: "Dataset", label: "Dataset" },
  { key: "From", label: "From", render: (r: any) => fdate(r.From) },
  { key: "To", label: "To", render: (r: any) => fdate(r.To) },
  { key: "Sessions", label: "Sessions", align: "r" as const, render: (r: any) => (r.Sessions ?? 0).toLocaleString("en-IN") },
];

const ICON: Record<string, string> = {
  flask: "M9 3h6M10 3v6l-5 9a2 2 0 002 3h10a2 2 0 002-3l-5-9V3",
  grid: "M4 4h7v7H4zM13 4h7v7h-7zM4 13h7v7H4zM13 13h7v7h-7z",
  stack: "M12 3l9 5-9 5-9-5 9-5zM3 13l9 5 9-5M3 17l9 5 9-5",
  play: "M6 4l13 8-13 8V4z",
  chart: "M4 19V5M4 19h16M8 15l4-5 3 3 5-7",
  brief: "M4 8h16v11H4zM9 8V5h6v3M4 13h16",
  book: "M5 4h11a3 3 0 013 3v13H8a3 3 0 01-3-3V4zM5 17a3 3 0 013-3h11",
};
const Icon = ({ d }: { d: string }) => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden><path d={d} /></svg>
);

type ToolLink = [to: string, icon: string, title: string, desc: string];
const LINKS: { area: "backtest" | "research" | "reference"; label: string; items: ToolLink[] }[] = [
  { area: "backtest", label: "Backtesting", items: [
    ["/backtest", "flask", "Backtest a strategy", "Multi-leg option strategies on 1-minute data, with costs and slippage."],
    ["/sweep", "grid", "Sweep parameters", "Vary one or two settings and see whether the edge sits on a plateau."],
    ["/runs", "stack", "Compare saved runs", "Keep results and overlay their equity curves."],
  ] },
  { area: "research", label: "Research", items: [
    ["/stocks", "chart", "Analyse a stock", "Trend, risk against the Nifty 50, and the futures and options picture."],
    ["/portfolio", "brief", "Review a portfolio", "Concentration, sector mix, correlation, drawdown and F&O payoff."],
  ] },
  { area: "reference", label: "Reference", items: [
    ["/reference", "book", "Data and rules", "Charges, lot sizes and gaps in the minute data."],
  ] },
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
    setNote(j.status === "done" ? { ok: true, text: "Data refreshed." } : { ok: false, text: j.error ?? "The refresh failed." });
    // this request also makes the server drop its cached data, so refetch only after it has answered
    load().catch(() => {}).finally(onDone);
  });
  const start = async () => {
    setNote(null);
    try { const r = await api.post("/refresh"); setLog(""); setJobId(r.job_id); } catch (e: any) { setNote({ ok: false, text: e.message }); }
  };
  return { running: !!jobId, job, log, note, start };
}

// ------------------------------------------------------------------ market today

type Tile = { key: string; label: string; group: "India" | "World"; value: number; unit: string; change: number | null;
  change_unit: "%" | "bp" | "pts"; date: string; days_old: number; spark: number[]; note: string | null; link?: string | null };

const PREFIX: Record<string, string> = { usdinr: "₹", gold: "₹", brent: "$" };
const SUFFIX: Record<string, string> = { us10y: "%" };

function tileFmt(t: Tile) {
  const d = t.change_unit === "bp" ? 2 : Math.abs(t.value) >= 1000 ? 1 : 2;
  return (x: number | null | undefined) =>
    typeof x === "number" && Number.isFinite(x)
      ? `${PREFIX[t.key] ?? ""}${x.toLocaleString("en-IN", { minimumFractionDigits: d, maximumFractionDigits: d })}${SUFFIX[t.key] ?? ""}`
      : "–";
}
function changeText(t: Tile) {
  if (t.change == null) return "–";
  if (t.change_unit === "%") return signed(t.change, Math.abs(t.change) < 0.01 && t.change !== 0 ? 3 : 2, "%");
  if (t.change_unit === "bp") return signed(t.change, 1, " bp");
  return signed(t.change, 2, " pts");
}

function TileCard({ t }: { t: Tile }) {
  const late = t.days_old > 3;
  const body = (
    <>
      <div className="tile-label" title={t.unit}>{t.label}</div>
      <div className="tile-value num"><Flash value={t.value}><CountUp n={t.value} fmt={tileFmt(t)} /></Flash></div>
      <div className="tile-row">
        <span className={`tile-change num ${signClass(t.change)}`}
              title={t.change_unit === "bp" ? "Change from the previous value, in basis points (0.01 percentage point)" : "Change from the previous value"}>
          {changeText(t)}
        </span>
        <Spark values={t.spark} width={72} height={20} />
      </div>
      <div className={`tile-date ${late ? "late" : ""}`}>{fdate(t.date)}{t.days_old > 0 && !late ? ` · ${t.days_old} day${t.days_old > 1 ? "s" : ""} old` : ""}</div>
      {t.note && <div className={`tile-note ${late ? "late" : ""}`}>{t.note}</div>}
    </>
  );
  return t.link
    ? <Link to={t.link} className="card lift tile" data-area="research" title="Open the volatility page">{body}</Link>
    : <div className="card tile">{body}</div>;
}

function TileSkeleton() {
  return (
    <div className="card tile" aria-hidden>
      <div className="sk" style={{ width: "60%", height: 11 }} />
      <div className="sk" style={{ width: "75%", height: 22, margin: "8px 0" }} />
      <div className="sk" style={{ width: "100%", height: 16 }} />
      <div className="sk" style={{ width: "45%", height: 10, marginTop: 8 }} />
    </div>
  );
}

function MarketToday({ tiles }: { tiles: { data?: { as_of: string; tiles: Tile[] }; error?: string; loading: boolean } }) {
  const d = tiles.data;
  return (
    <section>
      <div className="card-head ov-head">
        <h2>Market today</h2>
        <span className="hint">{d ? `latest NSE session ${fdate(d.as_of)} · each figure shows its own date · change is from the previous value` : "latest values on file"}</span>
      </div>
      {tiles.error && !d && <div className="muted small">Market figures are not available: {tiles.error}</div>}
      {!d && !tiles.error && (
        <div role="status" aria-label="Loading market figures" className="tiles">{Array.from({ length: 8 }, (_, i) => <TileSkeleton key={i} />)}</div>
      )}
      {d && (["India", "World"] as const).map((g) => {
        const rows = d.tiles.filter((t) => t.group === g);
        if (!rows.length) return null;
        return (
          <div key={g} className="tile-group">
            <h3>{g === "India" ? "Indian market" : "Outside forces"}</h3>
            <div className="tiles">{rows.map((t) => <TileCard key={t.key} t={t} />)}</div>
          </div>
        );
      })}
    </section>
  );
}

// ------------------------------------------------------------------ jump back in

function JumpBackIn() {
  const runs = useFetch<any[]>("/runs");
  const fwd = useFetch<any[]>("/forward");
  const items: { key: string; to: string; kind: string; name: string; date: ReactNode; net: number | null }[] = [];
  for (const f of (fwd.data ?? []).slice(0, 2)) {
    items.push({ key: `f-${f.id}`, to: "/forward", kind: "Forward test", name: f.name ?? f.id, date: <>data through {fdate(f.data_through)}</>, net: f.forward?.net_pnl ?? null });
  }
  for (const r of (runs.data ?? []).slice(0, 4 - items.length)) {
    items.push({ key: `r-${r.id}`, to: `/backtest/${r.id}`, kind: "Saved run", name: r.name ?? r.id, date: <>{fdate(r.start)} to {fdate(r.end)}</>, net: r.net_pnl ?? null });
  }
  if (!items.length) return null;
  return (
    <section data-area="backtest">
      <h3 className="area-label">Jump back in</h3>
      <div className="jump">
        {items.map((it) => (
          <Link key={it.key} to={it.to} className="card lift jump-card">
            <div className="jump-kind">{it.kind}</div>
            <div className="jump-name" title={it.name}>{it.name}</div>
            <div className="muted small">{it.date}</div>
            <div className={`jump-net num ${signClass(it.net)}`}>{it.net == null ? "–" : <>net {it.net > 0 ? "+" : ""}{inr(it.net)}</>}</div>
          </Link>
        ))}
      </div>
    </section>
  );
}

// ------------------------------------------------------------------ data status

type Fresh = "fresh" | "behind" | "missing";
const FRESH_TEXT: Record<Fresh, string> = { fresh: "up to date", behind: "behind", missing: "missing" };

function Pill({ name, state, detail, fresh }: { name: string; state: Fresh; detail: string; fresh?: string }) {
  const text = state === "fresh" && fresh ? fresh : FRESH_TEXT[state];
  return (
    <span className={`pill ${state}`} title={`${name}: ${text}${detail ? ` (${detail})` : ""}`}>
      <i aria-hidden /><b>{name}</b><span>{text}</span>{detail && <span className="muted">· {detail}</span>}
    </span>
  );
}

/** Freshness against the newest NSE daily file on disk (the only calendar the app holds); nothing is guessed. */
function DataStatus({ s }: { s: any }) {
  const newest: string | null = (s.eod ?? []).reduce((m: string | null, r: any) => (r.To && (!m || r.To > m) ? r.To : m), null);
  const ref = newest ?? s.archive_last_day ?? null;
  const groups = new Map<string, any[]>();
  for (const r of s.minute ?? []) {
    const k = String(r.Dataset).split(" ")[0];
    groups.set(k, [...(groups.get(k) ?? []), r]);
  }
  const minute = [...groups.entries()].map(([name, rows]) => {
    const ends = rows.map((r) => r.To).filter(Boolean) as string[];
    const missing = ends.length < rows.length || !ends.length;
    const to = ends.length ? ends.reduce((a, b) => (a < b ? a : b)) : null;
    const state: Fresh = missing ? "missing" : ref && to! < ref ? "behind" : "fresh";
    return { name, state, detail: missing ? (to ? `part missing, ends ${fdate(to)}` : "none on disk") : `ends ${fdate(to)}` };
  });
  const daily = (s.eod ?? []).map((r: any) => ({
    name: String(r.Dataset).replace(/^NSE /, "").replace(/ \(daily\)$/, ""),
    state: (!r.To || !r.Sessions ? "missing" : newest && r.To < newest ? "behind" : "fresh") as Fresh,
    detail: r.To ? `to ${fdate(r.To)}` : "none on disk",
    fresh: "newest file", // the app has no calendar beyond these files, so it cannot say whether NSE has published more
  }));
  return (
    <section className="card">
      <div className="card-head"><h2>Data status</h2>
        <span className="hint">{ref ? `compared with the newest NSE daily file, ${fdate(ref)}` : "no NSE daily files to compare with"}</span></div>
      <div className="status-block">
        <div className="status-title">Minute data <span className="muted small">from your archive, used by the backtester</span></div>
        <div className="pills">{minute.map((p) => <Pill key={p.name} {...p} />)}
          {!minute.length && <Pill name="Minute cache" state="missing" detail="none on disk" />}</div>
        {s.archive_lag_sessions > 0 && s.archive_last_day && (
          <div className="muted small">The archive ends {fdate(s.archive_last_day)}, {s.archive_lag_sessions} NSE session{s.archive_lag_sessions > 1 ? "s" : ""} before the newest daily file.</div>
        )}
      </div>
      <div className="status-block">
        <div className="status-title">Daily data <span className="muted small">from NSE, used for stocks, portfolio and lot sizes</span></div>
        <div className="pills">{daily.map((p: any) => <Pill key={p.name} {...p} />)}</div>
      </div>
      <details className="status-details">
        <summary className="small">Every dataset, with first and last dates</summary>
        <div className="grid cols-2" style={{ marginTop: 10 }}>
          <div className="card flush">
            <div className="card-head" style={{ padding: "14px 18px 0" }}><h2>Minute data</h2><span className="hint">from your archive, used by the backtester</span></div>
            <DataTable rows={s.minute} cols={COLS} />
          </div>
          <div className="card flush">
            <div className="card-head" style={{ padding: "14px 18px 0" }}><h2>Daily data</h2><span className="hint">from NSE, used for stocks, portfolio and lot sizes</span></div>
            <DataTable rows={s.eod} cols={COLS} />
          </div>
        </div>
      </details>
      <div className="muted small" style={{ marginTop: 10 }}>
        Archive <code>{s.archive_dir}</code> (read-only) · cache and downloads <code>{s.data_dir}</code> · refresh with{" "}
        <code>uv run fnolab cache</code> and <code>uv run fnolab eod</code>
      </div>
    </section>
  );
}

// ------------------------------------------------------------------ page

let introPlayed = false;

export default function Overview() {
  const { data: s, error, reload } = useFetch("/status");
  const tiles = useFetch<{ as_of: string; tiles: Tile[] }>("/market/tiles");
  const refresh = useRefresh(() => { reload(); tiles.reload(); });
  // sections rise in one after another on the first load only (not on every return to this page)
  const [intro, setIntro] = useState(!introPlayed);
  useEffect(() => {
    const t = window.setTimeout(() => { introPlayed = true; setIntro(false); }, 1500);
    return () => clearTimeout(t);
  }, []);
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
      {s && (
        <div className="ov-banners">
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
        </div>
      )}
      <div className={`stack ov ${intro ? "stagger" : ""}`}>
        <MarketToday tiles={tiles} />
        <JumpBackIn />
        <section>
          {LINKS.map((g) => (
            <div key={g.area} data-area={g.area} className="tool-group">
              <h3 className="area-label">{g.label}</h3>
              <div className="linkcards">
                {g.items.map(([to, icon, t, d]) => (
                  <Link key={to} to={to} className="card linkcard tool" data-area={g.area}>
                    <span className="tool-icon"><Icon d={ICON[icon]} /></span>
                    <span><span className="t">{t}</span><span className="d">{d}</span></span>
                  </Link>
                ))}
              </div>
            </div>
          ))}
        </section>
        {!s && !error && <Loading what="Checking your data" shape="table" />}
        {s && <DataStatus s={s} />}
      </div>
    </>
  );
}
