import { useMemo, useRef, useState } from "react";
import { Chart, signedBarOption } from "../components/Chart";
import { DataTable, Empty, ErrorBox, Findings, Loading, Metric, Tabs } from "../components/ui";
import { api, fdate, inr, num, pct, signClass, signed } from "../lib";
import "./backtesting.css";

/** Whole numbers while a count of things counts up. */
const whole = (x: number | null | undefined) => num(x == null ? x : Math.round(x), 0);
const adverse = (x: number | null | undefined) => (x != null ? signed(x, 2, "%") : "–");

const FIELDS: [string, string][] = [["symbol", "Trading symbol"], ["time", "Trade time"], ["side", "Buy / sell"], ["qty", "Quantity"], ["price", "Price"]];

export default function Journal() {
  const [parsed, setParsed] = useState<any>(null);
  const [mapping, setMapping] = useState<any>({});
  const [res, setRes] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [tab, setTab] = useState("Findings");
  const fileRef = useRef<HTMLInputElement>(null);

  async function upload(f: File | undefined) {
    if (!f) return;
    setErr(null); setRes(null);
    try { const r = await api.upload("/journal/parse", f); setParsed({ ...r, name: f.name }); setMapping(r.mapping); } catch (e: any) { setErr(e.message); }
    if (fileRef.current) fileRef.current.value = "";
  }
  async function analyse() {
    setBusy(true); setErr(null);
    try {
      const rows = parsed.rows.map((r: any) => Object.fromEntries(FIELDS.map(([k]) => [k, r[mapping[k]]])));
      setRes(await api.post("/journal/analyse", { rows }));
      setTab("Findings");
    } catch (e: any) { setErr(e.message); }
    setBusy(false);
  }
  const s = res?.summary;
  const hours = useMemo(() => res?.by_hour?.length && signedBarOption(res.by_hour.map((h: any) => `${String(h.hour).padStart(2, "0")}:00`), res.by_hour.map((h: any) => h.net_pnl), "Net P&L", inr), [res]);

  return (
    <>
      <div className="page-head">
        <div><h1>Trade journal</h1><div className="sub">Upload your broker tradebook to see what your real fills cost against the minute data, and your results after charges.</div></div>
        <div className="row"><input ref={fileRef} type="file" accept=".csv,.xlsx" hidden onChange={(e) => upload(e.target.files?.[0])} />
          <button className="btn primary" onClick={() => fileRef.current?.click()}>Upload tradebook</button></div>
      </div>
      {err && <ErrorBox error={err} />}
      {!parsed && !res && (
        <div className="card">
          <Empty icon="upload" title="No tradebook loaded" action={<button className="btn primary" onClick={() => fileRef.current?.click()}>Upload tradebook</button>}>
            A CSV or Excel export with one row per fill: trading symbol (for example NIFTY26DEC25000CE), time, buy or sell, quantity and price.
          </Empty>
          <p className="muted small bt-note">Fill quality is measured for NIFTY, BANKNIFTY and SENSEX contracts, which have minute data. Stock and other index F&O trades are still read for P&L and charges. The file stays on this machine.</p>
        </div>
      )}
      {parsed && (
        <div className="card" style={{ marginBottom: 16 }}>
          <div className="card-head"><h2>Map the columns of {parsed.name}</h2><span className="hint">{parsed.rows.length.toLocaleString("en-IN")} rows read</span></div>
          <div className="form-grid">
            {FIELDS.map(([k, label]) => (
              <label className="field" key={k}><span>{label}</span>
                <select value={mapping[k] ?? ""} onChange={(e) => setMapping({ ...mapping, [k]: e.target.value || null })}>
                  <option value="">Choose a column</option>{parsed.columns.map((c: string) => <option key={c}>{c}</option>)}
                </select></label>
            ))}
            <div className="row"><button className="btn primary" disabled={busy || FIELDS.some(([k]) => !mapping[k])} onClick={analyse}>{busy ? "Analysing…" : "Analyse"}</button></div>
          </div>
        </div>
      )}
      {busy && !res && <Loading what="Matching fills to minute data" shape="page" />}
      {res && (
        <div className="stack stagger">
          <div className="metrics">
            <Metric label="Fills" n={s.fills} fmt={whole} sub={`${num(s.matched ?? 0, 0)} matched to a minute bar${s.no_minute_data ? `, ${num(s.no_minute_data, 0)} without minute data` : ""}`} />
            <Metric label="Cost against mid-range" n={s.avg_adverse_pct} fmt={adverse} sub={s.adverse_rupees != null ? `${inr(s.adverse_rupees)} in total` : "no matched fills"} />
            <Metric label="Round trips" n={s.round_trips ?? 0} fmt={whole} sub={s.win_rate_pct != null ? `${pct(s.win_rate_pct)} winners` : undefined} />
            <Metric label="Gross P&L" n={s.gross_pnl} fmt={inr} cls={signClass(s.gross_pnl)} />
            <Metric label="Estimated charges" n={s.costs} fmt={inr} />
            <Metric label="Net P&L" n={s.net_pnl} fmt={inr} cls={signClass(s.net_pnl)} />
          </div>
          <div className="card">
            <Tabs tabs={["Findings", "Fills", "Round trips", "By hour"]} value={tab} onChange={setTab} />
            {tab === "Findings" && <><Findings items={res.findings} />
              <p className="muted small" style={{ marginTop: 12 }}>"Cost against mid-range" compares your price with the middle of that minute's high and low. The data has no bid or ask, so treat it as a consistent yardstick, not an exact spread. Open positions without a closing fill are left out of round trips.</p></>}
            {tab === "Fills" && <DataTable rows={res.fills} pageSize={50} cols={[
              { key: "time", label: "Time", render: (r: any) => fdate(r.time) }, { key: "symbol", label: "Symbol" }, { key: "side", label: "Side" },
              { key: "qty", label: "Qty", align: "r", render: (r: any) => num(r.qty, 0) }, { key: "price", label: "Your price", align: "r", render: (r: any) => num(r.price, 2) },
              { key: "bar_low", label: "Minute low", align: "r", render: (r: any) => num(r.bar_low, 2) }, { key: "bar_high", label: "Minute high", align: "r", render: (r: any) => num(r.bar_high, 2) },
              { key: "adverse_pct", label: "Cost vs mid", align: "r", render: (r: any) => <span className={r.adverse_pct > 0 ? "down" : r.adverse_pct < 0 ? "up" : ""}>{signed(r.adverse_pct, 2, "%")}</span> },
              { key: "status", label: "Match" },
            ]} />}
            {tab === "Round trips" && (res.round_trips.length ? <DataTable rows={res.round_trips} pageSize={50} cols={[
              { key: "entry_time", label: "Entry", render: (r: any) => fdate(r.entry_time) }, { key: "symbol", label: "Symbol" }, { key: "side", label: "Side" },
              { key: "qty", label: "Qty", align: "r", render: (r: any) => num(r.qty, 0) }, { key: "entry_price", label: "Entry price", align: "r", render: (r: any) => num(r.entry_price, 2) },
              { key: "exit_time", label: "Exit", render: (r: any) => fdate(r.exit_time) }, { key: "exit_price", label: "Exit price", align: "r", render: (r: any) => num(r.exit_price, 2) },
              { key: "costs", label: "Charges", align: "r", render: (r: any) => inr(r.costs) },
              { key: "net_pnl", label: "Net P&L", align: "r", render: (r: any) => <span className={signClass(r.net_pnl)}>{inr(r.net_pnl)}</span> },
            ]} /> : <Empty icon="search" title="No closed round trips">Every position in this file is still open, or has no closing fill, so there is nothing to pair up yet.</Empty>)}
            {tab === "By hour" && (hours ? <><h3>Net P&L by hour of exit (₹)</h3><Chart option={hours} height={240} label="Net profit and loss by hour of exit" /></> : <Empty icon="chart" title="No closed round trips">Results by hour are measured on closed round trips, and this file has none.</Empty>)}
          </div>
        </div>
      )}
    </>
  );
}
