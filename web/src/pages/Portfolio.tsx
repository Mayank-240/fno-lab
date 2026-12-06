import { DragEvent, useEffect, useMemo, useRef, useState } from "react";
import { Chart, hbarOption, heatmapOption, Legend, lineOption, signedBarOption } from "../components/Chart";
import { DataTable, Empty, ErrorBox, Findings, Loading, Metric, Skeleton, Tabs } from "../components/ui";
import { api, fdate, heat, inr, num, pct, signClass, signed, useLocal } from "../lib";
import "./research2.css";

type Holding = { symbol: string; qty: number | ""; avg_price: number | "" };
type Position = { symbol: string; expiry: string; strike: number | ""; type: string; qty: number | ""; avg_price: number | "" };
const toNum = (v: string): number | "" => (v.trim() === "" || Number.isNaN(+v) ? "" : +v);
/** Fixed shading scales (percent): a gain on cost or a one-year return of this size or more gets the strongest tint. */
const PNL_SCALE = 50, RET_SCALE = 50;
// formatters for figures that count up
const inrN = (v: number | null | undefined) => inr(v);
const int0 = (v: number | null | undefined) => num(v == null ? v : Math.round(v), 0);
const dec2 = (v: number | null | undefined) => num(v, 2);
const pct0 = (v: number | null | undefined) => pct(v, 0);
const sgn1 = (v: number | null | undefined) => signed(v, 1, "%");
const UPLOAD_ICON = "M12 16V4M7 9l5-5 5 5M4 20h16";

export default function Portfolio() {
  const [holdings, setHoldings] = useLocal<Holding[]>("fnolab-holdings", []);
  const [positions, setPositions] = useLocal<Position[]>("fnolab-positions", []);
  const [parsed, setParsed] = useState<any>(null);
  const [mapping, setMapping] = useState<any>({});
  const [res, setRes] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [tab, setTab] = useState("Findings");
  const [importing, setImporting] = useState(false);
  const [skipped, setSkipped] = useState<any[] | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  // sections rise in once per analysis of a newly loaded portfolio (first load, upload, import), not on every edit;
  // only blocks without inputs are re-keyed, so typing in the tables never loses focus
  const fresh = useRef(true);
  const [gen, setGen] = useState(0);
  useEffect(() => {
    if (!res) { fresh.current = true; return; }
    if (fresh.current) { fresh.current = false; setGen((g) => g + 1); }
  }, [res]);
  // drop zone: count enter/leave so moving over child elements does not flicker the highlight
  const [over, setOver] = useState(false);
  const depth = useRef(0);
  const dropProps = {
    onDragEnter: (e: DragEvent) => { e.preventDefault(); depth.current += 1; setOver(true); },
    onDragOver: (e: DragEvent) => { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; },
    onDragLeave: (e: DragEvent) => { e.preventDefault(); depth.current = Math.max(0, depth.current - 1); if (!depth.current) setOver(false); },
    onDrop: (e: DragEvent) => { e.preventDefault(); depth.current = 0; setOver(false); upload(e.dataTransfer.files?.[0]); },
  };
  const dropZone = (compact: boolean) => (
    <div className={`r2-drop${compact ? " compact" : ""}${over ? " over" : ""}`} {...dropProps}>
      <div className="r2-drop-art"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden><path d={UPLOAD_ICON} /></svg></div>
      <div className="r2-drop-t">Drop your holdings file here or <button type="button" className="r2-choose" onClick={() => fileRef.current?.click()}>choose a file</button></div>
      {!compact && <div className="small">CSV or Excel with a symbol column and a quantity column; title rows above the header are skipped.</div>}
    </div>
  );

  const cleanH = useMemo(() => holdings.filter((h) => h.symbol.trim() && h.qty !== "" && h.qty !== 0).map((h) => ({ symbol: h.symbol.trim().toUpperCase(), qty: +h.qty, avg_price: h.avg_price === "" ? null : +h.avg_price })), [holdings]);
  const cleanP = useMemo(() => positions.filter((p) => p.symbol.trim() && /^\d{4}-\d{2}-\d{2}$/.test(p.expiry) && p.qty !== "" && p.qty !== 0 && (p.type === "FUT" || p.strike !== ""))
    .map((p) => ({ symbol: p.symbol.trim().toUpperCase(), expiry: p.expiry, strike: p.type === "FUT" ? 0 : +p.strike, type: p.type, qty: +p.qty, avg_price: p.avg_price === "" ? 0 : +p.avg_price })), [positions]);
  const key = JSON.stringify([cleanH, cleanP]);

  useEffect(() => {
    if (!cleanH.length && !cleanP.length) { setRes(null); return; }
    let live = true;
    const t = setTimeout(() => {
      setBusy(true); setErr(null);
      api.post("/portfolio/analyse", { holdings: cleanH, positions: cleanP })
        .then((r) => live && setRes(r), (e) => live && setErr(e.message)).finally(() => live && setBusy(false));
    }, 500);
    return () => { live = false; clearTimeout(t); };
  }, [key]); // eslint-disable-line

  async function upload(f: File | undefined) {
    if (!f) return;
    setErr(null);
    try { const r = await api.upload("/portfolio/parse", f); setParsed({ ...r, name: f.name }); setMapping(r.mapping); } catch (e: any) { setErr(e.message); }
    if (fileRef.current) fileRef.current.value = "";
  }
  function applyUpload() {
    const rows: Holding[] = parsed.rows.map((r: any) => ({
      symbol: String(r[mapping.symbol] ?? "").toUpperCase().trim().replace(/-(EQ|BE|BZ)$/, ""),
      qty: toNum(String(r[mapping.qty] ?? "").replace(/,/g, "")),
      avg_price: mapping.avg_price ? toNum(String(r[mapping.avg_price] ?? "").replace(/,/g, "")) : "",
    })).filter((h: Holding) => h.symbol && h.symbol !== "NAN" && h.qty !== "");
    setHoldings(rows);
    fresh.current = true;
    setParsed(null);
    setTab("Findings");
  }
  async function importKite() {
    if (!window.confirm("This asks Zerodha Kite for your holdings and open positions, using the login that marketdata_service already has. It only reads; it cannot place or change orders. Continue?")) return;
    setImporting(true); setErr(null); setSkipped(null);
    try {
      const r = await api.post("/portfolio/import/kite");
      setHoldings(r.holdings.map((h: any) => ({ symbol: h.symbol, qty: h.qty, avg_price: h.avg_price ?? "" })));
      setPositions(r.positions.map((x: any) => ({ symbol: x.symbol, expiry: x.expiry, strike: x.strike, type: x.type, qty: x.qty, avg_price: x.avg_price })));
      setSkipped(r.skipped);
      fresh.current = true;
      setParsed(null);
      setTab("Findings");
    } catch (e: any) { setErr(e.message); } finally { setImporting(false); }
  }
  const setH = (i: number, patch: Partial<Holding>) => setHoldings(holdings.map((h, k) => (k === i ? { ...h, ...patch } : h)));
  const setP = (i: number, patch: Partial<Position>) => setPositions(positions.map((p, k) => (k === i ? { ...p, ...patch } : p)));

  const eq = res?.equity, fo = res?.fo;
  const full = eq && eq.total_value != null;
  // rows to analyse but no answer yet (the request waits 500 ms after the last edit, so `busy` alone starts late)
  const pending = busy || ((cleanH.length > 0 || cleanP.length > 0) && !res && !err);
  const weights = useMemo(() => full && hbarOption(eq.table.map((r: any) => r.symbol), eq.table.map((r: any) => +r.weight.toFixed(1)), "Weight", (v) => pct(v)), [eq]); // eslint-disable-line
  const sectors = useMemo(() => full && hbarOption(eq.sectors.map((r: any) => r.sector), eq.sectors.map((r: any) => +r.weight.toFixed(1)), "Weight", (v) => pct(v)), [eq]); // eslint-disable-line
  const curve = useMemo(() => full && lineOption(eq.curve, "d", [{ key: "portfolio", name: "Today's mix" }, { key: "bench", name: "Nifty 50" }], { yFmt: (v) => num(v, 1), axisFmt: (v) => num(v, 0) }), [eq]); // eslint-disable-line
  const corr = useMemo(() => full && eq.corr.symbols.length > 1 && heatmapOption(eq.corr.symbols, eq.corr.symbols, eq.corr.matrix, { fmt: (v) => num(v, 2), symmetric: [-1, 1] }), [eq]); // eslint-disable-line

  return (
    <>
      <div className="page-head">
        <div><h1>Portfolio review</h1><div className="sub">Your holdings stay on this machine: prices come from whole-market files already downloaded, so no symbol is looked up online.</div></div>
        <div className="row">
          <input ref={fileRef} type="file" accept=".csv,.xlsx" hidden onChange={(e) => upload(e.target.files?.[0])} />
          <button className="btn primary" onClick={() => fileRef.current?.click()}>Upload holdings file</button>
          <button className="btn" disabled={importing} onClick={importKite} title="Reads holdings and positions from Zerodha Kite. This is the one feature that contacts your broker; it is read-only.">{importing ? "Importing…" : "Import from Kite"}</button>
          {holdings.length > 0 && <button className="btn" onClick={() => { if (window.confirm("Remove all holdings from this page?")) setHoldings([]); }}>Clear</button>}
        </div>
      </div>
      {err && <ErrorBox error={err} />}
      {skipped && (
        <div className="banner info">
          <div>
            <b>Imported from Kite</b> (read-only; the one feature here that contacts your broker).{" "}
            {skipped.length === 0 ? "Everything was mapped." : `${skipped.length} item(s) were left out: `}
            {skipped.map((x: any) => `${x.symbol} (${x.reason})`).join("; ")}
            {" "}<button className="btn ghost" onClick={() => setSkipped(null)}>Dismiss</button>
          </div>
        </div>
      )}

      {parsed && (
        <div className="card" style={{ marginBottom: 16 }}>
          <div className="card-head"><h2>Map the columns of {parsed.name}</h2><span className="hint">{parsed.rows.length} rows read</span></div>
          <div className="form-grid">
            {[["symbol", "NSE symbol"], ["qty", "Quantity"], ["avg_price", "Average cost (optional)"]].map(([k, label]) => (
              <label className="field" key={k}><span>{label}</span>
                <select value={mapping[k] ?? ""} onChange={(e) => setMapping({ ...mapping, [k]: e.target.value || null })}>
                  <option value="">{k === "avg_price" ? "None" : "Choose a column"}</option>
                  {parsed.columns.map((c: string) => <option key={c}>{c}</option>)}
                </select>
              </label>
            ))}
            <div className="row"><button className="btn primary" disabled={!mapping.symbol || !mapping.qty} onClick={applyUpload}>Use these holdings</button><button className="btn" onClick={() => setParsed(null)}>Cancel</button></div>
          </div>
          <div className="table-wrap" style={{ marginTop: 12, maxHeight: 200 }}>
            <table><thead><tr>{parsed.columns.map((c: string) => <th key={c}>{c}</th>)}</tr></thead>
              <tbody>{parsed.rows.slice(0, 5).map((r: any, i: number) => <tr key={i}>{parsed.columns.map((c: string) => <td key={c}>{r[c] ?? ""}</td>)}</tr>)}</tbody></table>
          </div>
        </div>
      )}

      {holdings.length === 0 && positions.length === 0 && !parsed && (
        <div className="card appear">
          {dropZone(false)}
          <p className="muted" style={{ textAlign: "center", margin: "14px 0 10px" }}><b>No holdings yet.</b> Upload a CSV or Excel file with a symbol column and a quantity column (title rows above the header are skipped), or add rows by hand.</p>
          <div className="row" style={{ justifyContent: "center" }}>
            <button className="btn" onClick={() => { setHoldings([{ symbol: "", qty: "", avg_price: "" }]); setTab("Holdings"); }}>Add holdings by hand</button>
            <button className="btn" onClick={() => { setPositions([{ symbol: "", expiry: "", strike: "", type: "CE", qty: "", avg_price: "" }]); setTab("F&O positions"); }}>Add F&O positions</button>
          </div>
        </div>
      )}

      {(holdings.length > 0 || positions.length > 0) && (
        <div className="stack">
          {!res && !err && cleanH.length > 0 && <Skeleton shape="metrics" />}
          {full && (
            <div className="metrics appear" key={`m${gen}`}>
              <Metric label="Value" n={eq.total_value} fmt={inrN} sub={`closing prices of ${fdate(eq.as_of)}`} />
              <Metric label="Gain on cost" {...(eq.total_cost ? { n: eq.total_value - eq.total_cost, fmt: inrN } : { value: "–" })} cls={eq.total_cost ? signClass(eq.total_value - eq.total_cost) : ""}
                      sub={eq.total_cost ? signed((eq.total_value / eq.total_cost - 1) * 100, 1, "%") : "needs average cost"} />
              <Metric label="Holdings" n={eq.table.length} fmt={int0} sub={`effective ${num(eq.effective_n, 1)} by weight`} />
              <Metric label="Beta vs Nifty 50" n={eq.beta} fmt={dec2} />
              <Metric label="Volatility (1y)" n={eq.vol_1y} fmt={pct0} sub={`Nifty 50: ${pct(eq.bench_vol_1y, 0)}`} />
              <Metric label="Mix over past year" n={eq.ret_1y} fmt={sgn1} cls={signClass(eq.ret_1y)} sub={`Nifty 50: ${signed(eq.bench_ret_1y, 1, "%")}`} />
            </div>
          )}
          <div className="card">
            <div className="row">
              <div style={{ flex: 1, minWidth: 0 }}><Tabs tabs={["Findings", "Mix", "Risk", "Holdings", "F&O positions", "What-if", "Stress"]} value={tab} onChange={setTab} /></div>
              {busy && <span className="spinner" style={{ marginBottom: 16 }} />}
            </div>
            {tab === "Findings" && (
              !eq ? (pending ? <Loading what="Analysing" shape="table" /> : <Empty icon="search" title="No findings yet" action={<button className="btn" onClick={() => setTab("Holdings")}>Go to holdings</button>}>Add equity holdings on the Holdings tab to see findings.</Empty>) : (
                <>
                  <div className="appear" key={`f${gen}`}><Findings items={eq.findings} /></div>
                  <p className="muted small" style={{ marginTop: 14 }}>Fixed rules applied to prices, weights and sectors. They cannot see your goals, time horizon, tax position or the companies' fundamentals, and they are not buy or sell advice.</p>
                  <details className="muted small"><summary>Thresholds used</summary><pre style={{ marginTop: 8 }}>{Object.entries(res.rules).map(([k, v]) => `${k}: ${v}`).join("\n")}</pre></details>
                </>
              )
            )}
            {tab === "Mix" && (!full ? (pending && !eq ? <Loading what="Analysing" shape="chart" /> : <Empty icon="chart" title="No matched holdings">Add equity holdings whose symbols are in NSE data to see how the money is spread.</Empty>) : (
              <div className="grid cols-2">
                <div><h3>Weight by holding (%)</h3><Chart option={weights as any} height={Math.max(180, 26 * eq.table.length + 12)} label="Portfolio weight of each holding" /></div>
                <div><h3>Weight by sector (%)</h3><Chart option={sectors as any} height={Math.max(180, 26 * eq.sectors.length + 12)} label="Portfolio weight of each sector" />
                  <p className="muted small">Sectors come from NSE's Nifty 500 list; stocks outside it show as "Not in Nifty 500".</p></div>
              </div>
            ))}
            {tab === "Risk" && (!full ? (pending && !eq ? <Loading what="Analysing" shape="chart" /> : <Empty icon="chart" title="No matched holdings">Add equity holdings whose symbols are in NSE data to see how the mix would have moved.</Empty>) : (
              <div className="stack">
                <div><h3>How today's mix would have moved over three years (start = 100)</h3>
                  <Legend items={[{ name: "Today's mix", slot: 1 }, { name: "Nifty 50", slot: 2 }]} />
                  <Chart option={curve as any} height={300} label="Indexed value of the current portfolio mix against the Nifty 50" />
                  <p className="muted small">Hindsight on current weights, rebalanced daily. Worst fall {pct(eq.max_drawdown, 0)} against the Nifty 50's {pct(eq.bench_max_drawdown, 0)}. It is not your actual return history.</p></div>
                {corr && <div><h3>Correlation of daily returns, one year</h3><Chart option={corr as any} height={Math.max(260, 34 * eq.corr.symbols.length + 50)} label="Correlation matrix of holdings" />
                  <p className="muted small">Blue moves together, red moves opposite, grey is unrelated.</p></div>}
              </div>
            ))}
            {tab === "Holdings" && (
              <div className="stack">
                {holdings.length === 0 ? (
                  <Empty icon="inbox" title="No holdings on this list">Use "Add holding" below, or drop a file.</Empty>
                ) : (
                <div className="table-wrap">
                  <table>
                    <thead><tr><th>Symbol</th><th className="r">Quantity</th><th className="r">Average cost</th><th className="r">Close</th><th className="r">Value</th><th className="r">Weight</th><th className="r">Gain on cost</th><th className="r">1y return</th><th>Sector</th><th /></tr></thead>
                    <tbody>
                      {holdings.map((h, i) => {
                        const a = full ? eq.table.find((r: any) => r.symbol === h.symbol.trim().toUpperCase()) : null;
                        const missing = eq?.unmatched?.includes(h.symbol.trim().toUpperCase());
                        return (
                          <tr key={i}>
                            <td><input aria-label="Symbol" style={{ width: 130, textTransform: "uppercase" }} value={h.symbol} onChange={(e) => setH(i, { symbol: e.target.value })} /></td>
                            <td className="r"><input aria-label="Quantity" type="number" style={{ width: 100, textAlign: "right" }} value={h.qty} onChange={(e) => setH(i, { qty: toNum(e.target.value) })} /></td>
                            <td className="r"><input aria-label="Average cost" type="number" style={{ width: 110, textAlign: "right" }} value={h.avg_price} onChange={(e) => setH(i, { avg_price: toNum(e.target.value) })} /></td>
                            {missing ? <td colSpan={6} className="down">Not found in NSE data; left out</td> : <>
                              <td className="r">{a ? num(a.close, 2) : "–"}</td><td className="r">{a ? inr(a.value) : "–"}</td>
                              <td className="r">{a ? <span className="r2-weight">{pct(a.weight)}<i style={{ width: `${Math.min(100, Math.max(0, a.weight ?? 0))}%` }} /></span> : "–"}</td>
                              <td className={`r heat ${signClass(a?.pnl_pct)}`} style={a ? heat(a.pnl_pct, PNL_SCALE) : undefined}>{a ? signed(a.pnl_pct, 1, "%") : "–"}</td>
                              <td className={`r heat ${signClass(a?.ret_1y)}`} style={a ? heat(a.ret_1y, RET_SCALE) : undefined}>{a ? signed(a.ret_1y, 1, "%") : "–"}</td>
                              <td>{a?.sector ?? "–"}</td></>}
                            <td><button className="btn ghost" aria-label={`Remove ${h.symbol || "row"}`} onClick={() => setHoldings(holdings.filter((_, k) => k !== i))}>Remove</button></td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
                )}
                <div className="row"><button className="btn" onClick={() => setHoldings([...holdings, { symbol: "", qty: "", avg_price: "" }])}>Add holding</button>
                  <span className="muted small">Kept in this browser only. "Days to sell" in the findings assumes you trade 10% of a stock's average daily turnover.
                    Weight bars show each holding's share of the whole; gain on cost and 1-year return are shaded up to ±{PNL_SCALE}%.</span></div>
                {!parsed && dropZone(true)}
              </div>
            )}
            {tab === "What-if" && <WhatIf holdings={cleanH} positions={cleanP} onApply={(h, p2) => { setHoldings(h); setPositions(p2); setTab("Findings"); }} />}
            {tab === "Stress" && <Stress holdings={cleanH} positions={cleanP} />}
            {tab === "F&O positions" && (
              <div className="stack">
                <p className="muted">Open futures and options on NSE. Quantity is in shares or units, negative for short. Marked at the latest settlement price.</p>
                {positions.length === 0 ? (
                  <Empty icon="inbox" title="No futures or options positions">Use "Add position" below, or import them from Kite.</Empty>
                ) : (
                <div className="table-wrap">
                  <table>
                    <thead><tr><th>Symbol</th><th>Expiry</th><th>Type</th><th className="r">Strike</th><th className="r">Quantity</th><th className="r">Average price</th><th /></tr></thead>
                    <tbody>
                      {positions.map((p, i) => (
                        <tr key={i}>
                          <td><input aria-label="Symbol" style={{ width: 130, textTransform: "uppercase" }} value={p.symbol} onChange={(e) => setP(i, { symbol: e.target.value })} /></td>
                          <td><input aria-label="Expiry" type="date" style={{ width: 150 }} value={p.expiry} onChange={(e) => setP(i, { expiry: e.target.value })} /></td>
                          <td><select aria-label="Type" style={{ width: 80 }} value={p.type} onChange={(e) => setP(i, { type: e.target.value })}><option>CE</option><option>PE</option><option>FUT</option></select></td>
                          <td className="r"><input aria-label="Strike" type="number" disabled={p.type === "FUT"} style={{ width: 100, textAlign: "right" }} value={p.type === "FUT" ? "" : p.strike} onChange={(e) => setP(i, { strike: toNum(e.target.value) })} /></td>
                          <td className="r"><input aria-label="Quantity" type="number" style={{ width: 100, textAlign: "right" }} value={p.qty} onChange={(e) => setP(i, { qty: toNum(e.target.value) })} /></td>
                          <td className="r"><input aria-label="Average price" type="number" style={{ width: 110, textAlign: "right" }} value={p.avg_price} onChange={(e) => setP(i, { avg_price: toNum(e.target.value) })} /></td>
                          <td><button className="btn ghost" aria-label="Remove position" onClick={() => setPositions(positions.filter((_, k) => k !== i))}>Remove</button></td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                )}
                <div className="row"><button className="btn" onClick={() => setPositions([...positions, { symbol: "", expiry: "", strike: "", type: "CE", qty: "", avg_price: "" }])}>Add position</button></div>
                {fo?.missing?.length > 0 && <div className="banner warning"><div><b>Not in the latest NSE F&O file, left out:</b> {fo.missing.join("; ")}</div></div>}
                {fo?.totals && (
                  <>
                    <div className="metrics">
                      <Metric label="Open P&L" n={fo.totals.pnl} fmt={inrN} cls={signClass(fo.totals.pnl)} sub={`settlement of ${fdate(fo.as_of)}`} />
                      <Metric label="Theta per day" n={fo.totals.theta} fmt={inrN} />
                      <Metric label="Vega per vol point" n={fo.totals.vega} fmt={inrN} />
                      <Metric label="Legs" n={fo.table.length} fmt={int0} />
                      {fo.margin && <Metric label="Exchange SPAN + exposure" n={fo.margin.total} fmt={inrN} sub={`SPAN ${inr(fo.margin.span)} · file of ${fdate(fo.margin.file_date)}`} />}
                    </div>
                    <DataTable rows={fo.table} cols={[
                      { key: "symbol", label: "Symbol" }, { key: "expiry", label: "Expiry", render: (r: any) => fdate(r.expiry) }, { key: "type", label: "Type" },
                      { key: "strike", label: "Strike", align: "r", render: (r: any) => (r.type === "FUT" ? "–" : num(r.strike, 0)) },
                      { key: "qty", label: "Qty", align: "r", render: (r: any) => num(r.qty, 0) },
                      { key: "avg_price", label: "Avg price", align: "r", render: (r: any) => num(r.avg_price, 2) },
                      { key: "mark", label: "Mark", align: "r", render: (r: any) => num(r.mark, 2) },
                      { key: "pnl", label: "P&L", align: "r", render: (r: any) => <span className={signClass(r.pnl)}>{inr(r.pnl)}</span> },
                      { key: "iv", label: "IV %", align: "r", render: (r: any) => num(r.iv, 1) },
                      { key: "delta", label: "Delta (shares)", align: "r", render: (r: any) => num(r.delta, 0) },
                      { key: "theta", label: "Theta ₹/day", align: "r", render: (r: any) => num(r.theta, 0) },
                      { key: "vega", label: "Vega ₹/pt", align: "r", render: (r: any) => num(r.vega, 0) },
                    ]} />
                    {fo.margin && (
                      <p className="muted small">
                        SPAN is computed from NSE Clearing's own risk arrays for these contracts: scan risk {inr(fo.margin.by_symbol.reduce((a: number, r: any) => a + r.scan_risk, 0))},
                        calendar-spread charge {inr(fo.margin.by_symbol.reduce((a: number, r: any) => a + r.calendar_charge, 0))}, less net option value
                        {" "}{inr(fo.margin.by_symbol.reduce((a: number, r: any) => a + r.net_option_value, 0))} (short options count against you at their current price; you hold that premium as cash,
                        so the amount to bring yourself is about {inr(fo.margin.own_funds_total)}). Exposure margin {inr(fo.margin.exposure)} uses 2% of notional for indices (NSE's published rate) and 3.5% for stocks (unverified);
                        neither is in the exchange file. Your broker may add more.{fo.margin.missing.length ? ` Not in the file: ${fo.margin.missing.join("; ")}.` : ""}
                      </p>
                    )}
                    {fo.payoffs.map((p: any) => <Payoff key={p.symbol} p={p} />)}
                  </>
                )}
              </div>
            )}
          </div>
        </div>
      )}
    </>
  );
}

function Payoff({ p }: { p: any }) {
  const option = useMemo(() => {
    const d = p.spot > 5000 ? 0 : 1;
    const rows = p.points.map((x: any) => ({ x: x.x.toFixed(d), fo: x.fo, all: x.all }));
    const nearest = p.points.reduce((a: any, b: any) => (Math.abs(b.x - p.spot) < Math.abs(a.x - p.spot) ? b : a)).x.toFixed(d);
    const series = [{ key: "fo", name: "F&O legs only" }, ...(p.shares ? [{ key: "all", name: `With your ${num(p.shares, 0)} shares` }] : [])];
    return lineOption(rows, "x", series, { yFmt: inr, dates: false, zero: true, vline: { x: nearest, label: "spot" } });
  }, [p]);
  return (
    <div>
      <h3>{p.symbol}: profit or loss at expiry (₹) · net delta {signed(p.delta, 0)} shares</h3>
      {p.shares ? <Legend items={[{ name: "F&O legs only", slot: 1 }, { name: `With your ${num(p.shares, 0)} shares`, slot: 2 }]} /> : null}
      <Chart option={option} height={260} label={`Profit or loss at expiry for ${p.symbol} across underlying prices`} />
      {p.mixed_expiries && <p className="muted small">Legs have different expiries; this chart treats them as expiring together, which is only a rough guide.</p>}
    </div>
  );
}

type CleanH = { symbol: string; qty: number; avg_price: number | null };
type CleanP = { symbol: string; expiry: string; strike: number; type: string; qty: number; avg_price: number };

function Stress({ holdings, positions }: { holdings: CleanH[]; positions: CleanP[] }) {
  const [s, setS] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const key = JSON.stringify([holdings, positions]);
  useEffect(() => {
    let live = true;
    setErr(null);
    api.post("/portfolio/stress", { holdings, positions }).then((r) => live && setS(r), (e) => live && setErr(e.message));
    return () => { live = false; };
  }, [key]); // eslint-disable-line
  const chart = useMemo(() => s && signedBarOption(s.scenarios.map((x: any) => `Nifty ${signed(x.move_pct, 0)}%`), s.scenarios.map((x: any) => x.total_change), "Estimated change", inr), [s]);
  if (err) return <ErrorBox error={err} />;
  if (!s) return <Loading what="Running scenarios" shape="chart" />;
  const hasFo = s.legs.length > 0;
  const moves: number[] = s.moves;
  const col = (m: number) => m.toFixed(1);
  return (
    <div className="stack">
      <div><h3>Estimated change in portfolio value if the Nifty 50 moves (₹)</h3><Chart option={chart!} height={230} label="Estimated portfolio change for each index move" /></div>
      <DataTable rows={s.scenarios} cols={[
        { key: "move_pct", label: "Nifty 50 move", render: (r: any) => `${signed(r.move_pct, 0)}%` },
        { key: "equity_change", label: "Shares", align: "r", render: (r: any) => <span className={signClass(r.equity_change)}>{inr(r.equity_change)}</span> },
        ...(hasFo ? [{ key: "fo_change", label: "Futures and options", align: "r" as const, render: (r: any) => <span className={signClass(r.fo_change)}>{inr(r.fo_change)}</span> }] : []),
        { key: "total_change", label: "Total", align: "r", render: (r: any) => <b className={signClass(r.total_change)}>{inr(r.total_change)}</b> },
        { key: "total_pct_of_equity_value", label: "% of share value", align: "r", render: (r: any) => pct(r.total_pct_of_equity_value) },
      ]} />
      {s.notes.map((n: string, i: number) => <p key={i} className="muted small" style={{ margin: 0 }}>{n}</p>)}
      {s.fo_missing.length > 0 && <div className="banner warning"><div><b>Not in the latest NSE F&O file, left out:</b> {s.fo_missing.join("; ")}</div></div>}
      {s.holdings.length > 0 && (
        <div>
          <h3>By holding</h3>
          <DataTable rows={s.holdings} maxHeight={380} initialSort={{ key: "value", dir: -1 }} cols={[
            { key: "symbol", label: "Symbol" },
            { key: "value", label: "Value", align: "r", render: (r: any) => inr(r.value) },
            { key: "beta", label: "Beta (1y)", align: "r", render: (r: any) => num(r.beta, 2) + (r.beta_assumed ? " (assumed)" : "") },
            ...moves.map((m) => ({ key: `m${m}`, label: `Nifty ${signed(m, 0)}%`, align: "r" as const, sort: (r: any) => r.changes[col(m)], render: (r: any) => <span className={signClass(r.changes[col(m)])}>{inr(r.changes[col(m)])}</span> })),
          ]} />
        </div>
      )}
      {hasFo && (
        <div>
          <h3>By futures and options leg · repriced at settlement of {fdate(s.fo_as_of)}</h3>
          <DataTable rows={s.legs} cols={[
            { key: "symbol", label: "Symbol" }, { key: "expiry", label: "Expiry", render: (r: any) => fdate(r.expiry) }, { key: "type", label: "Type" },
            { key: "strike", label: "Strike", align: "r", render: (r: any) => (r.type === "FUT" ? "–" : num(r.strike, 0)) },
            { key: "qty", label: "Qty", align: "r", render: (r: any) => num(r.qty, 0) },
            { key: "beta", label: "Moves with index", align: "r", render: (r: any) => (r.is_index ? "1 to 1" : `beta ${num(r.beta, 2)}`) },
            ...moves.map((m) => ({ key: `m${m}`, label: `Nifty ${signed(m, 0)}%`, align: "r" as const, sort: (r: any) => r.changes[col(m)], render: (r: any) => <span className={signClass(r.changes[col(m)])}>{inr(r.changes[col(m)])}</span> })),
          ]} />
        </div>
      )}
    </div>
  );
}

const HEAD: [string, string, (v: any) => string, (v: any) => string][] = [
  ["value", "Value", (v) => inr(v), (v) => (v > 0 ? "+" : "") + inr(v)],
  ["holdings", "Holdings", (v) => num(v, 0), (v) => signed(v, 0)],
  ["top_weight", "Largest holding", (v) => pct(v), (v) => signed(v, 1, " pts")],
  ["top_sector_weight", "Largest sector", (v) => pct(v), (v) => signed(v, 1, " pts")],
  ["beta", "Beta vs Nifty 50", (v) => num(v, 2), (v) => signed(v, 2)],
  ["vol_1y", "Volatility (1y)", (v) => pct(v), (v) => signed(v, 1, " pts")],
  ["hindsight_max_drawdown", "Worst fall of this mix, 3 years", (v) => pct(v), (v) => signed(v, 1, " pts")],
];
const CHANGE_LABEL: Record<string, string> = { level: "Level changed", added: "New", removed: "Gone", numbers: "Numbers moved" };

function WhatIf({ holdings, positions, onApply }: { holdings: CleanH[]; positions: CleanP[]; onApply: (h: Holding[], p: Position[]) => void }) {
  const [dh, setDh] = useState<Holding[]>(() => holdings.map((h) => ({ symbol: h.symbol, qty: h.qty, avg_price: h.avg_price ?? "" })));
  const [dp, setDp] = useState<Position[]>(() => positions.map((p) => ({ ...p })));
  const [w, setW] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const reset = () => { setDh(holdings.map((h) => ({ symbol: h.symbol, qty: h.qty, avg_price: h.avg_price ?? "" }))); setDp(positions.map((p) => ({ ...p }))); };
  const afterH = useMemo(() => dh.filter((h) => h.symbol.trim() && h.qty !== "" && h.qty !== 0).map((h) => ({ symbol: h.symbol.trim().toUpperCase(), qty: +h.qty, avg_price: h.avg_price === "" ? null : +h.avg_price })), [dh]);
  const afterP = useMemo(() => dp.filter((p) => p.symbol.trim() && /^\d{4}-\d{2}-\d{2}$/.test(p.expiry) && p.qty !== "" && p.qty !== 0 && (p.type === "FUT" || p.strike !== ""))
    .map((p) => ({ symbol: p.symbol.trim().toUpperCase(), expiry: p.expiry, strike: p.type === "FUT" ? 0 : +p.strike, type: p.type, qty: +p.qty, avg_price: p.avg_price === "" ? 0 : +p.avg_price })), [dp]);
  const key = JSON.stringify([holdings, positions, afterH, afterP]);
  const same = JSON.stringify([holdings, positions]) === JSON.stringify([afterH, afterP]);
  useEffect(() => {
    let live = true;
    const t = setTimeout(() => {
      setBusy(true); setErr(null);
      api.post("/portfolio/whatif", { before: { holdings, positions }, after: { holdings: afterH, positions: afterP } })
        .then((r) => live && setW(r), (e) => live && setErr(e.message)).finally(() => live && setBusy(false));
    }, 600);
    return () => { live = false; clearTimeout(t); };
  }, [key]); // eslint-disable-line
  const setH = (i: number, patch: Partial<Holding>) => setDh(dh.map((h, k) => (k === i ? { ...h, ...patch } : h)));
  const setP = (i: number, patch: Partial<Position>) => setDp(dp.map((p, k) => (k === i ? { ...p, ...patch } : p)));
  const orig = (sym: string) => holdings.find((h) => h.symbol === sym.trim().toUpperCase())?.qty;
  const s10 = (side: any) => side?.stress?.find((x: any) => x.move_pct === -10)?.total_change;
  return (
    <div className="stack">
      <p className="muted" style={{ margin: 0 }}>Edit this copy: change a quantity, remove or add a stock, or add a hedge. Your real holdings are untouched until you choose to apply it.</p>
      <div className="grid cols-2">
        <div>
          <h3>Shares in the what-if</h3>
          <div className="table-wrap" style={{ maxHeight: 360 }}>
            <table>
              <thead><tr><th>Symbol</th><th className="r">Quantity</th><th className="r">Now</th><th /></tr></thead>
              <tbody>
                {dh.map((h, i) => (
                  <tr key={i}>
                    <td><input aria-label="Symbol" style={{ width: 130, textTransform: "uppercase" }} value={h.symbol} onChange={(e) => setH(i, { symbol: e.target.value })} /></td>
                    <td className="r"><input aria-label="Quantity" type="number" style={{ width: 100, textAlign: "right" }} value={h.qty} onChange={(e) => setH(i, { qty: toNum(e.target.value) })} /></td>
                    <td className="r muted">{orig(h.symbol) != null ? num(orig(h.symbol), 0) : "new"}</td>
                    <td><button className="btn ghost" aria-label={`Remove ${h.symbol || "row"} from the what-if`} onClick={() => setDh(dh.filter((_, k) => k !== i))}>Remove</button></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="row" style={{ marginTop: 8 }}><button className="btn" onClick={() => setDh([...dh, { symbol: "", qty: "", avg_price: "" }])}>Add a stock</button></div>
        </div>
        <div>
          <h3>Futures and options in the what-if</h3>
          <div className="table-wrap">
            <table>
              <thead><tr><th>Symbol</th><th>Expiry</th><th>Type</th><th className="r">Strike</th><th className="r">Quantity</th><th className="r">Price</th><th /></tr></thead>
              <tbody>
                {dp.map((p, i) => (
                  <tr key={i}>
                    <td><input aria-label="Symbol" style={{ width: 100, textTransform: "uppercase" }} value={p.symbol} onChange={(e) => setP(i, { symbol: e.target.value })} /></td>
                    <td><input aria-label="Expiry" type="date" style={{ width: 140 }} value={p.expiry} onChange={(e) => setP(i, { expiry: e.target.value })} /></td>
                    <td><select aria-label="Type" style={{ width: 70 }} value={p.type} onChange={(e) => setP(i, { type: e.target.value })}><option>CE</option><option>PE</option><option>FUT</option></select></td>
                    <td className="r"><input aria-label="Strike" type="number" disabled={p.type === "FUT"} style={{ width: 86, textAlign: "right" }} value={p.type === "FUT" ? "" : p.strike} onChange={(e) => setP(i, { strike: toNum(e.target.value) })} /></td>
                    <td className="r"><input aria-label="Quantity" type="number" style={{ width: 80, textAlign: "right" }} value={p.qty} onChange={(e) => setP(i, { qty: toNum(e.target.value) })} /></td>
                    <td className="r"><input aria-label="Price" type="number" style={{ width: 80, textAlign: "right" }} value={p.avg_price} onChange={(e) => setP(i, { avg_price: toNum(e.target.value) })} /></td>
                    <td><button className="btn ghost" aria-label="Remove leg from the what-if" onClick={() => setDp(dp.filter((_, k) => k !== i))}>Remove</button></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="row" style={{ marginTop: 8 }}>
            <button className="btn" onClick={() => setDp([...dp, { symbol: "NIFTY", expiry: "", strike: "", type: "PE", qty: "", avg_price: "" }])}>Add a hedge leg</button>
            <span className="muted small">Quantity in units, negative for short. A long NIFTY put is the usual hedge.</span>
          </div>
        </div>
      </div>
      <div className="row">
        <button className="btn" disabled={same} onClick={reset}>Reset to my holdings</button>
        <button className="btn primary" disabled={same} onClick={() => { if (window.confirm("Replace your holdings and positions on this page with the what-if version?")) onApply(dh, dp); }}>Apply to my holdings</button>
        {busy && <span className="spinner" />}
      </div>
      {err && <ErrorBox error={err} />}
      {w && (
        <>
          <div>
            <h3>Now against the what-if</h3>
            <table>
              <thead><tr><th>Measure</th><th className="r">Now</th><th className="r">What-if</th><th className="r">Change</th></tr></thead>
              <tbody>
                {HEAD.map(([k, label, f, fd]) => (
                  <tr key={k}>
                    <td>{label}{k === "top_weight" && w.before.headline.top_holding ? <span className="muted"> · {w.before.headline.top_holding}{w.after.headline.top_holding && w.after.headline.top_holding !== w.before.headline.top_holding ? ` → ${w.after.headline.top_holding}` : ""}</span> : null}
                      {k === "top_sector_weight" && w.before.headline.top_sector ? <span className="muted"> · {w.before.headline.top_sector}{w.after.headline.top_sector && w.after.headline.top_sector !== w.before.headline.top_sector ? ` → ${w.after.headline.top_sector}` : ""}</span> : null}</td>
                    <td className="r">{w.before.headline[k] != null ? f(w.before.headline[k]) : "–"}</td>
                    <td className="r">{w.after.headline[k] != null ? f(w.after.headline[k]) : "–"}</td>
                    <td className="r muted">{w.deltas[k] ? fd(w.deltas[k]) : "–"}</td>
                  </tr>
                ))}
                <tr>
                  <td>If the Nifty 50 falls 10% <span className="muted">· beta estimate, options repriced</span></td>
                  <td className={`r ${signClass(s10(w.before))}`}>{inr(s10(w.before))}</td>
                  <td className={`r ${signClass(s10(w.after))}`}>{inr(s10(w.after))}</td>
                  <td className="r muted">{s10(w.before) != null && s10(w.after) != null ? (s10(w.after) - s10(w.before) > 0 ? "+" : "") + inr(s10(w.after) - s10(w.before)) : "–"}</td>
                </tr>
                <tr>
                  <td>Findings <span className="muted">· risk / watch / good</span></td>
                  <td className="r num">{w.before.level_counts.risk} / {w.before.level_counts.watch} / {w.before.level_counts.good}</td>
                  <td className="r num">{w.after.level_counts.risk} / {w.after.level_counts.watch} / {w.after.level_counts.good}</td>
                  <td />
                </tr>
              </tbody>
            </table>
          </div>
          <div>
            <h3>What changes in the findings</h3>
            {w.changes.length === 0 ? <p className="muted">Nothing: the what-if is the same as your holdings.</p> : (
              <div className="findings">
                {w.changes.map((ch: any, i: number) => (
                  <div className="finding" key={i} style={{ gridTemplateColumns: "110px 1fr" }}>
                    <span className="muted small" style={{ fontWeight: 650, textTransform: "uppercase", letterSpacing: ".04em", paddingTop: 2 }}>{CHANGE_LABEL[ch.change]}</span>
                    <div>
                      {ch.before && <div className={ch.after ? "muted" : ""}><Level level={ch.before.level} /> {ch.after ? "Now: " : ""}{ch.before.headline}</div>}
                      {ch.after && <div><Level level={ch.after.level} /> {ch.before ? "What-if: " : ""}{ch.after.headline}</div>}
                      <div className="rule">Rule: {(ch.after ?? ch.before).rule}</div>
                    </div>
                  </div>
                ))}
              </div>
            )}
            {(w.after.unmatched.length > 0 || w.after.fo_missing.length > 0) && (
              <div className="banner warning" style={{ marginTop: 12 }}><div><b>Left out of the what-if:</b> {[...w.after.unmatched, ...w.after.fo_missing].join("; ")} (not found in NSE data)</div></div>
            )}
            <p className="muted small" style={{ marginTop: 12 }}>The same fixed rules as the Findings tab, applied to both versions. Not advice: it shows what the rules would say, not what you should do.</p>
          </div>
        </>
      )}
    </div>
  );
}

const LEVEL_NAME: Record<string, string> = { risk: "Risk", watch: "Watch", good: "Good", info: "Note" };
function Level({ level }: { level: string }) {
  return <span className={`badge ${level}`} style={{ marginRight: 6 }}><i />{LEVEL_NAME[level]}</span>;
}
