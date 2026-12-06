import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { Col, DataTable, Empty, ErrorBox, Loading, Spark, Toast } from "../components/ui";
import { api, fdate, heat, num, signClass, signed, useFetch, useLocal } from "../lib";
import "./research1.css";

type Range = { min: string; max: string };
type Filters = {
  sector: string; foOnly: boolean; trend: "" | "above" | "below"; buildup: string; minTurnover: string;
  ret_1m: Range; ret_1y: Range; vol_1y: Range; iv_percentile_1y: Range; from_high_pct: Range;
};
const R0: Range = { min: "", max: "" };
const EMPTY: Filters = { sector: "", foOnly: false, trend: "", buildup: "", minTurnover: "", ret_1m: R0, ret_1y: R0, vol_1y: R0, iv_percentile_1y: R0, from_high_pct: R0 };
const PRESETS: { name: string; hint: string; f: Partial<Filters>; sort: { key: string; dir: 1 | -1 } }[] = [
  { name: "High IV percentile", hint: "F&O names whose implied volatility is above 80% of the past year", f: { foOnly: true, iv_percentile_1y: { min: "80", max: "" } }, sort: { key: "iv_percentile_1y", dir: -1 } },
  { name: "Low IV percentile", hint: "F&O names whose implied volatility is below 20% of the past year", f: { foOnly: true, iv_percentile_1y: { min: "", max: "20" } }, sort: { key: "iv_percentile_1y", dir: 1 } },
  { name: "Uptrend near 52-week high", hint: "Above the 200-day average, within 5% of the high, at least Rs 10 crore a day", f: { trend: "above", from_high_pct: { min: "-5", max: "" }, minTurnover: "10" }, sort: { key: "ret_1y", dir: -1 } },
  { name: "Short build-up", hint: "Futures price down and open interest up over five sessions", f: { foOnly: true, buildup: "short build-up" }, sort: { key: "fut_oi_chg_5d", dir: -1 } },
  { name: "Long build-up", hint: "Futures price up and open interest up over five sessions", f: { foOnly: true, buildup: "long build-up" }, sort: { key: "fut_oi_chg_5d", dir: -1 } },
  { name: "Beaten down, liquid", hint: "More than 30% below the 52-week high, at least Rs 25 crore a day", f: { from_high_pct: { min: "", max: "-30" }, minTurnover: "25" }, sort: { key: "from_high_pct", dir: 1 } },
];
const RANGES: [keyof Filters, string][] = [
  ["ret_1m", "1-month return %"], ["ret_1y", "1-year return %"], ["vol_1y", "Volatility %"],
  ["from_high_pct", "From 52-week high %"], ["iv_percentile_1y", "IV percentile"],
];
const BUILDUPS = ["long build-up", "short build-up", "short covering", "long unwinding"];

/** Fixed heat scales (a value this far from zero gets the strongest shade). */
const HEAT: Record<string, number> = { ret_1m: 15, ret_3m: 25, ret_6m: 40, ret_1y: 60, from_high_pct: 50 };
const BUILDUP_DIR: Record<string, "up" | "down"> = { "long build-up": "up", "short covering": "up", "short build-up": "down", "long unwinding": "down" };

/** Fetches 60-day sparklines for the symbols whose cells are on screen, in batches, and remembers them. */
type SparkStore = { get: (s: string) => number[] | null | undefined; want: (s: string, cb: () => void) => () => void };
function makeSparkStore(): SparkStore {
  const cache = new Map<string, number[] | null>(); // null = asked, nothing came back
  const subs = new Map<string, Set<() => void>>();
  const queue = new Set<string>(), inflight = new Set<string>();
  let timer = 0;
  const settle = (syms: string[], got: Record<string, number[]>) => syms.forEach((x) => {
    cache.set(x, got[x] ?? null); inflight.delete(x); subs.get(x)?.forEach((f) => f());
  });
  const flush = () => {
    timer = 0;
    const all = [...queue]; queue.clear();
    for (let i = 0; i < all.length; i += 80) {
      const batch = all.slice(i, i + 80);
      batch.forEach((x) => inflight.add(x));
      api.post("/stocks/sparks", { symbols: batch, days: 60 }).then((r) => settle(batch, r?.sparks ?? {}), () => settle(batch, {}));
    }
  };
  return {
    get: (x) => cache.get(x),
    want: (x, cb) => {
      if (!subs.has(x)) subs.set(x, new Set());
      subs.get(x)!.add(cb);
      if (!cache.has(x) && !inflight.has(x)) { queue.add(x); if (!timer) timer = window.setTimeout(flush, 30); }
      return () => { subs.get(x)?.delete(cb); };
    },
  };
}
function SparkCell({ store, symbol }: { store: SparkStore; symbol: string }) {
  const [, bump] = useState(0);
  useEffect(() => store.want(symbol, () => bump((n) => n + 1)), [store, symbol]);
  const v = store.get(symbol);
  if (v === undefined) return <span className="r1-spark sk" aria-label="loading" />;
  return <span className="r1-spark"><Spark values={v ?? undefined} /></span>;
}

function inRange(v: number | null, r: Range): boolean {
  const lo = r.min.trim() === "" ? null : +r.min, hi = r.max.trim() === "" ? null : +r.max;
  if (lo == null && hi == null) return true;
  if (v == null) return false; // a filter on a missing value excludes the row
  return (lo == null || v >= lo) && (hi == null || v <= hi);
}

export default function Screener() {
  const s = useFetch("/screener");
  const [f, setF] = useLocal<Filters>("fnolab-screener-filters", EMPTY);
  const [preset, setPreset] = useState<string | null>(null);
  const [sort, setSort] = useState<{ key: string; dir: 1 | -1 }>({ key: "turnover_cr", dir: -1 });
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const sparks = useRef<SparkStore | null>(null);
  if (!sparks.current) sparks.current = makeSparkStore();
  const store = sparks.current;
  const filters: Filters = { ...EMPTY, ...f };
  const set = (patch: Partial<Filters>) => { setF({ ...filters, ...patch }); setPreset(null); };

  async function rebuild() {
    setBusy(true); setErr(null);
    try { const r = await api.post("/screener/build"); setToast(`Rebuilt: ${r.rows.toLocaleString("en-IN")} stocks in ${r.seconds}s`); s.reload(); }
    catch (e: any) { setErr(e.message); }
    finally { setBusy(false); }
  }

  const rows = useMemo(() => {
    if (!s.data) return [];
    const minT = filters.minTurnover.trim() === "" ? null : +filters.minTurnover;
    return s.data.rows.filter((r: any) =>
      (!filters.sector || r.sector === filters.sector) && (!filters.foOnly || r.fo) &&
      (!filters.trend || (filters.trend === "above" ? r.above_200dma === true : r.above_200dma === false)) &&
      (!filters.buildup || r.buildup === filters.buildup) && (minT == null || (r.turnover_cr ?? 0) >= minT) &&
      RANGES.every(([k]) => inRange(r[k], filters[k] as Range)));
  }, [s.data, JSON.stringify(filters)]); // eslint-disable-line

  const cols: Col<any>[] = useMemo(() => {
    const pctCol = (key: string, label: string, scale?: number): Col<any> => ({ key, label, align: "r", render: (r) => <span className={signClass(r[key])}>{signed(r[key], 1, "%")}</span>,
      cellStyle: scale ? (r) => heat(r[key], scale) : undefined });
    return [
      { key: "symbol", label: "Symbol", render: (r) => <Link to={`/stocks/${r.symbol}`} title={r.company ?? r.symbol}><b>{r.symbol}</b></Link> },
      { key: "sector", label: "Sector", render: (r) => r.sector ?? <span className="muted">–</span> },
      { key: "close", label: "Close", align: "r", render: (r) => num(r.close, 2) },
      { key: "spark", label: "60 days", render: (r) => <SparkCell store={store} symbol={r.symbol} />, noSort: true },
      pctCol("ret_1m", "1 month", HEAT.ret_1m), pctCol("ret_3m", "3 months", HEAT.ret_3m), pctCol("ret_6m", "6 months", HEAT.ret_6m), pctCol("ret_1y", "1 year", HEAT.ret_1y),
      { key: "vol_1y", label: "Volatility", align: "r", render: (r) => num(r.vol_1y, 0, "%") },
      { key: "beta_1y", label: "Beta", align: "r", render: (r) => num(r.beta_1y, 2) },
      { key: "from_high_pct", label: "From 52w high", align: "r", render: (r) => num(r.from_high_pct, 1, "%"), cellStyle: (r) => heat(r.from_high_pct, HEAT.from_high_pct) },
      { key: "above_200dma", label: "200-day trend", render: (r) => (r.above_200dma == null ? <span className="muted">–</span> : r.above_200dma ? "Above" : "Below"), sort: (r) => (r.above_200dma == null ? null : r.above_200dma ? 1 : 0) },
      { key: "turnover_cr", label: "Turnover ₹ cr", align: "r", render: (r) => num(r.turnover_cr, r.turnover_cr < 10 ? 1 : 0) },
      { key: "atm_iv", label: "ATM IV", align: "r", render: (r) => num(r.atm_iv, 1, "%") },
      { key: "iv_percentile_1y", label: "IV percentile", align: "r", render: (r) => num(r.iv_percentile_1y, 0) },
      { key: "pcr", label: "Put/call OI", align: "r", render: (r) => num(r.pcr, 2) },
      pctCol("fut_oi_chg_5d", "Futures OI 5d"),
      { key: "buildup", label: "Build-up", render: (r) => (r.buildup == null ? <span className="muted">–</span>
        : BUILDUP_DIR[r.buildup] ? <span className={`r1-pill ${BUILDUP_DIR[r.buildup]}`}>{r.buildup}</span> : r.buildup) },
      { key: "lot", label: "Lot", align: "r", render: (r) => num(r.lot, 0) },
    ];
  }, [store]);

  const notBuilt = s.error?.includes("not been built");
  const active = JSON.stringify(filters) !== JSON.stringify(EMPTY);
  const rangeOn = (r: Range) => r.min.trim() !== "" || r.max.trim() !== "";
  const nOn = [filters.sector, filters.trend, filters.buildup, filters.minTurnover.trim()].filter(Boolean).length + (filters.foOnly ? 1 : 0)
    + RANGES.filter(([k]) => rangeOn(filters[k] as Range)).length;
  const clearAll = () => { setF(EMPTY); setPreset(null); setSort({ key: "turnover_cr", dir: -1 }); };
  const on = (x: unknown) => (x ? "on" : undefined);
  return (
    <>
      <div className="page-head">
        <div>
          <h1>Screener</h1>
          <div className="sub">{s.data ? `${s.data.rows.length.toLocaleString("en-IN")} NSE stocks as of ${fdate(s.data.as_of)}. Price-based measures, plus the F&O picture where one exists.` : "Filter the whole market on trend, risk and the F&O picture."}</div>
        </div>
        <button className="btn" disabled={busy} onClick={rebuild}>{busy ? "Rebuilding…" : "Rebuild table"}</button>
      </div>
      {err && <ErrorBox error={err} />}
      {s.error && !notBuilt && <ErrorBox error={s.error} />}
      {notBuilt && (
        <div className="card empty">
          <p><b>The screener table has not been built yet.</b> It takes a few seconds and is rebuilt after each daily download.</p>
          <button className="btn primary" disabled={busy} onClick={rebuild}>{busy ? "Building…" : "Build it now"}</button>
        </div>
      )}
      {s.loading && !s.data && <Loading what="Loading the screener" shape="table" />}
      {s.data && (
        <div className="stack">
          {s.data.stale && <div className="banner warning"><div><b>The daily data is newer than this table.</b> Rebuild it to include the latest session.</div></div>}
          <div className="card">
            <h3>Presets</h3>
            <div className="chips" style={{ marginBottom: 14 }}>
              {PRESETS.map((p) => (
                <button key={p.name} className={`chip ${preset === p.name ? "on" : ""}`} title={p.hint} aria-pressed={preset === p.name}
                  onClick={() => { setF({ ...EMPTY, ...p.f }); setSort(p.sort); setPreset(p.name); }}>{p.name}</button>
              ))}
            </div>
            <div className="r1-filters">
            <div className="form-grid">
              <label className={`field ${on(filters.sector) ?? ""}`}><span>Sector</span>
                <select className={on(filters.sector)} value={filters.sector} onChange={(e) => set({ sector: e.target.value })}>
                  <option value="">All sectors</option>
                  {s.data.sectors.map((x: string) => <option key={x}>{x}</option>)}
                </select>
              </label>
              <label className={`field ${on(filters.trend) ?? ""}`}><span>200-day trend</span>
                <select value={filters.trend} onChange={(e) => set({ trend: e.target.value as Filters["trend"] })}>
                  <option value="">Any</option><option value="above">Above the average</option><option value="below">Below the average</option>
                </select>
              </label>
              <label className={`field ${on(filters.buildup) ?? ""}`}><span>Build-up (5 sessions)</span>
                <select value={filters.buildup} onChange={(e) => set({ buildup: e.target.value, foOnly: e.target.value ? true : filters.foOnly })}>
                  <option value="">Any</option>
                  {BUILDUPS.map((b) => <option key={b}>{b}</option>)}
                </select>
              </label>
              <label className={`field ${on(filters.minTurnover.trim()) ?? ""}`} title="Average of the last 20 sessions"><span>Min daily turnover (₹ cr)</span>
                <input type="number" min={0} placeholder="any" className={on(filters.minTurnover.trim())} value={filters.minTurnover} onChange={(e) => set({ minTurnover: e.target.value })} />
              </label>
              <label className={`row r1-check ${on(filters.foOnly) ?? ""}`} style={{ paddingBottom: 6 }}>
                <input type="checkbox" checked={filters.foOnly} onChange={(e) => set({ foOnly: e.target.checked })} /> F&O stocks only
              </label>
            </div>
            <div className="form-grid" style={{ marginTop: 12 }}>
              {RANGES.map(([k, label]) => {
                const r = filters[k] as Range;
                return (
                  <label className={`field ${on(rangeOn(r)) ?? ""}`} key={k}>
                    <span>{label}</span>
                    <span className="row" style={{ flexWrap: "nowrap", gap: 6 }}>
                      <input type="number" aria-label={`${label} minimum`} placeholder="min" className={on(r.min.trim())} value={r.min} onChange={(e) => set({ [k]: { ...r, min: e.target.value } } as Partial<Filters>)} />
                      <input type="number" aria-label={`${label} maximum`} placeholder="max" className={on(r.max.trim())} value={r.max} onChange={(e) => set({ [k]: { ...r, max: e.target.value } } as Partial<Filters>)} />
                    </span>
                  </label>
                );
              })}
            </div>
            <div className="r1-filterbar" aria-live="polite">
              {active ? <>
                <span className="count"><i aria-hidden />{nOn} filter{nOn === 1 ? "" : "s"} on</span>
                <button className="btn" onClick={clearAll}>Clear filters</button>
              </> : <span className="muted">No filters set: showing every stock.</span>}
            </div>
            </div>
          </div>
          <div className="card flush">
            <div className="card-head" style={{ padding: "14px 18px 0" }}>
              <h2>{rows.length.toLocaleString("en-IN")} match{rows.length === 1 ? "" : "es"}</h2>
              <span className="hint">Click a column to sort. A filter on a measure leaves out stocks that have no value for it.</span>
            </div>
            {rows.length === 0 ? <Empty icon="search" title="Nothing matches these filters" action={active ? <button className="btn" onClick={clearAll}>Clear filters</button> : undefined}>
                Loosen a filter, or clear them all to see every stock.</Empty>
              : <DataTable key={`${preset}-${sort.key}-${sort.dir}`} rows={rows} cols={cols} pageSize={50} initialSort={sort} />}
          </div>
          <p className="muted small">
            Returns are price only, adjusted for splits and bonuses inferred from price gaps. Volatility and beta use one year of daily returns.
            F&O columns come from NSE's daily file (settlement prices, from 2024): IV percentile is the share of the past year's days with lower
            at-the-money implied volatility. Sector is known only for Nifty 500 companies. Return shading is stronger the larger the figure: full at ±15% for 1 month, ±25% for 3 months, ±40% for 6 months, ±60% for 1 year and −50% from the 52-week high. The 60-day line is the adjusted close, drawn in the gain colour when it ended above where it started and the loss colour when below. This is a filter, not a recommendation.
          </p>
        </div>
      )}
      <Toast text={toast} onDone={() => setToast(null)} />
    </>
  );
}
