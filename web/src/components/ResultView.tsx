import { Ref, useEffect, useMemo, useState } from "react";
import { flushSync } from "react-dom";
import { areaOption, Chart, lineOption, signedBarOption } from "./Chart";
import { Col, DataTable, Empty, ErrorBox, Findings, Loading, Metric, Modal, Tabs } from "./ui";
import { api, fdate, heat, inr, num, pct, signClass } from "../lib";
import "../pages/backtesting.css";
import { Legend } from "./Chart";

const DETAIL: [string, string, (v: any) => string][] = [
  ["gross_pnl", "P&L before costs", inr], ["total_costs", "Costs and taxes", inr],
  ["points_pnl", "P&L in points (per lot)", (v) => num(v, 1)], ["avg_win", "Average winning trade", inr],
  ["avg_loss", "Average losing trade", inr], ["best_day", "Best day", inr], ["worst_day", "Worst day", inr],
  ["longest_losing_streak", "Longest losing streak (trades)", (v) => String(v)],
  ["max_drawdown_pct_of_capital", "Max drawdown, % of capital", (v) => pct(v)],
  ["return_over_max_drawdown", "Yearly P&L / max drawdown", (v) => num(v, 2)],
  ["sharpe_daily", "Sharpe (daily)", (v) => num(v, 2)], ["expectancy_per_trade", "Average per trade", inr],
  ["days_in_test", "Sessions tested", (v) => String(v)], ["legs_traded", "Option legs traded", (v) => String(v)],
  ["peak_margin_estimate", "Peak margin (estimate)", inr], ["typical_margin_estimate", "Typical margin on a trading day (estimate)", inr],
  ["annual_return_pct_of_peak_margin", "Yearly P&L, % of peak margin", (v) => pct(v)],
  ["days_margin_above_capital", "Days the margin estimate exceeded capital", (v) => String(v)],
  ["stale_fill_pct", "Legs filled on a stale price", (v) => pct(v)], ["fallback_lot_pct", "Legs on a fallback lot size", (v) => pct(v, 0)],
];

const TRADE_COLS: Col<any>[] = [
  { key: "entry_time", label: "Entry", render: (r) => fdate(r.entry_time) },
  { key: "side", label: "Side" },
  { key: "type", label: "Type" },
  { key: "strike", label: "Strike", align: "r", render: (r) => (r.type === "FUT" ? "–" : num(r.strike, 0)) },
  { key: "expiry", label: "Expiry", render: (r) => fdate(r.expiry) },
  { key: "qty", label: "Qty", align: "r", render: (r) => num(r.qty, 0) },
  { key: "entry_price", label: "Entry price", align: "r", render: (r) => num(r.entry_price, 2) },
  { key: "exit_time", label: "Exit", render: (r) => fdate(r.exit_time) },
  { key: "exit_price", label: "Exit price", align: "r", render: (r) => num(r.exit_price, 2) },
  { key: "exit_reason", label: "Exit reason" },
  { key: "points", label: "Points", align: "r", render: (r) => <span className={signClass(r.points)}>{num(r.points, 2)}</span> },
  { key: "costs", label: "Costs", align: "r", render: (r) => inr(r.costs) },
  { key: "net_pnl", label: "Net P&L", align: "r", render: (r) => <span className={signClass(r.net_pnl)}>{inr(r.net_pnl)}</span> },
];

/** Whole numbers while a count of things counts up. */
const whole = (x: number | null | undefined) => num(x == null ? x : Math.round(x), 0);
const n2 = (x: number | null | undefined) => num(x, 2);
const day = (t: unknown) => (typeof t === "string" ? t.slice(0, 10) : "");

/** Index of the last plotted time at or before `t` ("YYYY-MM-DDTHH:MM" strings compare in time order), or -1. */
function barAtOrBefore(ts: string[], t: unknown): number {
  if (typeof t !== "string" || !ts.length) return -1;
  const k = t.slice(0, 16);
  if (k < ts[0] || k.slice(0, 10) > ts[ts.length - 1].slice(0, 10)) return -1; // before the chart, or after a truncated chart ends
  let lo = 0, hi = ts.length - 1;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (ts[mid] <= k) lo = mid; else hi = mid - 1; }
  return lo;
}

/** Net P&L cells shaded by size. The scale is the 95th percentile of |net P&L| over all legs, so one outsized stop does not wash out the rest. */
function pnlScale(trades: any[]): number {
  const a = trades.map((t) => Math.abs(t.net_pnl)).filter((x) => Number.isFinite(x)).sort((x, y) => x - y);
  return a.length ? a[Math.min(a.length - 1, Math.floor(a.length * 0.95))] : 0;
}
const withPnlHeat = (cols: Col<any>[], scale: number): Col<any>[] => cols.map((c) => (c.key === "net_pnl" ? { ...c, cellStyle: (row: any) => heat(row.net_pnl, scale) } : c));

/** `animKey` decides when the result counts as new (it rises in again); it defaults to the result id. */
export default function ResultView({ r, metricsRef, animKey }: { r: any; metricsRef?: Ref<HTMLDivElement>; animKey?: string }) {
  const [tab, setTab] = useState("Equity");
  const [bd, setBd] = useState("Year");
  const [printing, setPrinting] = useState(false);
  useEffect(() => { // print every panel, not just the open tab
    const before = () => flushSync(() => setPrinting(true)), after = () => setPrinting(false);
    window.addEventListener("beforeprint", before); window.addEventListener("afterprint", after);
    return () => { window.removeEventListener("beforeprint", before); window.removeEventListener("afterprint", after); };
  }, []);
  const show = (t: string) => printing ? t !== "Trade log" : tab === t;
  const s = r.summary;
  const equity = useMemo(() => lineOption(r.daily, "date", [{ key: "equity", name: "Cumulative net P&L" }], { yFmt: inr, zero: true }), [r]);
  const dd = useMemo(() => areaOption(r.daily, "date", "drawdown", "Drawdown", inr), [r]);
  const monthly = useMemo(() => signedBarOption(r.monthly.map((m: any) => m.month), r.monthly.map((m: any) => m.pnl), "Net P&L", inr), [r]);
  const hasMargin = r.daily.some((d: any) => d.margin > 0);
  const margin = useMemo(() => lineOption(r.daily, "date", [{ key: "margin", name: "Margin estimate" }], { yFmt: inr }), [r]);
  const [drill, setDrill] = useState<number | null>(null);
  const bdRows: any[] = r.breakdowns?.[bd] ?? [];
  const bdChart = useMemo(() => signedBarOption(bdRows.map((x) => x.key), bdRows.map((x) => x.Net), "Net P&L", inr), [bdRows]);

  // linking the trade log and the cumulative P&L chart: daily x values are session dates, trades carry entry and exit timestamps
  const dateIdx = useMemo(() => new Map<string, number>(r.daily.map((d: any, i: number) => [day(d.date), i])), [r]);
  const scale = useMemo(() => pnlScale(r.trades), [r]);
  const tradeCols = useMemo(() => withPnlHeat(TRADE_COLS, scale), [scale]);
  const [rowTip, setRowTip] = useState<number | null>(null); // chart tooltip position asked for by a hovered row
  const [chartDay, setChartDay] = useState<string | null>(null); // session under the pointer on the chart
  const onTradeHover = (row: any | null) => {
    if (!row) { setRowTip(null); setChartDay(null); return; }
    setRowTip(dateIdx.get(day(row.exit_time)) ?? dateIdx.get(day(row.entry_time)) ?? null);
  };
  const onEquityPoint = (i: number | null) => setChartDay(i == null ? null : day(r.daily[i]?.date) || null);
  const dayLegs = useMemo(() => {
    if (!chartDay) return null;
    const legs = r.trades.filter((t: any) => day(t.exit_time) === chartDay);
    return { n: legs.length, net: legs.reduce((a: number, t: any) => a + (Number.isFinite(t.net_pnl) ? t.net_pnl : 0), 0) };
  }, [chartDay, r]);
  const tradeRowClass = (row: any) => (chartDay && (day(row.exit_time) === chartDay || day(row.entry_time) === chartDay) ? "active" : undefined);

  if (!r.daily.length) return <div className="card"><Empty icon="chart" title="No sessions in that date range">The archive has no trading sessions between these dates. Pick dates inside the range shown under the form and run again.</Empty></div>;
  return (
    <>
    <div className="stack stagger" key={animKey ?? r.id}>
      <div className="metrics" ref={metricsRef}>
        <Metric label="Net P&L" n={s.net_pnl} fmt={inr} cls={signClass(s.net_pnl)} sub={`${inr(s.total_costs)} costs`} />
        <Metric label="Return on capital / year" n={s.annual_return_pct_of_capital} fmt={pct} sub={`on ${inr(r.spec.capital)}`} />
        <Metric label="Peak margin (estimate)" n={s.peak_margin_estimate} fmt={inr} sub={s.annual_return_pct_of_peak_margin != null ? `${pct(s.annual_return_pct_of_peak_margin)} a year on it` : "long-only: no margin"} />
        <Metric label="Max drawdown" n={s.max_drawdown} fmt={inr} sub={`${pct(s.max_drawdown_pct_of_capital)} of capital`} />
        <Metric label="Trades" n={s.trades} fmt={whole} sub={`${num(s.years, 1)} years`} />
        <Metric label="Win rate" n={s.win_rate_pct} fmt={pct} sub={`avg ${inr(s.expectancy_per_trade)} per trade`} />
        <Metric label="Profit factor" n={s.profit_factor} fmt={n2} sub={`Sharpe ${num(s.sharpe_daily, 2)}`} />
      </div>
      <div className="card">
        <Tabs tabs={["Equity", "Can I trust this?", "Breakdowns", "Trade log", "All numbers"]} value={tab} onChange={setTab} />
        {show("Equity") && (
          <div className="stack">
            <div><h3>Cumulative net P&L (₹)</h3><Chart option={equity} height={300} label="Cumulative net profit and loss over time" /></div>
            <div><h3>Drawdown from peak (₹)</h3><Chart option={dd} height={170} label="Drawdown from the equity peak over time" /></div>
            <div><h3>Net P&L by month (₹)</h3><Chart option={monthly} height={220} label="Net profit and loss by month" /></div>
            {hasMargin && <div><h3>Peak margin each day (₹, estimate)</h3><Chart option={margin} height={170} label="Estimated peak margin used each day" />
              <p className="muted small">SPAN's 16 scenarios re-priced for each day, using NSE Clearing's scan ranges from the latest sampled file before that day, plus exposure margin. Not the exchange's own figure; fallback parameters are in <code>fnolab/reference/margin.yaml</code>.</p></div>}
          </div>
        )}
        {show("Can I trust this?") && (
          <>
            <Findings items={r.checks} />
            {r.robust?.net_pnl && (
              <div style={{ marginTop: 16 }}>
                <h3>If the same days had come in a different order ({r.robust.reps.toLocaleString("en-IN")} block-bootstrap resamples)</h3>
                <DataTable rows={[
                  { m: "Net P&L", lo: inr(r.robust.net_pnl[0]), mid: inr(r.robust.net_pnl[1]), hi: inr(r.robust.net_pnl[2]) },
                  { m: "Sharpe (daily, annualised)", lo: num(r.robust.sharpe[0], 2), mid: num(r.robust.sharpe[1], 2), hi: num(r.robust.sharpe[2], 2) },
                  { m: "Max drawdown", lo: inr(r.robust.max_drawdown[2]), mid: inr(r.robust.max_drawdown[1]), hi: inr(r.robust.max_drawdown[0]) },
                ]} cols={[{ key: "m", label: "Measure" }, { key: "lo", label: "Unlucky (5th percentile)", align: "r" }, { key: "mid", label: "Middle", align: "r" }, { key: "hi", label: "Lucky (95th percentile)", align: "r" }]} />
              </div>
            )}
            <p className="muted small" style={{ marginTop: 14 }}>
              {r.spec.data === "eod"
                ? "Daily-bar engine: entries, exits and stops happen at the day's close, so moves inside the day are not seen. Delivery at expiry is not modelled. "
                : "Orders placed on a bar's close fill at the next bar's open, with slippage against you. Per-leg stops are checked on each bar's high and low. Positions held to expiry settle at the exchange's official closing value where the daily index file has it (NIFTY and BANKNIFTY from 2021); otherwise at the last spot print, which is counted as a warning above. "}
              The margin figure re-creates SPAN's scenarios with the exchange's scan ranges where they are on file; it is an estimate, and typically within a few percent for straddles and futures and about 10% for spreads.
            </p>
          </>
        )}
        {show("Breakdowns") && (
          Object.keys(r.breakdowns ?? {}).length === 0 ? <Empty icon="chart" title="No trades">The strategy never entered a position in this period, so there is nothing to break down.</Empty> : (
            <div className="stack">
              <div className="chips">
                {Object.keys(r.breakdowns).map((k) => <button key={k} className={`chip ${k === bd ? "on" : ""}`} onClick={() => setBd(k)}>By {k.toLowerCase()}</button>)}
              </div>
              {bdRows.length <= 40 && <Chart option={bdChart} height={240} label={`Net profit and loss by ${bd.toLowerCase()}`} />}
              <DataTable rows={bdRows} maxHeight={360} cols={[
                { key: "key", label: bd },
                { key: bd === "Exit reason" ? "Legs" : "Trades", label: bd === "Exit reason" ? "Legs" : "Trades", align: "r" },
                { key: "Net", label: "Net P&L", align: "r", render: (x) => <span className={signClass(x.Net)}>{inr(x.Net)}</span> },
                { key: "Average", label: "Average", align: "r", render: (x) => inr(x.Average) },
                ...(bd === "Exit reason" ? [] : [{ key: "WinRate", label: "Win rate", align: "r" as const, render: (x: any) => pct(x.WinRate) }]),
              ]} />
            </div>
          )
        )}
        {show("Trade log") && (
          r.trades.length === 0 ? <Empty icon="chart" title="No trades">The strategy never entered a position in this period. Check the entry days, time and conditions above.</Empty> : (
            <>
              <div className="bt-strip">
                <div className="card-head" style={{ marginBottom: 2 }}><h3 style={{ margin: 0 }}>Cumulative net P&L (₹)</h3><span className="hint">{dayLegs && chartDay
                  ? (dayLegs.n ? <>{fdate(chartDay)}: {dayLegs.n} {dayLegs.n === 1 ? "leg" : "legs"} exited, net <span className={signClass(dayLegs.net)}>{inr(dayLegs.net)}</span>{" "}(marked on this page of the log)</> : `${fdate(chartDay)}: no legs exited`)
                  : "Point at a row to find its exit day here; point at the chart to mark that day's legs."}</span></div>
                <Chart option={equity} height={150} label="Cumulative net profit and loss, linked to the trade log" onPoint={onEquityPoint} activeIndex={rowTip} />
              </div>
              <div className="row" style={{ marginBottom: 10 }}>
                <span className="muted">{r.trades.length.toLocaleString("en-IN")} legs.{r.spec.data === "eod" ? " Daily-bar result: no minute chart." : " Click a row to see the trade on the minute chart."}</span>
                <span className="spacer" />
                <a className="btn" href={`/api/results/${r.id}/trades.csv`}>Download CSV</a>
              </div>
              <DataTable rows={r.trades} cols={tradeCols} pageSize={50} rowClass={tradeRowClass} onRowHover={onTradeHover} onRowClick={r.spec.data === "eod" ? undefined : (row) => setDrill(row.group)} />
            </>
          )
        )}
        {show("All numbers") && (
          <DataTable rows={DETAIL.filter(([k]) => s[k] != null).map(([k, label, f]) => ({ label, value: f(s[k]) }))}
                     cols={[{ key: "label", label: "Measure" }, { key: "value", label: "Value", align: "r" }]} />
        )}
      </div>
    </div>
    {/* outside the rising stack: a transformed ancestor would trap the fixed-position modal */}
    {drill != null && <TradeDrill resultId={r.id} group={drill} scale={scale} onClose={() => setDrill(null)} />}
    </>
  );
}


function TradeDrill({ resultId, group, scale, onClose }: { resultId: string; group: number; scale: number; onClose: () => void }) {
  const [d, setD] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { setD(null); api.get(`/results/${resultId}/trades/${group}/chart`).then(setD, (e) => setErr(e.message)); }, [resultId, group]);
  const spot = useMemo(() => d && lineOption(d.series, "t", [{ key: "spot", name: "Spot", slot: 7 }], { yFmt: (v) => num(v, 2), axisFmt: (v) => num(v, 0) }), [d]);
  const ts: string[] = useMemo(() => (d?.series ?? []).map((x: any) => String(x.t)), [d]);
  const [rowTip, setRowTip] = useState<number | null>(null);
  const [bar, setBar] = useState<number | null>(null);
  const drillCols = useMemo(() => d && withPnlHeat(TRADE_COLS.filter((c) => !["expiry", "costs"].includes(c.key)), scale), [d, scale]);
  const onRow = (row: any | null) => {
    if (!row) { setRowTip(null); setBar(null); return; }
    const i = barAtOrBefore(ts, row.exit_time);
    setRowTip(i >= 0 ? i : barAtOrBefore(ts, row.entry_time) >= 0 ? barAtOrBefore(ts, row.entry_time) : null);
  };
  const rowCls = (row: any) => (bar != null && (barAtOrBefore(ts, row.entry_time) === bar || barAtOrBefore(ts, row.exit_time) === bar) ? "active" : undefined);
  const legs = useMemo(() => d && lineOption(d.series, "t", d.legs.map((n: string) => ({ key: n, name: n })), {
    yFmt: (v) => num(v, 2), axisFmt: (v) => num(v, 0),
    marks: d.marks.map((m: any) => ({ series: m.leg, x: m.t, y: m.price, kind: m.kind, label: m.kind === "entry" ? num(m.price, 2) : `${num(m.price, 2)} ${m.label}` })),
  }), [d]);
  return (
    <Modal title={d ? <>Trade {group} · net <span className={signClass(d.net_pnl)}>{inr(d.net_pnl)}</span></> : `Trade ${group}`} onClose={onClose}>
      {err && <ErrorBox error={err} />}
      {!d && !err && <Loading what="Loading minute data" shape="chart" />}
      {d && (
        <div className="stack">
          <div><h3>Option prices (₹) · ▲ entry, □ exit</h3><Legend items={d.legs.map((n: string, i: number) => ({ name: n, slot: i + 1 }))} />
            <Chart option={legs!} height={280} label="Minute prices of each leg with entry and exit marked" onPoint={setBar} activeIndex={rowTip} /></div>
          <div><h3>Spot</h3><Chart option={spot!} height={180} label="Spot price over the life of the trade" onPoint={setBar} activeIndex={rowTip} /></div>
          <DataTable rows={d.table} cols={drillCols!} rowClass={rowCls} onRowHover={onRow} />
          <p className="muted small">{d.step_minutes > 1 ? `Shown at ${d.step_minutes}-minute steps because the trade spans several days; fills use 1-minute bars. ` : ""}
            {d.truncated ? "Only the first 12 sessions are shown. " : ""}Markers sit at the fill price, which includes slippage, so they can be off the line.</p>
        </div>
      )}
    </Modal>
  );
}
