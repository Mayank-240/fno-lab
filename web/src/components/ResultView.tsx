import { useEffect, useMemo, useState } from "react";
import { flushSync } from "react-dom";
import { areaOption, Chart, lineOption, signedBarOption } from "./Chart";
import { Col, DataTable, ErrorBox, Findings, Loading, Metric, Modal, Tabs } from "./ui";
import { api, fdate, inr, num, pct, signClass } from "../lib";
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

export default function ResultView({ r }: { r: any }) {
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
  if (!r.daily.length) return <div className="card empty">No sessions in that date range.</div>;
  return (
    <div className="stack">
      <div className="metrics">
        <Metric label="Net P&L" value={inr(s.net_pnl)} cls={signClass(s.net_pnl)} sub={`${inr(s.total_costs)} costs`} />
        <Metric label="Return on capital / year" value={pct(s.annual_return_pct_of_capital)} sub={`on ${inr(r.spec.capital)}`} />
        <Metric label="Peak margin (estimate)" value={inr(s.peak_margin_estimate)} sub={s.annual_return_pct_of_peak_margin != null ? `${pct(s.annual_return_pct_of_peak_margin)} a year on it` : "long-only: no margin"} />
        <Metric label="Max drawdown" value={inr(s.max_drawdown)} sub={`${pct(s.max_drawdown_pct_of_capital)} of capital`} />
        <Metric label="Trades" value={num(s.trades, 0)} sub={`${num(s.years, 1)} years`} />
        <Metric label="Win rate" value={pct(s.win_rate_pct)} sub={`avg ${inr(s.expectancy_per_trade)} per trade`} />
        <Metric label="Profit factor" value={num(s.profit_factor, 2)} sub={`Sharpe ${num(s.sharpe_daily, 2)}`} />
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
          Object.keys(r.breakdowns ?? {}).length === 0 ? <div className="empty">No trades.</div> : (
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
          r.trades.length === 0 ? <div className="empty">No trades.</div> : (
            <>
              <div className="row" style={{ marginBottom: 10 }}>
                <span className="muted">{r.trades.length.toLocaleString("en-IN")} legs.{r.spec.data === "eod" ? " Daily-bar result: no minute chart." : " Click a row to see the trade on the minute chart."}</span>
                <span className="spacer" />
                <a className="btn" href={`/api/results/${r.id}/trades.csv`}>Download CSV</a>
              </div>
              <DataTable rows={r.trades} cols={TRADE_COLS} pageSize={50} onRowClick={r.spec.data === "eod" ? undefined : (row) => setDrill(row.group)} />
              {drill != null && <TradeDrill resultId={r.id} group={drill} onClose={() => setDrill(null)} />}
            </>
          )
        )}
        {show("All numbers") && (
          <DataTable rows={DETAIL.filter(([k]) => s[k] != null).map(([k, label, f]) => ({ label, value: f(s[k]) }))}
                     cols={[{ key: "label", label: "Measure" }, { key: "value", label: "Value", align: "r" }]} />
        )}
      </div>
    </div>
  );
}


function TradeDrill({ resultId, group, onClose }: { resultId: string; group: number; onClose: () => void }) {
  const [d, setD] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { setD(null); api.get(`/results/${resultId}/trades/${group}/chart`).then(setD, (e) => setErr(e.message)); }, [resultId, group]);
  const spot = useMemo(() => d && lineOption(d.series, "t", [{ key: "spot", name: "Spot", slot: 7 }], { yFmt: (v) => num(v, 2), axisFmt: (v) => num(v, 0) }), [d]);
  const legs = useMemo(() => d && lineOption(d.series, "t", d.legs.map((n: string) => ({ key: n, name: n })), {
    yFmt: (v) => num(v, 2), axisFmt: (v) => num(v, 0),
    marks: d.marks.map((m: any) => ({ series: m.leg, x: m.t, y: m.price, kind: m.kind, label: m.kind === "entry" ? num(m.price, 2) : `${num(m.price, 2)} ${m.label}` })),
  }), [d]);
  return (
    <Modal title={d ? <>Trade {group} · net <span className={signClass(d.net_pnl)}>{inr(d.net_pnl)}</span></> : `Trade ${group}`} onClose={onClose}>
      {err && <ErrorBox error={err} />}
      {!d && !err && <Loading what="Loading minute data" />}
      {d && (
        <div className="stack">
          <div><h3>Option prices (₹) · ▲ entry, □ exit</h3><Legend items={d.legs.map((n: string, i: number) => ({ name: n, slot: i + 1 }))} />
            <Chart option={legs!} height={280} label="Minute prices of each leg with entry and exit marked" /></div>
          <div><h3>Spot</h3><Chart option={spot!} height={180} label="Spot price over the life of the trade" /></div>
          <DataTable rows={d.table} cols={TRADE_COLS.filter((c) => !["expiry", "costs"].includes(c.key))} />
          <p className="muted small">{d.step_minutes > 1 ? `Shown at ${d.step_minutes}-minute steps because the trade spans several days; fills use 1-minute bars. ` : ""}
            {d.truncated ? "Only the first 12 sessions are shown. " : ""}Markers sit at the fill price, which includes slippage, so they can be off the line.</p>
        </div>
      )}
    </Modal>
  );
}
