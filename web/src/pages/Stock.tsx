import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { areaOption, Chart, groupedBarOption, Legend, lineOption } from "../components/Chart";
import { DataTable, Empty, ErrorBox, Findings, Loading, Metric, Tabs } from "../components/ui";
import { canAnimate, compact, fdate, heat, inr, num, pct, signClass, signed, useFetch, useLocal } from "../lib";
import "./research1.css";

export function SymbolPicker({ list, value, onPick }: { list: any[]; value: string; onPick: (s: string) => void }) {
  const [q, setQ] = useState("");
  const [open, setOpen] = useState(false);
  const [hi, setHi] = useState(0);
  const box = useRef<HTMLDivElement>(null);
  const matches = useMemo(() => {
    const t = q.trim().toUpperCase();
    if (!t) return list.filter((s) => s.fo).slice(0, 40);
    const starts = list.filter((s) => s.symbol.startsWith(t));
    const rest = list.filter((s) => !s.symbol.startsWith(t) && (s.symbol.includes(t) || (s.company ?? "").toUpperCase().includes(t)));
    return [...starts, ...rest].slice(0, 40);
  }, [q, list]);
  useEffect(() => {
    const off = (e: MouseEvent) => { if (!box.current?.contains(e.target as Node)) setOpen(false); };
    document.addEventListener("mousedown", off);
    return () => document.removeEventListener("mousedown", off);
  }, []);
  const choose = (s: string) => { onPick(s); setQ(""); setOpen(false); };
  return (
    <div className="combo" ref={box} style={{ width: 360 }}>
      <input aria-label="Search stocks" role="combobox" aria-expanded={open} placeholder={`${value} · search symbol or company`} value={q}
        onFocus={() => setOpen(true)} onChange={(e) => { setQ(e.target.value); setOpen(true); setHi(0); }}
        onKeyDown={(e) => {
          if (e.key === "ArrowDown") { setHi(Math.min(hi + 1, matches.length - 1)); e.preventDefault(); }
          else if (e.key === "ArrowUp") { setHi(Math.max(hi - 1, 0)); e.preventDefault(); }
          else if (e.key === "Enter" && matches[hi]) choose(matches[hi].symbol);
          else if (e.key === "Escape") setOpen(false);
        }} />
      {open && (
        <div className="combo-list" role="listbox">
          {matches.length === 0 && <div className="combo-item muted">No match</div>}
          {matches.map((s, i) => (
            <div key={s.symbol} role="option" aria-selected={i === hi} className={`combo-item ${i === hi ? "on" : ""}`} onMouseDown={() => choose(s.symbol)} onMouseEnter={() => setHi(i)}>
              <span><b>{s.symbol}</b> <span className="muted">{s.company ?? ""}</span></span>
              {s.fo && <span className="muted small">F&O</span>}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

const SPANS: Record<string, number> = { "1 year": 252, "3 years": 756, All: 100000 };

/** Plays `.stagger` on the element's children when `key` changes to a new loaded value (not on other re-renders). */
function useStaggerOn(key: unknown) {
  const ref = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el || key == null) return;
    el.classList.remove("stagger");
    if (!canAnimate()) return;
    void el.offsetWidth; // restart
    el.classList.add("stagger");
    const t = window.setTimeout(() => el.classList.remove("stagger"), 800); // later children appear without replaying
    return () => clearTimeout(t);
  }, [key]);
  return ref;
}

export default function Stock() {
  const params = useParams();
  const nav = useNavigate();
  const [last, setLast] = useLocal("fnolab-last-stock", "RELIANCE");
  const symbol = (params.symbol ?? last).toUpperCase();
  const list = useFetch("/stocks");
  const st = useFetch(`/stocks/${symbol}`);
  const [tab, setTab] = useState("What stands out");
  const [span, setSpan] = useState("3 years");
  const s = st.data;
  const fo = useFetch(s?.has_fo && tab === "Futures and options" ? `/stocks/${symbol}/fo` : null);
  useEffect(() => { if (params.symbol && s) setLast(symbol); }, [s?.symbol]); // eslint-disable-line
  const reveal = useStaggerOn(s?.symbol);

  const view = useMemo(() => {
    if (!s) return null;
    const rows = s.series.slice(-SPANS[span]);
    const c0 = rows[0]?.close, b0 = rows.find((r: any) => r.bench != null)?.bench;
    let peak = -Infinity;
    return rows.map((r: any) => {
      peak = Math.max(peak, r.close);
      return { ...r, rel: (r.close / c0) * 100, relBench: r.bench != null ? (r.bench / b0) * 100 : null, dd: (r.close / peak - 1) * 100 };
    });
  }, [s, span]);
  const price = useMemo(() => view && lineOption(view, "d", [{ key: "close", name: "Adjusted close" }, { key: "dma50", name: "50-day average" }, { key: "dma200", name: "200-day average" }], { yFmt: (v) => inr(v, 2), axisFmt: (v) => num(v, 0) }), [view]);
  const rel = useMemo(() => view && lineOption(view, "d", [{ key: "rel", name: symbol }, { key: "relBench", name: "Nifty 50" }], { yFmt: (v) => num(v, 1), axisFmt: (v) => num(v, 0) }), [view, symbol]);
  const dd = useMemo(() => view && areaOption(view, "d", "dd", "Fall from peak", (v) => pct(v), (v) => num(v, 0) + "%"), [view]);
  const f = fo.data;
  const iv = useMemo(() => f && lineOption(f.history, "d", [{ key: "atm_iv", name: "ATM implied volatility" }], { yFmt: (v) => pct(v), axisFmt: (v) => num(v, 0) + "%" }), [f]);
  const oi = useMemo(() => f && lineOption(f.history, "d", [{ key: "fut_oi", name: "Futures open interest" }], { yFmt: (v) => num(v, 0), axisFmt: compact }), [f]);
  const chainChart = useMemo(() => {
    if (!f || !f.chain?.length) return null;
    const ks = f.chain.map((c: any) => c.strike);
    const nearest = ks.reduce((a: number, b: number) => (Math.abs(b - f.chain_info.spot) < Math.abs(a - f.chain_info.spot) ? b : a), ks[0]);
    return groupedBarOption(ks, { name: "Call OI", data: f.chain.map((c: any) => c.call_oi) }, { name: "Put OI", data: f.chain.map((c: any) => c.put_oi) }, (v) => num(v, 0), { x: nearest, label: "spot" });
  }, [f]);

  return (
    <>
      <div className="page-head">
        <div>
          <h1>{s?.company ?? symbol}</h1>
          <div className="sub">{s ? `${symbol} · ${s.sector ?? "sector not available (outside Nifty 500)"} · data to ${fdate(s.as_of)} · ${s.history_days.toLocaleString("en-IN")} sessions` : "Stock analysis"}</div>
          <nav className="r1-links" aria-label="Related pages">
            <Link className="chip on r1-link" to={`/signals?symbol=${encodeURIComponent(symbol)}`}>Test a signal on this stock</Link>
            {s?.has_fo && <Link className="chip on r1-link" to={`/volatility?symbol=${encodeURIComponent(symbol)}`}>Volatility</Link>}
          </nav>
        </div>
        {list.data && <SymbolPicker list={list.data} value={symbol} onPick={(x) => nav(`/stocks/${x}`)} />}
      </div>
      {(st.error || list.error) && <ErrorBox error={(st.error || list.error)!} />}
      {st.loading && !s && <Loading what="Loading the stock" shape="page" />}
      {s && (
        <div className="stack" ref={reveal}>
          <div className="metrics">
            <Metric label="Close" n={s.close} fmt={(x) => inr(x, 2)} />
            <Metric label="1-year return" n={s.returns["1 year"]} fmt={(x) => signed(x, 1, "%")} cls={signClass(s.returns["1 year"])}
                    sub={s.returns["1 year"] != null ? `${signed(s.returns["1 year"] - s.bench_returns["1 year"], 1)} pts vs Nifty 50` : undefined} />
            <Metric label="Volatility (1y)" n={s.vol_1y} fmt={(x) => pct(x, 0)} sub={`Nifty 50: ${pct(s.bench_vol_1y, 0)}`} />
            <Metric label="Beta (1y)" n={s.beta_1y} fmt={(x) => num(x, 2)} />
            <Metric label="From peak" n={s.current_drawdown} fmt={(x) => pct(x, 0)} sub={`worst ${pct(s.max_drawdown, 0)}`} />
            <Metric label="Daily turnover" n={s.avg_turnover_cr} fmt={(x) => `₹${num(x, s.avg_turnover_cr < 10 ? 1 : 0)} cr`} />
          </div>
          <div className="card">
            <Tabs tabs={["What stands out", "Price and risk", "Futures and options", "Data notes"]} value={tab} onChange={setTab} />
            {tab === "What stands out" && (
              <div className="stack">
                <Findings items={s.observations} />
                <div>
                  <h3>Returns, splits and bonuses adjusted</h3>
                  <DataTable rows={[{ name: symbol, ...s.returns }, { name: `${symbol} with dividends`, ...s.total_returns }, { name: "Nifty 50", ...s.bench_returns }]} cols={[
                    { key: "name", label: "" },
                    ...Object.keys(s.returns).map((k) => ({ key: k, label: k, align: "r" as const, render: (r: any) => <span className={signClass(r[k])}>{signed(r[k], 1, "%")}</span> })),
                  ]} />
                </div>
                <p className="muted small">Price-based observations with fixed rules. There are no fundamentals (earnings, debt, valuation) here, and none of this is a recommendation.</p>
              </div>
            )}
            {tab === "Price and risk" && view && (
              <div className="stack">
                <div className="chips">{Object.keys(SPANS).map((k) => <button key={k} className={`chip ${k === span ? "on" : ""}`} onClick={() => setSpan(k)}>{k}</button>)}</div>
                <div><h3>Price (₹, adjusted)</h3><Legend items={[{ name: "Adjusted close", slot: 1 }, { name: "50-day average", slot: 2 }, { name: "200-day average", slot: 3 }]} />
                  <Chart option={price!} height={320} label="Adjusted close with 50 and 200 day averages" /></div>
                <div><h3>Against the Nifty 50 (start of period = 100)</h3><Legend items={[{ name: symbol, slot: 1 }, { name: "Nifty 50", slot: 2 }]} />
                  <Chart option={rel!} height={240} label="Stock and Nifty 50 indexed to 100" /></div>
                <div><h3>Fall from peak in period (%)</h3><Chart option={dd!} height={170} label="Percentage fall from the running peak" /></div>
              </div>
            )}
            {tab === "Futures and options" && (
              !s.has_fo ? <Empty icon="chart" title="No futures and options">{symbol} has no futures and options on NSE.</Empty> :
              fo.error ? <ErrorBox error={fo.error} /> : !f ? <Loading what="Loading futures and options" shape="page" /> : (
                <div className="stack">
                  <div className="metrics">
                    <Metric label="Lot size" n={f.summary.lot} fmt={(x) => num(x, 0)} />
                    <Metric label="ATM implied volatility" n={f.summary.atm_iv} fmt={(x) => pct(x)} />
                    <Metric label="IV percentile (1y)" n={f.summary.iv_percentile_1y} fmt={(x) => pct(x, 0)} sub="share of days with lower IV" />
                    <Metric label="Put/call OI ratio" n={f.summary.pcr} fmt={(x) => num(x, 2)} />
                    <Metric label="Futures OI, 5 days" n={f.summary.fut_oi_chg_5d} fmt={(x) => signed(x, 1, "%")} sub={`futures price ${signed(f.summary.fut_px_chg_5d, 1, "%")}`} />
                  </div>
                  {f.summary.buildup && <div>The last five sessions look like <b>{f.summary.buildup}</b>.</div>}
                  <div><h3>ATM implied volatility, one year (%)</h3><Chart option={iv!} height={220} label="At the money implied volatility over one year" /></div>
                  <div><h3>Futures open interest, one year (shares)</h3><Chart option={oi!} height={200} label="Futures open interest over one year" /></div>
                  <div>
                    <h3>Open interest by strike · expiry {fdate(f.chain_info.expiry)} · spot {num(f.chain_info.spot, 2)}</h3>
                    <Legend items={[{ name: "Call OI", slot: 1 }, { name: "Put OI", slot: 2 }]} />
                    {chainChart ? <Chart option={chainChart} height={260} label="Call and put open interest by strike" />
                    : <Empty icon="chart" title="No option chain">No strikes with open interest on this expiry.</Empty>}
                  </div>
                  <DataTable rows={f.chain} maxHeight={420} cols={[
                    { key: "call_oi", label: "Call OI", align: "r", render: (r: any) => num(r.call_oi, 0) },
                    { key: "call_iv", label: "Call IV %", align: "r", render: (r: any) => num(r.call_iv, 1) },
                    { key: "call_price", label: "Call price", align: "r", render: (r: any) => num(r.call_price, 2) },
                    { key: "strike", label: "Strike", align: "r", render: (r: any) => <b>{num(r.strike, r.strike % 1 ? 1 : 0)}</b> },
                    { key: "put_price", label: "Put price", align: "r", render: (r: any) => num(r.put_price, 2) },
                    { key: "put_iv", label: "Put IV %", align: "r", render: (r: any) => num(r.put_iv, 1) },
                    { key: "put_oi", label: "Put OI", align: "r", render: (r: any) => num(r.put_oi, 0) },
                  ]} />
                  <p className="muted small">As of {fdate(f.chain_info.date)}. Implied volatility uses settlement prices, with the forward taken from put-call parity at the nearest strike.</p>
                </div>
              )
            )}
            {tab === "Data notes" && (
              <div className="stack">
                <div>
                  <h3>Splits and bonuses applied</h3>
                  {s.actions.length ? <DataTable rows={s.actions} cols={[{ key: "date", label: "Ex-date", render: (r: any) => fdate(r.date) }, { key: "factor", label: "Old shares / new shares", align: "r", render: (r: any) => num(r.factor, 3) }, { key: "source", label: "Source" }, { key: "note", label: "Exchange text" }]} /> : <p>None in this history.</p>}
                </div>
                {s.dividends.length > 0 && <div><h3>Recent dividends (₹ per share)</h3>
                  <DataTable rows={s.dividends} cols={[{ key: "date", label: "Ex-date", render: (r: any) => fdate(r.date) }, { key: "dividend", label: "Dividend", align: "r", render: (r: any) => num(r.dividend, 2) }]} /></div>}
                {s.suspicious.length > 0 && (
                  <div>
                    <h3>Large overnight gaps not matched to a clean ratio</h3>
                    <DataTable rows={s.suspicious} cols={[{ key: "date", label: "Date", render: (r: any) => fdate(r.date) }, { key: "prev_close", label: "Previous close", align: "r", render: (r: any) => num(r.prev_close, 2) }, { key: "o", label: "Open", align: "r", render: (r: any) => num(r.o, 2) }, { key: "gap_pct", label: "Gap", align: "r", render: (r: any) => pct(r.gap_pct) }]} />
                  </div>
                )}
                <p className="muted small">"Official" actions come from the corporate-actions file in NSE's daily report bundle, sampled every third session, so the odd one is missed; "inferred" ones are deduced from a price gap that matches a clean share ratio. Demergers are not adjusted and show as unexplained gaps. Correct mistakes in <code>fnolab/reference/corporate_actions.yaml</code>. History is keyed by symbol, so a renamed company starts afresh.</p>
              </div>
            )}
          </div>
          <SignalsToday symbol={symbol} />
          <Sensitivity symbol={symbol} />
        </div>
      )}
    </>
  );
}

// ------------------------------------------------------------------ signals today and option levels

function SignalsToday({ symbol }: { symbol: string }) {
  const q = useFetch(`/signals/stock/${encodeURIComponent(symbol)}`);
  const d = q.data;
  const on: any[] = d ? d.signals.filter((x: any) => x.on_now === true) : [];
  const rest: any[] = d ? d.signals.filter((x: any) => x.on_now !== true) : [];
  const see = (x: any) => <Link to={`/signals?symbol=${encodeURIComponent(symbol)}&signal=${encodeURIComponent(x.key)}`}>see how it has done</Link>;
  const state = (x: any) => !x.available ? "no data for this stock" : x.on_now == null ? "not known today"
    : `not true today${x.last_fired ? ` · last turned true on ${fdate(x.last_fired)}` : " · never true in this history"}`;
  return (
    <div className="card">
      <div className="card-head"><h2>Signals today</h2>{d && <span className="hint">as of {fdate(d.as_of)} · default settings</span>}</div>
      {q.error && <ErrorBox error={q.error} />}
      {q.loading && !d && <Loading what="Checking signals" shape="text" />}
      {d && (
        <div className="stack">
          {on.length ? (
            <div className="sig-list">
              {on.map((x) => (
                <div key={x.key} className="sig-item">
                  <div><Dir expect={x.expect} /><b>{x.label}</b> <span className="muted">· true since {fdate(x.since)}</span></div>
                  <div className="muted small">{x.describe}</div>
                  <div className="small">{see(x)}</div>
                </div>
              ))}
            </div>
          ) : <Empty icon="search" title="No signal is true today">None of the {d.signals.length} signals is true on {fdate(d.as_of)}.</Empty>}
          {rest.length > 0 && (
            <details className="sig-details">
              <summary>Other signals ({rest.length}): not true today or no data</summary>
              <div className="sig-list compact">
                {rest.map((x) => (
                  <div key={x.key} className="sig-item">
                    <span>{x.label}</span> <span className="muted small">· {state(x)}</span>
                    {x.available && <> <span className="small">· {see(x)}</span></>}
                  </div>
                ))}
              </div>
            </details>
          )}
          <p className="muted small">"True since" is the session the condition last turned true. A signal being true says nothing by itself about what comes next; the link shows what followed in the past.
            {on.length > 0 && <> The small marker shows how a signal is conventionally read: <span className="r1-dir up" aria-hidden />usually read as strength, <span className="r1-dir down" aria-hidden />usually read as weakness, <span className="r1-dir none" aria-hidden />no usual reading. It is a label, not a forecast.</>}</p>
          {d.late_series?.length > 0 && (
            <p className="muted small">
              Published late, so signals built on them use an older value and may change at the next refresh:{" "}
              {d.late_series.map((x: any) => `${x.label} (${fdate(x.last)})`).join(", ")}.
            </p>
          )}
          {d.levels && <OptionLevels lv={d.levels} />}
        </div>
      )}
    </div>
  );
}

/** How a signal is conventionally read. A label with a text alternative, never a forecast. */
function Dir({ expect }: { expect?: string | null }) {
  const k = expect === "up" ? "up" : expect === "down" ? "down" : "none";
  const text = k === "up" ? "usually read as strength" : k === "down" ? "usually read as weakness" : "no usual reading";
  return <span title={text}><span className={`r1-dir ${k}`} aria-hidden /><span className="r1-sr">({text}) </span></span>;
}

function OptionLevels({ lv }: { lv: any }) {
  const rows: any[] = lv.by_strike ?? [];
  const [rowHover, setRowHover] = useState<number | null>(null); // table -> chart tooltip
  const [chartAt, setChartAt] = useState<number | null>(null); // chart -> table row highlight
  const walls: any[] = [...(lv.call_walls ?? []), ...(lv.put_walls ?? [])].filter((w) => typeof w.distance_pct === "number");
  const above = walls.filter((w) => w.distance_pct > 0).reduce((a: any, b: any) => (!a || b.distance_pct < a.distance_pct ? b : a), null);
  const below = walls.filter((w) => w.distance_pct < 0).reduce((a: any, b: any) => (!a || b.distance_pct > a.distance_pct ? b : a), null);
  const chartStrike = chartAt != null ? rows[chartAt]?.strike : null;
  const chart = useMemo(() => {
    if (!rows.length) return null;
    const ks = rows.map((r) => r.strike);
    const nearest = lv.spot != null ? ks.reduce((a: number, b: number) => (Math.abs(b - lv.spot) < Math.abs(a - lv.spot) ? b : a), ks[0]) : null;
    return groupedBarOption(ks, { name: "Call OI", data: rows.map((r) => r.call_oi) }, { name: "Put OI", data: rows.map((r) => r.put_oi) }, (v) => num(v, 0),
      nearest != null ? { x: nearest, label: "spot" } : undefined);
  }, [lv]); // eslint-disable-line
  const wallCols = [
    { key: "strike", label: "Strike", align: "r" as const, render: (r: any) => <><b>{num(r.strike, r.strike % 1 ? 1 : 0)}</b>
        {r === above && <span className="r1-near">nearest above spot</span>}{r === below && <span className="r1-near">nearest below spot</span>}</> },
    { key: "oi", label: "Open interest", align: "r" as const, render: (r: any) => num(r.oi, 0) },
    { key: "oi_change", label: "Change today", align: "r" as const, render: (r: any) => <span className={signClass(r.oi_change)}>{signed(r.oi_change, 0)}</span> },
    { key: "distance_pct", label: "From spot", align: "r" as const, render: (r: any) => signed(r.distance_pct, 2, "%") },
  ];
  const wallRowClass = (r: any) => [r === above || r === below ? "r1-near-row" : "", chartStrike != null && r.strike === chartStrike ? "active" : ""].join(" ").trim() || undefined;
  const hoverWall = (r: any) => { if (!r) { setRowHover(null); setChartAt(null); return; } const i = rows.findIndex((x) => x.strike === r.strike); setRowHover(i >= 0 ? i : null); };
  return (
    <div className="stack">
      <h2 style={{ marginTop: 6 }}>Option levels (nearest expiry)</h2>
      <div className="metrics">
        <Metric label="Spot" n={lv.spot} fmt={(x) => num(x, 2)} sub={lv.date ? `as of ${fdate(lv.date)}` : undefined} />
        <Metric label="Expiry" value={fdate(lv.expiry)} sub={lv.lot != null ? `lot ${num(lv.lot, 0)}` : undefined} />
        <Metric label="Max pain" n={lv.max_pain} fmt={(x) => num(x, lv.max_pain % 1 ? 1 : 0)}
                sub={lv.max_pain != null && lv.spot ? `${signed((lv.max_pain / lv.spot - 1) * 100, 2, "%")} from spot` : undefined} />
        <Metric label="Put/call OI ratio" n={lv.pcr_oi} fmt={(x) => num(x, 2)} sub={lv.pcr_volume != null ? `by volume ${num(lv.pcr_volume, 2)}` : undefined} />
      </div>
      <div className="grid cols-2">
        <div><h3>Call walls</h3>{lv.call_walls?.length ? <DataTable rows={lv.call_walls} cols={wallCols} rowClass={wallRowClass} onRowHover={hoverWall} /> : <div className="muted small">None.</div>}</div>
        <div><h3>Put walls</h3>{lv.put_walls?.length ? <DataTable rows={lv.put_walls} cols={wallCols} rowClass={wallRowClass} onRowHover={hoverWall} /> : <div className="muted small">None.</div>}</div>
      </div>
      {chart && (
        <div>
          <h3>Open interest by strike</h3>
          <Legend items={[{ name: "Call OI", slot: 1 }, { name: "Put OI", slot: 2 }]} />
          <Chart option={chart} height={260} label="Call and put open interest by strike, nearest expiry" activeIndex={rowHover} onPoint={setChartAt} />
          <p className="muted small" style={{ marginTop: 4 }}>Point at a wall in the tables to see that strike on the chart, or at the chart to find the strike in the tables.</p>
        </div>
      )}
      {lv.notes?.length > 0 && <div>{lv.notes.map((n: string, i: number) => <p key={i} className="muted small">{n}</p>)}</div>}
    </div>
  );
}


function Sensitivity({ symbol }: { symbol: string }) {
  const { data: d, error, loading } = useFetch<any>(`/signals/sensitivity/${encodeURIComponent(symbol)}`, [symbol]);
  if (error) return null; // macro data not set up: say nothing rather than show an error on every stock
  const clear = (t: unknown) => typeof t === "number" && Math.abs(t) >= 2;
  // shade only readings that are statistically clear; one scale per row (units differ by factor), kept light
  const rowScale = (x: any) => 2.5 * Math.max(Math.abs(x.beta ?? 0), Math.abs(x.beta_ex_market ?? 0), 1e-9);
  const shade = (beta: unknown, t: unknown, x: any) => (clear(t) ? heat(beta, rowScale(x)) : undefined);
  const cell = (beta: unknown, t: unknown) =>
    typeof beta !== "number" ? <span className="muted">–</span>
      : <span className={clear(t) ? signClass(beta) : "muted"}>{signed(beta, 2, "%")}</span>;
  return (
    <div className="card">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <h2>Outside forces</h2>
        {d && <span className="muted small">last {num(d.days, 0)} sessions</span>}
      </div>
      <p className="muted">How this stock's daily move has lined up with the rupee, US markets and rates, crude, gold and volatility.</p>
      {loading && <Loading what="Measuring" shape="table" />}
      {d && (
        <>
          {!d.factors?.length ? <Empty icon="chart" title="Nothing to measure">No outside factor has enough overlapping sessions with this stock.</Empty> :
          <DataTable rows={d.factors} cols={[
            { key: "label", label: "Factor", render: (x: any) => (
              <div style={{ whiteSpace: "normal", minWidth: 260 }}>
                <b>{x.label}</b>
                <div className={clear(x.t) || clear(x.t_ex_market) ? "small" : "muted small"}>{x.reading}</div>
              </div>) },
            { key: "beta_per", label: "Stock's move for each", render: (x: any) => <div className="muted small" style={{ whiteSpace: "normal", minWidth: 180 }}>{x.beta_per}</div> },
            { key: "beta", label: "Overall", align: "r", render: (x: any) => cell(x.beta, x.t), cellStyle: (x: any) => shade(x.beta, x.t, x) },
            { key: "beta_ex_market", label: "Beyond the Nifty", align: "r", render: (x: any) => cell(x.beta_ex_market, x.t_ex_market), cellStyle: (x: any) => shade(x.beta_ex_market, x.t_ex_market, x) },
            { key: "n", label: "Sessions", align: "r", render: (x: any) => num(x.n, 0) },
          ]} />}
          <p className="muted small" style={{ marginTop: 10 }}>Figures in grey are too weak to tell apart from chance. Clear ones get a light shade, stronger for the larger of the two in that row.</p>
          <ul className="muted small" style={{ margin: "6px 0 0", paddingLeft: 18 }}>
            {d.notes.map((n: string) => <li key={n}>{n}</li>)}
          </ul>
        </>
      )}
    </div>
  );
}
