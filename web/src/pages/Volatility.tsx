import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { Chart, Legend, lineOption, OptionFn } from "../components/Chart";
import { DataTable, Empty, ErrorBox, Field, Findings, Loading, Metric, Tabs } from "../components/ui";
import { canAnimate, fdate, heat, num, pct, signClass, signed, useFetch, useLocal } from "../lib";
import "./research1.css";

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
    const t = window.setTimeout(() => el.classList.remove("stagger"), 800);
    return () => clearTimeout(t);
  }, [key]);
  return ref;
}

/** Fixed heat scales for each event's price move: a move this size (%) gets the strongest shade. */
const MOVE_SCALE = 5;

function Picker({ list, value, onPick }: { list: any[]; value: string; onPick: (s: string) => void }) {
  const [q, setQ] = useState("");
  const [open, setOpen] = useState(false);
  const [hi, setHi] = useState(0);
  const box = useRef<HTMLDivElement>(null);
  const matches = useMemo(() => {
    const t = q.trim().toUpperCase();
    if (!t) return list.slice(0, 40);
    const starts = list.filter((s) => s.symbol.startsWith(t));
    const rest = list.filter((s) => !s.symbol.startsWith(t) && (s.symbol.includes(t) || String(s.name).toUpperCase().includes(t)));
    return [...starts, ...rest].slice(0, 40);
  }, [q, list]);
  useEffect(() => {
    const off = (e: MouseEvent) => { if (!box.current?.contains(e.target as Node)) setOpen(false); };
    document.addEventListener("mousedown", off);
    return () => document.removeEventListener("mousedown", off);
  }, []);
  const choose = (s: string) => { onPick(s); setQ(""); setOpen(false); };
  return (
    <div className="combo" ref={box} style={{ width: 340 }}>
      <input aria-label="Search F&O symbols" role="combobox" aria-expanded={open} placeholder={`${value} · search index or stock`} value={q}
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
              <span><b>{s.symbol}</b> <span className="muted">{s.name !== s.symbol ? s.name : ""}</span></span>
              {s.index && <span className="muted small">Index</span>}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

/** Show the points themselves: these curves have few, unevenly spaced observations. */
const withMarkers = (o: OptionFn, size = 6): OptionFn => (t) => {
  const out = o(t);
  out.series.forEach((s: any) => { s.showSymbol = true; s.symbol = "circle"; s.symbolSize = size; });
  return out;
};

const SPANS: Record<string, number> = { "6 months": 126, "1 year": 252, "2 years": 504 };
const TABS = ["Implied vs realised", "Smile", "Term structure", "Events"];

export default function Volatility() {
  const [sp, setSp] = useSearchParams();
  const [last, setLast] = useLocal("fnolab-last-vol-symbol", "NIFTY");
  const symbol = (sp.get("symbol") ?? last).toUpperCase();
  const expiry = sp.get("expiry");
  const list = useFetch("/volatility");
  const v = useFetch(`/volatility/${encodeURIComponent(symbol)}${expiry ? `?expiry=${expiry}` : ""}`);
  const [tab, setTab] = useState(TABS[0]);
  const [span, setSpan] = useState("1 year");
  const [xMode, setXMode] = useState<"strike" | "moneyness">("moneyness");
  const d = v.data;
  useEffect(() => { if (d?.symbol && d.symbol !== last) setLast(d.symbol); }, [d?.symbol]); // eslint-disable-line
  const pick = (s: string) => setSp({ symbol: s });
  const pickExpiry = (e: string) => setSp({ symbol, expiry: e });
  const reveal = useStaggerOn(d?.symbol);

  const hist = useMemo(() => (d ? d.history.slice(-SPANS[span]) : []), [d, span]);
  const ivRv = useMemo<OptionFn | null>(() => {
    if (!d) return null;
    const base = lineOption(hist, "d", [{ key: "iv", name: "ATM implied" }, { key: "rv", name: `${d.rv_window}-day realised` }], { yFmt: (x) => pct(x), axisFmt: (x) => num(x, 0) + "%" });
    const marks = hist.filter((r: any) => r.event);
    return (t) => {
      const o = base(t);
      if (marks.length) {
        o.series[0].markLine = {
          silent: true, symbol: "none", lineStyle: { color: t.line, type: "dashed" },
          label: { color: t.ink2, fontSize: 11, formatter: (p: any) => p.name },
          data: marks.map((r: any) => ({ xAxis: r.d, name: String(r.event).replace("Union ", "").replace("General election result", "Election") })),
        };
        o.grid = { ...o.grid, top: 26 };
      }
      return o;
    };
  }, [d, hist]);
  const spread = useMemo(() => d && lineOption(hist, "d", [{ key: "spread", name: "Implied minus realised" }], { yFmt: (x) => signed(x, 1, " pts"), axisFmt: (x) => num(x, 0), zero: true }), [d, hist]);

  const smile = useMemo<OptionFn | null>(() => {
    const pts: any[] = d?.smile?.points ?? [];
    if (!pts.length) return null;
    const label = (p: any) => (xMode === "strike" ? String(p.strike) : (p.moneyness_pct > 0 ? "+" : "") + p.moneyness_pct.toFixed(1) + "%");
    const rows = pts.map((p) => ({ x: label(p), iv: p.iv }));
    const atm = pts.reduce((a, b) => (Math.abs(b.moneyness_pct) < Math.abs(a.moneyness_pct) ? b : a));
    return withMarkers(lineOption(rows, "x", [{ key: "iv", name: "Implied volatility" }], { yFmt: (x) => pct(x), axisFmt: (x) => num(x, 0) + "%", dates: false, vline: { x: label(atm), label: "forward" } }), pts.length > 60 ? 3 : 5);
  }, [d, xMode]);

  const term = useMemo<OptionFn | null>(() => {
    const rows: any[] = d?.term ?? [];
    if (rows.length < 2) return null;
    return withMarkers(lineOption(rows.map((r) => ({ x: `${fdate(r.expiry).slice(0, 6)} ${r.expiry.slice(2, 4)} · ${r.days}d`, iv: r.atm_iv })), "x", [{ key: "iv", name: "ATM implied volatility" }], { yFmt: (x) => pct(x), axisFmt: (x) => num(x, 0) + "%", dates: false }), 8);
  }, [d]);

  const s = d?.summary;
  const ratio = s?.atm_iv != null && s?.realised_vol ? s.atm_iv / s.realised_vol : null;
  return (
    <>
      <div className="page-head">
        <div>
          <h1>Volatility{d ? ` · ${d.name}` : ""}</h1>
          <div className="sub">
            {d ? <>{d.symbol} · settlement prices of {fdate(d.as_of)} · implied-volatility history from {fdate(d.history_from)}{!list.data?.find((x: any) => x.symbol === d.symbol)?.index && <> · <Link to={`/stocks/${d.symbol}`}>stock page</Link></>}</>
              : "Implied against realised volatility, the smile, the term structure and events."}
          </div>
        </div>
        {list.data && <Picker list={list.data} value={symbol} onPick={pick} />}
      </div>
      {(v.error || list.error) && <ErrorBox error={(v.error || list.error)!} />}
      {v.loading && !d && <Loading what="Computing implied volatilities" shape="page" />}
      {d && s && (
        <div className="stack" ref={reveal} style={{ opacity: v.loading ? 0.6 : 1, transition: "opacity .2s" }}>
          <div className="metrics">
            <Metric label="ATM implied volatility" n={s.atm_iv} fmt={(x) => pct(x)} sub="nearest expiry 5+ days out" />
            <Metric label={`${d.rv_window}-day realised`} n={s.realised_vol} fmt={(x) => pct(x)} sub={ratio != null ? `implied is ${num(ratio, 2)}x realised` : undefined} />
            <Metric label="Implied minus realised" n={s.spread} fmt={(x) => signed(x, 1, " pts")} cls={signClass(s.spread)} />
            <Metric label="IV percentile (1y)" n={s.iv_percentile_1y} fmt={(x) => pct(x, 0)} sub="share of days with lower IV" />
            <Metric label="Skew, 5% put over 5% call" n={s.skew_pts} fmt={(x) => signed(x, 1, " pts")} sub={`expiry ${fdate(d.expiry)}`} />
          </div>
          <div className="card"><h2>What stands out</h2><Findings items={d.findings} /></div>
          <div className="card">
            <Tabs tabs={TABS} value={tab} onChange={setTab} />
            {tab === "Implied vs realised" && ivRv && spread && (
              <div className="stack">
                <div className="chips">{Object.keys(SPANS).map((k) => <button key={k} className={`chip ${k === span ? "on" : ""}`} onClick={() => setSpan(k)}>{k}</button>)}</div>
                <div>
                  <h3>Annualised volatility (%)</h3>
                  <Legend items={[{ name: "ATM implied", slot: 1 }, { name: `${d.rv_window}-day realised`, slot: 2 }]} />
                  <Chart option={ivRv} height={300} label="At the money implied volatility against realised volatility" />
                </div>
                <div><h3>Implied minus realised (volatility points)</h3><Chart option={spread} height={190} label="Gap between implied and realised volatility" /></div>
                <p className="muted small">
                  Implied is the at-the-money figure for the nearest expiry at least five days away, so it jumps a little when that expiry rolls.
                  Realised is the standard deviation of the last {d.rv_window} daily returns ({d.realised_source}), annualised. Realised looks
                  back and implied looks ahead: a gap is not by itself a mispricing. Dashed lines mark dates in <code>reference/events.yaml</code>.
                </p>
              </div>
            )}
            {tab === "Smile" && (
              <div className="stack">
                <div className="row">
                  <Field label="Expiry">
                    <select style={{ width: 230 }} value={d.expiry} onChange={(e) => pickExpiry(e.target.value)}>
                      {d.expiries.map((e: string) => <option key={e} value={e}>{fdate(e)}</option>)}
                    </select>
                  </Field>
                  <div className="chips" style={{ alignSelf: "flex-end", paddingBottom: 2 }}>
                    <button className={`chip ${xMode === "moneyness" ? "on" : ""}`} onClick={() => setXMode("moneyness")}>By distance from forward</button>
                    <button className={`chip ${xMode === "strike" ? "on" : ""}`} onClick={() => setXMode("strike")}>By strike</button>
                  </div>
                </div>
                {smile ? (
                  <>
                    <div><h3>Implied volatility by {xMode === "strike" ? "strike" : "distance from the forward"} · {d.smile.days} days to expiry (%)</h3>
                      <Chart option={smile} height={300} label="Implied volatility across strikes for the chosen expiry" /></div>
                    <div className="metrics">
                      <Metric label="Forward" n={d.smile.forward} fmt={(x) => num(x, 2)} sub={`spot ${num(d.smile.spot, 2)}`} />
                      <Metric label="At the forward" n={d.smile.atm_iv} fmt={(x) => pct(x)} />
                      <Metric label="5% below (puts)" n={d.smile.put_5pct_iv} fmt={(x) => pct(x)} />
                      <Metric label="5% above (calls)" n={d.smile.call_5pct_iv} fmt={(x) => pct(x)} />
                      <Metric label="Skew" n={d.smile.skew_pts} fmt={(x) => signed(x, 1, " pts")} sub="put side minus call side" />
                    </div>
                    <p className="muted small">Each point is an out-of-the-money option with open interest or volume that day: puts below the forward, calls above, within 20% of it. Far strikes settle at stale prices, so the wings are noisier than the middle.</p>
                  </>
                ) : <Empty icon="chart" title="No smile for this expiry">No strike on this expiry is quoted on both sides, so there is no smile to draw.</Empty>}
              </div>
            )}
            {tab === "Term structure" && (
              term ? (
                <div className="stack">
                  <div><h3>At-the-money implied volatility by expiry (%)</h3><Chart option={term} height={280} label="At the money implied volatility for each expiry" /></div>
                  <DataTable rows={d.term} cols={[
                    { key: "expiry", label: "Expiry", render: (r: any) => fdate(r.expiry) },
                    { key: "days", label: "Days", align: "r" },
                    { key: "atm_iv", label: "ATM IV", align: "r", render: (r: any) => pct(r.atm_iv) },
                    { key: "atm_strike", label: "ATM strike", align: "r", render: (r: any) => num(r.atm_strike, r.atm_strike % 1 ? 1 : 0) },
                    { key: "atm_volume", label: "Volume at that strike", align: "r", render: (r: any) => num(r.atm_volume, 0) },
                  ]} />
                  <p className="muted small">Expiries more than 100 days out are shown only if their at-the-money strike traded that day. Thinly traded expiries (low volume in the table) carry settlement prices that may not reflect a real quote.</p>
                </div>
              ) : <Empty icon="chart" title="No term structure">Fewer than two expiries have a usable at-the-money quote.</Empty>
            )}
            {tab === "Events" && (
              <div className="stack">
                <div className="banner warning"><div>{d.events.note}</div></div>
                {d.events.by_type.length > 0 && (
                  <div>
                    <h3>Average by event type</h3>
                    <DataTable rows={d.events.by_type} cols={[
                      { key: "type", label: "Event" },
                      { key: "events", label: "Events", align: "r" },
                      { key: "avg_iv_runup_5d", label: "IV, 5 days before", align: "r", render: (r: any) => signed(r.avg_iv_runup_5d, 1, " pts") },
                      { key: "avg_iv_change", label: "IV on the day", align: "r", render: (r: any) => signed(r.avg_iv_change, 1, " pts") },
                      { key: "avg_abs_move_pct", label: "Move on the day", align: "r", render: (r: any) => num(r.avg_abs_move_pct, 2, "%") },
                      { key: "avg_abs_next_day_move_pct", label: "Move next day", align: "r", render: (r: any) => num(r.avg_abs_next_day_move_pct, 2, "%") },
                      { key: "typical_abs_move_pct", label: "Ordinary day", align: "r", render: (r: any) => num(r.typical_abs_move_pct, 2, "%") },
                      { key: "enough", label: "Sample", render: (r: any) => (r.enough ? "Usable" : `Too few (under ${d.rules.min_events})`) },
                    ]} />
                  </div>
                )}
                {d.events.by_type.length === 0 && d.events.events.length === 0 && (
                  <Empty icon="search" title="No events in this history">None of the dates in the events file falls inside the F&amp;O history for {d.symbol}.</Empty>
                )}
                {d.events.events.length > 0 && (
                  <div>
                    <h3>Each event</h3>
                    <DataTable rows={d.events.events} initialSort={{ key: "date", dir: -1 }} cols={[
                      { key: "date", label: "Date", render: (r: any) => fdate(r.date) + (r.session !== r.date ? ` (traded ${fdate(r.session).slice(0, 6)})` : "") },
                      { key: "type", label: "Event" },
                      { key: "iv_before", label: "IV before", align: "r", render: (r: any) => pct(r.iv_before) },
                      { key: "iv_after", label: "IV after", align: "r", render: (r: any) => pct(r.iv_after) },
                      { key: "iv_change", label: "Change", align: "r", render: (r: any) => signed(r.iv_change, 1, " pts") },
                      { key: "iv_runup_5d", label: "5 days before", align: "r", render: (r: any) => signed(r.iv_runup_5d, 1, " pts") },
                      { key: "move_pct", label: "Move on the day", align: "r", render: (r: any) => <span className={signClass(r.move_pct)}>{signed(r.move_pct, 2, "%")}</span>, cellStyle: (r: any) => heat(r.move_pct, MOVE_SCALE) },
                      { key: "next_day_move_pct", label: "Next day", align: "r", render: (r: any) => <span className={signClass(r.next_day_move_pct)}>{signed(r.next_day_move_pct, 2, "%")}</span>, cellStyle: (r: any) => heat(r.next_day_move_pct, MOVE_SCALE) },
                    ]} />
                  </div>
                )}
                <p className="muted small">
                  "IV on the day" compares the close before the event with the close of the event session; averages of moves use absolute size. "Ordinary day"
                  is the median absolute daily move over the whole history. Event dates come from <code>fnolab/reference/events.yaml</code>, which you can extend;
                  the daily F&O file starts in 2024, so few events are covered. Price moves for each event are shaded by direction, full at a {MOVE_SCALE}% move.
                </p>
              </div>
            )}
          </div>
        </div>
      )}
    </>
  );
}
