import { useEffect, useRef, useState } from "react";
import { Link, useLocation, useNavigate, useParams } from "react-router-dom";
import ResultView from "../components/ResultView";
import { ErrorBox, Field, JobProgress, Loading, Toast } from "../components/ui";
import { api, celebrate, fdate, inr, useFetch, useJob } from "../lib";
import "./backtesting.css";

const HOLDS: Record<string, string> = { intraday: "Same day (intraday)", dte: "Hold until N days to expiry", expiry: "Hold to expiry settlement", roll: "Hold and roll N days before expiry" };
const SIZING: Record<string, string> = { fixed: "Fixed lots", margin: "Fill a share of capital (by margin estimate)", risk: "Risk a fixed amount per trade" };
const IND_HELP = "spot, vwap (near-month future), sma:N, ema:N, orb_high:N, orb_low:N (first N minutes), prev_close, day_open, vix (previous close), gap_pct, day_change_pct, or a number.";
const STRIKE_HELP = "atm: strikes away from ATM off spot, positive = out of the money. atm_forward: the same off the synthetic future. premium: price closest to the value. delta: |delta| closest to the value (0 to 1). pct_otm: % out of the money.";
const newLeg = () => ({ side: "SELL", type: "CE", expiry: "weekly", strike: { by: "atm", value: 0 }, lots: 1, sl_pct: null, target_pct: null, trail_pct: null, reentries: 0 });
const operand = (v: string) => (v.trim() !== "" && !Number.isNaN(+v) ? +v : v.trim());
const numOrNull = (v: string) => (v.trim() === "" || Number.isNaN(+v) ? null : +v);

// A run the user started on this page; its result gets one sweep of light when it arrives. Module level so a remount on navigation cannot lose it.
let justRan: string | null = null;

export default function Backtest() {
  const { id } = useParams();
  const nav = useNavigate();
  const loc = useLocation();
  const meta = useFetch("/meta");
  const result = useFetch(id ? `/results/${id}` : null);
  const eodList = useFetch("/eod-underlyings");
  const [spec, setSpec] = useState<any>(null);
  const [doc, setDoc] = useState<string | null>(null);
  const [file, setFile] = useState("");
  const [jobId, setJobId] = useState<string | null>(null);
  const [runError, setRunError] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [dteText, setDteText] = useState("");
  const [notes, setNotes] = useState("");
  useEffect(() => setNotes(result.data?.notes ?? ""), [result.data?.id, result.data?.notes]);
  const compare = (loc.state as any)?.compare as { id: string; net: number; slippage: number } | undefined;

  // builder contents: a loaded result's spec, else the default
  useEffect(() => {
    if (id && result.data) load(result.data.spec, result.data.doc ?? null);
    else if (!id && meta.data && !spec) load(meta.data.default_spec);
  }, [id, result.data, meta.data]); // eslint-disable-line

  function load(s0: any, d: string | null = null) {
    const s = structuredClone(s0);
    const range = meta.data?.underlyings[s.underlying];
    if (range && s.data !== "eod") { // keep the dates inside what the archive covers
      if (s.start < range.first || s.start > range.last) s.start = range.first;
      if (s.end > range.last || s.end < s.start) s.end = range.last;
    }
    setSpec(s);
    setDoc(d);
    const dte = s.entry?.dte;
    setDteText(Array.isArray(dte) ? dte.join(",") : dte == null ? "" : String(dte));
  }
  async function pick(f: string) {
    setFile(f);
    setRunError(null);
    if (!f) return load(meta.data.default_spec);
    try { const r = await api.get(`/strategies/${encodeURIComponent(f)}`); load(r.spec, r.doc); } catch (e: any) { setRunError(e.message); }
  }
  const pending = useRef<any>(undefined);
  const aliasOf = useRef<Record<string, string>>({}); // saved run id -> the result it was saved from, so saving does not count as a new result
  const canon = (x: string) => aliasOf.current[x] ?? x;
  const metricsRef = useRef<HTMLDivElement>(null);
  const job = useJob(jobId, (j) => {
    setJobId(null);
    if (j.status === "done") { justRan = j.id; nav(`/backtest/${j.id}`, { state: pending.current }); }
    else setRunError(j.error ?? "The run failed.");
    pending.current = undefined;
  });

  useEffect(() => {
    if (result.data && justRan && result.data.id === justRan) { justRan = null; celebrate(metricsRef.current); }
  }, [result.data]);

  const set = (patch: any) => setSpec((s: any) => ({ ...s, ...patch }));
  const setLeg = (i: number, patch: any) => setSpec((s: any) => ({ ...s, legs: s.legs.map((l: any, k: number) => (k === i ? { ...l, ...patch } : l)) }));

  function finalSpec() {
    if (spec.python) return spec;
    const dte = dteText.split(",").map((x) => x.trim()).filter(Boolean).map(Number);
    if (dte.some((x) => !Number.isInteger(x) || x < 0)) throw new Error("Days to expiry must be whole numbers separated by commas.");
    return { ...spec, entry: { ...spec.entry, dte: dte.length ? dte : null } };
  }
  async function run(override?: any, state?: any) {
    setRunError(null);
    try {
      const body = override ?? finalSpec();
      pending.current = state;
      const r = await api.post(body.data === "eod" ? "/eod-backtests" : "/backtests", { spec: body });
      setJobId(r.job_id);
    } catch (e: any) { setRunError(e.message); }
  }
  async function saveStrategy() {
    try { const r = await api.post("/strategies", { spec: finalSpec() }); setToast(`Saved strategies/${r.file}`); meta.reload(); } catch (e: any) { setRunError(e.message); }
  }
  async function saveRun() {
    try { const r = await api.post(`/results/${id}/save`); aliasOf.current[r.run_id] = canon(id!); setToast("Run saved"); nav(`/backtest/${r.run_id}`, { replace: true }); } catch (e: any) { setRunError(e.message); }
  }
  async function trackForward() {
    try { await api.post("/forward", { result_id: id }); nav("/forward"); } catch (e: any) { setRunError(e.message); }
  }
  async function saveNotes() {
    try { await fetch(`/api/runs/${id}/notes`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ notes }) }); setToast("Notes saved"); result.reload(); } catch (e: any) { setRunError(e.message); }
  }
  function stress() {
    const r = result.data;
    const slip = +(r.spec.slippage_pct ?? 0.5);
    run({ ...r.spec, slippage_pct: slip * 2, name: `${String(r.spec.name).replace(/ \(\d+(\.\d+)?x slippage\)$/, "")} (2x slippage)` },
        { compare: { id: r.id, net: r.summary.net_pnl, slippage: slip } });
  }

  if (meta.error) return <ErrorBox error={meta.error} />;
  if (!meta.data || !spec) return <Loading shape="page" />;
  const isEod = spec.data === "eod";
  const eodU = (eodList.data ?? []).find((x: any) => x.symbol === String(spec.underlying).toUpperCase());
  const u = isEod ? (eodU ?? { first: "2024-01-01", last: "2099-12-31", sessions: 0 }) : (meta.data.underlyings[spec.underlying] ?? Object.values(meta.data.underlyings)[0]);
  function switchData(mode: string) {
    setFile("");
    if (mode === "eod") {
      const last = (eodList.data ?? [])[0]?.last ?? spec.end;
      setSpec({ name: "Covered-style short strangle (daily bars)", data: "eod", underlying: "RELIANCE", start: "2024-01-01", end: last, capital: spec.capital ?? 250000,
        slippage_pct: spec.slippage_pct ?? 0.5, costs: true, entry: { dte: [15] }, exit: { hold: "expiry", dte: 0 },
        legs: [{ ...newLeg(), type: "CE", expiry: "monthly", strike: { by: "pct_otm", value: 5 }, sl_pct: 100 }, { ...newLeg(), type: "PE", expiry: "monthly", strike: { by: "pct_otm", value: 5 }, sl_pct: 100 }] });
      setDteText("15"); setDoc(null);
    } else load(meta.data.default_spec);
  }
  const running = !!jobId;
  const noLegs = !spec.python && spec.legs.length === 0;
  const conds: any[] = spec.entry?.conditions ?? [];
  const sizing: any = spec.sizing ?? {};
  const setCond = (i: number, patch: any) => set({ entry: { ...spec.entry, conditions: conds.map((c, k) => (k === i ? { ...c, ...patch } : c)) } });
  const noDays = !spec.python && !isEod && (spec.entry.weekdays ?? []).length === 0;
  const r = result.data;
  const sameRun = !!(id && r && canon(r.id) === canon(id)); // the loaded result is the one in the address (or the run it was just saved as)

  return (
    <>
      <div className="page-head">
        <div><h1>Backtest</h1><div className="sub">Define a strategy, run it on 1-minute data, then check whether the result deserves trust.</div></div>
        <label className="field" style={{ minWidth: 280 }}>
          <span>Start from</span>
          <select value={file} onChange={(e) => pick(e.target.value)}>
            <option value="">New strategy (short straddle template)</option>
            {meta.data.strategies.map((s: any) => <option key={s.file} value={s.file}>{s.name}{s.kind === "python" ? " · Python" : ""}</option>)}
          </select>
        </label>
      </div>

      <div className="stack">
        <div className="card no-print">
          <div className="bt-groups">
          <div className="bt-group">
          <div className="bt-label">Strategy and data</div>
          <div className="form-grid">
            <div style={{ gridColumn: "span 2" }}><Field label="Name"><input value={spec.name ?? ""} onChange={(e) => set({ name: e.target.value })} /></Field></div>
            <Field label="Data" hint="1-minute bars exist for the indices and MCX commodities. Stock futures and options have daily bars only (from 2024), so they use a simpler positional engine.">
              <select value={isEod ? "eod" : "minute"} onChange={(e) => switchData(e.target.value)} disabled={!!spec.python}>
                <option value="minute">1-minute (indices, commodities)</option><option value="eod">Daily bars (stock F&O)</option>
              </select>
            </Field>
            {isEod ? (
              <Field label="Underlying (NSE F&O symbol)">
                <><input list="eod-symbols" style={{ textTransform: "uppercase" }} value={spec.underlying} onChange={(e) => set({ underlying: e.target.value.toUpperCase() })} />
                  <datalist id="eod-symbols">{(eodList.data ?? []).map((x: any) => <option key={x.symbol} value={x.symbol} />)}</datalist></>
              </Field>
            ) : (
            <Field label="Underlying">
              <select value={spec.underlying} onChange={(e) => {
                const nu = meta.data.underlyings[e.target.value];
                set({ underlying: e.target.value, start: spec.start < nu.first ? nu.first : spec.start, end: spec.end > nu.last ? nu.last : spec.end });
              }}>
                {Object.keys(meta.data.underlyings).map((k) => <option key={k}>{k}</option>)}
              </select>
            </Field>
            )}
          </div>
          </div>
          <div className="bt-group">
          <div className="bt-label">Period</div>
          <div className="form-grid">
            <Field label="From"><input type="date" value={spec.start} min={u.first} max={u.last} onChange={(e) => set({ start: e.target.value })} /></Field>
            <Field label="To"><input type="date" value={spec.end} min={u.first} max={u.last} onChange={(e) => set({ end: e.target.value })} /></Field>
          </div>
          </div>
          <div className="bt-group">
          <div className="bt-label">Money and fills</div>
          <div className="form-grid">
            <Field label="Capital (₹)" hint="Only scales the percentage figures. Margin is not modelled.">
              <input type="number" min={10000} step={10000} value={spec.capital ?? 250000} onChange={(e) => set({ capital: +e.target.value })} />
            </Field>
            <Field label="Slippage %" hint="Applied against you on every market fill, as a % of the option price.">
              <input type="number" min={0} max={5} step={0.1} value={spec.slippage_pct ?? 0.5} onChange={(e) => set({ slippage_pct: +e.target.value })} />
            </Field>
            {!isEod && <Field label="Fill model" hint="Flat: slippage % of the price. Liquidity-aware: also at least one tick, and 2-3x in minutes with little or no volume. The data has no bid or ask, so both are models.">
              <select value={spec.fill?.model ?? "flat"} onChange={(e) => set({ fill: { min_ticks: 1, ...spec.fill, model: e.target.value } })}>
                <option value="flat">Flat %</option><option value="liquidity">Liquidity-aware</option>
              </select>
            </Field>}
          </div>
          </div>
          </div>
          <div className="muted small" style={{ marginTop: 10 }}>
            {isEod ? (eodU ? `Daily F&O data for ${eodU.symbol}: ${fdate(eodU.first)} to ${fdate(eodU.last)}.` : "Pick a symbol that has futures and options on NSE.")
              : `Minute data for ${spec.underlying}: ${fdate(u.first)} to ${fdate(u.last)} (${u.sessions.toLocaleString("en-IN")} sessions).`}
            {(spec.start < u.first || spec.end > u.last) && " Dates outside that range have no data."}
            {!isEod && meta.data.underlyings[spec.underlying]?.exchange === "MCX" && " MCX: the reference price is the future its options settle into; contract multipliers and some charges are from broker pages, so treat rupee figures with care. Sessions run to 23:30."}
          </div>
        </div>

        {spec.python ? (
          <div className="card">
            <div className="card-head"><h2>Custom Python strategy</h2><span className="hint"><code>{spec.python}</code></span></div>
            {doc && <pre style={{ marginBottom: 14 }}>{doc}</pre>}
            <h3>Parameters</h3>
            <div className="form-grid">
              {Object.entries(spec.params ?? {}).map(([k, v]) => (
                <Field key={k} label={k}>
                  {typeof v === "boolean" ? (
                    <select value={String(v)} onChange={(e) => set({ params: { ...spec.params, [k]: e.target.value === "true" } })}><option>true</option><option>false</option></select>
                  ) : typeof v === "number" ? (
                    <input type="number" value={v} onChange={(e) => set({ params: { ...spec.params, [k]: +e.target.value } })} />
                  ) : (
                    <input value={String(v)} onChange={(e) => set({ params: { ...spec.params, [k]: e.target.value } })} />
                  )}
                </Field>
              ))}
            </div>
          </div>
        ) : (
          <>
            {isEod && <div className="banner info"><div><b>Daily-bar mode.</b> Entries and exits happen at the day's close. Stops, targets, trailing stops and the overall stop and target are all checked on closing prices only, and a stop moved today takes effect from the next close. Monthly expiries; strikes by ATM offset or % out of the money; entry a fixed number of trading days before expiry. Stock options settle by delivery, which is not modelled. Re-entries, the fill model and position sizing are not available here.</div></div>}
            <div className="card">
              <h2>When</h2>
              {isEod ? (
                <div className="form-grid">
                  <Field label="Enter at days to expiry" hint="Trading days before the monthly expiry"><input type="number" min={1} max={40} value={dteText} onChange={(e) => setDteText(e.target.value)} /></Field>
                  <Field label="Holding"><select value={spec.exit.hold} onChange={(e) => set({ exit: { ...spec.exit, hold: e.target.value } })}><option value="expiry">Hold to expiry settlement</option><option value="dte">Exit N days before expiry</option></select></Field>
                  <Field label="Exit at days to expiry"><input type="number" min={0} max={30} disabled={spec.exit.hold !== "dte"} value={spec.exit.dte ?? 0} onChange={(e) => set({ exit: { ...spec.exit, dte: +e.target.value } })} /></Field>
                </div>
              ) : (<>
              <div className="form-grid">
                <Field label="Entry time"><input type="time" value={spec.entry.time} onChange={(e) => set({ entry: { ...spec.entry, time: e.target.value } })} /></Field>
                <div style={{ gridColumn: "span 2" }}>
                  <label className="field"><span>Entry weekdays</span></label>
                  <div className="chips" style={{ marginTop: 4 }}>
                    {meta.data.weekdays.map((d: string) => {
                      const on = (spec.entry.weekdays ?? []).includes(d);
                      return <button key={d} type="button" className={`chip ${on ? "on" : ""}`} aria-pressed={on}
                        onClick={() => set({ entry: { ...spec.entry, weekdays: meta.data.weekdays.filter((x: string) => (x === d ? !on : (spec.entry.weekdays ?? []).includes(x))) } })}>{d}</button>;
                    })}
                  </div>
                </div>
                <Field label="Only at days to expiry" hint="Trading days to the first leg's expiry. 0 = expiry day. Example: 0,1. Blank = any day.">
                  <input placeholder="any" value={dteText} onChange={(e) => setDteText(e.target.value)} />
                </Field>
                <Field label="Holding">
                  <select value={spec.exit.hold} onChange={(e) => set({ exit: { ...spec.exit, hold: e.target.value } })}>
                    {Object.entries(HOLDS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
                  </select>
                </Field>
                <Field label="Exit time"><input type="time" disabled={spec.exit.hold === "expiry"} value={spec.exit.time} onChange={(e) => set({ exit: { ...spec.exit, time: e.target.value } })} /></Field>
                <Field label={spec.exit.hold === "roll" ? "Roll at days to expiry" : "Exit at days to expiry"}><input type="number" min={0} max={30} disabled={spec.exit.hold !== "dte" && spec.exit.hold !== "roll"} value={spec.exit.dte ?? 0} onChange={(e) => set({ exit: { ...spec.exit, dte: +e.target.value } })} /></Field>
              </div>
              <div style={{ marginTop: 16 }}>
                <div className="card-head" style={{ marginBottom: 6 }}><h3 style={{ margin: 0 }}>Entry conditions (optional)</h3><span className="hint" title={IND_HELP}>What can I compare? ⓘ</span></div>
                <datalist id="indicators">{(meta.data.indicators ?? []).map((x: string) => <option key={x} value={x} />)}</datalist>
                {conds.map((c: any, i: number) => (
                  <div className="row" key={i} style={{ marginBottom: 6 }}>
                    <input aria-label="Left side" list="indicators" style={{ width: 170 }} value={String(c.left ?? "spot")} onChange={(e) => setCond(i, { left: operand(e.target.value) })} />
                    <select aria-label="Comparison" style={{ width: 110 }} value={c.op ?? "above"} onChange={(e) => setCond(i, { op: e.target.value })}><option value="above">is above</option><option value="below">is below</option></select>
                    <input aria-label="Right side" list="indicators" style={{ width: 170 }} value={String(c.right ?? "")} onChange={(e) => setCond(i, { right: operand(e.target.value) })} />
                    <button className="btn ghost" aria-label={`Remove condition ${i + 1}`} onClick={() => set({ entry: { ...spec.entry, conditions: conds.filter((_: any, k: number) => k !== i) } })}>Remove</button>
                  </div>
                ))}
                <div className="row">
                  <button className="btn" onClick={() => set({ entry: { ...spec.entry, conditions: [...conds, { left: "spot", op: "above", right: "vwap" }] } })}>Add condition</button>
                  {conds.length > 0 && (
                    <label className="row muted small">keep checking until
                      <input type="time" aria-label="Entry window end" style={{ width: 120 }} value={spec.entry.until ?? ""} onChange={(e) => set({ entry: { ...spec.entry, until: e.target.value || null } })} />
                      <span>(blank = only at the entry time)</span>
                    </label>
                  )}
                  <label className="row muted small" title="Dates listed in fnolab/reference/events.yaml: budgets and election results for all years, RBI policy days only for 2022 (partly) and 2025 onward, so the filter is uneven across a long test. Add your own dates.">
                    <input type="checkbox" checked={!!spec.entry.skip_event_days} onChange={(e) => set({ entry: { ...spec.entry, skip_event_days: e.target.checked } })} /> Skip event days
                  </label>
                </div>
              </div>
              </>)}
            </div>

            <div className="card">
              <div className="card-head"><h2>Legs</h2><span className="hint" title={STRIKE_HELP}>How strike selection works ⓘ</span></div>
              <div className="table-wrap">
                <table>
                  <thead><tr><th>Side</th><th>Type</th><th>Expiry</th><th title={STRIKE_HELP}>Strike by</th><th>Strike value</th><th>Lots</th><th>Stop-loss %</th><th>Target %</th><th title="Keeps the stop this far from the best close since entry; it only tightens">Trail %</th>{!isEod && <th>Re-entries</th>}<th /></tr></thead>
                  <tbody>
                    {spec.legs.map((l: any, i: number) => (
                      <tr key={i}>
                        <td><select aria-label="Side" value={l.side} onChange={(e) => setLeg(i, { side: e.target.value })}><option>SELL</option><option>BUY</option></select></td>
                        <td><select aria-label="Type" value={l.type} onChange={(e) => setLeg(i, { type: e.target.value })}><option>CE</option><option>PE</option><option>FUT</option></select></td>
                        <td><select aria-label="Expiry" value={l.expiry} onChange={(e) => setLeg(i, { expiry: e.target.value })}>{(isEod ? ["monthly", "next_monthly"] : ["weekly", "next_weekly", "monthly", "next_monthly"]).map((x) => <option key={x}>{x}</option>)}</select></td>
                        <td><select aria-label="Strike by" disabled={l.type === "FUT"} value={l.strike?.by ?? "atm"} onChange={(e) => setLeg(i, { strike: { ...l.strike, by: e.target.value } })}>{(isEod ? ["atm", "pct_otm"] : ["atm", "atm_forward", "premium", "delta", "pct_otm"]).map((x) => <option key={x}>{x}</option>)}</select></td>
                        <td><input aria-label="Strike value" type="number" step="any" disabled={l.type === "FUT"} style={{ width: 90 }} value={l.strike?.value ?? 0} onChange={(e) => setLeg(i, { strike: { ...l.strike, value: +e.target.value } })} /></td>
                        <td><input aria-label="Lots" type="number" min={1} style={{ width: 70 }} value={l.lots} onChange={(e) => setLeg(i, { lots: Math.max(1, +e.target.value) })} /></td>
                        <td><input aria-label="Stop-loss %" type="number" min={0} placeholder="none" style={{ width: 90 }} value={l.sl_pct ?? ""} onChange={(e) => setLeg(i, { sl_pct: numOrNull(e.target.value) })} /></td>
                        <td><input aria-label="Target %" type="number" min={0} placeholder="none" style={{ width: 90 }} value={l.target_pct ?? ""} onChange={(e) => setLeg(i, { target_pct: numOrNull(e.target.value) })} /></td>
                        <td><input aria-label="Trail %" type="number" min={0} placeholder="none" style={{ width: 80 }} value={l.trail_pct ?? ""} onChange={(e) => setLeg(i, { trail_pct: numOrNull(e.target.value) })} /></td>
                        {!isEod && <td><input aria-label="Re-entries" type="number" min={0} style={{ width: 70 }} value={l.reentries ?? 0} onChange={(e) => setLeg(i, { reentries: Math.max(0, +e.target.value) })} /></td>}
                        <td><button className="btn ghost" aria-label={`Remove leg ${i + 1}`} onClick={() => set({ legs: spec.legs.filter((_: any, k: number) => k !== i) })}>Remove</button></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="row" style={{ marginTop: 10 }}><button className="btn" onClick={() => set({ legs: [...spec.legs, newLeg()] })}>Add leg</button></div>
              <div className="bt-label bt-sub">Whole position</div>
              <div className="form-grid">
                <Field label="Overall stop-loss (₹)"><input type="number" min={0} step={500} placeholder="none" value={spec.overall?.sl_rupees ?? ""} onChange={(e) => set({ overall: { ...spec.overall, sl_rupees: numOrNull(e.target.value) || null } })} /></Field>
                <Field label="Overall target (₹)"><input type="number" min={0} step={500} placeholder="none" value={spec.overall?.target_rupees ?? ""} onChange={(e) => set({ overall: { ...spec.overall, target_rupees: numOrNull(e.target.value) || null } })} /></Field>
                {!isEod && <Field label="Position size">
                  <select value={sizing.mode ?? "fixed"} onChange={(e) => set({ sizing: { fraction: 0.8, rupees: 5000, ...sizing, mode: e.target.value } })}>
                    {Object.entries(SIZING).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
                  </select>
                </Field>}
                {!isEod && sizing.mode === "margin" && <Field label="Share of capital to use" hint="Lots are multiplied until the estimated margin reaches this share of capital"><input type="number" min={0.05} max={1} step={0.05} value={sizing.fraction ?? 0.8} onChange={(e) => set({ sizing: { ...sizing, fraction: +e.target.value } })} /></Field>}
                {!isEod && sizing.mode === "risk" && <Field label="Risk per trade (₹)" hint="Lots are multiplied until the legs' stop-losses add up to this amount"><input type="number" min={100} step={500} value={sizing.rupees ?? 5000} onChange={(e) => set({ sizing: { ...sizing, rupees: +e.target.value } })} /></Field>}
                <label className="row" style={{ gridColumn: "span 2", paddingBottom: 6 }}>
                  <input type="checkbox" checked={!!spec.overall?.move_sl_to_cost} onChange={(e) => set({ overall: { ...spec.overall, move_sl_to_cost: e.target.checked } })} />
                  When one leg stops out, move the others' stop to entry price
                </label>
              </div>
            </div>
          </>
        )}

        <div className="row">
          <button className="btn primary" disabled={running || noLegs || noDays} onClick={() => run()}>{running ? "Running…" : "Run backtest"}</button>
          <button className="btn" onClick={saveStrategy}>Save strategy</button>
          <label className="row muted"><input type="checkbox" checked={spec.costs !== false} onChange={(e) => set({ costs: e.target.checked })} /> Include brokerage, taxes and exchange charges</label>
        </div>
        {(noLegs || noDays) && <div className="muted small">{noLegs ? "Add at least one leg to run." : "Pick at least one entry weekday to run."}</div>}
        {runError && <ErrorBox error={runError} />}
        <JobProgress job={job} label="Running backtest" />

        {id && result.loading && !sameRun && !running && <Loading what="Loading result" shape="page" />}
        {id && result.error && <ErrorBox error={result.error} />}
        {id && r && sameRun && !running && (
          <>
            <div className="page-head" style={{ marginTop: 14, marginBottom: 0 }}>
              <div>
                <h1 style={{ fontSize: 18 }}>{r.spec.name}</h1>
                <div className="sub">{r.spec.underlying} · {fdate(r.spec.start)} to {fdate(r.spec.end)} · slippage {r.spec.slippage_pct}% · {r.spec.costs === false ? "no costs" : "with costs"}{r.saved ? " · saved run" : ""}</div>
              </div>
              <div className="row">
                {!r.saved && <button className="btn" onClick={saveRun}>Save this run</button>}
                <button className="btn" onClick={stress} title="A quick stress test of the fill assumption">Re-run with double slippage</button>
                <Link className="btn" to={`/sweep?from=${r.id}`}>Sweep parameters</Link>
                <button className="btn" onClick={trackForward} title="Keep following this strategy on new data, separately from the backtest">Track forward</button>
                <button className="btn" onClick={() => window.print()} title="Print, or save as PDF from the print dialog">Print / PDF</button>
              </div>
            </div>
            {compare && (
              <div className="banner info">
                <div>Net P&L at {compare.slippage}% slippage was <b>{inr(compare.net)}</b>; at {r.spec.slippage_pct}% it is <b>{inr(r.summary.net_pnl)}</b>.{" "}
                  <Link to={`/backtest/${compare.id}`}>Back to the original run</Link></div>
              </div>
            )}
            {r.saved && (
              <div className="card no-print">
                <div className="card-head"><h2>Notes</h2><button className="btn" onClick={saveNotes} disabled={notes === (r.notes ?? "")}>Save notes</button></div>
                <textarea rows={3} placeholder="Why you ran this, what you concluded…" value={notes} onChange={(e) => setNotes(e.target.value)} />
              </div>
            )}
            <ResultView r={r} metricsRef={metricsRef} animKey={canon(r.id)} />
          </>
        )}
      </div>
      <Toast text={toast} onDone={() => setToast(null)} />
    </>
  );
}
