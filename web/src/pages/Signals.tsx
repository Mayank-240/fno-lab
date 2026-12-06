import { ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { Chart, Legend, lineOption, OptionFn } from "../components/Chart";
import { DataTable, ErrorBox, Field, JobProgress, Loading } from "../components/ui";
import { api, fdate, num, pct, signClass, signed, useFetch, useJob, useLocal } from "../lib";
import { SymbolPicker } from "./Stock";

type Param = { key: string; label: string; default: number; lo: number; hi: number; step: number };
type Sig = { key: string; label: string; group: string; describe: string; needs: "price" | "fo" | "delivery" | "macro"; expect: string | null; params: Param[] };
type Verdict = { level: "none" | "flat" | "good" | "bad"; text: string };
type HRow = {
  horizon: number; events: number; months?: number; any_day_mean: number | null; any_day_hit: number | null; mean: number | null; hit: number | null;
  edge: number | null; edge_lo: number | null; edge_hi: number | null; vs_nifty: number | null; worst?: number | null; best?: number | null; verdict: Verdict;
};

const NEEDS: Record<string, string> = { fo: "futures-and-options", delivery: "delivery" };
const pc = (x: unknown) => signed(x, 2, "%");

/** Chip style from the API level; chip words from the range itself (a "good" down-signal means lower returns). */
export function VerdictChip({ row }: { row: HRow }) {
  const v = row.verdict;
  const cls = { good: "good", bad: "risk", flat: "info", none: "none" }[v.level] ?? "none";
  const word = v.level === "none" ? "Too few events"
    : v.level === "flat" ? "No clear difference"
    : (row.edge_lo ?? 0) > 0 ? "Higher than any day" : "Lower than any day";
  return <span className={`badge ${cls}`}><i />{word}</span>;
}

function rangeText(lo: number | null, hi: number | null) {
  return lo == null || hi == null ? "–" : `${signed(lo, 2)} to ${signed(hi, 2)}`;
}

function HorizonTable({ rows, pooled }: { rows: HRow[]; pooled?: boolean }) {
  return (
    <div className="table-wrap">
      <table className="sig-table">
        <thead>
          <tr>
            <th>Sessions after</th>
            <th className="r">{pooled ? "Events" : "Independent events"}</th>
            {pooled && <th className="r">Months covered</th>}
            <th className="r">Average after the signal</th>
            <th className="r">Average on any day</th>
            <th className="r">Edge</th>
            <th className="r">90% range of edge</th>
            <th className="r">Rose after the signal</th>
            <th className="r">Rose on any day</th>
            <th className="r" title="Average return after the signal minus Nifty 50's return over the same sessions">Versus Nifty 50</th>
            {!pooled && <th className="r">Worst</th>}
            {!pooled && <th className="r">Best</th>}
            <th>Verdict</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.horizon}>
              <td><b>{r.horizon}</b></td>
              <td className="r">{num(r.events, 0)}</td>
              {pooled && <td className="r">{num(r.months, 0)}</td>}
              <td className={`r ${signClass(r.mean)}`}>{pc(r.mean)}</td>
              <td className={`r ${signClass(r.any_day_mean)}`}>{pc(r.any_day_mean)}</td>
              <td className={`r ${signClass(r.edge)}`}><b>{pc(r.edge)}</b></td>
              <td className="r">{rangeText(r.edge_lo, r.edge_hi)}</td>
              <td className="r">{pct(r.hit, 2)}</td>
              <td className="r">{pct(r.any_day_hit, 2)}</td>
              <td className={`r ${signClass(r.vs_nifty)}`}>{pc(r.vs_nifty)}</td>
              {!pooled && <td className={`r ${signClass(r.worst)}`}>{pc(r.worst)}</td>}
              {!pooled && <td className={`r ${signClass(r.best)}`}>{pc(r.best)}</td>}
              <td className="sig-verdict"><VerdictChip row={r} /><div className="small">{r.verdict.text}</div></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function paramText(sig: Sig | undefined, params: Record<string, number> | undefined) {
  if (!params || !Object.keys(params).length) return "no settings";
  return Object.entries(params).map(([k, v]) => `${sig?.params.find((p) => p.key === k)?.label ?? k}: ${v}`).join(" · ");
}

function useDebounced<T>(value: T, ms: number): T {
  const [v, setV] = useState(value);
  useEffect(() => { const t = setTimeout(() => setV(value), ms); return () => clearTimeout(t); }, [value, ms]);
  return v;
}

export default function Signals() {
  const [sp, setSp] = useSearchParams();
  const setQ = (changes: Record<string, string | null>) =>
    setSp((prev) => {
      const n = new URLSearchParams(prev);
      for (const [k, v] of Object.entries(changes)) { if (v == null) n.delete(k); else n.set(k, v); }
      return n;
    }, { replace: true });

  const cat = useFetch("/signals");
  const stocks = useFetch("/stocks");
  const [lastSym, setLastSym] = useLocal("fnolab-last-signal-symbol", "RELIANCE");
  const symbol = (sp.get("symbol") ?? lastSym).toUpperCase();
  const sigs: Sig[] = cat.data?.signals ?? [];
  const sig = sigs.find((s) => s.key === sp.get("signal")) ?? sigs[0];
  const groups: string[] = cat.data?.groups ?? [];

  // typed parameter text, kept per signal so one signal's settings never leak into another's request
  const [typed, setTyped] = useState<Record<string, Record<string, string>>>({});
  const fields = (sig?.params ?? []).map((p) => {
    const raw = typed[sig!.key]?.[p.key] ?? String(p.default);
    const v = raw.trim() === "" ? NaN : Number(raw);
    const ok = Number.isFinite(v) && v >= p.lo && v <= p.hi;
    return { p, raw, v, ok };
  });
  const valid = fields.every((f) => f.ok);
  const params = Object.fromEntries(fields.map((f) => [f.p.key, f.v]));
  const isDefault = fields.every((f) => f.v === f.p.default);
  const reqKey = sig && valid ? JSON.stringify({ symbol, signal: sig.key, params }) : null;
  const debouncedKey = useDebounced(reqKey, 350);

  // ---- one-stock test
  const [res, setRes] = useState<{ data?: any; error?: string; loading: boolean }>({ loading: false });
  const seq = useRef(0);
  useEffect(() => {
    if (!debouncedKey) return;
    const me = ++seq.current;
    setRes((s) => ({ ...s, loading: true, error: undefined }));
    api.post("/signals/test", JSON.parse(debouncedKey)).then(
      (data) => { if (me === seq.current) setRes({ data, loading: false }); },
      (e) => { if (me === seq.current) setRes({ error: e.message, loading: false }); },
    );
  }, [debouncedKey]);
  const r = res.data;
  useEffect(() => { if (r?.symbol && r.symbol !== lastSym) setLastSym(r.symbol); }, [r?.symbol]); // eslint-disable-line

  const pathChart = useMemo<OptionFn | null>(() => {
    if (!r?.available || !r.path?.length) return null;
    const base = lineOption(r.path, "day", [{ key: "after_signal", name: "After the signal", slot: 1 }, { key: "any_day", name: "Any day", slot: 2 }],
      { dates: false, zero: true, yFmt: (v) => pc(v), axisFmt: (v) => num(v, 1) + "%" });
    return (t) => {
      const o = base(t);
      o.xAxis = { ...o.xAxis, name: "Sessions after entry", nameLocation: "middle", nameGap: 28, nameTextStyle: { color: t.ink2, fontSize: 11.5 } };
      o.grid = { ...o.grid, bottom: 44 };
      o.tooltip = {
        ...o.tooltip,
        formatter: (ps: any[]) => `Session ${ps[0]?.axisValue ?? ""} after entry<br/>` + ps.map((p) =>
          `${p.marker}${p.seriesName}: <b>${typeof p.value === "number" ? pc(p.value) : "too few paths"}</b>`).join("<br/>"),
      };
      return o;
    };
  }, [r]);

  // ---- pooled run
  const universes: { key: string; label: string; count: number }[] = cat.data?.universes ?? [];
  const [uni, setUni] = useState("nifty50");
  const chosenUni = universes.find((u) => u.key === uni) ?? universes[0];
  const jobId = sp.get("job");
  const [pooled, setPooled] = useState<{ id?: string; data?: any; error?: string; loading: boolean }>({ loading: false });
  const [startErr, setStartErr] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const job = useJob(jobId, (j) => {
    if (j.status !== "done") return;
    setPooled({ id: j.id, loading: true });
    api.get(`/signals/pooled/${j.id}`).then(
      (data) => setPooled({ id: j.id, data, loading: false }),
      (e) => setPooled({ id: j.id, error: e.message, loading: false }),
    );
  });
  useEffect(() => { if (!jobId) setPooled({ loading: false }); }, [jobId]);
  async function runPooled() {
    if (!sig || !valid || !chosenUni) return;
    setStartErr(null); setStarting(true);
    try {
      const out = await api.post("/signals/pooled", { universe: chosenUni.key, signal: sig.key, params });
      setPooled({ loading: false });
      setQ({ job: out.job_id });
    } catch (e: any) { setStartErr(e.message); }
    setStarting(false);
  }
  const running = job?.status === "running" || starting;
  const pd = pooled.id === jobId ? pooled.data : undefined;
  const pdSig = sigs.find((s) => s.key === pd?.signal);

  const factsFor = (x: any): ReactNode => (
    <div className="sig-facts">
      <span>Data from <b>{fdate(x.first_day)}</b> to <b>{fdate(x.last_day)}</b></span>
      <span>Signal true on <b>{num(x.true_sessions, 0)}</b> of <b>{num(x.sessions, 0)}</b> sessions</span>
      <span>Fired <b>{num(x.fires, 0)}</b> {x.fires === 1 ? "time" : "times"}</span>
      <span>Last fired on <b>{x.last_fired ? fdate(x.last_fired) : "never"}</b></span>
      <span>True today: <b>{x.on_now ? "yes" : "no"}</b></span>
    </div>
  );

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Signals</h1>
          <div className="sub">What a stock did over the next 5, 20 and 60 sessions each time a condition turned true, against what it does on any day.</div>
        </div>
      </div>
      {(cat.error || stocks.error) && <ErrorBox error={(cat.error || stocks.error)!} />}
      {cat.loading && !cat.data && <Loading what="Loading signals" />}
      {cat.data && !sigs.length && <div className="card empty">No signals are registered yet.</div>}
      {cat.data && sig && (
        <div className="stack">
          <div className="card">
            <div className="sig-controls">
              {/* not a <label>: a click on a list item would refocus the input and reopen the list */}
              <div className="sig-field">
                <span>Stock</span>
                {stocks.data ? <SymbolPicker list={stocks.data} value={symbol} onPick={(x) => setQ({ symbol: x })} /> : <input aria-label="Stock" disabled value={symbol} readOnly />}
              </div>
              <Field label="Signal">
                <select className="sig-select" value={sig.key} onChange={(e) => setQ({ signal: e.target.value })}>
                  {groups.map((g) => {
                    const inGroup = sigs.filter((s) => s.group === g);
                    return inGroup.length ? (
                      <optgroup key={g} label={g}>
                        {inGroup.map((s) => <option key={s.key} value={s.key}>{s.label}{NEEDS[s.needs] ? ` (needs ${NEEDS[s.needs]} data)` : ""}</option>)}
                      </optgroup>
                    ) : null;
                  })}
                </select>
              </Field>
              {fields.map((f) => (
                <Field key={f.p.key} label={f.p.label}>
                  <input type="number" className="sig-num" min={f.p.lo} max={f.p.hi} step={f.p.step} value={f.raw} aria-invalid={!f.ok}
                    onChange={(e) => setTyped({ ...typed, [sig.key]: { ...(typed[sig.key] ?? {}), [f.p.key]: e.target.value } })} />
                </Field>
              ))}
              {fields.length > 0 && (
                <button className="linkbtn" disabled={isDefault} onClick={() => setTyped({ ...typed, [sig.key]: {} })}>Reset to defaults</button>
              )}
            </div>
            <p className="sig-describe">{sig.describe}</p>
            {fields.filter((f) => !f.ok).map((f) => (
              <div key={f.p.key} className="small down">{f.p.label} must be a number from {num(f.p.lo, f.p.lo % 1 ? 2 : 0)} to {num(f.p.hi, f.p.hi % 1 ? 2 : 0)}.</div>
            ))}
          </div>

          <div className="card">
            <h2>How to read this</h2>
            <p><b>Edge</b> = average return after the signal minus the average return on any day (the same stock, over the same number of sessions, starting from every session).
              The <b>90% range</b> is where the edge plausibly lies given how scattered the results were; when it includes zero, the signal made no measurable difference.
              No verdict is given with fewer than {cat.data.min_events} independent events.</p>
            <ul className="sig-caveats">
              {cat.data.caveats.map((c: string) => <li key={c}>{c}</li>)}
            </ul>
          </div>

          {res.error && <ErrorBox error={res.error} />}
          {res.loading && !r && <Loading what="Testing the signal" />}
          {!res.loading && !r && !res.error && !valid && <div className="card empty">Fix the settings above to see a result.</div>}
          {r && (
            <div className="stack" style={{ opacity: res.loading ? 0.6 : 1 }}>
              {!r.available ? (
                <div className="card empty">
                  {r.symbol} has no {NEEDS[sigs.find((s) => s.key === r.signal)?.needs ?? ""] ?? "suitable"} data, which this signal needs.
                </div>
              ) : (
                <>
                  <div className="card">
                    <div className="card-head">
                      <h2>{r.symbol} · {r.label}</h2>
                      <span className="hint">{paramText(sig, r.params)}</span>
                    </div>
                    <HorizonTable rows={r.horizons} />
                    <p className="muted small" style={{ marginTop: 10 }}>
                      Independent events are the times it fired with no overlap: a new firing within the horizon of the previous one is left out, so
                      the counts fall as the horizon grows and differ from the number of times it fired. Returns are from the next session's open; costs are not deducted.
                    </p>
                  </div>
                  <div className="card">
                    {factsFor(r)}
                  </div>
                  <div className="card">
                    <h3>Average path after entry (%)</h3>
                    <Legend items={[{ name: "After the signal", slot: 1 }, { name: "Any day", slot: 2 }]} />
                    {pathChart && <Chart option={pathChart} height={300} label="Average return over the 60 sessions after the signal, against any day" />}
                    <p className="muted small">Average over the {num(r.path_events, 0)} events used in the 5-session row. Later points rest on overlapping periods, so they can differ from the 20- and 60-session rows above. Where fewer than five events have that many sessions of data, the line stops.</p>
                  </div>
                  <details className="card sig-details">
                    <summary><b>Every time it fired</b> <span className="muted">({num(r.events.length, 0)}{r.events.length >= 200 ? ", most recent 200" : ""}, newest first)</span></summary>
                    {r.events.length ? (
                      <DataTable rows={r.events} maxHeight={420} cols={[
                        { key: "d", label: "Date", render: (x: any) => fdate(x.d) },
                        { key: "close", label: "Close", align: "r", render: (x: any) => num(x.close, 2) },
                        ...[5, 20, 60].map((h) => ({ key: `r${h}`, label: `After ${h} sessions`, align: "r" as const,
                          render: (x: any) => x[`r${h}`] == null ? <span className="muted">not yet</span> : <span className={signClass(x[`r${h}`])}>{pc(x[`r${h}`])}</span> })),
                      ]} />
                    ) : <div className="empty">It never fired in this history.</div>}
                  </details>
                </>
              )}
            </div>
          )}

          <div className="card">
            <h2>Test across many stocks</h2>
            <p className="muted">The same test on every stock in a list, pooled: each stock's return after the signal is compared with that stock's own any-day average, then the differences are combined.</p>
            <div className="row">
              <Field label="Stock list">
                <select style={{ width: 240 }} value={chosenUni?.key ?? ""} onChange={(e) => setUni(e.target.value)}>
                  {universes.map((u) => <option key={u.key} value={u.key}>{u.label} ({num(u.count, 0)} stocks)</option>)}
                </select>
              </Field>
              <button className="btn primary" style={{ alignSelf: "flex-end" }} disabled={running || !valid || !chosenUni} onClick={runPooled}>
                {running ? "Running…" : `Run across ${num(chosenUni?.count ?? 0, 0)} stocks`}
              </button>
              <span className="muted small" style={{ alignSelf: "flex-end", paddingBottom: 6 }}>Uses the signal and settings chosen above. The Nifty 500 run can take several minutes.</span>
            </div>
          </div>
          {startErr && <ErrorBox error={startErr} />}
          <JobProgress job={job} label="Testing across the stock list" />
          {job?.status === "error" && (
            <ErrorBox error={job.error?.toLowerCase().includes("not found") ? "That result is no longer stored. Run the test again." : (job.error ?? "The run failed.")} />
          )}
          {jobId && job?.status === "done" && pooled.loading && <Loading what="Loading the pooled result" />}
          {pooled.id === jobId && pooled.error && <ErrorBox error={pooled.error} />}
          {pd && (
            <>
              <div className="card">
                <div className="card-head">
                  <h2>{pd.universe?.label ?? "Stock list"} · {pd.label}</h2>
                  <span className="hint">{paramText(pdSig, pd.params)}</span>
                </div>
                <p className="muted small">
                  {num(pd.stocks_used, 0)} stocks used{pd.stocks_skipped ? `, ${num(pd.stocks_skipped, 0)} skipped for lack of data` : ""}.
                  {pd.signal !== sig.key && <> This result is for a different signal from the one chosen above.</>}
                </p>
                <HorizonTable rows={pd.horizons} pooled />
                <p className="muted small" style={{ marginTop: 10 }}>
                  Here the edge is the average of each stock's own difference from its any-day average, so it need not equal the difference of the two average columns.
                  Many stocks firing in the same week are close to one observation, not many: the 90% range is worked out by calendar month, and the verdict
                  counts at most three events per month covered, so it can quote fewer events than the events column.
                </p>
              </div>
              <div className="card flush">
                <div className="card-head" style={{ padding: "14px 18px 0" }}><h2>By stock</h2><span className="hint">Click a column to sort; a symbol opens that stock above</span></div>
                {pd.per_stock?.length ? (
                  <DataTable rows={pd.per_stock} pageSize={50} initialSort={{ key: "fires", dir: -1 }} cols={[
                    { key: "symbol", label: "Stock", render: (x: any) => <Link to={`/signals?symbol=${encodeURIComponent(x.symbol)}&signal=${encodeURIComponent(pd.signal)}&job=${jobId}`}>{x.symbol}</Link> },
                    { key: "fires", label: "Times fired", align: "r" },
                    ...[5, 20, 60].flatMap((h) => [
                      { key: `n${h}`, label: `Events, ${h}`, align: "r" as const },
                      { key: `edge${h}`, label: `Edge, ${h} sessions`, align: "r" as const, render: (x: any) => <span className={signClass(x[`edge${h}`])}>{pc(x[`edge${h}`])}</span> },
                    ]),
                  ]} />
                ) : <div className="empty">No stock in this list had the data this signal needs.</div>}
                <p className="muted small" style={{ padding: "8px 18px 12px", margin: 0 }}>One stock's edge rests on few events and swings widely; read the pooled rows above, not the extremes of this table.</p>
              </div>
            </>
          )}
        </div>
      )}
    </>
  );
}
