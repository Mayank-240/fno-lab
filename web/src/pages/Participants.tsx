import { useMemo, useState } from "react";
import { Chart, Legend, lineOption } from "../components/Chart";
import { DataTable, Empty, ErrorBox, Findings, Loading, Metric } from "../components/ui";
import { fdate, num, signClass, signed, useFetch } from "../lib";

const SPANS: Record<string, number> = { "6 months": 126, "1 year": 252, "2 years": 504, "All": 3000 };
const WHO: Record<string, string> = { Client: "Clients", DII: "Domestic institutions", FII: "Foreign investors", Pro: "Proprietary desks" };
const contracts = (v: unknown) => signed(v, 0);
// counting figures pass through fractions; round them so the count-up shows whole contracts and percentages
const contractsN = (v: number | null | undefined) => contracts(v == null ? v : Math.round(v));
const shareN = (v: number | null | undefined) => num(v, 0, "%");
/** The one-session change in brackets, coloured by its sign (the sign is kept in the text too). */
const chg = (v: unknown) => <span className={signClass(v) || "muted"}>({contracts(v)})</span>;

export default function Participants() {
  const [span, setSpan] = useState("1 year");
  const { data: d, error, loading } = useFetch(`/participants?days=${SPANS[span]}`);
  const net = useMemo(() => d && lineOption(d.history, "d", [{ key: "net_FII", name: "Foreign investors" }, { key: "net_Client", name: "Clients" }, { key: "net_Pro", name: "Proprietary desks" }],
    { yFmt: (v) => num(v, 0), zero: true }), [d]);
  const share = useMemo(() => d && lineOption(d.history, "d", [{ key: "share_FII", name: "Foreign investors" }, { key: "share_Client", name: "Clients" }, { key: "share_Pro", name: "Proprietary desks" }],
    { yFmt: (v) => num(v, 1, "%"), axisFmt: (v) => num(v, 0) + "%" }), [d]);
  const row = (w: string) => d?.today.find((r: any) => r.who === w);
  const fii = row("FII"), cli = row("Client");
  return (
    <>
      <div className="page-head">
        <div><h1>Who holds what</h1>
          <div className="sub">{d ? `Open positions in NSE index derivatives by participant type · ${fdate(d.as_of)} · ${d.sessions.toLocaleString("en-IN")} sessions from ${fdate(d.from)}` : "Participant-wise open interest"}</div></div>
      </div>
      {error && <ErrorBox error={error} />}
      {loading && !d && <Loading what="Loading positions" shape="page" />}
      {d && !d.today?.length && <div className="card"><Empty icon="chart" title="No participant data yet">The daily participant-wise open interest file has not been downloaded for this period.</Empty></div>}
      {d && d.today?.length > 0 && (
        <div className="stack">
          <div className="metrics">
            {fii && <Metric label="FII net index futures" n={fii.net_fut_idx} fmt={contractsN} cls={signClass(fii.net_fut_idx)} sub={`${contracts(fii.net_fut_idx_chg5)} in 5 sessions`} />}
            {fii && <Metric label="FII long share" n={fii.long_share} fmt={shareN} sub={fii.long_share_pctile != null ? `${num(fii.long_share_pctile, 0)}th percentile of past year` : "too little history"} />}
            {cli && <Metric label="Client net index futures" n={cli.net_fut_idx} fmt={contractsN} cls={signClass(cli.net_fut_idx)} sub={`${contracts(cli.net_fut_idx_chg5)} in 5 sessions`} />}
            {cli && <Metric label="Client long share" n={cli.long_share} fmt={shareN} sub={cli.long_share_pctile != null ? `${num(cli.long_share_pctile, 0)}th percentile of past year` : "too little history"} />}
          </div>
          <div className="card"><h2>What stands out</h2><Findings items={d.findings} /></div>
          <div className="card">
            <div className="chips" style={{ marginBottom: 12 }}>{Object.keys(SPANS).map((k) => <button key={k} className={`chip ${k === span ? "on" : ""}`} onClick={() => setSpan(k)}>{k}</button>)}</div>
            <h3>Net index-futures position (contracts, long minus short)</h3>
            <Legend items={[{ name: "Foreign investors", slot: 1 }, { name: "Clients", slot: 2 }, { name: "Proprietary desks", slot: 3 }]} />
            <Chart option={net!} height={300} label="Net index futures position of foreign investors, clients and proprietary desks over time" />
            <h3 style={{ marginTop: 16 }}>Share of index-futures contracts held long (%)</h3>
            <Legend items={[{ name: "Foreign investors", slot: 1 }, { name: "Clients", slot: 2 }, { name: "Proprietary desks", slot: 3 }]} />
            <Chart option={share!} height={240} label="Percentage of each participant's index futures contracts that are long" />
          </div>
          <div className="card flush">
            <div className="card-head" style={{ padding: "14px 18px 0" }}><h2>Positions on {fdate(d.as_of)}</h2><span className="hint">contracts; change over one session in brackets</span></div>
            <DataTable rows={d.today} cols={[
              { key: "who", label: "Participant", render: (r: any) => WHO[r.who] ?? r.who },
              { key: "fut_idx_long", label: "Index futures long", align: "r", render: (r: any) => num(r.fut_idx_long, 0) },
              { key: "fut_idx_short", label: "Index futures short", align: "r", render: (r: any) => num(r.fut_idx_short, 0) },
              { key: "net_fut_idx", label: "Net index futures", align: "r", render: (r: any) => <><span className={signClass(r.net_fut_idx)}>{contracts(r.net_fut_idx)}</span> {chg(r.net_fut_idx_chg1)}</> },
              { key: "long_share", label: "Long share", align: "r", render: (r: any) => num(r.long_share, 0, "%") },
              { key: "net_idx_calls", label: "Net index calls", align: "r", render: (r: any) => <><span className={signClass(r.net_idx_calls)}>{contracts(r.net_idx_calls)}</span> {chg(r.net_idx_calls_chg1)}</> },
              { key: "net_idx_puts", label: "Net index puts", align: "r", render: (r: any) => <><span className={signClass(r.net_idx_puts)}>{contracts(r.net_idx_puts)}</span> {chg(r.net_idx_puts_chg1)}</> },
              { key: "net_fut_stk", label: "Net stock futures", align: "r", render: (r: any) => <span className={signClass(r.net_fut_stk)}>{contracts(r.net_fut_stk)}</span> },
            ]} />
          </div>
          <p className="muted small">Source: NSE Clearing's daily participant-wise open interest file. Counts are contracts across all index products and expiries, so they ignore contract size; lot sizes changed in 2024 and 2025, which makes long histories uneven. Net long calls and net short puts are both bullish; a net figure alone does not say which strikes. This is positioning data, not a signal that has been tested here.</p>
        </div>
      )}
    </>
  );
}
