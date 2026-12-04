import { useState } from "react";
import { DataTable, ErrorBox, Loading, Tabs } from "../components/ui";
import { fdate, num, useFetch } from "../lib";

export default function Reference() {
  const { data: r, error, loading } = useFetch("/reference");
  const [tab, setTab] = useState("Charges");
  return (
    <>
      <div className="page-head"><div><h1>Data and rules</h1><div className="sub">The assumptions behind every rupee figure. Edit the files under <code>fnolab/reference</code> to change them.</div></div></div>
      {error && <ErrorBox error={error} />}
      {loading && <Loading />}
      {r && (
        <>
          <Tabs tabs={["Charges", "Lot sizes", "Gaps in minute data"]} value={tab} onChange={setTab} />
          {tab === "Charges" && (
            <div className="stack">
              <div className="banner warning"><div><b>Check these against a recent contract note.</b> Rates before 2026 were entered from memory of the published schedules.</div></div>
              <div className="card">
                Brokerage ₹{r.charges.brokerage_per_order} per order · GST {num(r.charges.gst_pct, 0)}% · SEBI fee {num(r.charges.sebi_fee_pct, 4)}% ·
                stamp duty (buy side) options {num(r.charges.stamp_opt_pct, 3)}%, futures {num(r.charges.stamp_fut_pct, 3)}%
              </div>
              <div className="card flush">
                <DataTable rows={r.charges.rows} cols={[
                  { key: "charge", label: "Charge" },
                  { key: "from", label: "From", render: (x: any) => fdate(x.from) },
                  { key: "rate_pct", label: "Rate %", align: "r", render: (x: any) => num(x.rate_pct, 5) },
                ]} />
              </div>
            </div>
          )}
          {tab === "Lot sizes" && (
            <div className="stack">
              <div className="card">From 2024, lot sizes come from the NSE daily F&O file, per contract and per day. Before that, and for SENSEX,
                the fallback table below applies. Rows marked UNVERIFIED need checking; points P&L does not depend on them.</div>
              <pre>{r.lots_yaml}</pre>
            </div>
          )}
          {tab === "Gaps in minute data" && (
            <div className="stack">
              {Object.entries(r.gaps as Record<string, string[]>).map(([name, gaps]) => (
                <div className="card" key={name}>
                  <h2>{name}</h2>
                  <p>{gaps.length} NSE session(s) inside the archive's range have no option data (checked from 2021).</p>
                  {gaps.length > 0 && <div className="muted num small">{gaps.slice(0, 200).map(fdate).join(" · ")}</div>}
                </div>
              ))}
              <div className="muted small">A backtest has no trades on those days. Sessions before 2021 are not checked because the NSE index download starts there.</div>
            </div>
          )}
        </>
      )}
    </>
  );
}
