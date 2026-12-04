import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { Chart, heatmapOption, Legend, lineOption } from "../components/Chart";
import { DataTable, ErrorBox, Findings, Loading, Metric } from "../components/ui";
import { api, fdate, inr, num, signClass, useFetch } from "../lib";

export default function Runs() {
  const runs = useFetch("/runs");
  const [picked, setPicked] = useState<string[]>([]);
  const cmp = useFetch(picked.length >= 2 ? `/runs/portfolio?ids=${picked.join(",")}` : null);
  const toggle = (id: string) => setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : p.length < 6 ? [...p, id] : p));
  const names: string[] = cmp.data?.parts.map((x: any) => x.name) ?? [];
  const chart = useMemo(() => cmp.data && lineOption(cmp.data.equity, "date", [{ key: "combined", name: "All together", slot: 7 }, ...names.map((n, i) => ({ key: n, name: n, slot: i + 1 }))], { yFmt: inr, zero: true }), [cmp.data]); // eslint-disable-line
  const corr = useMemo(() => cmp.data && heatmapOption(cmp.data.corr.names, cmp.data.corr.names, cmp.data.corr.matrix, { fmt: (v) => num(v, 2), symmetric: [-1, 1] }), [cmp.data]);

  async function remove(id: string, name: string) {
    if (!window.confirm(`Delete the saved run "${name}"? This cannot be undone.`)) return;
    await api.del(`/runs/${id}`);
    setPicked((p) => p.filter((x) => x !== id));
    runs.reload();
  }

  return (
    <>
      <div className="page-head"><div><h1>Saved runs</h1><div className="sub">Tick two to six runs to see them traded together as one book.</div></div></div>
      {runs.error && <ErrorBox error={runs.error} />}
      {runs.loading && !runs.data && <Loading />}
      {runs.data && runs.data.length === 0 && (
        <div className="card empty"><p>No saved runs yet. Use <b>Save this run</b> on a backtest result.</p><Link className="btn primary" to="/backtest">Go to Backtest</Link></div>
      )}
      {runs.data && runs.data.length > 0 && (
        <div className="stack">
          {picked.length >= 2 && cmp.error && <ErrorBox error={cmp.error} />}
          {picked.length >= 2 && !cmp.data && !cmp.error && <Loading />}
          {picked.length >= 2 && cmp.data && (
            <>
              <div className="metrics">
                <Metric label="Combined net P&L" value={inr(cmp.data.net_pnl)} cls={signClass(cmp.data.net_pnl)} />
                <Metric label="Combined max drawdown" value={inr(cmp.data.max_drawdown)} sub={`separately they add up to ${inr(cmp.data.sum_of_solo_drawdowns)}`} />
                <Metric label="Sharpe (daily)" value={num(cmp.data.sharpe_daily, 2)} />
                <Metric label="Peak margin together (estimate)" value={inr(cmp.data.peak_margin_estimate)} />
              </div>
              <div className="card">
                <h3>Cumulative net P&L (₹), one unit of each</h3>
                <Legend items={[{ name: "All together", slot: 7 }, ...names.map((n, i) => ({ name: n, slot: i + 1 }))]} />
                <Chart option={chart!} height={320} label="Cumulative profit and loss of the selected runs and their sum" />
              </div>
              <div className="grid cols-2">
                <div className="card"><h2>What combining them does</h2><Findings items={cmp.data.findings} /></div>
                <div className="card"><h3>Correlation of daily P&L</h3><Chart option={corr!} height={Math.max(200, 44 * names.length + 60)} label="Correlation of daily profit and loss between runs" />
                  <p className="muted small">Measured on days when at least two of them traded.</p></div>
              </div>
            </>
          )}
          <div className="card flush">
            <DataTable rows={runs.data} cols={[
              { key: "pick", label: "", render: (r: any) => <input type="checkbox" aria-label={`Compare ${r.name}`} checked={picked.includes(r.id)} onChange={() => toggle(r.id)} /> },
              { key: "name", label: "Strategy", render: (r: any) => <div><Link to={`/backtest/${r.id}`}>{r.name}</Link>{r.note && <div className="muted small">{r.note}</div>}</div> },
              { key: "id", label: "Saved", render: (r: any) => fdate(`${r.id.slice(0, 4)}-${r.id.slice(4, 6)}-${r.id.slice(6, 8)}T${r.id.slice(9, 11)}:${r.id.slice(11, 13)}`) },
              { key: "underlying", label: "Underlying" },
              { key: "start", label: "From", render: (r: any) => fdate(r.start) },
              { key: "end", label: "To", render: (r: any) => fdate(r.end) },
              { key: "net_pnl", label: "Net P&L", align: "r", render: (r: any) => <span className={signClass(r.net_pnl)}>{inr(r.net_pnl)}</span> },
              { key: "max_drawdown", label: "Max drawdown", align: "r", render: (r: any) => inr(r.max_drawdown) },
              { key: "trades", label: "Trades", align: "r", render: (r: any) => num(r.trades, 0) },
              { key: "win_rate_pct", label: "Win rate", align: "r", render: (r: any) => num(r.win_rate_pct, 1, "%") },
              { key: "profit_factor", label: "Profit factor", align: "r", render: (r: any) => num(r.profit_factor, 2) },
              { key: "slippage_pct", label: "Slippage %", align: "r" },
              { key: "del", label: "", render: (r: any) => <button className="btn ghost danger" onClick={() => remove(r.id, r.name)}>Delete</button> },
            ]} />
          </div>
        </div>
      )}
    </>
  );
}
