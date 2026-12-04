import { ReactNode, useEffect, useMemo, useState } from "react";
import { Job } from "../lib";

export function Metric({ label, value, sub, cls }: { label: string; value: ReactNode; sub?: ReactNode; cls?: string }) {
  return (
    <div className="metric">
      <div className="label" title={label}>{label}</div>
      <div className={`value ${cls ?? ""}`}>{value}</div>
      {sub != null && <div className="sub">{sub}</div>}
    </div>
  );
}

export type Finding = { level: "risk" | "watch" | "good" | "info"; headline: string; rule: string };
const LEVEL = { risk: "Risk", watch: "Watch", good: "Good", info: "Note" };
export function Findings({ items }: { items: Finding[] }) {
  if (!items?.length) return <div className="empty">Nothing to report.</div>;
  return (
    <div className="findings">
      {items.map((f, i) => (
        <div className="finding" key={i}>
          <span className={`badge ${f.level}`}><i />{LEVEL[f.level]}</span>
          <div>
            <div>{f.headline}</div>
            <div className="rule">Rule: {f.rule}</div>
          </div>
        </div>
      ))}
    </div>
  );
}

export function Tabs({ tabs, value, onChange }: { tabs: string[]; value: string; onChange: (t: string) => void }) {
  return (
    <div className="tabs" role="tablist">
      {tabs.map((t) => (
        <button key={t} role="tab" aria-selected={t === value} className={`tab ${t === value ? "on" : ""}`} onClick={() => onChange(t)}>{t}</button>
      ))}
    </div>
  );
}

export function Field({ label, children, hint }: { label: string; children: ReactNode; hint?: string }) {
  return (
    <label className="field" title={hint}>
      <span>{label}</span>
      {children}
    </label>
  );
}

export const Loading = ({ what = "Loading" }: { what?: string }) => (
  <div className="empty"><span className="spinner" /> &nbsp;{what}…</div>
);
export const ErrorBox = ({ error }: { error: string }) => (
  <div className="banner critical"><div><b>Something went wrong.</b> {error}</div></div>
);

export function JobProgress({ job, label }: { job: Job | null; label: string }) {
  if (!job || job.status !== "running") return null;
  return (
    <div className="card">
      <div className="row" style={{ marginBottom: 8 }}>
        <span className="spinner" /> <b>{label}</b>
        <span className="spacer" />
        <span className="muted num">{Math.round(job.progress * 100)}%</span>
      </div>
      <div className="progress"><div style={{ width: `${Math.max(job.progress * 100, 2)}%` }} /></div>
    </div>
  );
}

export function Toast({ text, onDone }: { text: string | null; onDone: () => void }) {
  useEffect(() => {
    if (!text) return;
    const t = setTimeout(onDone, 2600);
    return () => clearTimeout(t);
  }, [text]); // eslint-disable-line
  return text ? <div className="toast" role="status">{text}</div> : null;
}

export type Col<R> = { key: string; label: string; align?: "r"; render?: (row: R) => ReactNode; sort?: (row: R) => number | string | null };
export function DataTable<R extends Record<string, any>>({ rows, cols, pageSize = 0, initialSort, maxHeight, onRowClick }: {
  rows: R[]; cols: Col<R>[]; pageSize?: number; initialSort?: { key: string; dir: 1 | -1 }; maxHeight?: number; onRowClick?: (row: R) => void;
}) {
  const [sort, setSort] = useState(initialSort ?? null);
  const [page, setPage] = useState(0);
  const sorted = useMemo(() => {
    if (!sort) return rows;
    const col = cols.find((c) => c.key === sort.key);
    const val = (r: R) => (col?.sort ? col.sort(r) : r[sort.key]);
    return [...rows].sort((a, b) => {
      const x = val(a), y = val(b);
      if (x == null) return 1;
      if (y == null) return -1;
      return (x < y ? -1 : x > y ? 1 : 0) * sort.dir;
    });
  }, [rows, sort, cols]);
  useEffect(() => setPage(0), [rows, sort]);
  const pages = pageSize ? Math.max(1, Math.ceil(sorted.length / pageSize)) : 1;
  const shown = pageSize ? sorted.slice(page * pageSize, (page + 1) * pageSize) : sorted;
  return (
    <>
      <div className="table-wrap" style={maxHeight ? { maxHeight } : undefined}>
        <table>
          <thead>
            <tr>
              {cols.map((c) => (
                <th key={c.key} className={`sortable ${c.align ?? ""}`}
                    onClick={() => setSort((s) => (s?.key === c.key ? { key: c.key, dir: s.dir === 1 ? -1 : 1 } : { key: c.key, dir: c.align ? -1 : 1 }))}>
                  {c.label}{sort?.key === c.key ? (sort.dir === 1 ? " ↑" : " ↓") : ""}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {shown.map((r, i) => (
              <tr key={i} className={onRowClick ? "clickable" : undefined} onClick={onRowClick ? () => onRowClick(r) : undefined}
                  tabIndex={onRowClick ? 0 : undefined} onKeyDown={onRowClick ? (e) => { if (e.key === "Enter") onRowClick(r); } : undefined}>
                {cols.map((c) => <td key={c.key} className={c.align ?? ""}>{c.render ? c.render(r) : r[c.key] ?? "–"}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {pageSize > 0 && sorted.length > pageSize && (
        <div className="table-foot">
          <span className="num">{page * pageSize + 1}–{Math.min((page + 1) * pageSize, sorted.length)} of {sorted.length.toLocaleString("en-IN")}</span>
          <span className="row">
            <button className="btn" disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</button>
            <button className="btn" disabled={page >= pages - 1} onClick={() => setPage(page + 1)}>Next</button>
          </span>
        </div>
      )}
    </>
  );
}

export function Modal({ title, onClose, children }: { title: ReactNode; onClose: () => void; children: ReactNode }) {
  useEffect(() => {
    const k = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    document.addEventListener("keydown", k);
    return () => document.removeEventListener("keydown", k);
  }, [onClose]);
  return (
    <div className="modal-back" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div className="modal" role="dialog" aria-modal="true">
        <div className="card-head"><h2>{title}</h2><button className="btn ghost" onClick={onClose} aria-label="Close">Close</button></div>
        {children}
      </div>
    </div>
  );
}
