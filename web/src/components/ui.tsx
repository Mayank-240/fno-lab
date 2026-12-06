import { CSSProperties, ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { Job, useCountUp } from "../lib";

/** A number that counts up to its value when it appears or changes. `fmt` turns the running number into text. */
export function CountUp({ n, fmt }: { n: number | null | undefined; fmt: (x: number | null | undefined) => string }) {
  return <>{fmt(useCountUp(n))}</>;
}

/** Pass `n` and `fmt` instead of `value` to have the figure count up. */
export function Metric({ label, value, sub, cls, n, fmt }: {
  label: string; value?: ReactNode; sub?: ReactNode; cls?: string; n?: number | null; fmt?: (x: number | null | undefined) => string;
}) {
  return (
    <div className="metric">
      <div className="label" title={label}>{label}</div>
      <div className={`value ${cls ?? ""}`}>{fmt ? <CountUp n={n} fmt={fmt} /> : value}</div>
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
        <div className={`finding lvl-${f.level}`} key={i}>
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

const bar = (w: string, h = 12, key?: number) => <div key={key} className="sk" style={{ width: w, height: h }} />;
/** A grey placeholder in the shape of what is coming. */
export function Skeleton({ shape = "text", rows = 4 }: { shape?: "text" | "metrics" | "chart" | "table" | "page"; rows?: number }) {
  if (shape === "metrics") return <div className="sk-metrics">{[0, 1, 2, 3, 4].map((i) => <div key={i} className="sk" style={{ height: 62 }} />)}</div>;
  if (shape === "chart") return <div className="sk" style={{ height: 260, width: "100%" }} />;
  if (shape === "table") return <div className="sk-wrap">{bar("100%", 16)}{Array.from({ length: rows }, (_, i) => bar(`${96 - (i % 3) * 7}%`, 12, i))}</div>;
  if (shape === "page") return <div className="sk-wrap" style={{ gap: 14 }}><Skeleton shape="metrics" /><Skeleton shape="chart" /><Skeleton shape="table" /></div>;
  return <div className="sk-wrap">{Array.from({ length: rows }, (_, i) => bar(`${[92, 78, 85, 60][i % 4]}%`, 12, i))}</div>;
}

/** Loading placeholder. `shape` picks the skeleton; the words are kept for screen readers and as a small caption. */
export const Loading = ({ what = "Loading", shape = "text" }: { what?: string; shape?: "text" | "metrics" | "chart" | "table" | "page" }) => (
  <div role="status" aria-live="polite" style={{ padding: "6px 0" }}>
    <div className="sk-label" style={{ marginBottom: 8 }}>{what}…</div>
    <Skeleton shape={shape} />
  </div>
);

const ART: Record<string, string> = {
  chart: "M4 19V5M4 19h16M8 15l4-5 3 3 5-7", search: "M11 18a7 7 0 100-14 7 7 0 000 14zM20 20l-4-4", inbox: "M4 13l2.5-8h11L20 13v6H4v-6zM4 13h5l1 2h4l1-2h5",
  flask: "M9 3h6M10 3v6l-5 9a2 2 0 002 3h10a2 2 0 002-3l-5-9V3", upload: "M12 16V4M7 9l5-5 5 5M4 20h16", play: "M6 4l13 8-13 8V4z",
};
/** An empty area that says what would be here and offers the one next step. */
export function Empty({ icon = "inbox", title, children, action }: { icon?: keyof typeof ART | string; title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="empty-state appear">
      <div className="art"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden><path d={ART[icon] ?? ART.inbox} /></svg></div>
      <div className="t">{title}</div>
      {children && <div className="d">{children}</div>}
      {action}
    </div>
  );
}

/** A tiny line of recent values, coloured by whether it ended above or below where it started. No axes: it sits beside the number. */
export function Spark({ values, width = 84, height = 22 }: { values: (number | null)[] | undefined; width?: number; height?: number }) {
  const v = (values ?? []).filter((x): x is number => typeof x === "number" && Number.isFinite(x));
  if (v.length < 2) return <span className="muted">–</span>;
  const lo = Math.min(...v), hi = Math.max(...v), span = hi - lo || 1;
  const d = v.map((y, i) => `${i ? "L" : "M"}${((i / (v.length - 1)) * width).toFixed(1)} ${(height - 2 - ((y - lo) / span) * (height - 4)).toFixed(1)}`).join(" ");
  const dir = v[v.length - 1] > v[0] ? "up" : v[v.length - 1] < v[0] ? "down" : "flat";
  return <svg className={`spark ${dir}`} width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img" aria-label={dir === "up" ? "rising" : dir === "down" ? "falling" : "flat"}><path d={d} /></svg>;
}

/** Wraps a value and tints it briefly when the number behind it changes (not when it first appears). */
export function Flash({ value, children }: { value: number | null | undefined; children: ReactNode }) {
  const prev = useRef(value);
  const [cls, setCls] = useState("");
  useEffect(() => {
    const was = prev.current;
    prev.current = value;
    if (typeof was !== "number" || typeof value !== "number" || was === value) return;
    setCls(value > was ? "flash-up" : "flash-down");
    const t = window.setTimeout(() => setCls(""), 1500);
    return () => clearTimeout(t);
  }, [value]);
  return <span className={cls}>{children}</span>;
}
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

export type Col<R> = { key: string; label: string; align?: "r"; render?: (row: R) => ReactNode; sort?: (row: R) => number | string | null;
  /** shade the cell by a number (see `heat` in lib): return the style for this row, or undefined for none */
  cellStyle?: (row: R) => CSSProperties | undefined;
  /** a column with nothing to sort by (a sparkline, a button) */
  noSort?: boolean };
export function DataTable<R extends Record<string, any>>({ rows, cols, pageSize = 0, initialSort, maxHeight, onRowClick, rowClass, onRowHover }: {
  rows: R[]; cols: Col<R>[]; pageSize?: number; initialSort?: { key: string; dir: 1 | -1 }; maxHeight?: number; onRowClick?: (row: R) => void;
  /** extra class for a row: "tint-up", "tint-down" or "active" */
  rowClass?: (row: R) => string | undefined;
  /** called with the row under the pointer, and with null when it leaves the table */
  onRowHover?: (row: R | null) => void;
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
                <th key={c.key} className={`${c.noSort ? "" : "sortable"} ${c.align ?? ""}`}
                    onClick={c.noSort ? undefined : () => setSort((s) => (s?.key === c.key ? { key: c.key, dir: s.dir === 1 ? -1 : 1 } : { key: c.key, dir: c.align ? -1 : 1 }))}>
                  {c.label}{sort?.key === c.key ? (sort.dir === 1 ? " ↑" : " ↓") : ""}
                </th>
              ))}
            </tr>
          </thead>
          <tbody onMouseLeave={onRowHover ? () => onRowHover(null) : undefined}>
            {shown.map((r, i) => (
              <tr key={i} className={[onRowClick ? "clickable" : "", rowClass?.(r) ?? ""].join(" ").trim() || undefined} onClick={onRowClick ? () => onRowClick(r) : undefined}
                  onMouseEnter={onRowHover ? () => onRowHover(r) : undefined}
                  tabIndex={onRowClick ? 0 : undefined} onKeyDown={onRowClick ? (e) => { if (e.key === "Enter") onRowClick(r); } : undefined}>
                {cols.map((c) => <td key={c.key} className={`${c.align ?? ""}${c.cellStyle ? " heat" : ""}`} style={c.cellStyle?.(r)}>{c.render ? c.render(r) : r[c.key] ?? "–"}</td>)}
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
