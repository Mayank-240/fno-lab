import { useCallback, useEffect, useRef, useState } from "react";

// ------------------------------------------------------------------ api
export type Any = any; // eslint-disable-line

async function handle(r: Response) {
  if (r.ok) return r.json();
  if (r.status === 401) window.location.assign("/login");
  let msg = `${r.status} ${r.statusText}`;
  try {
    const j = await r.json();
    if (j?.detail) msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
  } catch { /* not json */ }
  throw new Error(msg);
}
export const api = {
  get: (path: string) => fetch(`/api${path}`).then(handle),
  post: (path: string, body?: unknown) =>
    fetch(`/api${path}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body ?? {}) }).then(handle),
  del: (path: string) => fetch(`/api${path}`, { method: "DELETE" }).then(handle),
  upload: (path: string, file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return fetch(`/api${path}`, { method: "POST", body: fd }).then(handle);
  },
};

export function useFetch<T = Any>(path: string | null, deps: unknown[] = []) {
  const [state, setState] = useState<{ data?: T; error?: string; loading: boolean }>({ loading: !!path });
  const reload = useCallback(() => {
    if (!path) return setState({ loading: false });
    let live = true;
    setState((s) => ({ ...s, loading: true, error: undefined }));
    api.get(path).then((data) => live && setState({ data, loading: false }), (e) => live && setState({ error: e.message, loading: false }));
    return () => { live = false; };
  }, [path, ...deps]); // eslint-disable-line
  useEffect(() => reload(), [reload]);
  return { ...state, reload };
}

export type Job = { id: string; status: "running" | "done" | "error"; progress: number; error?: string };

/** Poll a job until it finishes. */
export function useJob(jobId: string | null, onDone: (j: Job) => void) {
  const [job, setJob] = useState<Job | null>(null);
  const cb = useRef(onDone);
  cb.current = onDone;
  useEffect(() => {
    if (!jobId) return setJob(null);
    let live = true;
    let timer: number;
    const tick = () =>
      api.get(`/jobs/${jobId}`).then((j: Job) => {
        if (!live) return;
        setJob(j);
        if (j.status === "running") timer = window.setTimeout(tick, 600);
        else cb.current(j);
      }, (e) => live && setJob({ id: jobId, status: "error", progress: 0, error: e.message }));
    tick();
    return () => { live = false; clearTimeout(timer); };
  }, [jobId]);
  return job;
}

export function useLocal<T>(key: string, initial: T): [T, (v: T) => void] {
  const [v, setV] = useState<T>(() => {
    try { const s = localStorage.getItem(key); return s ? JSON.parse(s) : initial; } catch { return initial; }
  });
  const set = (x: T) => { setV(x); try { localStorage.setItem(key, JSON.stringify(x)); } catch { /* ignore */ } };
  return [v, set];
}

// ------------------------------------------------------------------ formatting
const isNum = (x: unknown): x is number => typeof x === "number" && Number.isFinite(x);
const inrFmt = (d: number) => new Intl.NumberFormat("en-IN", { minimumFractionDigits: d, maximumFractionDigits: d });
const F0 = inrFmt(0), F2 = inrFmt(2), F1 = inrFmt(1);

/** ₹12,34,567 with a true minus sign. */
export function inr(x: unknown, decimals = 0): string {
  if (!isNum(x)) return "–";
  const body = (decimals === 2 ? F2 : decimals === 1 ? F1 : F0).format(Math.abs(x));
  return (x < 0 ? "−" : "") + "₹" + body;
}
export function num(x: unknown, decimals = 2, suffix = ""): string {
  if (!isNum(x)) return "–";
  const f = decimals === 0 ? F0 : decimals === 1 ? F1 : decimals === 2 ? F2 : inrFmt(decimals);
  return (x < 0 ? "−" : "") + f.format(Math.abs(x)) + suffix;
}
export const pct = (x: unknown, d = 1) => num(x, d, "%");
export const signed = (x: unknown, d = 1, suffix = "") => (isNum(x) ? (x > 0 ? "+" : "") + num(x, d, suffix) : "–");
/** Compact rupee axis labels: 1.2L, 3.4Cr. */
export function compact(x: number): string {
  const a = Math.abs(x), s = x < 0 ? "−" : "";
  if (a >= 1e7) return `${s}${+(a / 1e7).toFixed(1)}Cr`;
  if (a >= 1e5) return `${s}${+(a / 1e5).toFixed(1)}L`;
  if (a >= 1e3) return `${s}${+(a / 1e3).toFixed(1)}k`;
  return `${s}${+a.toFixed(1)}`;
}
const MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
/** "2026-01-02" -> "02 Jan 2026"; "2026-01-02T09:20:00" -> "02 Jan 2026 09:20". No Date object: these are IST wall-clock strings. */
export function fdate(s: unknown): string {
  if (typeof s !== "string" || s.length < 10) return "–";
  const d = `${s.slice(8, 10)} ${MON[+s.slice(5, 7) - 1]} ${s.slice(0, 4)}`;
  return s.length >= 16 ? `${d} ${s.slice(11, 16)}` : d;
}
export const signClass = (x: unknown) => (isNum(x) ? (x > 0 ? "up" : x < 0 ? "down" : "") : "");

// ------------------------------------------------------------------ motion and colour helpers
/** Motion is only played when it can actually be seen: a hidden tab does not run animation frames, and
 *  some people ask their device for less motion. Everything animated must look right when this is false. */
export function canAnimate(): boolean {
  try { return document.visibilityState === "visible" && !window.matchMedia("(prefers-reduced-motion: reduce)").matches; } catch { return false; }
}

/** Counts from the previous value (0 the first time) to `target`. Returns `target` itself whenever motion is off. */
export function useCountUp(target: number | null | undefined, ms = 550): number | null | undefined {
  const [v, setV] = useState<number | null | undefined>(() => (isNum(target) && canAnimate() ? 0 : target));
  const shown = useRef<number>(0);
  useEffect(() => {
    if (!isNum(target)) { setV(target); return; }
    const start = shown.current;
    shown.current = target;
    if (!canAnimate() || start === target) { setV(target); return; }
    let raf = 0;
    const t0 = performance.now();
    const step = (now: number) => {
      const p = Math.min(1, (now - t0) / ms);
      setV(start + (target - start) * (1 - Math.pow(1 - p, 3)));
      if (p < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    const guard = window.setTimeout(() => setV(target), ms + 300); // frames can stall; never leave a half-counted number
    return () => { cancelAnimationFrame(raf); clearTimeout(guard); };
  }, [target, ms]);
  return v;
}

/** Background for a table cell, in the same green and red as signed figures: stronger as |v| approaches `scale`. */
export function heat(v: unknown, scale: number): { background: string } | undefined {
  if (!isNum(v) || !(scale > 0) || v === 0) return undefined;
  const a = Math.round(Math.min(1, Math.abs(v) / scale) * 30);
  return a < 2 ? undefined : { background: `color-mix(in srgb, var(--${v > 0 ? "up-text" : "down-text"}) ${a}%, transparent)` };
}

/** One sweep of light across an element (a finished run). Does nothing when motion is off. */
export function celebrate(el: HTMLElement | null) {
  if (!el || !canAnimate()) return;
  el.classList.remove("celebrate");
  void el.offsetWidth; // restart the animation
  el.classList.add("celebrate");
  window.setTimeout(() => el.classList.remove("celebrate"), 1200);
}
