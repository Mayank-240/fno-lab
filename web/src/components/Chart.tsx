import { BarChart, HeatmapChart, LineChart } from "echarts/charts";
import { GridComponent, MarkLineComponent, MarkPointComponent, TooltipComponent, VisualMapComponent } from "echarts/components";
import * as echarts from "echarts/core";
import { CanvasRenderer } from "echarts/renderers";
import { createContext, useContext, useEffect, useMemo, useRef } from "react";
import { canAnimate, compact, num } from "../lib";

echarts.use([LineChart, BarChart, HeatmapChart, GridComponent, TooltipComponent, VisualMapComponent, MarkLineComponent, MarkPointComponent, CanvasRenderer]);

export const ThemeContext = createContext("light");

export type Tokens = Record<"surface" | "ink" | "ink2" | "grid" | "line" | "gain" | "loss" | "mid", string> & { s: string[] };
function tokens(): Tokens {
  const cs = getComputedStyle(document.documentElement);
  const v = (n: string) => cs.getPropertyValue(n).trim();
  return { surface: v("--surface"), ink: v("--ink"), ink2: v("--ink-2"), grid: v("--grid"), line: v("--line-strong"),
           gain: v("--gain"), loss: v("--loss"), mid: v("--mid"), s: [1, 2, 3, 4, 5, 6, 7, 8].map((i) => v(`--s${i}`)) };
}

export type OptionFn = (t: Tokens) => Record<string, any>;

/** Text on wide screens is scaled by --k in CSS; chart labels are plain numbers, so scale them the same way. */
function scaleFonts(o: any, k: number): any {
  if (k === 1 || !o || typeof o !== "object") return o;
  if (Array.isArray(o)) { if (o.length && typeof o[0] === "object") o.forEach((x) => scaleFonts(x, k)); return o; }
  for (const key of Object.keys(o)) {
    if (key === "fontSize" && typeof o[key] === "number") o[key] = Math.round(o[key] * k * 10) / 10;
    else if (key !== "data" || (Array.isArray(o[key]) && o[key].length < 400)) scaleFonts(o[key], k);
  }
  return o;
}

/**
 * `onPoint(i)` reports the x position under the pointer (index into the x axis; null when the pointer leaves).
 * `activeIndex` shows the tooltip at that x position from outside, for example while a table row is hovered.
 */
export function Chart({ option, height = 300, label, onPoint, activeIndex }: {
  option: OptionFn; height?: number; label: string; onPoint?: (i: number | null) => void; activeIndex?: number | null;
}) {
  const el = useRef<HTMLDivElement>(null);
  const inst = useRef<echarts.ECharts | null>(null);
  const theme = useContext(ThemeContext);
  const drawn = useRef<string | null>(null); // theme of the last draw; null before the first
  const onPointRef = useRef(onPoint);
  onPointRef.current = onPoint;
  useEffect(() => {
    const c = echarts.init(el.current!);
    inst.current = c;
    c.on("updateAxisPointer", (e: any) => { const i = e?.axesInfo?.[0]?.value; onPointRef.current?.(typeof i === "number" ? i : null); });
    c.on("globalout", () => onPointRef.current?.(null));
    const ro = new ResizeObserver(() => c.resize());
    ro.observe(el.current!);
    return () => { ro.disconnect(); c.dispose(); inst.current = null; drawn.current = null; };
  }, []);
  const built = useMemo(() => option, [option]);
  useEffect(() => {
    // Draw straight away. requestAnimationFrame does not fire in a background or covered
    // window, which left charts blank until the next interaction. The theme attribute is
    // set before React re-renders, so the CSS variables read here are already the new ones.
    if (typeof built !== "function" || !inst.current) return;
    const k = parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--k")) || 1;
    const opt = scaleFonts(built(tokens()), k);
    const points = (opt.series ?? []).reduce((n: number, s: any) => Math.max(n, s?.data?.length ?? 0), 0);
    // animate only when it will be seen and the series is short enough to stay smooth; otherwise draw the final state
    const animate = canAnimate() && points <= 1500;
    Object.assign(opt, { animation: animate, animationDuration: 600, animationEasing: "cubicOut", animationDurationUpdate: 320, animationEasingUpdate: "cubicOut" });
    const fresh = drawn.current === null || drawn.current !== theme;
    // first draw and theme changes replace everything; later changes merge, so lines and bars move to their new values
    inst.current.setOption(opt, fresh ? { notMerge: true } : { replaceMerge: ["series", "xAxis", "yAxis", "visualMap"] });
    drawn.current = theme;
  }, [built, theme]);
  useEffect(() => {
    const c = inst.current;
    if (!c || activeIndex === undefined) return;
    if (activeIndex === null || activeIndex < 0) c.dispatchAction({ type: "hideTip" });
    else c.dispatchAction({ type: "showTip", seriesIndex: 0, dataIndex: activeIndex });
  }, [activeIndex]);
  return <div ref={el} className="chart" style={{ height }} role="img" aria-label={label} />;
}

export function Legend({ items }: { items: { name: string; slot: number; dashed?: boolean }[] }) {
  return (
    <div className="legend">
      {items.map((it) => (
        <span key={it.name}><i style={{ background: `var(--s${it.slot})`, opacity: it.dashed ? 0.7 : 1 }} />{it.name}</span>
      ))}
    </div>
  );
}

// ------------------------------------------------------------------ option builders

type Fmt = (v: number) => string;
const MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const base = (t: Tokens, yFmt: Fmt, left = 56) => ({
  animation: false,
  textStyle: { fontFamily: "-apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif", color: t.ink2 },
  grid: { left, right: 14, top: 14, bottom: 26, containLabel: false },
  tooltip: {
    trigger: "axis", backgroundColor: t.surface, borderColor: t.line, borderWidth: 1, padding: [8, 10],
    textStyle: { color: t.ink, fontSize: 12.5 }, axisPointer: { type: "line", lineStyle: { color: t.line } },
    valueFormatter: (v: unknown) => (typeof v === "number" ? yFmt(v) : "–"),
  },
});
const catAxis = (t: Tokens, data: (string | number)[], dates = true, sameDay = String(data[0]).slice(0, 10) === String(data[data.length - 1]).slice(0, 10)) => ({
  type: "category", data, boundaryGap: false, axisLine: { lineStyle: { color: t.line } }, axisTick: { show: false },
  axisLabel: { color: t.ink2, fontSize: 11.5, hideOverlap: true,
               // short ranges show the day, long ranges the month and year
               formatter: dates ? (s: string) => (s.length < 10 ? s : s.length >= 16 ? (sameDay ? s.slice(11, 16) : `${s.slice(8, 10)} ${MON[+s.slice(5, 7) - 1]} ${s.slice(11, 16)}`)
                 : data.length <= 260 ? `${s.slice(8, 10)} ${MON[+s.slice(5, 7) - 1]}` : `${MON[+s.slice(5, 7) - 1]} ${s.slice(2, 4)}`) : undefined,
               interval: dates || data.length > 40 ? Math.max(0, Math.floor(data.length / 8)) : "auto" },
});
const valAxis = (t: Tokens, fmt: Fmt, extra: Record<string, any> = {}) => ({
  type: "value", scale: true, axisLabel: { color: t.ink2, fontSize: 11.5, formatter: (v: number) => fmt(v) },
  splitLine: { lineStyle: { color: t.grid } }, ...extra,
});

export type SeriesDef = { key: string; name: string; slot?: number; dashed?: boolean };
/** A labelled point on a line: x must be one of the category values. */
export type Mark = { series: string; x: string; y: number; label: string; kind: "entry" | "exit" };

/** Lines over a category x axis (dates as strings, so no timezone shifting and no weekend gaps). */
export function lineOption(rows: any[], xKey: string, series: SeriesDef[], opts: { yFmt?: Fmt; axisFmt?: Fmt; dates?: boolean; zero?: boolean; vline?: { x: string | number; label: string }; marks?: Mark[] } = {}): OptionFn {
  const yFmt = opts.yFmt ?? ((v) => num(v, 2));
  return (t) => ({
    ...base(t, yFmt),
    xAxis: catAxis(t, rows.map((r) => r[xKey]), opts.dates ?? true),
    yAxis: valAxis(t, opts.axisFmt ?? compact),
    series: series.map((s, i) => ({
      type: "line", name: s.name, data: rows.map((r) => r[s.key]), showSymbol: false, connectNulls: false,
      lineStyle: { width: 2, color: t.s[(s.slot ?? i + 1) - 1], type: s.dashed ? "dashed" : "solid" },
      itemStyle: { color: t.s[(s.slot ?? i + 1) - 1] }, emphasis: { disabled: true },
      markPoint: opts.marks?.some((m) => m.series === s.name) ? {
        symbolSize: 11, animation: false,
        label: { show: true, position: "top", color: t.ink, fontSize: 11, formatter: (p: any) => p.data.label, backgroundColor: t.surface, padding: [1, 3] },
        data: opts.marks.filter((m) => m.series === s.name).map((m) => ({
          coord: [m.x, m.y], label: m.label, symbol: m.kind === "entry" ? "triangle" : "rect",
          itemStyle: { color: m.kind === "entry" ? t.s[(s.slot ?? i + 1) - 1] : t.surface, borderColor: t.s[(s.slot ?? i + 1) - 1], borderWidth: 2 } })),
      } : undefined,
      markLine: i === 0 && (opts.zero || opts.vline) ? {
        silent: true, symbol: "none", label: { color: t.ink2, fontSize: 11 }, lineStyle: { color: t.line, type: "dashed" },
        data: [...(opts.zero ? [{ yAxis: 0, label: { show: false }, lineStyle: { type: "solid" } }] : []),
               ...(opts.vline ? [{ xAxis: String(opts.vline.x), label: { formatter: opts.vline.label } }] : [])],
      } : undefined,
    })),
  });
}

/** One filled series below zero (drawdown). */
export function areaOption(rows: any[], xKey: string, yKey: string, name: string, yFmt: Fmt, axisFmt: Fmt = compact): OptionFn {
  return (t) => ({
    ...base(t, yFmt),
    xAxis: catAxis(t, rows.map((r) => r[xKey])),
    yAxis: valAxis(t, axisFmt, { scale: false, max: 0 }),
    series: [{ type: "line", name, data: rows.map((r) => r[yKey]), showSymbol: false, lineStyle: { width: 1.5, color: t.loss },
               itemStyle: { color: t.loss }, areaStyle: { color: t.loss, opacity: 0.16 }, emphasis: { disabled: true } }],
  });
}

/** Vertical bars coloured by sign: gain blue, loss red. */
export function signedBarOption(labels: (string | number)[], values: (number | null)[], name: string, yFmt: Fmt, axisFmt: Fmt = compact): OptionFn {
  return (t) => ({
    ...base(t, yFmt),
    tooltip: { ...base(t, yFmt).tooltip, axisPointer: { type: "shadow", shadowStyle: { color: t.grid, opacity: 0.5 } } },
    xAxis: { ...catAxis(t, labels.map(String), false), boundaryGap: true },
    yAxis: valAxis(t, axisFmt, { scale: false }),
    series: [{ type: "bar", name, barMaxWidth: 38, barCategoryGap: "28%",
               data: values.map((v) => ({ value: v, itemStyle: { color: (v ?? 0) >= 0 ? t.gain : t.loss, borderRadius: (v ?? 0) >= 0 ? [3, 3, 0, 0] : [0, 0, 3, 3] } })) }],
  });
}

/** Horizontal bars, one colour, largest at the top. */
export function hbarOption(labels: string[], values: number[], name: string, yFmt: Fmt): OptionFn {
  return (t) => ({
    ...base(t, yFmt, 150),
    grid: { left: 8, right: 44, top: 6, bottom: 6, containLabel: true },
    tooltip: { ...base(t, yFmt).tooltip, axisPointer: { type: "shadow", shadowStyle: { color: t.grid, opacity: 0.5 } } },
    xAxis: { type: "value", show: false },
    yAxis: { type: "category", data: labels, inverse: true, axisLine: { show: false }, axisTick: { show: false },
             axisLabel: { color: t.ink, fontSize: 12.5, width: 190, overflow: "truncate" } },
    series: [{ type: "bar", name, data: values, barMaxWidth: 16, itemStyle: { color: t.s[0], borderRadius: [0, 3, 3, 0] },
               label: { show: true, position: "right", color: t.ink2, fontSize: 12, formatter: (p: any) => yFmt(p.value) } }],
  });
}

/** Two bar series side by side (call vs put open interest). */
export function groupedBarOption(labels: (string | number)[], a: { name: string; data: number[] }, b: { name: string; data: number[] }, yFmt: Fmt, vline?: { x: string | number; label: string }): OptionFn {
  return (t) => ({
    ...base(t, yFmt),
    tooltip: { ...base(t, yFmt).tooltip, axisPointer: { type: "shadow", shadowStyle: { color: t.grid, opacity: 0.5 } } },
    xAxis: { ...catAxis(t, labels.map(String), false), boundaryGap: true },
    yAxis: valAxis(t, compact, { scale: false }),
    series: [a, b].map((s, i) => ({
      type: "bar", name: s.name, data: s.data, barGap: "8%", itemStyle: { color: t.s[i], borderRadius: [2, 2, 0, 0] },
      markLine: i === 0 && vline ? { silent: true, symbol: "none", lineStyle: { color: t.line, type: "dashed" },
                                      label: { color: t.ink2, fontSize: 11, formatter: vline.label }, data: [{ xAxis: String(vline.x) }] } : undefined,
    })),
  });
}

/** Diverging heatmap: red below mid, neutral at mid, blue above. */
export function heatmapOption(xs: (string | number)[], ys: (string | number)[], z: (number | null)[][], opts: { fmt: Fmt; mid?: number; xName?: string; yName?: string; symmetric?: [number, number] }): OptionFn {
  const flat = z.flat().filter((v): v is number => typeof v === "number" && Number.isFinite(v));
  const mid = opts.mid ?? 0;
  const span = Math.max(...flat.map((v) => Math.abs(v - mid)), 1e-9);
  const [lo, hi] = opts.symmetric ?? [mid - span, mid + span];
  return (t) => ({
    animation: false,
    textStyle: { fontFamily: "-apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif" },
    grid: { left: 8, right: 16, top: 10, bottom: opts.xName ? 44 : 26, containLabel: true },
    tooltip: { backgroundColor: t.surface, borderColor: t.line, borderWidth: 1, textStyle: { color: t.ink, fontSize: 12.5 },
               formatter: (p: any) => `${opts.yName ? opts.yName + " " : ""}${ys[p.value[1]]} · ${opts.xName ? opts.xName + " " : ""}${xs[p.value[0]]}<br/><b>${opts.fmt(p.value[2])}</b>` },
    xAxis: { type: "category", data: xs.map(String), name: opts.xName, nameLocation: "middle", nameGap: 30, nameTextStyle: { color: t.ink2 },
             axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: t.ink2, fontSize: 11.5, interval: 0, hideOverlap: true }, splitArea: { show: false } },
    yAxis: { type: "category", data: ys.map(String), inverse: true, name: opts.yName, nameTextStyle: { color: t.ink2 },
             axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: t.ink2, fontSize: 11.5 } },
    visualMap: { show: false, min: lo, max: hi, inRange: { color: [t.loss, t.mid, t.gain] } },
    series: [{ type: "heatmap", data: z.flatMap((row, j) => row.map((v, i) => [i, j, v ?? "-"])),
               itemStyle: { borderColor: t.surface, borderWidth: 2, borderRadius: 3 },
               label: { show: xs.length <= 14, color: t.ink, fontSize: 11.5, formatter: (p: any) => (typeof p.value[2] === "number" ? opts.fmt(p.value[2]) : "") },
               emphasis: { itemStyle: { borderColor: t.ink, borderWidth: 1 } } }],
  });
}
