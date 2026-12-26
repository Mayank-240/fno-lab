import { Fragment, useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { useLocation, useNavigate } from "react-router-dom";
import { areaOf } from "../App";
import { api, canAnimate } from "../lib";
import "./palette.css";

/** Command palette (Cmd+K / Ctrl+K, or "/"): jump to pages, stocks, saved runs, forward tests and signals. */

type Area = ReturnType<typeof areaOf>;
type Hit = { start: number; len: number; score: number };
type SubAction = { label: string; to: string };
type Item = {
  id: string;
  group: string;
  label: string;
  hit?: Hit | null; // highlight within label
  sub?: string;
  subHit?: Hit | null; // highlight within sub
  tag?: string;
  area: Area;
  icon?: string;
  to?: string; // in-app route
  href?: string; // full page load (sign out)
  run?: () => void;
  actions?: SubAction[];
  score: number;
};
type Recent = { id: string; label: string; sub?: string; area: Area; icon?: string; to: string };

// ------------------------------------------------------------------ pages (mirrors the nav in App.tsx)
const ICON = {
  home: "M3 11l9-8 9 8M5 10v10h14V10",
  flask: "M9 3h6M10 3v6l-5 9a2 2 0 002 3h10a2 2 0 002-3l-5-9V3",
  grid: "M4 4h7v7H4zM13 4h7v7h-7zM4 13h7v7H4zM13 13h7v7h-7z",
  stack: "M12 3l9 5-9 5-9-5 9-5zM3 13l9 5 9-5M3 17l9 5 9-5",
  chart: "M4 19V5M4 19h16M8 15l4-5 3 3 5-7",
  brief: "M4 8h16v11H4zM9 8V5h6v3M4 13h16",
  play: "M6 4l13 8-13 8V4z",
  people: "M16 19v-1a4 4 0 00-4-4H7a4 4 0 00-4 4v1M9.5 10a3.5 3.5 0 100-7 3.5 3.5 0 000 7zM21 19v-1a4 4 0 00-3-3.85M15.5 3.2a3.5 3.5 0 010 6.6",
  pen: "M4 20h4L19 9l-4-4L4 16v4zM14 6l4 4",
  filter: "M4 5h16l-6 8v6l-4-2v-4L4 5z",
  wave: "M3 12c3-8 5-8 8 0s5 8 8 0M3 19h18",
  book: "M5 4h11a3 3 0 013 3v13H8a3 3 0 01-3-3V4zM5 17a3 3 0 013-3h11",
  signal: "M12 12h.01M8.5 15.5a5 5 0 010-7M15.5 8.5a5 5 0 010 7M5.6 18.4a9 9 0 010-12.8M18.4 5.6a9 9 0 010 12.8",
  model: "M4 6h10M4 12h16M4 18h7M17 4v4M20 10v4M14 16v4",
  search: "M11 18a7 7 0 100-14 7 7 0 000 14zM20 20l-4-4",
  sun: "M12 17a5 5 0 100-10 5 5 0 000 10zM12 1v2M12 21v2M4.2 4.2l1.4 1.4M18.4 18.4l1.4 1.4M1 12h2M21 12h2M4.2 19.8l1.4-1.4M18.4 5.6l1.4-1.4",
  out: "M9 21H5a2 2 0 01-2-2V5a2 2 0 012-2h4M16 17l5-5-5-5M21 12H9",
  clock: "M12 21a9 9 0 100-18 9 9 0 000 18zM12 7v5l3 2",
};
const PAGES: { to: string; label: string; icon: string }[] = [
  { to: "/", label: "Overview", icon: ICON.home },
  { to: "/backtest", label: "Backtest", icon: ICON.flask },
  { to: "/sweep", label: "Parameter sweep", icon: ICON.grid },
  { to: "/runs", label: "Saved runs", icon: ICON.stack },
  { to: "/forward", label: "Forward tests", icon: ICON.play },
  { to: "/journal", label: "Trade journal", icon: ICON.pen },
  { to: "/screener", label: "Screener", icon: ICON.filter },
  { to: "/stocks", label: "Stock analysis", icon: ICON.chart },
  { to: "/volatility", label: "Volatility", icon: ICON.wave },
  { to: "/signals", label: "Signals", icon: ICON.signal },
  { to: "/model", label: "Strategy model", icon: ICON.model },
  { to: "/participants", label: "Participant positions", icon: ICON.people },
  { to: "/portfolio", label: "Portfolio review", icon: ICON.brief },
  { to: "/reference", label: "Data and rules", icon: ICON.book },
];
const AREA_NAME: Record<Area, string> = { home: "Home", backtest: "Backtesting", research: "Research", reference: "Reference" };

// ------------------------------------------------------------------ data, cached in module scope
type Stock = { symbol: string; company: string | null; fo: boolean; U: string; C: string };
type Named = { id: string; name: string | null; underlying?: string | null };
type Sig = { key: string; label: string; group?: string };
const cache: {
  stocks?: Stock[]; stocksP?: Promise<void>;
  signals?: Sig[]; signalsP?: Promise<void>;
  forward?: Named[]; forwardP?: Promise<void>;
  runs?: Named[];
  login?: boolean; loginP?: Promise<void>;
} = {};

/** Starts whatever fetches are due; calls `done` whenever one of them lands. Failures leave that group empty. */
function load(done: () => void) {
  const quiet = () => undefined;
  // no market data: show pages only (no error), and try again the next time the palette opens
  cache.stocksP ??= api.get("/stocks").then((d: any[]) => {
    cache.stocks = (Array.isArray(d) ? d : []).map((s) => ({ symbol: s.symbol, company: s.company ?? null, fo: !!s.fo, U: String(s.symbol).toUpperCase(), C: String(s.company ?? "").toUpperCase() }));
  }, () => { cache.stocks = []; cache.stocksP = undefined; });
  cache.signalsP ??= api.get("/signals").then((d: any) => { cache.signals = Array.isArray(d?.signals) ? d.signals : []; }, quiet);
  cache.loginP ??= api.get("/session").then((d: any) => { cache.login = !!d?.login_required; }, quiet);
  // forward tests are recomputed on the server for each item, so they are fetched once per session
  cache.forwardP ??= api.get("/forward").then((d: any) => { cache.forward = Array.isArray(d) ? d : []; }, quiet);
  // saved runs are a cheap listing: refreshed each time the palette opens
  const runsP = api.get("/runs").then((d: any) => { cache.runs = Array.isArray(d) ? d : []; }, quiet);
  for (const p of [cache.stocksP, cache.signalsP, cache.loginP, cache.forwardP, runsP]) p.then(done);
}

// ------------------------------------------------------------------ recent
const RECENT_KEY = "fnolab-palette-recent";
function readRecent(): Recent[] {
  try { const v = JSON.parse(localStorage.getItem(RECENT_KEY) || "[]"); return Array.isArray(v) ? v.slice(0, 5) : []; } catch { return []; }
}
function pushRecent(r: Recent) {
  try {
    const next = [r, ...readRecent().filter((x) => x.to !== r.to && x.id !== r.id)].slice(0, 5);
    localStorage.setItem(RECENT_KEY, JSON.stringify(next));
  } catch { /* ignore */ }
}

// ------------------------------------------------------------------ matching
/** 0 exact, 1 prefix, 2 word start, 3 substring; null when absent. `text` and `q` are already upper-cased. */
function match(text: string, q: string): Hit | null {
  if (!q || !text) return null;
  const i = text.indexOf(q);
  if (i < 0) return null;
  if (i === 0) return { start: 0, len: q.length, score: text.length === q.length ? 0 : 1 };
  let j = i;
  while (j >= 0) {
    if (!/[A-Z0-9]/.test(text[j - 1])) return { start: j, len: q.length, score: 2 };
    j = text.indexOf(q, j + 1);
  }
  return { start: i, len: q.length, score: 3 };
}
const up = (s: string | null | undefined) => (s ?? "").toUpperCase();

function Mark({ text, hit }: { text: string; hit?: Hit | null }) {
  if (!hit) return <>{text}</>;
  return <>{text.slice(0, hit.start)}<mark>{text.slice(hit.start, hit.start + hit.len)}</mark>{text.slice(hit.start + hit.len)}</>;
}
const Svg = ({ d }: { d: string }) => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden><path d={d} /></svg>
);

const isMac = typeof navigator !== "undefined" && /Mac|iPhone|iPad|iPod/.test(navigator.platform || navigator.userAgent);
const SHORTCUT = isMac ? "⌘K" : "Ctrl+K";

function editable(el: EventTarget | null) {
  const e = el as HTMLElement | null;
  if (!e || !e.tagName) return false;
  return /^(INPUT|TEXTAREA|SELECT)$/.test(e.tagName) || e.isContentEditable;
}

/** The theme button in the sidebar footer, found by its wording ("Light theme" / "Dark theme"). */
function themeButton(): HTMLButtonElement | null {
  const btns = Array.from(document.querySelectorAll<HTMLButtonElement>(".side-foot button"));
  return btns.find((b) => /^(light|dark) theme$/i.test((b.textContent ?? "").trim())) ?? null;
}

// ------------------------------------------------------------------ component
export default function Palette() {
  const [open, setOpen] = useState(false);
  const openRef = useRef(false);
  openRef.current = open;
  const trigger = useRef<HTMLButtonElement>(null);
  const returnTo = useRef<HTMLElement | null>(null);

  const show = useCallback(() => {
    const a = document.activeElement as HTMLElement | null;
    returnTo.current = a && a !== document.body ? a : trigger.current;
    setOpen(true);
  }, []);
  const hide = useCallback((restore = true) => {
    setOpen(false);
    const el = returnTo.current;
    if (restore) window.setTimeout(() => (el && el.isConnected ? el : trigger.current)?.focus(), 0);
  }, []);

  // the only always-on work: the shortcut listener
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && !e.altKey && !e.shiftKey && e.key.toLowerCase() === "k") {
        e.preventDefault();
        if (openRef.current) hide(); else show();
      } else if (e.key === "/" && !e.metaKey && !e.ctrlKey && !e.altKey && !editable(e.target) && !editable(document.activeElement)) {
        e.preventDefault();
        show();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [show, hide]);

  return (
    <>
      <button ref={trigger} type="button" className="pal-trigger" aria-label="Search and jump (Cmd+K)" title={`Search and jump (${SHORTCUT})`}
              aria-haspopup="dialog" aria-expanded={open} onClick={() => (open ? hide() : show())}>
        <Svg d={ICON.search} />
      </button>
      {open && createPortal(<Dialog onClose={hide} />, document.body)}
    </>
  );
}

function Dialog({ onClose }: { onClose: (restore?: boolean) => void }) {
  const nav = useNavigate();
  const loc = useLocation();
  const base = useId();
  const listId = `${base}-list`;
  const input = useRef<HTMLInputElement>(null);
  const panel = useRef<HTMLDivElement>(null);
  const [q, setQ] = useState("");
  const [sel, setSel] = useState(0);
  const [subSel, setSubSel] = useState(0); // 0 = primary action, 1.. = chips on the selected row
  const [, setTick] = useState(0);
  const [anim] = useState(() => canAnimate());
  const recent = useMemo(readRecent, []);

  useEffect(() => {
    let live = true;
    load(() => live && setTick((t) => t + 1));
    return () => { live = false; };
  }, []);
  useLayoutEffect(() => { input.current?.focus(); }, []);

  // ---- the current URL decides what Signals links keep
  const params = new URLSearchParams(loc.search);
  const onSignals = loc.pathname === "/signals";
  const signalsTo = (sp: Record<string, string | null | undefined>) => {
    const n = new URLSearchParams();
    for (const [k, v] of Object.entries(sp)) if (v) n.set(k, v);
    const s = n.toString();
    return `/signals${s ? `?${s}` : ""}`;
  };

  const theme = themeButton();
  const themeLabel = theme ? `Switch to ${(theme.textContent ?? "").trim().split(/\s+/)[0].toLowerCase()} theme` : null;

  const items: Item[] = useMemo(() => {
    const t = q.trim().toUpperCase();
    const pageItem = (p: (typeof PAGES)[number], hit: Hit | null = null): Item => ({
      id: `page:${p.to}`, group: "Pages", label: p.label, hit, sub: AREA_NAME[areaOf(p.to)], area: areaOf(p.to), icon: p.icon, to: p.to, score: hit?.score ?? 9,
    });
    if (!t) {
      const out: Item[] = PAGES.map((p) => pageItem(p));
      recent.forEach((r) => out.push({ id: `recent:${r.id}`, group: "Recent", label: r.label, sub: r.sub, area: r.area, icon: r.icon ?? ICON.clock, to: r.to, score: 9 }));
      return out;
    }
    const groups: Record<string, Item[]> = {};
    const add = (it: Item) => (groups[it.group] ??= []).push(it);

    // pages
    for (const p of PAGES) { const h = match(up(p.label), t); if (h) add(pageItem(p, h)); }

    // stocks: exact symbol > symbol prefix > symbol substring > company word start > company substring
    if (cache.stocks) {
      const found: { s: Stock; score: number; sh: Hit | null; ch: Hit | null }[] = [];
      for (const s of cache.stocks) {
        const i = s.U.indexOf(t);
        let score = -1, sh: Hit | null = null, ch: Hit | null = null;
        if (i === 0) { score = s.U.length === t.length ? 0 : 1; sh = { start: 0, len: t.length, score }; }
        else if (i > 0) { score = 2; sh = { start: i, len: t.length, score }; }
        else {
          const c = s.C ? match(s.C, t) : null;
          if (c) { score = c.score <= 2 ? 3 : 4; ch = c; }
        }
        if (score >= 0) found.push({ s, score, sh, ch });
      }
      found.sort((a, b) => a.score - b.score || a.s.U.length - b.s.U.length || (a.s.U < b.s.U ? -1 : 1));
      for (const { s, score, sh, ch } of found.slice(0, 8)) {
        const actions: SubAction[] = [{ label: "Signals", to: signalsTo({ symbol: s.symbol, signal: onSignals ? params.get("signal") : null }) }];
        if (s.fo) actions.push({ label: "Volatility", to: `/volatility?symbol=${encodeURIComponent(s.symbol)}` });
        add({ id: `stock:${s.symbol}`, group: "Stocks", label: s.symbol, hit: sh, sub: s.company ?? undefined, subHit: ch, tag: s.fo ? "F&O" : undefined,
              area: "research", to: `/stocks/${encodeURIComponent(s.symbol)}`, actions, score: Math.min(score, 3) });
      }
    }

    // signals catalogue
    for (const s of cache.signals ?? []) {
      const h = match(up(s.label), t);
      if (h) add({ id: `signal:${s.key}`, group: "Signals", label: s.label, hit: h, sub: s.group, area: "research", icon: ICON.signal,
                   to: signalsTo({ symbol: onSignals ? params.get("symbol") : null, signal: s.key }), score: h.score });
    }
    (groups.Signals ?? []).sort((a, b) => a.score - b.score);

    // saved runs and forward tests
    const named = (list: Named[] | undefined, group: string, icon: string, to: (r: Named) => string, prefix: string) => {
      const out: Item[] = [];
      for (const r of list ?? []) {
        const name = r.name || r.id;
        const h = match(up(name), t);
        if (h) out.push({ id: `${prefix}:${r.id}`, group, label: name, hit: h, sub: r.underlying ?? undefined, area: "backtest", icon, to: to(r), score: h.score });
      }
      out.sort((a, b) => a.score - b.score).slice(0, 5).forEach(add);
    };
    named(cache.runs, "Saved runs", ICON.stack, (r) => `/backtest/${encodeURIComponent(r.id)}`, "run");
    named(cache.forward, "Forward tests", ICON.play, () => "/forward", "fwd");

    // actions
    if (themeLabel) { const h = match(up(themeLabel), t); if (h) add({ id: "act:theme", group: "Actions", label: themeLabel, hit: h, area: "home", icon: ICON.sun, run: () => themeButton()?.click(), score: h.score }); }
    if (cache.login) { const h = match("SIGN OUT", t); if (h) add({ id: "act:logout", group: "Actions", label: "Sign out", hit: h, area: "home", icon: ICON.out, href: "/logout", score: h.score }); }

    // groups ordered by their best match, ties in this fixed order
    const ORDER = ["Stocks", "Pages", "Signals", "Saved runs", "Forward tests", "Actions"];
    const best = (g: string) => Math.min(...groups[g].map((i) => i.score));
    return ORDER.filter((g) => groups[g]?.length).sort((a, b) => best(a) - best(b) || ORDER.indexOf(a) - ORDER.indexOf(b)).flatMap((g) => groups[g]);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [q, recent, loc.pathname, loc.search, themeLabel, cache.stocks, cache.signals, cache.runs, cache.forward, cache.login]);

  const cur = items[Math.min(sel, items.length - 1)];
  useEffect(() => { setSel(0); setSubSel(0); }, [q]);
  useEffect(() => {
    if (!cur) return;
    document.getElementById(`${base}-opt-${items.indexOf(cur)}`)?.scrollIntoView({ block: "nearest" });
  }, [cur, base, items]);

  const choose = (it: Item, sub = 0) => {
    if (it.run) { onClose(true); it.run(); return; }
    if (it.href) { window.location.assign(it.href); return; }
    const action = sub > 0 ? it.actions?.[sub - 1] : undefined;
    const to = action?.to ?? it.to;
    if (!to) return;
    pushRecent({
      id: action ? `${it.id}:${action.label}` : it.id.replace(/^recent:/, ""),
      label: action ? `${it.label} · ${action.label}` : it.label,
      sub: action ? undefined : it.sub, area: areaOf(to.split("?")[0]), icon: it.icon === ICON.clock ? undefined : it.icon, to,
    });
    onClose(false);
    nav(to);
  };

  const move = (i: number) => { if (items.length) { setSel(Math.max(0, Math.min(items.length - 1, i))); setSubSel(0); } };
  const onKeyDown = (e: React.KeyboardEvent) => {
    const n = items.length;
    const idx = Math.min(sel, n - 1);
    if (e.key === "ArrowDown") { e.preventDefault(); move(idx + 1 >= n ? 0 : idx + 1); }
    else if (e.key === "ArrowUp") { e.preventDefault(); move(idx - 1 < 0 ? n - 1 : idx - 1); }
    else if (e.key === "Home") { e.preventDefault(); move(0); }
    else if (e.key === "End") { e.preventDefault(); move(n - 1); }
    else if (e.key === "PageDown") { e.preventDefault(); move(idx + 8); }
    else if (e.key === "PageUp") { e.preventDefault(); move(idx - 8); }
    else if (e.key === "Enter") { e.preventDefault(); if (cur) choose(cur, subSel); }
    else if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); onClose(true); }
    else if (e.key === "Tab") {
      // focus stays in the input (trapped); Tab walks the selected row's extra actions
      e.preventDefault();
      const k = cur?.actions?.length ?? 0;
      if (k) setSubSel((s) => (e.shiftKey ? (s - 1 + k + 1) % (k + 1) : (s + 1) % (k + 1)));
    }
  };

  const selIndex = cur ? items.indexOf(cur) : -1;
  const activeId = cur ? (subSel > 0 ? `${base}-opt-${selIndex}-a${subSel}` : `${base}-opt-${selIndex}`) : undefined;
  const subLabel = cur && subSel > 0 ? cur.actions?.[subSel - 1]?.label : null;
  const loadingStocks = !!q.trim() && cache.stocks === undefined;

  let lastGroup = "";
  return (
    <div className={`pal-back ${anim ? "pal-anim" : ""}`} onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(true); }}>
      <div ref={panel} className="pal-panel" role="dialog" aria-modal="true" aria-label="Search and jump" onKeyDown={onKeyDown}
           onMouseDown={(e) => { if (e.target !== input.current) e.preventDefault(); /* keep focus in the box */ }}>
        <div className="pal-search">
          <Svg d={ICON.search} />
          <input ref={input} className="pal-input" type="text" role="combobox" aria-expanded={items.length > 0} aria-controls={listId} aria-autocomplete="list"
                 aria-activedescendant={activeId} aria-label="Search stocks, pages, saved runs" placeholder="Search stocks, pages, saved runs…"
                 spellCheck={false} autoComplete="off" value={q} onChange={(e) => setQ(e.target.value)} />
          <span className="kbd pal-esc" aria-hidden>Esc</span>
        </div>
        <div className="pal-list" role="listbox" id={listId} aria-label="Results">
          {items.map((it, i) => {
            const head = it.group !== lastGroup ? it.group : null;
            lastGroup = it.group;
            const on = it === cur;
            return (
              <Fragment key={it.id}>
                {head && <div className="pal-group" role="presentation">{head}</div>}
                <div id={`${base}-opt-${i}`} role="option" aria-selected={on} data-area={it.area} className={`pal-item ${on ? "on" : ""} ${on && subSel === 0 ? "primary" : ""}`}
                     onMouseMove={() => { if (!on) { setSel(i); setSubSel(0); } }}
                     onMouseDown={(e) => e.preventDefault()} onClick={() => choose(it)}>
                  <span className="pal-ic" aria-hidden>{it.icon ? <Svg d={it.icon} /> : <span className="pal-dot" />}</span>
                  <span className="pal-text">
                    <span className="pal-label"><Mark text={it.label} hit={it.hit} /></span>
                    {it.sub && <span className="pal-sub"><Mark text={it.sub} hit={it.subHit} /></span>}
                  </span>
                  {it.tag && <span className="pal-tag">{it.tag}</span>}
                  {on && it.actions && (
                    <span className="pal-acts">
                      {it.actions.map((a, k) => (
                        <button key={a.label} id={`${base}-opt-${i}-a${k + 1}`} type="button" tabIndex={-1} className={`pal-chip ${subSel === k + 1 ? "on" : ""}`}
                                aria-label={`${it.label}: ${a.label}`} onMouseDown={(e) => e.preventDefault()}
                                onClick={(e) => { e.stopPropagation(); choose(it, k + 1); }}>{a.label}</button>
                      ))}
                    </span>
                  )}
                  {on && <span className="pal-enter" aria-hidden>{subLabel ?? (it.actions ? "Stock analysis" : it.href || it.run ? "Run" : "Open")} ↵</span>}
                </div>
              </Fragment>
            );
          })}
          {items.length === 0 && <div className="pal-none">{loadingStocks ? "Loading stocks…" : `Nothing matches “${q.trim()}”.`}</div>}
          {items.length > 0 && loadingStocks && <div className="pal-none small">Loading stocks…</div>}
        </div>
        <div className="pal-foot" aria-hidden>
          <span><span className="kbd">↑</span> <span className="kbd">↓</span> to move</span>
          <span><span className="kbd">Enter</span> to open</span>
          {cur?.actions && <span><span className="kbd">Tab</span> more actions</span>}
          <span><span className="kbd">Esc</span> to close</span>
        </div>
        <div className="pal-sr" aria-live="polite">{subLabel ? `${cur?.label}: ${subLabel}` : ""}</div>
      </div>
    </div>
  );
}
