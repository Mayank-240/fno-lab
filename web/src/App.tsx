import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { NavLink, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { ThemeContext } from "./components/Chart";
import Palette from "./components/Palette";
import { canAnimate, useFetch } from "./lib";
import Backtest from "./pages/Backtest";
import Forward from "./pages/Forward";
import Journal from "./pages/Journal";
import Model from "./pages/Model";
import Overview from "./pages/Overview";
import Participants from "./pages/Participants";
import Portfolio from "./pages/Portfolio";
import Reference from "./pages/Reference";
import Runs from "./pages/Runs";
import Screener from "./pages/Screener";
import Signals from "./pages/Signals";
import Volatility from "./pages/Volatility";
import Stock from "./pages/Stock";
import Sweep from "./pages/Sweep";

const I = ({ d }: { d: string }) => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden><path d={d} /></svg>
);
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
};

/** Which coloured area a path belongs to. */
export function areaOf(path: string): "home" | "backtest" | "research" | "reference" {
  if (path === "/") return "home";
  if (/^\/(backtest|sweep|runs|forward|journal)(\/|$)/.test(path)) return "backtest";
  if (/^\/reference(\/|$)/.test(path)) return "reference";
  return "research";
}

function systemTheme() {
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

export default function App() {
  const [theme, setTheme] = useState<string>(() => document.documentElement.dataset.theme || systemTheme());
  useEffect(() => {
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const on = () => { if (!document.documentElement.dataset.theme) setTheme(systemTheme()); };
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, []);
  const toggle = () => {
    const next = theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("fnolab-theme", next); } catch { /* ignore */ }
    setTheme(next);
  };
  const link = (to: string, icon: string, label: string) => (
    <NavLink to={to} data-area={areaOf(to)} className={({ isActive }) => (isActive ? "active" : "")} end={to === "/"}><I d={icon} />{label}</NavLink>
  );
  const { pathname } = useLocation();
  const area = areaOf(pathname);
  const section = pathname.split("/")[1] ?? "";
  const nav = useRef<HTMLElement>(null);
  const marker = useRef<HTMLDivElement>(null);
  const main = useRef<HTMLElement>(null);
  // the highlight behind the current page slides to it
  useLayoutEffect(() => {
    const place = () => {
      const a = nav.current?.querySelector<HTMLElement>("a.active");
      const m = marker.current;
      if (!a || !m || !nav.current) { nav.current?.classList.remove("has-marker"); return; }
      m.style.transform = `translateY(${a.offsetTop}px)`;
      m.style.height = `${a.offsetHeight}px`;
      m.dataset.area = a.dataset.area;
      nav.current.classList.add("has-marker");
    };
    place();
    window.addEventListener("resize", place);
    return () => window.removeEventListener("resize", place);
  }, [section]);
  // a short rise when moving to another page; not on query changes or sub-routes of the same page
  const firstPage = useRef(true);
  useEffect(() => {
    if (firstPage.current) { firstPage.current = false; return; }
    if (canAnimate()) main.current?.animate([{ opacity: 0.4, transform: "translateY(6px)" }, { opacity: 1, transform: "none" }], { duration: 220, easing: "cubic-bezier(.2,.7,.2,1)" });
    main.current?.scrollTo?.(0, 0);
  }, [section]);
  const session = useFetch<{ login_required: boolean }>("/session");
  return (
    <ThemeContext.Provider value={theme}>
      <div className="app" data-area={area}>
        <aside className="side">
          <div className="brand">
            <span className="brand-mark"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#fff" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round"><path d="M4 17l5-6 4 4 7-9" /></svg></span>
            FnO Lab
            <span className="spacer" />
            <Palette />
          </div>
          <nav className="nav" ref={nav}>
            <div className="nav-marker" ref={marker} aria-hidden />
            {link("/", ICON.home, "Overview")}
            <div className="nav-group">Backtesting</div>
            {link("/backtest", ICON.flask, "Backtest")}
            {link("/sweep", ICON.grid, "Parameter sweep")}
            {link("/runs", ICON.stack, "Saved runs")}
            {link("/forward", ICON.play, "Forward tests")}
            {link("/journal", ICON.pen, "Trade journal")}
            <div className="nav-group">Research</div>
            {link("/screener", ICON.filter, "Screener")}
            {link("/stocks", ICON.chart, "Stock analysis")}
            {link("/volatility", ICON.wave, "Volatility")}
            {link("/signals", ICON.signal, "Signals")}
            {link("/model", ICON.model, "Model")}
            {link("/participants", ICON.people, "Participant positions")}
            {link("/portfolio", ICON.brief, "Portfolio review")}
            <div className="nav-group">Reference</div>
            {link("/reference", ICON.book, "Data and rules")}
          </nav>
          <div className="side-foot">
            <button className="btn" onClick={toggle}>{theme === "dark" ? "Light theme" : "Dark theme"}</button>
            {session.data?.login_required && <a className="btn" href="/logout">Sign out</a>}
            <span className="muted small">{session.data?.login_required ? "Runs on your Mac. Places no orders." : "Local only. Places no orders."}</span>
          </div>
        </aside>
        <main className="main" ref={main}>
          <Routes>
            <Route path="/" element={<Overview />} />
            <Route path="/backtest" element={<Backtest />} />
            <Route path="/backtest/:id" element={<Backtest />} />
            <Route path="/sweep" element={<Sweep />} />
            <Route path="/sweep/:id" element={<Sweep />} />
            <Route path="/runs" element={<Runs />} />
            <Route path="/forward" element={<Forward />} />
            <Route path="/journal" element={<Journal />} />
            <Route path="/screener" element={<Screener />} />
            <Route path="/volatility" element={<Volatility />} />
            <Route path="/signals" element={<Signals />} />
            <Route path="/model" element={<Model />} />
            <Route path="/participants" element={<Participants />} />
            <Route path="/stocks" element={<Stock />} />
            <Route path="/stocks/:symbol" element={<Stock />} />
            <Route path="/portfolio" element={<Portfolio />} />
            <Route path="/reference" element={<Reference />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </main>
      </div>
    </ThemeContext.Provider>
  );
}
