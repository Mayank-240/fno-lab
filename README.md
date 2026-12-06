# FnO Lab

A local research platform for Indian markets. Three things in one web app:

1. **F&O backtesting** on the 1-minute archive kept by `~/Desktop/marketdata_service`
   (NIFTY from 2018, BANKNIFTY and SENSEX from 2025, six MCX commodities from 2023), plus
   daily-bar testing of stock F&O.
2. **Stock analysis** on NSE daily data (price, risk, trend, and the futures/options picture).
3. **Portfolio review**: upload holdings, get rule-based findings on concentration, sector mix,
   correlation, drawdown and liquidity, plus payoff and Greeks for F&O positions.

It never places orders. Your holdings stay on this machine, with one exception you trigger yourself:
**Import from Kite** on the portfolio screen asks Zerodha for your holdings and open positions. It makes two
read-only requests (`GET /portfolio/holdings`, `GET /portfolio/positions`) with the login that
`marketdata_service` already has, never logs in for you, and cannot place, change or cancel anything.

## Run it

```bash
cd ~/projects/fno-lab
uv run fnolab app          # http://127.0.0.1:8610  (builds the front end on first run; needs Node.js)
uv run fnolab app --rebuild   # after changing anything under web/
```

The server binds to 127.0.0.1 only. It can run strategy code from `strategies/` and read your
holdings, so do not expose it on a network.

Front-end development with hot reload: keep `uv run fnolab app` running, then in `web/` run
`npm run dev` and open http://127.0.0.1:5173 (it proxies `/api` to port 8610).

## Keep data fresh

A launchd job (`com.fnolab.refresh`) runs the refresh every day at 06:30 and logs to
`data/refresh-schedule.log`. `uv run fnolab schedule-refresh status|uninstall|install` manages it.

```bash
uv run fnolab cache        # after marketdata_service has updated the minute archive
uv run fnolab eod          # download new NSE daily files (stocks, indices, F&O)
uv run fnolab status       # coverage and gaps
uv run fnolab check-stale  # sessions the minute archive is behind; exit 1 if more than one (--notify for a macOS alert)
uv run fnolab alert-schedule   # prints a launchd schedule for that check; installs nothing
```

The minute archive is read-only to this project. `fnolab cache` rewrites it as one file per
trading day under `data/minute` (about 3 GB) so a backtest reads a couple of MB per day.

## Screens

| Screen | What it does |
|---|---|
| Overview | Data coverage, staleness banner, one-click **Refresh data** (rebuilds the minute cache and downloads NSE/BSE daily files) |
| Backtest | Strategy builder and results: equity, trust checks, breakdowns, trade log with a click-through minute chart, margin estimate, notes, print/PDF |
| Parameter sweep | One or two settings varied in parallel; **Walk-forward** and **Cross-validation** tabs re-score the sweep on unseen data; sweeps can be kept |
| Saved runs | Saved results; tick several to see them traded together as one book (combined drawdown, correlation, margin, overnight net delta and vega against limits you set) |
| Forward tests | Paper tracking: a strategy followed on data that arrived after a commit date, against its backtest |
| Trade journal | Upload a broker tradebook; fills are matched to minute bars to measure real slippage and P&L after charges |
| Screener | Whole-market table (returns, trend, volatility, IV percentile, OI build-up) with filters and presets |
| Stock analysis | Trend, risk, F&O picture, official splits/bonuses/dividends |
| Volatility | Implied vs realised, smile and skew, term structure, behaviour around events |
| Participant positions | Daily FII, DII, Pro and Client index futures and options positions from NSE Clearing, 2018 onward |
| Portfolio review | Findings, mix, risk, what-if edits, index-move stress, F&O payoff; file upload or read-only import from Kite |
| Data and rules | Charges, lot sizes, gaps |

## Strategies

- **From the UI**: Backtest screen. Timed entry with optional indicator conditions (VWAP, moving
  averages, opening range, previous close, VIX, gap) and an entry window; any number of legs;
  strike by ATM offset / premium / delta / % OTM; per-leg stop, target and trailing stop; re-entry;
  overall rupee stop and target; sizing by fixed lots, share of capital (margin estimate) or risk;
  intraday, positional, or hold-and-roll.
- **As a file**: `strategies/*.yaml` (same fields). `uv run fnolab run strategies/x.yaml`.
- **As code**: a Python file with a `Strategy` subclass and `build(params)`; see
  `strategies/level_flip.py`. Point a YAML at it with `python: strategies/level_flip.py`.
- **What can be tested**: NIFTY, BANKNIFTY, SENSEX and six MCX commodities on 1-minute bars; any NSE
  stock or index with F&O on daily bars (2024 onward, a simpler positional engine).

Every option beyond the basics is off by default, so older strategy files give the same numbers.

## How fills work (read before trusting a result)

- A strategy sees a bar only after it closes; its orders fill at the **next bar's open**, with
  slippage against you (default 0.5% of the option price). The optional liquidity-aware model
  also charges at least one tick and 2-3x in minutes with little or no volume. The archive has no
  bid or ask, so both are models.
- Per-leg stops and targets are checked against each bar's high/low. A gap through the level
  fills at the open. Stop and target in the same bar: the stop wins. Trailing stops move on
  closed bars and only tighten.
- Positions open on expiry day settle at intrinsic value off the exchange's final settlement
  price, which is the index's official close (checked against all 224 NIFTY and BANKNIFTY expiry
  days in NSE's F&O file). That is available for NIFTY and BANKNIFTY from 2021; earlier dates,
  SENSEX and MCX settle on the last spot print and the result says so.
- Indicators use only bars already closed. VWAP comes from the near-month future (spot has no
  volume); VIX is the previous day's close.
- Costs use dated rates in `fnolab/reference/charges.yaml`; each row names its source or is
  marked UNVERIFIED. **Check them against a contract note.**
- Lot sizes come from the exchange daily files (NSE from 2024, BSE for SENSEX); before 2024 they
  come from `fnolab/reference/lots.yaml`.
- **Margin.** Two figures, labelled differently:
  - *Exchange SPAN* (portfolio screen, positions you hold today): computed from the risk arrays in
    NSE Clearing's latest daily file, the same arithmetic the exchange uses. Exposure margin is not
    in that file; 2% (index) and 3.5% (stock) of notional are assumed and unverified.
  - *Margin estimate* (backtests): SPAN's 16 scenarios re-priced with Black-76, using the
    exchange's scan ranges from the latest sampled file dated before the trade day (sampled
    monthly from 2018; NIFTY's range was 7.1% before March 2020 and 19.7% in April 2020). Against the exchange's own arrays on 4 Dec 2026 it was within 1-3% for a
    future, a straddle and a strangle, and within about 12% for spreads. The NSE Clearing file covers SENSEX
    too. For MCX it uses the fallback values in `fnolab/reference/margin.yaml` and says so.
  - Backtest margin leaves out the premium you receive on short options (you hold it as cash);
    the exchange figure adds it. The portfolio screen shows both.
- Sessions that do not open at 09:15 (Muhurat trading) are skipped for the indices.
- Before February 2019 NIFTY had no weekly options, so the `weekly` rule picks the monthly contract.
- **MCX**: the reference price is the future each option settles into; multipliers and some
  charges come from broker pages (see `fnolab/reference/mcx.yaml`), so treat rupee figures with care.
- **Daily-bar stock mode**: entries, exits, stops, targets and trailing stops act on closing
  prices only; physical delivery at expiry is not modelled.

## How sure is a result

Every result and sweep carries statistics on how much could be luck, implemented here from the
published methods (no outside code):

- **Block-bootstrap ranges** for net P&L, Sharpe and drawdown, and the share of resamples that lose.
- **Probabilistic Sharpe** on each result; **deflated Sharpe** on a sweep's best setting, which
  raises the bar with the number of settings tried.
- **Probability of overfitting** (combinatorially symmetric cross-validation) on sweeps of four or
  more settings. It is a noisy figure: only values near 0% or above 50% mean much.
- **Walk-forward** on any sweep.

## Limits

- Fundamentals (earnings, debt, valuation) are not included: there is no free official
  whole-market source. Stock and portfolio findings are price-based.
- Corporate actions come from NSE's daily report bundle, sampled every third session, with gap
  inference as a fallback; demergers are not adjusted.
- Stock F&O has no intraday data, so stock strategies cannot use intraday rules.
- The Kite import and the tradebook journal are tested against documented formats and synthetic
  files, not against a live account.
- Print / PDF prints every result panel except the trade log (use the CSV for that); the print
  dialog itself was not exercised in testing.
- `fnolab check-stale --notify` reports how far the minute archive is behind;
  `fnolab alert-schedule` prints a launchd job you can install to run it daily.

## Layout

```
fnolab/data        minute cache, NSE downloader, coverage report
fnolab/backtest    engine, declarative strategy, metrics, trust checks, runner and sweeps
fnolab/options     Black-76, implied vol, Greeks
fnolab/analysis    adjusted prices, stock snapshot, F&O history
fnolab/portfolio   portfolio review and F&O position payoff
fnolab/reference   charges, lot sizes, corporate-action overrides (edit these)
fnolab/api         FastAPI app; backtests and sweeps run as background jobs in their own process
web/               React + TypeScript + Vite front end (ECharts); `web/dist` is what the server serves
strategies/        saved strategies      runs/  saved results      data/  cache, downloads, job results
tests/             uv run pytest
```

Unsaved backtest results and all sweep results live in `data/jobs`; only the latest 60 are kept. Use
**Save this run** for anything you want to keep (sweeps cannot be saved yet).

All analysis logic lives in Python; the front end only draws what the API returns. API docs are at
http://127.0.0.1:8610/api/docs while the app runs.

Related: `~/projects/trading-platform` holds the design for a live-trading system. This project
is the Python research side that design assumes (Parquet + DuckDB); nothing is shared in code.

## Opening the app from another location

The app listens only on this Mac. To reach it from elsewhere it goes through a Cloudflare tunnel, behind a password.

1. `uv run fnolab set-password` (in a Terminal window; at least 12 characters). From then on every browser must sign in, including on this Mac. Only a salted hash is stored, in `data/auth.json`.
2. `brew install cloudflared` (once).
3. `uv run fnolab app` in one window, `uv run fnolab share` in another. The second prints an `https://….trycloudflare.com` address. It works until you press Ctrl+C and is different on every run. The Mac must stay awake.

`fnolab share` refuses to start without a password. After five wrong passwords the login page makes everyone wait (30 seconds, doubling up to 15 minutes). Traffic is decrypted at Cloudflare on its way to this Mac. `uv run fnolab remove-password` turns the login off again; do not share without one, because the app can run strategy code and shows your portfolio.
