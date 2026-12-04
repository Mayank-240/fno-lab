"""SENSEX lot sizes from BSE's daily derivatives bhavcopy (a whole-market file).

Only the lot size per contract is kept. One file every fifth session is enough: every
SENSEX contract is listed for several weeks, and lot sizes change a few times a year.
"""
from __future__ import annotations

import io
import json
import time
from datetime import date

import pandas as pd
import requests

from fnolab import config

URL = "https://www.bseindia.com/download/Bhavcopy/Derivative/BhavCopy_BSE_FO_0_0_0_{d:%Y%m%d}_F_0000.CSV"
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36",
           "Referer": "https://www.bseindia.com/"}
SYMBOLS = ("SENSEX",)
EVERY = 5


def store():
    return config.EOD_DIR / "bse_lots.parquet"


def ingest(log=print) -> None:
    opt = config.MINUTE_DIR / "SENSEX_OPTION"
    days = sorted(date.fromisoformat(p.name[2:]) for p in opt.glob("d=*")) if opt.exists() else []
    if not days:
        return
    state_file = config.EOD_DIR / "bse_lots_state.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {"done": [], "none": []}
    old = pd.read_parquet(store()) if store().exists() else pd.DataFrame()
    want = [d for d in sorted(set(days[::EVERY]) | {days[-1]}) if str(d) not in state["done"] and str(d) not in state["none"]]
    frames, errors = [old] if len(old) else [], 0
    with requests.Session() as s:
        for d in want:
            try:
                r = s.get(URL.format(d=d), headers=HEADERS, timeout=40)
            except requests.RequestException:
                errors += 1
                time.sleep(5)
                continue
            if r.status_code == 404:
                state["none"].append(str(d))
            elif r.status_code == 200 and r.content[:6] == b"TradDt":
                df = pd.read_csv(io.BytesIO(r.content), usecols=["FinInstrmTp", "TckrSymb", "XpryDt", "NewBrdLotQty"], low_memory=False)
                df = df[df["TckrSymb"].isin(SYMBOLS) & df["FinInstrmTp"].isin(["IDO", "IDF"])]
                frames.append(pd.DataFrame({"d": pd.Timestamp(d), "symbol": df["TckrSymb"], "expiry": pd.to_datetime(df["XpryDt"]),
                                            "lot": df["NewBrdLotQty"].astype(int)}).drop_duplicates())
                state["done"].append(str(d))
            else:
                errors += 1  # throttled or an error page: try again on the next run
                time.sleep(5)
            time.sleep(0.4)
    if frames:
        out = pd.concat(frames, ignore_index=True).drop_duplicates(["d", "symbol", "expiry"]).sort_values(["symbol", "expiry", "d"])
        store().parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(store(), index=False)
    state_file.write_text(json.dumps(state))
    log(f"bse lots: {len(state['done'])} files read, {len(state['none'])} not published, {errors} to retry")
