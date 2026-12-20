"""Capture two public indices and one consistent stock-return source for the v2 roster."""

from datetime import date
from math import isfinite
from pathlib import Path
from time import sleep

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from corpus import ROOT
from market.contract import keyed
from market.events import WINDOWS
from market.samples import MAIN
from market.snapshot import load_json, save_json
from market.supplement import CENTRE, VALUATION

MARKET = "000300"
ROBOT = "H30590"
START = "2025-08-01"
END = str(WINDOWS[MAIN][-1])
CSI = "https://www.csindex.com.cn/csindex-home/perf/index-perf"


def _series(code, field, rows):
    """Store only dates and one field. Reject duplicate dates before caching."""
    values = {}
    for stamp, value in rows:
        if (
            date.fromisoformat(stamp).isoformat() != stamp
            or not START <= stamp <= END
            or stamp in values
        ):
            raise ValueError("历史行情日期越界或重复")
        number = float(value) if value is not None else None
        floor = 0 if field == "csindex" else -100
        if number is not None and (not isfinite(number) or number <= floor):
            raise ValueError("长期指数点位或涨跌幅异常")
        if number is None and field == "csindex":
            raise ValueError("指数点位缺失")
        values[stamp] = number
    if not any(v is not None for v in values.values()):
        raise ValueError("历史行情为空")
    return {
        "code": code,
        "field": field,
        "start": START,
        "end": END,
        "close" if field == "csindex" else "returns": values,
    }


def read_history(folder: Path, code: str):
    """Apply the download checks to cached data as well. Never mix return sources."""
    raw = load_json(folder / f"{code}.json")
    field = "csindex" if code in (MARKET, ROBOT) else "CHANGE_RATE"
    key = "close" if field == "csindex" else "returns"
    identifiers = ("code", "field", "start", "end")
    if (
        not isinstance(raw, dict)
        or tuple(raw.get(name) for name in identifiers) != (code, field, START, END)
        or not isinstance(raw.get(key), dict)
    ):
        raise ValueError("长期行情主体、时间范围或字段不符")
    return _series(code, field, raw[key].items())[key]


def index_history(session, code: str):
    params = {
        "indexCode": code,
        "startDate": START.replace("-", ""),
        "endDate": END.replace("-", ""),
    }
    res = session.get(CSI, params=params, timeout=25)
    res.raise_for_status()
    raw = res.json()
    data = raw.get("data") if isinstance(raw, dict) else None
    if (
        not isinstance(data, list)
        or not data
        or not raw.get("success")
        or any(not isinstance(r, dict) or r.get("indexCode") != code for r in data)
    ):
        raise ValueError("中证指数代码或响应无效")

    def prices():
        for row in data:
            stamp = str(row["tradeDate"])
            yield f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:]}", row["close"]

    return _series(code, "csindex", prices())


def stock_history(session, ticker: str):
    """Use the provider's daily percentage change, never percentage changes of raw closes."""
    params = {
        "reportName": VALUATION,
        "columns": "SECUCODE,CHANGE_RATE,TRADE_DATE",
        "pageSize": 500,
        "pageNumber": 1,
        "source": "WEB",
        "client": "WEB",
        "filter": f"(TRADE_DATE>='{START}')(TRADE_DATE<='{END}')(SECURITY_CODE=\"{ticker[:6]}\")",
    }
    res = session.get(CENTRE, params=params, timeout=25)
    res.raise_for_status()
    payload = res.json()
    result = payload.get("result") if isinstance(payload, dict) else None
    if (
        not isinstance(result, dict)
        or not payload.get("success")
        or not isinstance(result.get("data"), list)
        or result.get("count") != len(result["data"])
    ):
        raise ValueError("历史涨跌幅响应或分页不完整")
    data = result["data"]
    if any(not isinstance(row, dict) or row.get("SECUCODE") != ticker for row in data):
        raise ValueError("长期涨跌幅证券代码不符")
    return _series(ticker, "CHANGE_RATE", ((r["TRADE_DATE"][:10], r["CHANGE_RATE"]) for r in data))


def _capture(session, folder, code):
    file = folder / f"{code}.json"
    if file.exists():
        read_history(folder, code)
        return
    data = index_history(session, code) if code in (MARKET, ROBOT) else stock_history(session, code)
    temp = file.with_suffix(".json.part")
    save_json(temp, data)
    temp.replace(file)
    sleep(0.6)


def collect(folder: Path):
    """Each response is checkpointed. Rerunning only fetches missing public tickers."""
    returns = folder / "returns"
    returns.mkdir(exist_ok=True, parents=True)
    tickers = keyed(ROOT / "sample/companies_v2.csv").index
    with requests.Session() as session:
        retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
        session.mount("https://", HTTPAdapter(max_retries=retry))
        for code in (MARKET, ROBOT):
            _capture(session, folder, code)
        for number, code in enumerate(tickers, 1):
            try:
                _capture(session, returns, code)
            except (
                requests.RequestException,
                ValueError,
                KeyError,
                TypeError,
                IndexError,
            ) as error:
                raise ValueError(
                    f"第 {number} 份历史行情未能获取。已保留缓存，核查数据源后可重试"
                ) from error
            if number % 100 == 0 or number == len(tickers):
                print(f"历史行情已核对 {number}/{len(tickers)}", flush=True)
