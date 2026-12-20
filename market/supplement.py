"""Opt-in collection of point-in-time controls using only the public v2 roster."""

from datetime import date
from pathlib import Path
from time import sleep

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from corpus import ROOT
from market.contract import keyed
from market.events import CUTOFF
from market.snapshot import load_json, save_json

QUARTER = "2026-09-30"
VALUATION = "RPT_VALUEANALYSIS_DET"
INCOME = "RPT_F10_FINANCE_GINCOME"
CASHFLOW = "RPT_F10_FINANCE_GCASHFLOW"
VOLUME = "SINA_DAILY"
CENTRE = "https://datacenter-web.eastmoney.com/api/data/v1/get"
DAILY = (
    "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
)
FINANCIAL_DATES = "SECURITY_CODE,REPORT_DATE,NOTICE_DATE,UPDATE_DATE,"
COLUMNS = {
    VALUATION: (
        "SECURITY_CODE,TRADE_DATE,CLOSE_PRICE,TOTAL_MARKET_CAP,NOTLIMITED_MARKETCAP_A,"
        "TOTAL_SHARES,FREE_SHARES_A,PE_TTM,PB_MRQ"
    ),
    INCOME: FINANCIAL_DATES + "TOTAL_OPERATE_INCOME,RESEARCH_EXPENSE",
    CASHFLOW: FINANCIAL_DATES + "NETCASH_OPERATE",
}


def request_rows(session, name: str, codes: list[str]) -> dict:
    date_key, period = ("TRADE_DATE", CUTOFF) if name == VALUATION else ("REPORT_DATE", QUARTER)
    names = ",".join(f'"{code}"' for code in codes)
    params = {
        "reportName": name,
        "columns": COLUMNS[name],
        "pageSize": 100,
        "pageNumber": 1,
        "source": "WEB",
        "client": "WEB",
        "filter": f"({date_key}='{period}')(SECURITY_CODE in ({names}))",
    }
    response = session.get(CENTRE, params=params, timeout=20)
    response.raise_for_status()
    payload = response.json()
    result = payload.get("result") if isinstance(payload, dict) else None
    if (
        not isinstance(result, dict)
        or not payload.get("success")
        or not isinstance(result.get("data"), list)
        or result.get("count") != len(result["data"])
    ):
        raise ValueError(f"{name} 返回不完整，请核对数据源和页数")
    rows = {}
    for row in result["data"]:
        code = row["SECURITY_CODE"]
        if code not in codes or code in rows or row[date_key][:10] != period:
            raise ValueError(f"{name} 的代码、唯一性或日期错误")
        rows[code] = {field: row[field] for field in COLUMNS[name].split(",")}
    return rows


def daily_row(session, ticker: str) -> dict:
    """Take only the unadjusted close and shares traded on the specified trading day."""
    code, exchange = ticker.split(".")
    length = max(80, (date.today() - date.fromisoformat(CUTOFF)).days + 5)
    params = {"symbol": exchange.lower() + code, "scale": 240, "ma": "no", "datalen": length}
    response = session.get(DAILY, params=params, timeout=20)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, list):
        raise ValueError("日线接口返回格式异常")
    match = [row for row in data if row["day"] == CUTOFF]
    if len(match) > 1:
        raise ValueError("同一交易日返回重复记录")
    if not match:
        return {}
    return {"SECURITY_CODE": code, **{k: match[0][k] for k in ("day", "close", "volume")}}


def _checkpoint(path: Path, rows: dict) -> None:
    """Leave the last successful batch intact if serialization is interrupted."""
    staging = path.with_suffix(".json.part")
    save_json(staging, rows)
    staging.replace(path)


def collect(folder: Path) -> None:
    """Save each batch before the next request. Resume without overwriting observed values."""
    tickers = keyed(ROOT / "sample/companies_v2.csv").index
    codes = list(tickers.str[:6])
    folder.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
        session.mount("https://", HTTPAdapter(max_retries=retry))
        for name in COLUMNS:
            path = folder / f"{name}.json"
            rows = load_json(path) if path.is_file() else {}
            missing = [c for c in codes if c not in rows]
            for i in range(0, len(missing), 60):
                rows.update(request_rows(session, name, missing[i : i + 60]))
                _checkpoint(path, rows)
                sleep(0.6)
            print(name, len(rows), flush=True)

        path = folder / f"{VOLUME}.json"
        rows = load_json(path) if path.is_file() else {}
        for ticker in tickers:
            code = ticker[:6]
            if code in rows:
                continue
            row = daily_row(session, ticker)
            if row:
                rows[code] = row
                _checkpoint(path, rows)
                if len(rows) % 100 == 0:
                    print(VOLUME, len(rows), flush=True)
            sleep(0.6)
        if not path.exists():
            _checkpoint(path, rows)
        print(VOLUME, len(rows), flush=True)
