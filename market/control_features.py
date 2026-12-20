"""Pre-event covariates for the paired controls experiment. Never read stage or returns here."""

from datetime import date
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from market.events import CUTOFF, PRE, read_prices
from market.snapshot import load_json
from market.supplement import CASHFLOW, COLUMNS, INCOME, QUARTER, VALUATION, VOLUME

TRADES = ["市场Beta20", "近5日收益", "相对成交量对数"]
FINANCIALS = ["营收资产比对数", "归母利润营收比asinh"]
MARKET = ["总市值对数", "流通A股占比", "市净率对数", "盈利市值比", "换手率对数"]
INNOVATION = ["研发费用率", "经营现金流资产比"]


def source_digest(snapshot: Path, codes: pd.Index, supplement: Path | None) -> str:
    """Pin raw inputs used beyond the existing market audit without listing private tickers."""
    files = [snapshot / name for name in ("balance.json", "profit.json")]
    files.extend(snapshot / "行情" / f"{code}.csv" for code in ["000300", *codes.str[:6]])
    if supplement is not None:
        files.extend(supplement / f"{name}.json" for name in (*COLUMNS, VOLUME))
    digest = sha256()
    for path in files:
        digest.update(path.name.encode("utf-8"))
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def trading_controls(prices: pd.DataFrame, benchmark: pd.Series) -> list[float]:
    """The raw volume scale cancels in a within-stock ratio. It is not turnover."""
    window = prices.reindex(PRE)
    close = window["close"]
    volume = window["volume"].iloc[1:]
    if not window["field"].eq("qfqday").all() or not close.gt(0).all() or not volume.gt(0).all():
        raise ValueError("事前日线复权标志、收盘价或成交量异常")
    returns = close.pct_change(fill_method=None).iloc[1:]
    beta = returns.cov(benchmark) / benchmark.var()
    recent = (close.iloc[-1] / close.iloc[-6] - 1) * 100
    ratio = np.log(volume.iloc[-5:].mean() / volume.iloc[:-5].mean())
    return [beta, recent, ratio]


def available(row: dict) -> bool:
    if row["REPORT_DATE"][:10] != QUARTER:
        raise ValueError("补充财务表报告期错误")
    for key in ("NOTICE_DATE", "UPDATE_DATE"):
        stamp = row.get(key)
        if not stamp or not (
            date.fromisoformat(QUARTER)
            <= date.fromisoformat(stamp[:10])
            <= date.fromisoformat(CUTOFF)
        ):
            return False
    return True


def market_controls(quote: dict, daily: dict, local_volume: float) -> list[float]:
    """Use unadjusted same-day quotes, shares outstanding and traded shares in the same units."""
    if quote["TRADE_DATE"][:10] != CUTOFF or daily["day"] != CUTOFF:
        raise ValueError("估值或换手日期错误")
    price, shares, free = quote["CLOSE_PRICE"], quote["TOTAL_SHARES"], quote["FREE_SHARES_A"]
    cap, float_cap = quote["TOTAL_MARKET_CAP"], quote["NOTLIMITED_MARKETCAP_A"]
    if not (0 < free <= shares and price > 0 and float(daily["volume"]) > 0):
        raise ValueError("补充行情价格、股本或成交股数异常")
    # Tencent series can be in shares or lots. Compute turnover only from the share feed.
    if not any(
        np.isclose(float(daily["volume"]), local_volume * unit, rtol=0.001) for unit in (1, 100)
    ):
        raise ValueError("成交股数无法与原行情核对")
    if not np.allclose(
        [price * shares, price * free, price],
        [cap, float_cap, float(daily["close"])],
        rtol=1e-6,
        atol=1e-5,
    ):
        raise ValueError("未复权收盘价、股本与市值交叉核对失败")
    pb, pe = quote["PB_MRQ"], quote["PE_TTM"]
    return [
        np.log(cap),
        free / shares,
        np.log(pb) if pb and pb > 0 else np.nan,
        1 / pe if pe else np.nan,
        np.log1p(100 * float(daily["volume"]) / free),
    ]


def extra_controls(
    tables: dict, code: str, sales: float, assets: float, local_volume: float
) -> tuple[list, str]:
    if any(code not in rows for rows in tables.values()):
        return [np.nan] * (len(MARKET) + len(INNOVATION)), "补充记录缺失"
    if any(rows[code]["SECURITY_CODE"] != code for rows in tables.values()):
        raise ValueError("补充数据主体与代码不符")
    income, cash = tables[INCOME][code], tables[CASHFLOW][code]
    if not available(income) or not available(cash):
        return [np.nan] * (len(MARKET) + len(INNOVATION)), "补充财报逾期或日期缺失"
    if not np.isclose(income["TOTAL_OPERATE_INCOME"], sales, atol=0.01, rtol=1e-8):
        raise ValueError("补充利润表与原三季报收入不符")
    values = market_controls(tables[VALUATION][code], tables[VOLUME][code], local_volume)
    rd, net = income.get("RESEARCH_EXPENSE"), cash.get("NETCASH_OPERATE")
    values.extend(
        [rd / sales if rd is not None else np.nan, net / assets if net is not None else np.nan]
    )
    return values, "" if np.isfinite(values).all() else "估值或财报指标缺失"


def build(snapshot: Path, codes: pd.Index, supplement: Path | None) -> tuple[pd.DataFrame, dict]:
    """The caller passes only already-audited, eligible companies and locks the intersection."""
    index, _ = read_prices(snapshot / "行情/000300.csv")
    benchmark = index.loc[PRE].pct_change(fill_method=None).iloc[1:]
    if not np.isfinite(benchmark).all() or benchmark.var() <= 0:
        raise ValueError("事前市场收益缺失或没有变异")
    balance, profit = (load_json(snapshot / f"{name}.json") for name in ("balance", "profit"))
    tables = {}
    if supplement is not None:
        tables = {k: load_json(supplement / f"{k}.json") for k in (*COLUMNS, VOLUME)}
    columns = TRADES + FINANCIALS + (MARKET + INNOVATION if tables else [])
    rows, reasons = [], {}
    for ticker in codes:
        code = ticker[:6]
        b, p = balance[code], profit[code]
        assets, sales, net = b["TOTAL_ASSETS"], p["TOTAL_OPERATE_INCOME"], p["PARENT_NETPROFIT"]
        if not (assets and assets > 0 and sales and sales > 0 and net is not None):
            reasons["基础财务比率不可用"] = reasons.get("基础财务比率不可用", 0) + 1
            rows.append([np.nan] * len(columns))
            continue
        prices = pd.read_csv(snapshot / f"行情/{code}.csv", index_col="date")
        values = trading_controls(prices, benchmark)
        values.extend([np.log(sales / assets), np.arcsinh(net / sales)])
        if tables:
            extra, reason = extra_controls(
                tables, code, sales, assets, prices.loc[CUTOFF, "volume"]
            )
            values.extend(extra)
            if reason:
                reasons[reason] = reasons.get(reason, 0) + 1
        rows.append(values)
    return pd.DataFrame(rows, index=codes, columns=columns, dtype=float), reasons
