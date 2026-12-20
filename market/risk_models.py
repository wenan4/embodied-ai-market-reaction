"""Estimate each firm's pre-event exposures, keeping realized factor shocks out of X."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from market.events import BASE, CUTOFF, PRE, WINDOWS, read_prices
from market.price_history import END, MARKET, ROBOT, read_history
from market.samples import MAIN

MIN_DAYS = {120: 100, 250: 200}
MIN_PEERS = 3
LOADINGS = [
    "单因子截距",
    "单因子市场系数",
    "双因子截距",
    "双因子市场系数",
    "机器人超额系数",
    "特异波动率",
    "下行波动率",
    "双因子拟合优度",
]


@dataclass(frozen=True)
class Panel:
    # Daily returns and event sums are in percentage points.
    stocks: pd.DataFrame
    factors: pd.DataFrame
    event_market: float
    event_spread: float
    overlap_max: float = 0.0
    overlap_median: float = 0.0


def digest(folder: Path, codes: pd.Index) -> str:
    result = sha256()
    for code in (MARKET, ROBOT, *codes):
        result.update(code.encode("utf8"))
        path = folder if code in (MARKET, ROBOT) else folder / "returns"
        result.update(sha256((path / f"{code}.json").read_bytes()).digest())
    return result.hexdigest()


def _history(folder, code):
    return pd.Series(read_history(folder, code), dtype=float).sort_index()


def overlap_error(rates: pd.Series, old: Path) -> np.ndarray:
    """Use only the pre-event window to compare published returns and adjusted prices."""
    short, field = read_prices(old)
    reference = short.loc[PRE].pct_change(fill_method=None).iloc[1:] * 100
    delta = (rates.reindex(reference.index) - reference).abs().to_numpy()
    # Providers use different adjustment and rounding conventions. Check percentage points.
    if (
        field != "qfqday"
        or not np.isfinite(delta).all()
        or np.median(delta) > 0.1
        or delta.max() > 1
    ):
        raise ValueError("事前涨跌幅与原快照的复权收益不一致，请复核行情版本")
    return delta


def load_panel(folder: Path, snapshot: Path, universe: pd.Index, cohort: pd.Index) -> Panel:
    if (
        not universe.is_unique
        or not cohort.is_unique
        or not len(cohort)
        or not cohort.isin(universe).all()
    ):
        raise ValueError("长期行情样本与公司清单不匹配")
    market, robot = (_history(folder, c) for c in (MARKET, ROBOT))
    if not market.index.equals(robot.index) or market.isna().any() or robot.isna().any():
        raise ValueError("两条指数的交易日不同或存在空值")
    dates = market.index
    if not dates[dates >= BASE].equals(pd.Index([BASE, *WINDOWS[MAIN]])) or CUTOFF not in dates:
        raise ValueError("指数交易日与研究窗口不一致")
    keep = dates[dates <= CUTOFF]
    if len(keep) <= max(MIN_DAYS):
        raise ValueError("共同指数历史不足 250 个收益日")
    quotes = snapshot / "行情"
    index_close, _ = read_prices(quotes / "000300.csv")
    overlap = index_close.index[index_close.index <= END]
    if not np.allclose(market.reindex(overlap), index_close.loc[overlap], rtol=0, atol=1e-6):
        raise ValueError("沪深 300 指数与原始快照不一致")
    stocks, errors = {}, []
    for code in universe:
        series = _history(folder / "returns", code)
        if not series.index.isin(dates).all():
            raise ValueError("个股含基准交易日历外的记录")
        daily = series.reindex(keep)
        if code in cohort:
            errors.append(overlap_error(daily, quotes / f"{code[:6]}.csv"))
        # Skip the first reported return and the first day back after a missing session.
        stocks[code] = daily.where(daily.shift(1).notna())
    rates = pd.DataFrame(stocks).iloc[1:]
    index = pd.DataFrame({MARKET: market, ROBOT: robot}).pct_change(fill_method=None) * 100
    index[ROBOT] -= index[MARKET]
    event = index.loc[WINDOWS[MAIN]].sum(skipna=False)
    return Panel(
        rates,
        index.loc[rates.index],
        float(event[MARKET]),
        float(event[ROBOT]),
        float(np.max(errors)),
        float(np.median(errors)),
    )


def exposures(stocks: pd.DataFrame, factors: pd.DataFrame, length: int) -> pd.DataFrame:
    """Two OLS time-series models with intercepts. A short or singular series stays missing."""
    if (
        not stocks.index.equals(factors.index)
        or not stocks.index.is_monotonic_increasing
        or not stocks.index.is_unique
    ):
        raise ValueError("历史交易日未按时间一对一对齐")
    if len(stocks) < length or stocks.index[-1] != CUTOFF or not stocks.columns.is_unique:
        raise ValueError("事前估计窗口或公司集合无效")
    x = factors.loc[:, [MARKET, ROBOT]].tail(length).to_numpy(float)
    if not np.isfinite(x).all():
        raise ValueError("事前因子缺失")
    design = np.column_stack((np.ones(length), x))
    out = pd.DataFrame(np.nan, index=stocks.columns, columns=LOADINGS)
    for code, series in stocks.tail(length).items():
        ok = np.isfinite(series.to_numpy())
        z = design[ok]
        y = series.to_numpy(float)[ok]
        if len(y) < MIN_DAYS[length] or np.var(y) <= 1e-12 or np.linalg.matrix_rank(z) < 3:
            continue
        single = np.linalg.lstsq(z[:, :2], y, rcond=None)[0]
        both = np.linalg.lstsq(z, y, rcond=None)[0]
        residual = y - z @ both
        sse = residual @ residual
        sigma = np.sqrt(sse / (len(y) - 3))
        downside = np.sqrt(np.mean(np.minimum(y, 0) ** 2))
        r2 = 1 - sse / np.sum((y - y.mean()) ** 2)
        out.loc[code] = [*single, *both, sigma, downside, r2]
    return out


def alternative_car(base: pd.Series, loadings: pd.DataFrame, panel: Panel) -> dict[str, pd.Series]:
    """Subtract fitted normal returns only from Y, never from a prediction error."""
    if not base.index.equals(loadings.index):
        raise ValueError("阶段样本和因子系数未对齐")
    market, spread = panel.event_market, panel.event_spread
    raw = base + market
    n = len(WINDOWS[MAIN])
    return {
        "市场模型": raw - n * loadings["单因子截距"] - market * loadings["单因子市场系数"],
        "市场与机器人": raw
        - n * loadings["双因子截距"]
        - market * loadings["双因子市场系数"]
        - spread * loadings["机器人超额系数"],
    }


def industry_car(companies: pd.DataFrame, cohort: pd.Index) -> pd.Series:
    """No company in the comparison cohort supplies a peer return for anyone else."""
    if not companies.index.is_unique or not cohort.is_unique:
        raise ValueError("行业对照含重复公司")
    peers = companies.loc[companies["主表可用"] & ~companies.index.isin(cohort)]
    groups = peers.groupby("行业参考")[MAIN]
    benchmark = groups.mean().where(groups.count() >= MIN_PEERS)
    target = companies.loc[cohort]
    return target[MAIN] - target["行业参考"].map(benchmark)
