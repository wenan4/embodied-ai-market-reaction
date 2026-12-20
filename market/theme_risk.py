"""Trailing theme exposures for the public ETF universe, always excluding the focal issuer."""

from pathlib import Path

import numpy as np
import pandas as pd

from market.events import CUTOFF
from market.risk_models import MIN_DAYS

MIN_WEIGHT_SHARE = 0.80


def read_weights(path: Path, membership: pd.Series) -> pd.DataFrame:
    """Map six-digit holdings back to the exchange-qualified roster without guessing codes."""
    links = pd.read_csv(path, encoding="utf-8-sig", dtype={"代码": str})
    codes = membership.index.str[:6]
    if not codes.is_unique or links[["代码", "基金主题", "权重百分比"]].isna().any().any():
        raise ValueError("持仓范围缺失或六位代码不唯一")
    if links.duplicated(["代码", "基金主题"]).any():
        raise ValueError("同一主题出现重复持仓")
    weights = pd.to_numeric(links["权重百分比"], errors="raise")
    if not np.isfinite(weights).all() or not weights.between(0.1, 100).all():
        raise ValueError("持仓权重超出公开清单适用范围")
    matrix = (
        links.assign(权重百分比=weights)
        .pivot(index="代码", columns="基金主题", values="权重百分比")
        .fillna(0)
    )
    if not matrix.index.sort_values().equals(codes.sort_values()):
        raise ValueError("持仓与 v2 公司集合不同")
    matrix = matrix.loc[codes].set_axis(membership.index)
    expected = membership.str.get_dummies(sep="、")
    if not matrix.gt(0).equals(expected.gt(0)):
        raise ValueError("主题持仓与 v2 清单不一致")
    return matrix


def peer_portfolios(returns: pd.DataFrame, weights: pd.DataFrame, codes: pd.Index):
    """Renormalize available weights by day, after subtracting the company's own position."""
    if not returns.columns.equals(weights.index) or not codes.isin(weights.index).all():
        raise ValueError("主题组合公司集合未对齐")
    w = weights.to_numpy(float)
    if not np.isfinite(w).all() or (w < 0).any() or (w > 0).sum(axis=0).min() < 2:
        raise ValueError("持仓权重或组合公司数量无效")
    r = returns.fillna(0).to_numpy(float)
    valid = returns.notna().to_numpy(float)
    aggregate = r @ w
    available = valid @ w
    total = w.sum(axis=0)
    for code in codes:
        i = weights.index.get_loc(code)
        numerator = aggregate - r[:, i, None] * w[i]
        denominator = available - valid[:, i, None] * w[i]
        # A thin basket cannot stand in for its theme. Do not fill missing stock returns.
        enough = denominator >= MIN_WEIGHT_SHARE * (total - w[i])
        daily = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=enough)
        yield code, daily


def exposures(returns, market, weights, codes, length):
    """For each theme separately, regress the firm's returns on an intercept, market and basket."""
    if (
        length not in MIN_DAYS
        or len(returns) < length
        or not returns.index.equals(market.index)
        or not market.index.is_monotonic_increasing
        or not market.index.is_unique
        or market.index[-1] != CUTOFF
        or not np.isfinite(market).all()
    ):
        raise ValueError("主题估计窗口与事前日历不一致")
    window = returns.tail(length)
    base = np.column_stack((np.ones(length), market.tail(length)))
    columns = ["主题系数_" + name for name in weights.columns]
    result = pd.DataFrame(np.nan, index=codes, columns=columns)
    for code, themes in peer_portfolios(window, weights, codes):
        y = window[code].to_numpy(float)
        # A day with too few constituents in one basket is still valid for other baskets.
        for name, portfolio in zip(columns, themes.T, strict=True):
            ok = np.isfinite(y) & np.isfinite(portfolio)
            if ok.sum() < MIN_DAYS[length]:
                continue
            x = np.column_stack((base[ok], portfolio[ok]))
            coefficients, _, rank, _ = np.linalg.lstsq(x, y[ok], rcond=None)
            if rank == x.shape[1]:
                result.at[code, name] = coefficients[-1]
    return result
