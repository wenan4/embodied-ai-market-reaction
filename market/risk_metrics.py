"""Aggregate predictive error, including concentration by pre-event volatility."""

import numpy as np
import pandas as pd

ERRORS = (
    "RMSE",
    "MAE",
    "绝对误差中位数",
    "超过4占比",
    "误差90分位",
    "最大20家平方误差份额",
    "收益R2",
)


def metrics(y, pred):
    """Report absolute errors in addition to the squared loss used by inner CV."""
    if y.ndim != 1 or not len(y) or pred.shape != y.shape or not np.isfinite([y, pred]).all():
        raise ValueError("折外预测形状或覆盖无效")
    err = np.abs(y - pred)
    loss = err @ err
    centered = y - y.mean()
    total = centered @ centered
    return {
        "RMSE": np.sqrt(loss / len(err)),
        "MAE": err.mean(),
        "绝对误差中位数": np.median(err),
        "超过4占比": np.mean(err > 4),
        "误差90分位": np.quantile(err, 0.9),
        "最大20家平方误差份额": np.sum(np.sort(err)[-20:] ** 2) / loss if loss else np.nan,
        "收益R2": 1 - loss / total if total else np.nan,
    }


def volatility_profile(volatility, errors_by_plan):
    """Aggregate only. Do not release firm errors or feed subgroup results back into training."""
    if len(volatility) < 3 or not errors_by_plan:
        return pd.DataFrame()
    if not np.isfinite(volatility).all():
        raise ValueError("事前波动率缺失")
    low, high = np.quantile(volatility, [1 / 3, 2 / 3])
    strata = {
        "全样本": np.ones(len(volatility), dtype=bool),
        "低波动": volatility <= low,
        "中波动": (volatility > low) & (volatility <= high),
        "高波动": volatility > high,
    }
    # If a boundary is tied too often, retain the overall numbers only.
    if min(mask.sum() for mask in strata.values()) < 10:
        strata = {"全样本": strata["全样本"]}
    rows = []
    for name, errors in errors_by_plan.items():
        absolute = np.abs(np.asarray(errors, dtype=float))
        if (
            absolute.ndim != 2
            or absolute.shape[1] != len(volatility)
            or not len(absolute)
            or not np.isfinite(absolute).all()
        ):
            raise ValueError("误差分层的公司或轮次覆盖不足")
        squares = absolute**2
        total = squares.sum(axis=1)
        for label, keep in strata.items():
            observed = absolute[:, keep]
            loss = squares[:, keep]
            exceed = observed > 4
            mass = np.divide(loss.sum(axis=1), total, out=np.zeros_like(total), where=total > 0)
            rows.append(
                {
                    "方案": name,
                    "分层": label,
                    "公司数": int(keep.sum()),
                    "有效轮数": len(errors),
                    "事前日波动率中位数": np.median(volatility[keep]),
                    "RMSE": np.median(np.sqrt(loss.mean(axis=1))),
                    "MAE": np.median(observed.mean(axis=1)),
                    "超过4占比": np.median(exceed.mean(axis=1)),
                    "每轮都超过4的公司数": int(exceed.all(axis=0).sum()),
                    "每轮都不超过4的公司数": int((~exceed).all(axis=0).sum()),
                    "平方误差份额": np.median(mass) if np.all(total > 0) else np.nan,
                }
            )
    return pd.DataFrame(rows)
