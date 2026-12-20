"""Separate same-outcome prediction tests from event-study benchmark sensitivity."""

from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import LeaveOneGroupOut

from market import controls, diagnostics, dml, nuisance, risk_models as risk, theme_risk
from market.inference import InsufficientData, linear
from market.risk_metrics import ERRORS, metrics, volatility_profile

LONG = "长期共同样本"
PEERS = "同行共同样本"
ENTIRE = "原完整样本"
RAW = "原三日CAR"
SECTOR = "相对同行"
CORE = "原特征"
LASSO = "原特征 Lasso"
ROBUST = "原特征 Huber"
BLEND = "四模型等权"
ANNUAL = "增加250日风险"
EQUAL = "250日主题等权"
WEIGHTED = "250日主题持仓加权"
HALF_YEAR = "120日主题持仓加权"
BLEND_PARTS = (LASSO, ROBUST, "增加120日风险", ANNUAL)
RUNS = "风险模型逐次"
SUMMARY = "误差与区间汇总"
OLS = "同样本OLS"
COVERAGE = "历史覆盖"
FOLDS = "行业折核验"
CHOICES = "训练折参数"
LEAVE_ONE = "逐行业留出"
PROFILE = "事前波动与误差"
CATCH = (InsufficientData, ConvergenceWarning)


@dataclass(frozen=True)
class Batch:
    name: str
    designs: dict[str, pd.DataFrame]
    targets: dict[str, pd.Series]
    d: np.ndarray
    industries: np.ndarray

    @property
    def info(self):
        return {
            "样本": self.name,
            "公司数": len(self.d),
            "行业数": len(np.unique(self.industries)),
            "研发组": int((self.d == 0).sum()),
            "验证交付组": int(self.d.sum()),
        }


def _align(name, study, features, alternatives, theme_columns=()):
    """Lock the intersection before splitting. Always include a same-company original CAR."""
    x = study.designs[controls.FULL]
    y = pd.Series(study.y, index=x.index)
    designs = {CORE: x}
    targets = {RAW: y, **alternatives}
    keep = pd.Series(True, index=x.index)
    for label, frame in features.items():
        expected = list(risk.LOADINGS)
        if label in (EQUAL, WEIGHTED, HALF_YEAR):
            expected.extend(theme_columns)
        if list(frame) != expected:
            raise ValueError("长期特征超出规定清单")
        if not frame.index.equals(x.index):
            raise ValueError("长期特征公司与主样本顺序不一致")
        designs[label] = x.join(frame)
    for data in (*designs.values(), *targets.values()):
        if not data.index.equals(x.index):
            raise ValueError("收益公司与主样本顺序不一致")
        valid = np.isfinite(data)
        keep &= valid.all(axis=1) if data.ndim == 2 else valid
    return Batch(
        name,
        {k: v.loc[keep] for k, v in designs.items()},
        {k: v.loc[keep] for k, v in targets.items()},
        study.d[keep],
        study.industries[keep],
    )


def comparisons(study, panel, peer_car, weights):
    """Fit normal returns in the past. Apply event shocks only to the alternative outcomes."""
    codes = study.designs[controls.FULL].index
    car = pd.Series(study.y, index=codes)
    features, alternatives, coverage = {}, {}, []
    for length, minimum in risk.MIN_DAYS.items():
        beta = risk.exposures(panel.stocks.loc[:, codes], panel.factors, length)
        features[f"增加{length}日风险"] = beta
        for name, series in risk.alternative_car(car, beta, panel).items():
            alternatives[f"{name} {length}日"] = series
        coverage.append(
            {
                "条件": f"{length}日估计期",
                "最低有效日": minimum,
                "起点": panel.factors.index[-length],
                "终点": panel.factors.index[-1],
                "可用公司": int(beta.notna().all(axis=1).sum()),
            }
        )
    for label, length, w in [
        (HALF_YEAR, 120, weights),
        (WEIGHTED, 250, weights),
        (EQUAL, 250, weights.gt(0).astype(float)),
    ]:
        loadings = theme_risk.exposures(panel.stocks, panel.factors[risk.MARKET], w, codes, length)
        features[label] = features[f"增加{length}日风险"].join(loadings)
        coverage.append({"条件": label, "可用公司": int(features[label].notna().all(axis=1).sum())})
    columns = ["主题系数_" + name for name in weights.columns]
    main = _align(LONG, study, features, alternatives, columns)
    peers = _align(PEERS, study, {}, {SECTOR: peer_car})
    coverage.extend(
        [
            {"条件": "原特征完整", "可用公司": len(codes)},
            {"条件": LONG, "可用公司": len(main.d)},
            {"条件": f"至少{risk.MIN_PEERS}家样本外同行", "可用公司": len(peers.d)},
        ]
    )
    batches = [main, peers]
    if len(main.d) != len(codes):
        batches.append(_align(ENTIRE, study, {}, {}))
    return batches, pd.DataFrame(coverage)


def _record(batch, design, target, label, yhat, tags, propensity=None):
    """Huber and the blend are prediction-only, never substituted into the PLR score."""
    y = batch.targets[target].to_numpy(float)
    row = {
        **tags,
        "目标": target,
        "方案": label,
        "特征数": batch.designs[design].shape[1],
        "用途": "阶段差" if propensity is not None else "仅预测",
        "限制": "",
    }
    if isinstance(yhat, str):
        return {**row, "限制": yhat}
    row.update(metrics(y, yhat))
    if propensity is not None:
        if isinstance(propensity, str):
            return {**row, "限制": propensity}
        fit = dml.from_predictions(
            batch.designs[design].to_numpy(),
            y,
            batch.d,
            yhat,
            propensity,
            True,
            tags["折数"],
            clusters=batch.industries,
        )
        row.update(
            {
                key: value
                for key, value in fit.diagnostics.items()
                if key not in ("收益RMSE", "收益R2")
            }
        )
        try:
            row.update(fit.estimate().record())
        except InsufficientData as exc:
            row["限制"] = str(exc)
    return row


def _plans(batch):
    # Two independent axes. Each row varies the feature set OR the return benchmark.
    yield CORE, RAW, LASSO
    if batch.name != PEERS:
        yield CORE, RAW, ROBUST
    for label in batch.designs:
        if label != CORE:
            yield label, RAW, label
    for outcome in batch.targets:
        if outcome != RAW:
            yield CORE, outcome, outcome


def _seed(batch, cfg, audit, choices, errors):
    tags = {**batch.info, "种子": cfg.seed}
    try:
        outer = dml.folds(batch.d, True, cfg, clusters=batch.industries)
        if any(np.unique(batch.d[i]).size != 2 for pair in outer for i in pair):
            raise InsufficientData("外层训练或验证行业缺组")
        nested = list(nuisance.nested_splits(batch.d, batch.industries, outer, cfg))
    except InsufficientData as exc:
        for x, y, label in _plans(batch):
            yield _record(batch, x, y, label, str(exc), tags, None if label == ROBUST else str(exc))
        if batch.name == LONG:
            yield _record(batch, CORE, RAW, BLEND, str(exc), tags)
        return
    tags["折数"] = len(outer)
    for fold, tr, te, inner in nested:
        audit.append(
            {
                **tags,
                "折号": fold,
                "验证公司": len(te),
                "验证行业": len(np.unique(batch.industries[te])),
                "交叉行业": len(np.intersect1d(batch.industries[tr], batch.industries[te])),
                "内层交叉行业": sum(
                    len(np.intersect1d(batch.industries[tr[a]], batch.industries[tr[b]]))
                    for a, b in inner
                ),
            }
        )

    def fit(design, target, task, **kwargs):
        try:
            predictions, records = nuisance.fit_grid(
                batch.designs[design], target, nested, cfg, **kwargs
            )
        except CATCH as exc:
            return str(exc)
        choices.extend({**tags, "控制项": design, "任务": task, **r} for r in records)
        return predictions

    probabilities = {name: fit(name, batch.d, "组别", binary=True) for name in batch.designs}
    means = {
        name: metrics(t.to_numpy(), diagnostics.training_means(t.to_numpy(), outer))["RMSE"]
        for name, t in batch.targets.items()
    }
    original = {}
    for x, y, label in _plans(batch):
        observed = batch.targets[y].to_numpy(float)
        family = nuisance.HUBER if label == ROBUST else "L1"
        predicted = fit(x, observed, y, family=family)
        if (
            batch.name == LONG
            and label in (LASSO, ANNUAL, EQUAL)
            and isinstance(predicted, np.ndarray)
        ):
            errors[label].append(observed - predicted)
        if label in BLEND_PARTS:
            original[label] = predicted
        p = None if label == ROBUST else probabilities[x]
        row = _record(batch, x, y, label, predicted, tags, p)
        row["同目标均值RMSE"] = means[y]
        yield row
    if batch.name == LONG:
        valid = all(isinstance(original.get(k), np.ndarray) for k in BLEND_PARTS)
        combined = (
            np.mean([original[k] for k in BLEND_PARTS], axis=0) if valid else "组成预测不完整"
        )
        row = _record(batch, CORE, RAW, BLEND, combined, tags)
        row["特征数"] = np.nan
        row["同目标均值RMSE"] = means[RAW]
        yield row


def leave_one_industry(batch, settings):
    """Each industry is the sole test group once. No stage estimate from singleton folds."""
    y = batch.targets[RAW].to_numpy()
    groups = batch.industries
    try:
        # Retain the existing sample and support thresholds for this additional comparison.
        dml.folds(batch.d, True, settings, clusters=groups)
        split = LeaveOneGroupOut().split(y, groups=groups)
        nested = list(nuisance.nested_splits(batch.d, groups, split, settings))
    except InsufficientData as exc:
        return pd.DataFrame([{**batch.info, "限制": str(exc)}])

    rows, baseline = [], None
    for name, features in batch.designs.items():
        label = LASSO if name == CORE else name
        row = {**batch.info, "方案": label, "折数": len(nested), "限制": ""}
        try:
            pred, _ = nuisance.fit_grid(features, y, nested, settings)
            row.update(metrics(y, pred))
            loss = (y - pred) ** 2
            if name == CORE:
                baseline = loss
            elif baseline is not None:
                delta = loss - baseline
                sector = pd.Series(delta).groupby(groups).sum()
                row["误差下降公司数"] = int((delta < 0).sum())
                row["平方误差下降行业数"] = int((sector < 0).sum())
                row["汇总时去掉任一行业后平方误差仍下降"] = bool((sector.sum() - sector < 0).all())
        except CATCH as exc:
            row["限制"] = str(exc)
        rows.append(row)
    return pd.DataFrame(rows)


def _ols(batch):
    for design, target, label in _plans(batch):
        if label == ROBUST:
            continue
        obs = batch.targets[target].to_numpy()
        info = {**batch.info, "目标": target, "控制项": design}
        try:
            if not len(batch.d) or len(np.unique(batch.d)) < 2:
                raise InsufficientData("共同样本为空或缺少业务组别")
            info["研发组均值"] = obs[batch.d == 0].mean()
            info["验证交付组均值"] = obs[batch.d == 1].mean()
            info["未调整差"] = info["验证交付组均值"] - info["研发组均值"]
            estimate = linear(
                obs,
                batch.d,
                batch.designs[design].to_numpy(),
                batch.industries,
            )
            yield {**info, **estimate.record(), "限制": ""}
        except InsufficientData as exc:
            yield {**info, "限制": str(exc)}


def summarize(frame):
    """Pair within cohort and seed. Never award a win for changing the response variable."""
    rows = []
    for _, batch in frame.groupby("样本", sort=False):
        base = batch.loc[batch.方案.eq(LASSO)].set_index("种子")
        for _, part in batch.groupby("方案", sort=False):
            item = part.iloc[0]
            row = item[["样本", "公司数", "行业数", "目标", "用途", "方案", "特征数"]].to_dict()
            for metric in (*ERRORS, "同目标均值RMSE", "Brier", "估计值"):
                values = part[metric].dropna()
                row[metric] = values.median() if len(values) else np.nan
            row["预测次数"] = part.RMSE.count()
            row["估计次数"] = part.估计值.count()
            row["区间含零次数"] = ((part.下限 <= 0) & (part.上限 >= 0)).sum()
            if item.目标 == RAW:
                fit = part.set_index("种子")
                for metric in ("RMSE", "MAE", "超过4占比"):
                    delta = (fit[metric] - base[metric]).dropna()
                    row[metric + "配对次数"] = len(delta)
                    row[metric + "改善次数"] = (delta < 0).sum()
                    row[metric + "配对差中位数"] = delta.median() if len(delta) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def run(study, panel, peer_car, weights, settings, repeats):
    extra_seeds = max(settings.folds + repeats - 1, len(np.unique(study.industries)))
    if repeats < 1 or settings.seed + extra_seeds > np.iinfo(np.uint32).max:
        raise ValueError("种子范围或重复次数无效")
    batches, coverage = comparisons(study, panel, peer_car, weights)
    rows, audit, ols, choices = [], [], [], []
    errors = defaultdict(list)
    codes = batches[0].designs[CORE].index
    volatility = panel.stocks.loc[:, codes].tail(250).std(ddof=1).to_numpy()
    for batch in batches:
        ols.extend(_ols(batch))
        for offset in range(repeats):
            cfg = replace(settings, seed=settings.seed + offset)
            rows.extend(_seed(batch, cfg, audit, choices, errors))
    frame = pd.DataFrame(rows)
    for col in (*ERRORS, "估计值", "下限", "上限", "p值", "同目标均值RMSE", "Brier"):
        if col not in frame:
            frame[col] = np.nan
    return {
        SUMMARY: summarize(frame),
        LEAVE_ONE: leave_one_industry(batches[0], settings),
        PROFILE: volatility_profile(volatility, errors),
        OLS: pd.DataFrame(ols),
        RUNS: frame,
        COVERAGE: coverage,
        FOLDS: pd.DataFrame(audit),
        CHOICES: pd.DataFrame(choices),
    }
