"""Paired industry-held-out comparisons for the broad-stage, three-day cross section."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score

from market import control_features as features
from market import diagnostics, dml, nuisance, samples
from market.inference import InsufficientData, linear

BASE = "原控制"
FULL = "全部扩展"
MEAN = "训练折均值"
RUNS = "控制项逐次"
SUMMARY = "控制项汇总"
CHOICES = "内层选模"
BALANCE = "平衡诊断"
OLS = "同样本OLS"
FOLDS = "行业折核验"
METRICS = ("收益RMSE", "收益R2", "Brier", "组别AUC", "估计值")
TUNED = (nuisance.SPARSE, nuisance.ADAPTIVE)


def designs(x: pd.DataFrame, extra: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Prespecify feature blocks and interactions before fitting either nuisance model."""
    if not x.index.equals(extra.index) or not x.index.is_unique:
        raise ValueError("控制变量行序或公司集合不一致")
    basic = features.TRADES + features.FINANCIALS
    all_controls = basic + features.MARKET + features.INNOVATION
    if not extra.columns.is_unique or set(extra) not in (set(basic), set(all_controls)):
        raise ValueError("补充项存在未声明的列或缺少规定的控制项")
    extra = extra[all_controls if len(extra.columns) == len(all_controls) else basic]
    frames = {
        BASE: x,
        "加两项财务": x.join(extra[features.FINANCIALS]),
        "加三项交易": x.join(extra[features.TRADES]),
        "加五项": x.join(extra[basic]),
    }
    if list(extra) == all_controls:
        frames["加市值、估值与换手率"] = x.join(extra[features.MARKET])
        frames["加研发与现金流"] = x.join(extra[features.INNOVATION])
    # No sample statistics or labels enter the transformations.
    expanded = x.join(extra)
    if samples.KEYWORD in x:
        expanded["词频对数"] = np.log1p(x[samples.KEYWORD])
    if set(samples.TRADING).issubset(x):
        expanded["收益与波动交互"] = x[samples.TRADING[0]] * x[samples.TRADING[1]]
    frames[FULL] = expanded
    return frames


@dataclass
class Study:
    designs: dict[str, pd.DataFrame]
    y: np.ndarray
    d: np.ndarray
    industries: np.ndarray

    @property
    def sizes(self):
        return {
            "样本量": len(self.y),
            "研发组": int((self.d == 0).sum()),
            "验证交付组": int(self.d.sum()),
            "行业数": len(np.unique(self.industries)),
        }


def prepare(sample: pd.DataFrame, extra: pd.DataFrame) -> Study:
    """Take the complete-case intersection once, including the baseline."""
    if not sample.index.equals(extra.index) or not sample.index.is_unique:
        raise ValueError("补充表和阶段样本不匹配")
    x = samples.covariates(sample, samples.PRIMARY)
    keep = np.isfinite(x).all(axis=1) & np.isfinite(extra).all(axis=1)
    if not keep.any():
        raise InsufficientData("控制项完整的共同样本为空")
    frame = sample.loc[keep]
    x = samples.covariates(frame, samples.PRIMARY)
    specs = designs(x, extra.loc[keep])
    y = frame[samples.MAIN].to_numpy(float)
    if not np.isfinite(y).all() or not np.isfinite(specs[FULL]).all().all():
        raise ValueError("三日 CAR 或扩展控制项不可用")
    if np.ptp(y) == 0:
        raise InsufficientData("三日 CAR 无变异，不能比较收益预测")
    if frame["行业参考"].fillna("").astype(str).str.strip().eq("").any():
        raise InsufficientData("共同样本有行业标识缺失")
    return Study(specs, y, samples.exposure(frame, samples.PRIMARY), frame["行业参考"].to_numpy())


def _balance(study, probability):
    """Compare all fits on the same baseline covariates. Do not reweight the PLR slope."""
    x = study.designs[BASE]
    weight = np.where(study.d == 1, 1 - probability, probability)
    raw, adjusted = [], []
    for level in (0, 1):
        mask = study.d == level
        raw.append(x.loc[mask].mean())
        adjusted.append(np.average(x.loc[mask], weights=weight[mask], axis=0))
    scale = x.std(ddof=1)
    first = (raw[1] - raw[0]).abs() / scale
    second = np.abs(adjusted[1] - adjusted[0]) / scale
    return [
        {"特征": key, "加权前绝对标准化差": first[key], "加权后绝对标准化差": second[key]}
        for key in x.columns
    ]


def _score(study, yh, ph, k):
    fit = dml.from_predictions(
        study.designs[BASE].to_numpy(float),
        study.y,
        study.d,
        yh,
        ph,
        True,
        k,
        clusters=study.industries,
    )
    row = {**fit.diagnostics, "组别AUC": roc_auc_score(study.d, ph), "限制": fit.warning}
    try:
        estimate = fit.estimate()
    except InsufficientData as error:
        return {**row, "限制": str(error)}, []
    return {**row, **estimate.record()}, _balance(study, ph)


def _paired_folds(study, cfg):
    folds = dml.folds(study.d, True, cfg, clusters=study.industries)
    for tr, te in folds:
        if np.intersect1d(study.industries[tr], study.industries[te]).size:
            raise ValueError("训练与验证行业重叠")
        if any(np.unique(study.d[idx]).size != 2 for idx in (tr, te)):
            raise InsufficientData("行业分折后训练或验证折缺少组别")
    return folds


def _fit_seed(study, cfg, split, runs, choices, balances, audits):
    tags = {"种子": cfg.seed, **study.sizes}
    for i, (tr, te) in enumerate(split, 1):
        audits.append(
            {
                "种子": cfg.seed,
                "折号": i,
                "训练公司": len(tr),
                "验证公司": len(te),
                "验证行业": len(np.unique(study.industries[te])),
                "交叉行业": len(np.intersect1d(study.industries[tr], study.industries[te])),
            }
        )
    mean = diagnostics.score(None, study.y, study.d, split, MEAN, cfg)
    runs.append({**tags, "方案": MEAN, "特征数": 0, "折数": len(split), **mean})

    def record(label, size, yh, ph):
        metrics, balance = _score(study, yh, ph, len(split))
        runs.append({**tags, "特征数": size, "方案": label, **metrics})
        balances.extend({"种子": cfg.seed, "方案": label, **r} for r in balance)

    for name, frame in study.designs.items():
        info = {**tags, "特征数": frame.shape[1]}
        x = frame.to_numpy(float)
        yh = dml.predict_oof(x, study.y, split, dml.RIDGE, False, cfg)
        ph = dml.predict_oof(x, study.d, split, dml.RIDGE, True, cfg)
        predictions = {name: (yh, ph)}
        if name in (BASE, FULL):
            try:
                tuned, records = nuisance.cross_fit(
                    frame, study.y, study.d, study.industries, split, cfg
                )
                choices.extend({"种子": cfg.seed, "控制项": name, **r} for r in records)
                predictions.update({f"{name} · {method}": pair for method, pair in tuned.items()})
            except (InsufficientData, ConvergenceWarning) as error:
                for method in TUNED:
                    runs.append({**info, "方案": f"{name} · {method}", "限制": str(error)})
        for label, (pred_y, pred_d) in predictions.items():
            record(label, frame.shape[1], pred_y, pred_d)
    try:
        pair, records = nuisance.cross_fit_blocks(
            study.designs, study.y, study.d, study.industries, split, cfg
        )
        choices.extend({"种子": cfg.seed, **r} for r in records)
        record(nuisance.BLOCKS, np.nan, *pair)
    except (InsufficientData, ConvergenceWarning) as error:
        runs.append({**tags, "方案": nuisance.BLOCKS, "特征数": np.nan, "限制": str(error)})


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Summarize split variation separately from each seed's cluster confidence interval."""
    baseline = runs.loc[runs["方案"].eq(BASE)].set_index("种子")
    rows = []
    for name, group in runs.groupby("方案", sort=False):
        frame = group.set_index("种子")
        row = {"方案": name, "特征数": frame["特征数"].iloc[0], "重复次数": len(frame)}
        for metric in METRICS:
            values = frame[metric].dropna()
            lo, med, hi = values.quantile([0.25, 0.5, 0.75])
            row.update({metric: med, metric + "下四分位": lo, metric + "上四分位": hi})
        for metric in ("收益RMSE", "Brier"):
            diff = (frame[metric] - baseline[metric]).dropna()
            row.update(
                {
                    metric + "配对次数": len(diff),
                    metric + "改善次数": int((diff < 0).sum()),
                    metric + "配对差中位数": diff.median(),
                }
            )
        row.update(
            {
                "估计次数": int(frame["估计值"].count()),
                "区间含零次数": int(((frame["下限"] <= 0) & (frame["上限"] >= 0)).sum()),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _unsupported(study, seed, reason):
    """Keep every planned comparison when a split fails. Never draw replacement folds."""
    info = {"种子": seed, **study.sizes, "限制": reason}
    yield {**info, "方案": MEAN, "特征数": 0}
    for name, frame in study.designs.items():
        row = {**info, "特征数": frame.shape[1]}
        yield {**row, "方案": name}
        if name in (BASE, FULL):
            for method in TUNED:
                yield {**row, "方案": f"{name} · {method}"}
    yield {**info, "方案": nuisance.BLOCKS, "特征数": np.nan}


def run(study: Study, settings: dml.Settings, repeats: int) -> dict[str, pd.DataFrame]:
    if repeats < 1 or settings.seed + repeats - 1 + settings.folds > np.iinfo(np.uint32).max:
        raise ValueError("重复次数或种子范围无效")
    runs, choices, balances, audits, ols = [], [], [], [], []
    for offset in range(repeats):
        cfg = replace(settings, seed=settings.seed + offset)
        try:
            split = _paired_folds(study, cfg)
        except InsufficientData as error:
            runs.extend(_unsupported(study, cfg.seed, str(error)))
            continue
        _fit_seed(study, cfg, split, runs, choices, balances, audits)
    frame = pd.DataFrame(runs)
    for column in (*METRICS, "下限", "上限", "p值"):
        if column not in frame:
            frame[column] = np.nan
    for name in (BASE, FULL):
        try:
            fit = linear(study.y, study.d, study.designs[name].to_numpy(), study.industries)
            row = {**fit.record(), "限制": ""}
        except InsufficientData as error:
            row = {"限制": str(error)}
        ols.append({"方案": name, **study.sizes, **row})
    balance = pd.DataFrame(balances)
    if not balance.empty:
        balance = balance.groupby(["方案", "特征"], sort=False, as_index=False).agg(
            加权前绝对标准化差=("加权前绝对标准化差", "first"),
            加权后中位数=("加权后绝对标准化差", "median"),
            有效次数=("种子", "count"),
        )
    return {
        SUMMARY: summarize(frame),
        OLS: pd.DataFrame(ols),
        RUNS: frame,
        CHOICES: pd.DataFrame(choices),
        FOLDS: pd.DataFrame(audits),
        BALANCE: balance,
    }
