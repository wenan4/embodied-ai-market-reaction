"""Prespecified comparisons. This layer knows nothing about files or rendering."""

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from market import dml, relevance
from market.contract import RELEVANCE
from market.heterogeneity import forest_groups
from market.inference import InsufficientData, linear
from market.robustness import interaction_slopes, leave_one_out
from market.samples import (
    CONTINUOUS,
    DELIVERY,
    DIRECT,
    DYNAMIC,
    GROUPS,
    MAIN,
    PRIMARY,
    PROJECT_DELIVERY,
    SEMANTIC,
    covariates,
    eligible,
    exposure,
)


@dataclass
class Results:
    groups: list[dict] = field(default_factory=list)
    omissions: list[dict] = field(default_factory=list)
    interactions: list[dict] = field(default_factory=list)
    models: list[dict] = field(default_factory=list)
    diagnostics: list[dict] = field(default_factory=list)
    support: list[dict] = field(default_factory=list)
    heterogeneity: list[dict] = field(default_factory=list)
    scope_counts: list[dict] = field(default_factory=list)
    scope_contrasts: list[dict] = field(default_factory=list)
    limits: list[dict] = field(default_factory=list)
    path: pd.DataFrame = field(default_factory=pd.DataFrame)

    def tables(self):
        return {
            "分组描述": pd.DataFrame(self.groups),
            "相关性覆盖": pd.DataFrame(self.scope_counts),
            "范围异质性": pd.DataFrame(self.scope_contrasts),
            "模型对照": pd.DataFrame(self.models),
            "样本外诊断": pd.DataFrame(self.diagnostics),
            "逐项剔除": pd.DataFrame(self.omissions),
            "线性交互": pd.DataFrame(self.interactions),
            "倾向分布": pd.DataFrame(self.support),
            "异质性": pd.DataFrame(self.heterogeneity),
            "估计限制": pd.DataFrame(self.limits),
            "事件路径": self.path,
        }


def describe(sample: pd.DataFrame, study: str, outcome: str, scope: str, d: np.ndarray) -> dict:
    info = {"研究": study, "口径": scope, "窗口": outcome, "样本量": len(d)}
    if study not in CONTINUOUS:
        info.update({"研发组": int((d == 0).sum()), "验证交付组": int((d == 1).sum())})
    else:
        info["原量纲标准差"] = sample[study].std(ddof=1)
    return info


def compare_linear(result, info, y, d, x, model, clusters=None):
    record = {**info, "模型": model}
    try:
        estimate = linear(y, d, x, clusters)
        result.models.append({**record, **estimate.record()})
    except InsufficientData as error:
        result.limits.append({**record, "原因": str(error)})


def compare_dml(
    result, info, y, d, x, settings, kind, clusters=None, *, explore=False, repeat=False
):
    model = "DML · " + kind
    record = {**info, "模型": model, "种子": settings.seed}
    binary = info["研究"] not in CONTINUOUS
    variants = [(record, None)]
    if clusters is not None:
        variants.append(({**record, "口径": "行业整折聚类"}, clusters))
    for entry, groups in variants:
        try:
            fit = dml.fit(x.to_numpy(), y, d, binary, kind, settings, clusters=groups)
            result.diagnostics.append({**entry, **fit.diagnostics, "限制": fit.warning})
            if binary and info["研究"] == PRIMARY and entry["口径"] == "主窗口" and not repeat:
                result.support.extend(
                    {"模型": model, **row} for row in dml.calibration(d, fit.predicted_d)
                )
            result.models.append({**entry, **fit.estimate().record()})
        except InsufficientData as error:
            result.limits.append({**entry, "原因": str(error)})
            if groups is None:
                explore = False
    if explore:
        try:
            groups = forest_groups(x, y, d, binary, settings)
            result.heterogeneity.extend({"研究": info["研究"], **row} for row in groups)
        except InsufficientData as error:
            result.limits.append({**record, "模型": "因果森林", "原因": str(error)})


def run_window(
    result: Results,
    frame: pd.DataFrame,
    study: str,
    outcome: str,
    scope: str,
    settings: dml.Settings,
    *,
    explore: bool = False,
) -> None:
    sample = frame.dropna(subset=[outcome])
    binary = study not in CONTINUOUS
    short = {"研究": study, "窗口": outcome, "口径": scope, "样本量": len(sample)}
    if binary:
        for level, label in enumerate(GROUPS):
            group = sample.loc[exposure(sample, study) == level, outcome]
            result.groups.append(
                {
                    "研究": study,
                    "口径": scope,
                    "窗口": outcome,
                    "分组": DELIVERY + "组"
                    if study in (DELIVERY, PROJECT_DELIVERY) and level
                    else label,
                    "样本量": len(group),
                    "均值": group.mean() if len(group) >= 2 else None,
                    "标准差": group.std() if len(group) >= 2 else None,
                }
            )
    if len(sample) < 4 or (not binary and sample[study].nunique() < 2):
        result.limits.append({**short, "原因": "样本或特征变化不足"})
        return
    d, y = exposure(sample, study), sample[outcome].to_numpy(float)
    info = describe(sample, study, outcome, scope, d)
    if binary and min(d.sum(), len(d) - d.sum()) < 2:
        result.limits.append({**info, "原因": "至少一组不足两家，无法推断"})
        return
    if scope == "主窗口":
        compare_linear(result, info, y, d, None, "均值差" if binary else "单变量")
        compare_linear(
            result, info, y, d, covariates(sample, study, full=False).to_numpy(), "OLS · 交易"
        )
    # Missing textual controls must not silently remove a company from raw group counts.
    x = covariates(sample, study)
    complete = np.isfinite(x).all(axis=1)
    if not complete.all():
        result.limits.append({**info, "原因": f"完整控制项缺失 {int((~complete).sum())} 家"})
        sample = sample.loc[complete]
        if len(sample) < 4 or (not binary and sample[study].nunique() < 2):
            return
        d, y = exposure(sample, study), sample[outcome].to_numpy(float)
        x = covariates(sample, study)
        info = describe(sample, study, outcome, scope, d)
        if binary and min(d.sum(), len(d) - d.sum()) < 2:
            result.limits.append({**info, "原因": "完整控制后至少一组不足两家"})
            return
    compare_linear(result, info, y, d, x.to_numpy(), "OLS · 完整")
    if scope != "主窗口":
        compare_dml(result, info, y, d, x, settings, dml.RIDGE)
        return
    clusters = sample["行业参考"].to_numpy()
    compare_linear(result, {**info, "口径": "行业聚类"}, y, d, x.to_numpy(), "OLS · 完整", clusters)
    if study in (PRIMARY, SEMANTIC):
        result.omissions.extend(leave_one_out(sample, study))
        result.interactions.extend(interaction_slopes(x, y, d, study))
    for kind in dml.LEARNERS:
        compare_dml(
            result,
            info,
            y,
            d,
            x,
            settings,
            kind,
            clusters,
            explore=explore and kind == dml.RIDGE and study in (PRIMARY, SEMANTIC),
        )
        for offset in (1, 2):
            compare_dml(
                result,
                {**info, "口径": "更换分折"},
                y,
                d,
                x,
                replace(settings, seed=settings.seed + offset),
                kind,
                repeat=True,
            )


def event_path(frame: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """One fixed group per company and no replenishment after a suspension."""
    if frame.empty:
        return pd.DataFrame()
    d = exposure(frame, PRIMARY)
    if min(d.sum(), len(d) - d.sum()) < 2:
        return pd.DataFrame()
    values = daily.loc[frame.index]
    if values.isna().any().any():
        raise ValueError("共同样本中存在日收益缺口")
    running = values.to_numpy().cumsum(axis=1)
    path = {"交易日": np.arange(1, running.shape[1] + 1), "日期": values.columns}
    for level, label in enumerate(GROUPS):
        group = running[d == level]
        path[label] = group.mean(axis=0)
        path[label + "样本量"] = len(group)
    path["组间差"] = path[GROUPS[1]] - path[GROUPS[0]]
    return pd.DataFrame(path)


def run_series(
    result: Results,
    main: pd.DataFrame,
    study: str,
    settings: dml.Settings,
    *,
    explore: bool = False,
) -> pd.DataFrame:
    """Keep the three-day sample intact. Use a common panel for horizon comparisons."""
    run_window(result, main, study, MAIN, "主窗口", settings, explore=explore)
    run_window(result, main, study, "公告前5日CAR", "公告前", settings)
    balanced = main.dropna(subset=DYNAMIC)
    for window in DYNAMIC:
        run_window(result, balanced, study, window, "共同样本", settings)
    # Correct within a study and model, only across estimable secondary windows.
    for model in ("OLS · 完整", "DML · " + dml.RIDGE):
        rows = [
            r
            for r in result.models
            if r["研究"] == study and r["模型"] == model and r["口径"] in {"公告前", "共同样本"}
        ]
        if rows:
            adjusted = multipletests([r["p值"] for r in rows], method="holm")[1]
            for row, p in zip(rows, adjusted):
                row["窗口Holm_p"] = p
    return balanced


def run(
    companies: pd.DataFrame,
    daily: pd.DataFrame,
    settings: dml.Settings,
    *,
    grouped: bool,
    explore: bool = True,
) -> Results:
    if not companies.index.is_unique or not daily.index.is_unique:
        raise ValueError("每家公司只能出现一次")
    result = Results()
    studies = [PRIMARY, DELIVERY, *CONTINUOUS] if grouped else CONTINUOUS
    for study in studies:
        main = eligible(companies, study)
        if study == DELIVERY:
            run_window(result, main, study, MAIN, "主窗口", settings)
            continue
        balanced = run_series(result, main, study, settings, explore=grouped and explore)
        if study == PRIMARY:
            result.path = event_path(balanced, daily)
            if RELEVANCE in main:
                result.scope_counts = relevance.coverage(main)
                result.scope_contrasts = relevance.contrasts(main)
                direct = eligible(main, DIRECT)
                run_window(result, direct, DIRECT, MAIN, "主窗口", settings)
            else:
                result.limits.append(
                    {"研究": DIRECT, "原因": "未交付人形机器人相关性，跳过范围检验"}
                )
    return result
