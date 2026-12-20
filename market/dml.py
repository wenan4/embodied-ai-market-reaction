"""Cross-fitted nuisance regressions for partially linear (PLR) estimation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from market.inference import InsufficientData, partial_slope

RIDGE = "正则化"
FOREST = "随机森林"
LEARNERS = (RIDGE, FOREST)
RIDGE_ALPHA = 10
LOGISTIC_C = 0.1


@dataclass(frozen=True)
class Settings:
    seed: int = 20261117
    folds: int = 5
    trees: int = 200

    def __post_init__(self):
        if self.folds < 2 or self.trees < 1 or self.seed < 0:
            raise ValueError("折数、树数或随机种子设置无效")


def learner(kind: str, classification: bool, settings: Settings):
    if kind == RIDGE:
        estimator = (
            LogisticRegression(C=LOGISTIC_C, max_iter=2000)
            if classification
            else Ridge(alpha=RIDGE_ALPHA)
        )
        return make_pipeline(StandardScaler(), estimator)
    if kind == FOREST:
        cls = RandomForestClassifier if classification else RandomForestRegressor
        return cls(
            n_estimators=settings.trees,
            min_samples_leaf=5,
            max_features=0.7,
            n_jobs=1,
            random_state=settings.seed,
        )
    raise ValueError(f"未知学习器 {kind}")


def industry_folds(groups: np.ndarray, k: int, seed: int):
    """Split whole industries without using returns or stage labels to assign folds."""
    groups = np.asarray(groups)
    if groups.ndim != 1 or pd.isna(groups).any() or any(not str(g).strip() for g in groups):
        raise InsufficientData("行业标识缺失")
    if len(np.unique(groups)) < k:
        raise InsufficientData("训练样本的行业数不足以整组分折")
    splitter = GroupKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(splitter.split(groups, groups=groups))


def folds(d: np.ndarray, binary: bool, settings: Settings, *, clusters=None):
    """Use the same held-out companies for both targets, optionally by industry."""
    if len(d) < 60:
        raise InsufficientData("可用公司不足 60 家")
    k = min(settings.folds, len(d) // 10)
    if binary:
        minority = min((d == 0).sum(), (d == 1).sum())
        if minority < 15:
            raise InsufficientData("较小组不足 15 家")
        k = min(k, minority // 4)
    if clusters is not None:
        if len(clusters) != len(d):
            raise ValueError("行业和公司样本长度不一致")
        split = industry_folds(clusters, k, settings.seed)
        if len(np.unique(clusters)) < 10:
            raise InsufficientData("有效行业簇少于 10")
        return split
    if binary:
        splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=settings.seed)
    else:
        splitter = KFold(n_splits=k, shuffle=True, random_state=settings.seed)
    return list(splitter.split(d, d))


def predict_oof(
    x: np.ndarray,
    target: np.ndarray,
    splits: list,
    kind: str,
    classification: bool,
    settings: Settings,
) -> np.ndarray:
    predictions = np.full(len(target), np.nan)
    for train, test in splits:
        if np.intersect1d(train, test).size or np.isfinite(predictions[test]).any():
            raise ValueError("折间公司重复")
        if classification and (
            len(np.unique(target[train])) != 2 or len(np.unique(target[test])) != 2
        ):
            raise InsufficientData("训练折或验证折缺少组别")
        model = learner(kind, classification, settings)
        model.fit(x[train], target[train])
        if classification:
            predictions[test] = model.predict_proba(x[test])[:, 1]
        else:
            predictions[test] = model.predict(x[test])
    if not np.isfinite(predictions).all():
        raise ValueError("样本外预测不完整")
    return predictions


def overlap(x: np.ndarray, d: np.ndarray, p: np.ndarray) -> dict:
    """Overlap weights are used for balance diagnostics only, never to refit PLR."""
    weights = np.where(d == 1, 1 - p, p)
    scale = x.std(axis=0, ddof=1)
    scale = np.where(scale > 1e-12, scale, 1)
    means, weighted, ess = [], [], []
    for level in (0, 1):
        z, w = x[d == level], weights[d == level]
        means.append(z.mean(axis=0))
        weighted.append(
            np.average(z, axis=0, weights=w) if w.sum() > 0 else np.full(x.shape[1], np.nan)
        )
        ess.append(float(w.sum() ** 2 / (w @ w)) if w.sum() > 0 else 0.0)
    return {
        "Brier": brier_score_loss(d, p),
        "倾向P05": np.quantile(p, 0.05),
        "倾向P95": np.quantile(p, 0.95),
        "极端占比": np.mean((p < 0.05) | (p > 0.95)),
        "研发有效样本": ess[0],
        "验证有效样本": ess[1],
        "最大标准差异": np.max(abs(means[1] - means[0]) / scale),
        "加权后最大标准差异": np.max(abs(weighted[1] - weighted[0]) / scale),
    }


@dataclass
class CrossFit:
    u: np.ndarray
    v: np.ndarray
    predicted_d: np.ndarray
    diagnostics: dict
    warning: str
    clusters: np.ndarray | None = None

    def estimate(self):
        if self.warning:
            raise InsufficientData(self.warning)
        return partial_slope(self.u, self.v, self.clusters)


def fit(
    x: np.ndarray,
    y: np.ndarray,
    d: np.ndarray,
    binary: bool,
    kind: str,
    settings: Settings,
    *,
    clusters: np.ndarray | None = None,
) -> CrossFit:
    if not all(np.isfinite(a).all() for a in (x, y, d)):
        raise ValueError("交叉拟合输入存在缺失或无穷值")
    if x.shape[1] == 0 or np.var(d) <= 1e-12:
        raise InsufficientData("控制变量或目标变量没有有效变异")
    split = folds(d, binary, settings, clusters=clusters)
    l_hat = predict_oof(x, y, split, kind, False, settings)
    m_hat = predict_oof(x, d, split, kind, binary, settings)
    return from_predictions(x, y, d, l_hat, m_hat, binary, len(split), clusters=clusters)


def from_predictions(x, y, d, l_hat, m_hat, binary, k, *, clusters=None) -> CrossFit:
    """Apply identical PLR support checks to fixed and nested out-of-fold predictions."""
    if any(a.shape != d.shape or not np.isfinite(a).all() for a in (l_hat, m_hat)):
        raise ValueError("折外预测不完整")
    if binary and ((m_hat < 0) | (m_hat > 1)).any():
        raise ValueError("阶段概率越界")
    residual = d - m_hat
    diagnostics = {
        "折数": k,
        "收益RMSE": root_mean_squared_error(y, l_hat),
        "收益R2": r2_score(y, l_hat),
        "暴露RMSE": root_mean_squared_error(d, m_hat),
        "暴露R2": r2_score(d, m_hat),
        "残差均方": np.mean(residual**2),
    }
    warning = ""
    if binary:
        diagnostics.update(overlap(x, d, m_hat))
        if (
            diagnostics["极端占比"] > 0.2
            or min(diagnostics["研发有效样本"], diagnostics["验证有效样本"]) < 10
            or m_hat[d == 1].min() > m_hat[d == 0].max()
            or m_hat[d == 0].min() > m_hat[d == 1].max()
        ):
            warning = "两组倾向重叠不足"
    elif np.mean(residual**2) < 0.01:
        warning = "连续特征剩余变异过低"
    return CrossFit(y - l_hat, residual, m_hat, diagnostics, warning, clusters)


def calibration(d: np.ndarray, p: np.ndarray) -> list[dict]:
    """Fixed bins show support and empirical rates without releasing OOF rows."""
    bins = pd.cut(p, bins=np.linspace(0, 1, 11), include_lowest=True, labels=False)
    return [
        {
            "下界": i / 10,
            "上界": (i + 1) / 10,
            "研发组": int(((d == 0) & (bins == i)).sum()),
            "验证交付组": int(((d == 1) & (bins == i)).sum()),
            "平均概率": p[bins == i].mean() if (bins == i).any() else None,
            "实际比例": d[bins == i].mean() if (bins == i).any() else None,
        }
        for i in range(10)
    ]
