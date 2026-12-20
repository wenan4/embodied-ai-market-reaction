"""Fold-local selection of the two nuisance regressions, with industry-held-out validation."""

from dataclasses import dataclass
from warnings import catch_warnings, simplefilter

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import HuberRegressor, Lasso, LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from market import dml
from market.inference import InsufficientData

SPARSE = "L1 筛选"
ADAPTIVE = "分别选模"
BLOCKS = "按任务选变量组"
INNER = 3
HUBER = "Huber"
HUBER_GRID = (1, 10, 30, 100, 300)
# Ridge and Lasso use alpha. Logistic regression uses inverse penalty C.
GRID = {
    "收益": {"L1": (0.03, 0.1, 0.3, 1.0, 3.0), "L2": (1, 10, 30, 100, 300)},
    "组别": {"L1": (0.03, 0.1, 0.3, 1.0, 3.0), "L2": (0.01, 0.03, 0.1, 0.3, 1.0)},
}


@dataclass(frozen=True)
class Candidate:
    family: str
    penalty: float | None = None

    def learner(self, binary: bool, settings: dml.Settings):
        if self.family == dml.FOREST:
            return dml.learner(dml.FOREST, binary, settings)
        if self.family == "L1":
            model = (
                LogisticRegression(
                    C=self.penalty,
                    solver="liblinear",
                    l1_ratio=1,
                    intercept_scaling=100,
                    random_state=settings.seed,
                    max_iter=5000,
                    tol=1e-6,
                )
                if binary
                else Lasso(alpha=self.penalty, max_iter=60000, tol=1e-6)
            )
        elif self.family == "L2":
            model = (
                LogisticRegression(C=self.penalty, max_iter=2000)
                if binary
                else Ridge(alpha=self.penalty)
            )
        elif self.family == HUBER and not binary:
            model = HuberRegressor(epsilon=1.35, alpha=self.penalty, max_iter=2000)
        else:
            raise ValueError("未知辅助预测模型")
        return make_pipeline(StandardScaler(), model)


def _predict(candidate, x, target, train, held, binary, settings):
    with catch_warnings():
        simplefilter("error", ConvergenceWarning)
        model = candidate.learner(binary, settings)
        model.fit(x[train], target[train])
    values = model.predict_proba(x[held])[:, 1] if binary else model.predict(x[held])
    if not np.isfinite(values).all():
        raise InsufficientData("辅助模型预测不可用")
    return values, model


def _loss(candidate, x, target, inner, binary, settings):
    """Pool company losses rather than giving a small industry the weight of a large one."""
    error = 0.0
    for train, held in inner:
        pred, _ = _predict(candidate, x, target, train, held, binary, settings)
        error += np.sum((target[held] - pred) ** 2)
    return error / len(target)


def select(x, target, inner, task, settings):
    """Compare penalties and learners for a fixed set of features."""
    candidates = [Candidate(name, p) for name, grid in GRID[task].items() for p in grid]
    candidates.append(Candidate(dml.FOREST))
    loss = {m: _loss(m, x, target, inner, task == "组别", settings) for m in candidates}
    sparse = [m for m in candidates if m.family == "L1"]
    return {
        SPARSE: min(sparse, key=loss.get),
        ADAPTIVE: min(candidates, key=loss.get),
    }, loss


def nested_splits(d, industries, outer, settings):
    """Inner indices are relative to the current outer training set."""
    seen = np.zeros(len(d), dtype=bool)
    for fold, (train, held) in enumerate(outer, 1):
        if np.intersect1d(industries[train], industries[held]).size:
            raise ValueError("外层训练和验证行业重叠")
        if seen[held].any() or len(np.unique(held)) != len(held):
            raise ValueError("外层验证公司重复")
        seen[held] = True
        inner = dml.industry_folds(industries[train], INNER, settings.seed + fold)
        if any(np.unique(d[train][idx]).size != 2 for idx, _ in inner):
            raise InsufficientData("内层训练折缺少业务组别")
        yield fold, train, held, inner
    if not seen.all():
        raise ValueError("嵌套交叉拟合预测不完整")


def fit_grid(frame, target, splits, settings, *, binary=False, family="L1"):
    """Cross-fit one target and return only aggregate decisions alongside the predictions."""
    if family == HUBER and not binary:
        grid = HUBER_GRID
    elif family == "L1":
        grid = GRID["组别" if binary else "收益"][family]
    else:
        raise ValueError("不支持该目标和学习器组合")
    x = frame.to_numpy(float)
    candidates = [Candidate(family, p) for p in grid]
    predictions = np.full(len(target), np.nan)
    choices = []
    for fold, train, held, inner in splits:
        losses = {m: _loss(m, x[train], target[train], inner, binary, settings) for m in candidates}
        best = min(losses, key=losses.get)
        predictions[held], fitted = _predict(best, x, target, train, held, binary, settings)
        nonzero = np.abs(fitted[-1].coef_.ravel()) > 1e-9
        choices.append(
            {
                "折号": fold,
                "学习器": family,
                "参数": best.penalty,
                "内层均方误差": losses[best],
                "非零列数": int(nonzero.sum()),
                "非零特征": "、".join(frame.columns[nonzero]) if family == "L1" else "",
            }
        )
    if not np.isfinite(predictions).all():
        raise InsufficientData("嵌套预测覆盖不足")
    return predictions, choices


def cross_fit_blocks(designs, y, d, industries, outer, settings):
    """Exploratory block selection. Fix the penalties and always keep the core controls."""
    matrices = {key: frame.to_numpy(float) for key, frame in designs.items()}
    predictions = np.full((2, len(d)), np.nan)
    records = []
    for fold, train, held, inner in nested_splits(d, industries, outer, settings):
        for j, (task, target) in enumerate((("收益", y), ("组别", d))):
            candidate = Candidate("L2", dml.LOGISTIC_C if j else dml.RIDGE_ALPHA)
            losses = {
                name: _loss(candidate, x[train], target[train], inner, j == 1, settings)
                for name, x in matrices.items()
            }
            name = min(losses, key=losses.get)
            predictions[j, held], _ = _predict(
                candidate, matrices[name], target, train, held, j == 1, settings
            )
            records.append(
                {
                    "外折": fold,
                    "任务": task,
                    "控制项": name,
                    "方法": BLOCKS,
                    "学习器": candidate.family,
                    "参数": candidate.penalty,
                    "内层均方误差": losses[name],
                }
            )
    return predictions, records


def cross_fit(frame, y, d, industries, outer, settings):
    """Refit each inner winner on its outer training set. Return no firm IDs or labels."""
    x = frame.to_numpy(float)
    predictions = {mode: np.full((2, len(d)), np.nan) for mode in (SPARSE, ADAPTIVE)}
    records = []
    for fold, train, held, inner in nested_splits(d, industries, outer, settings):
        for j, (task, target) in enumerate((("收益", y), ("组别", d))):
            winners, losses = select(x[train], target[train], inner, task, settings)
            fitted = {}
            for mode, winner in winners.items():
                if winner not in fitted:
                    fitted[winner] = _predict(winner, x, target, train, held, j == 1, settings)
                pred, model = fitted[winner]
                predictions[mode][j, held] = pred
                nonzero = None
                features = ""
                if winner.family == "L1":
                    mask = np.abs(model[-1].coef_.ravel()) > 1e-9
                    nonzero = int(mask.sum())
                    features = "、".join(frame.columns[mask])
                records.append(
                    {
                        "外折": fold,
                        "任务": task,
                        "方法": mode,
                        "学习器": winner.family,
                        "参数": winner.penalty,
                        "内层均方误差": losses[winner],
                        "非零列数": nonzero,
                        "非零特征": features,
                    }
                )
    return predictions, records
