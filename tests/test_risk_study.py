"""Synthetic checks of the paired return study, including the offline reporting path."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from market import control_features, controls, dml, nuisance, risk_charts, risk_metrics
from market import risk_models as risk
from market import risk_study as study
from market import samples, theme_risk
from run import main
from tests.test_controls import SETTINGS, inputs
from tests.test_risk_models import simulated_panel


class Errors(unittest.TestCase):
    def test_points_threshold_and_concentration(self):
        errors = np.array([0.0, 4.0, -4.0, 5.0])
        stats = risk_metrics.metrics(errors, np.zeros(4))
        self.assertAlmostEqual(stats["RMSE"], np.sqrt(57 / 4))
        self.assertAlmostEqual(stats["MAE"], 13 / 4)
        self.assertEqual(stats["超过4占比"], 0.25)
        self.assertEqual(stats["绝对误差中位数"], 4)
        self.assertAlmostEqual(stats["最大20家平方误差份额"], 1)
        with self.assertRaises(ValueError):
            risk_metrics.metrics(errors, np.zeros((4, 1)))
        with self.assertRaises(ValueError):
            risk_metrics.metrics(errors, np.full(4, np.nan))

    def test_persistent_large_errors_and_volatility_groups(self):
        err = np.zeros((2, 60))
        err[0, :3] = [4, 5, 6]
        err[1, :3] = [-6, 4, -5]
        profile = risk_metrics.volatility_profile(np.arange(60), {"test": err}).set_index("分层")
        self.assertEqual(profile.loc["全样本", "每轮都超过4的公司数"], 1)
        self.assertEqual(profile.loc["全样本", "每轮都不超过4的公司数"], 57)
        self.assertEqual(profile.loc["低波动", "公司数"], 20)
        self.assertEqual(profile.loc["低波动", "平方误差份额"], 1)
        self.assertEqual(profile.loc["高波动", "MAE"], 0)
        self.assertEqual(len(risk_metrics.volatility_profile(np.ones(60), {"test": err})), 1)
        with self.assertRaisesRegex(ValueError, "覆盖"):
            risk_metrics.volatility_profile(np.arange(60), {"test": err[:, 1:]})

    def test_training_only_penalties_scaler_and_refit(self):
        rng = np.random.default_rng(78)
        groups = np.repeat(np.arange(12), 8)
        d = np.arange(96) % 2
        x = pd.DataFrame(rng.normal(size=(96, 4)), columns=list("abcd"))
        y = 3 * x.a.to_numpy() + rng.normal(size=len(d))
        outer = dml.folds(d, True, SETTINGS, clusters=groups)
        splits = list(nuisance.nested_splits(d, groups, outer, SETTINGS))
        baseline, log = nuisance.fit_grid(x, y, splits, SETTINGS)
        train, held = outer[0]
        changed = y.copy()
        changed[held] += 25
        altered, records = nuisance.fit_grid(x, changed, splits, SETTINGS)
        np.testing.assert_allclose(baseline[held], altered[held])
        self.assertEqual(log[0], records[0])
        model = make_pipeline(
            StandardScaler(), Lasso(alpha=log[0]["参数"], max_iter=60000, tol=1e-6)
        )
        explicit = model.fit(x.iloc[train], y[train]).predict(x.iloc[held])
        np.testing.assert_allclose(baseline[held], explicit)
        with self.assertRaisesRegex(ValueError, "不支持"):
            nuisance.fit_grid(x, d, splits, SETTINGS, binary=True, family=nuisance.HUBER)


class Experiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.companies, cls.sample, cls.extra = inputs()
        cls.data = controls.prepare(cls.sample, cls.extra)
        cls.panel = simulated_panel(cls.companies.index)
        rng = np.random.default_rng(82)
        cls.weights = pd.DataFrame(
            rng.uniform(0.1, 5, (len(cls.companies), 2)),
            index=cls.companies.index,
            columns=["主题甲", "主题乙"],
        )
        cls.peer = pd.Series(cls.data.y + rng.normal(size=len(cls.data.y)), index=cls.sample.index)
        cls.tables = study.run(cls.data, cls.panel, cls.peer, cls.weights, SETTINGS, 1)

    def test_target_separation_and_sector_shocks(self):
        original, _ = study.comparisons(self.data, self.panel, self.peer, self.weights)
        changed = replace(self.panel, event_spread=40)
        alt, _ = study.comparisons(self.data, changed, self.peer, self.weights)
        fixed, other = original[0], alt[0]
        self.assertEqual(list(fixed.designs), list(other.designs))
        for label in fixed.designs:
            pd.testing.assert_frame_equal(fixed.designs[label], other.designs[label])
        for name in [study.RAW, "市场模型 120日", "市场模型 250日"]:
            pd.testing.assert_series_equal(fixed.targets[name], other.targets[name])
        self.assertFalse(
            fixed.targets["市场与机器人 120日"].equals(other.targets["市场与机器人 120日"])
        )
        self.assertEqual(
            len(fixed.designs[study.EQUAL].columns), len(fixed.designs[study.CORE].columns) + 10
        )
        with self.assertRaisesRegex(ValueError, "顺序"):
            study.comparisons(self.data, self.panel, self.peer.iloc[::-1], self.weights)

    def test_complete_case_lock_and_fallback(self):
        stocks = self.panel.stocks.copy()
        stocks[self.sample.index[0]] = np.nan
        peer = self.peer.copy()
        peer.iloc[-2:] = np.nan
        batches, _ = study.comparisons(
            self.data, replace(self.panel, stocks=stocks), peer, self.weights
        )
        long, peers, full = batches
        self.assertEqual(full.name, study.ENTIRE)
        self.assertEqual(len(full.d), len(self.sample))
        self.assertEqual(len(long.d), len(self.sample) - 1)
        self.assertEqual(len(peers.d), len(self.sample) - 2)
        for frame in (*long.designs.values(), *long.targets.values()):
            self.assertTrue(frame.index.equals(self.sample.index[1:]))
        self.assertTrue(peers.targets[study.RAW].index.equals(self.sample.index[:-2]))

    def test_no_claim_of_improvement_on_different_outcomes(self):
        runs = self.tables[study.RUNS]
        self.assertEqual(len(runs), 14)
        self.assertTrue(runs.限制.eq("").all())
        self.assertTrue(runs.RMSE.notna().all())
        summary = self.tables[study.SUMMARY]
        self.assertTrue(summary.loc[summary.目标.ne(study.RAW), "RMSE改善次数"].isna().all())
        only = runs.loc[runs.用途.eq("仅预测")]
        self.assertEqual(set(only.方案), {study.ROBUST, study.BLEND})
        self.assertTrue(only[["Brier", "估计值", "下限", "上限"]].isna().all().all())
        for _, group in runs.groupby("样本"):
            base = group[group.方案.eq(study.LASSO)].iloc[0]
            self.assertTrue(group.loc[group.目标.ne(study.RAW), "Brier"].eq(base.Brier).all())
        self.assertEqual(len(self.tables[study.OLS]), 12)
        raw = self.tables[study.OLS].iloc[0]
        y, d = self.data.y, self.data.d
        self.assertAlmostEqual(raw.未调整差, y[d == 1].mean() - y[d == 0].mean())

    def test_industries_and_inner_decisions(self):
        audit = self.tables[study.FOLDS]
        self.assertEqual(len(audit), 10)
        self.assertTrue(audit[["交叉行业", "内层交叉行业"]].eq(0).all().all())
        self.assertTrue(audit.groupby("样本").验证公司.sum().eq(len(self.sample)).all())
        choices = self.tables[study.CHOICES]
        self.assertEqual(len(choices), 100)
        keys = ["样本", "控制项", "任务", "学习器", "种子", "折号"]
        self.assertFalse(choices.duplicated(keys).any())
        check = self.tables[study.LEAVE_ONE]
        self.assertTrue(check.折数.eq(12).all())
        self.assertEqual(len(check), 6)
        self.assertTrue(check.RMSE.notna().all())
        self.assertEqual(len(self.tables[study.PROFILE]), 12)

    def test_insufficient_support_keeps_all_attempts(self):
        small = replace(self.data, industries=np.arange(len(self.sample)) % 4)
        tables = study.run(small, self.panel, self.peer, self.weights, SETTINGS, 2)
        self.assertTrue(tables[study.RUNS].限制.str.contains("行业").all())
        self.assertEqual(len(tables[study.RUNS]), 28)
        self.assertTrue(tables[study.CHOICES].empty)
        self.assertTrue(tables[study.LEAVE_ONE].限制.str.contains("行业").all())
        self.assertIn("没有可配对", risk_charts.overview(tables, SETTINGS.seed))
        self.assertEqual(list(risk_charts.risk_charts(tables, SETTINGS.seed)), [])
        with self.assertRaises(ValueError):
            study.run(self.data, self.panel, self.peer, self.weights, SETTINGS, 0)

    def test_figures_and_summary_use_aggregates(self):
        html = risk_charts.overview(self.tables, SETTINGS.seed)
        self.assertNotIn("demo-", html)
        self.assertIn("主题等权", html)
        self.assertIn("超过 4 个百分点", html)
        self.assertIn("非零系数中位数", html)
        figures = dict(risk_charts.risk_charts(self.tables, SETTINGS.seed))
        self.assertEqual(
            set(figures),
            {
                "三日预测误差",
                "事前波动与大误差",
                "两项预测的特征筛选",
                "控制项与阶段差",
                "收益基准与阶段差",
            },
        )
        for fig in figures.values():
            fig.clear()
        for data in self.tables.values():
            self.assertFalse({"代码", "简称", "业务阶段", "标签"}.intersection(data.columns))

    def test_offline_command_pins_inputs_and_rejects_mid_run_changes(self):
        labels = self.companies[["标注状态", "广义阶段", "广义严格交付", samples.KEYWORD]]
        checked = SimpleNamespace(
            companies=self.companies.drop(columns=labels.columns),
            features=labels,
            counts={"候选": len(self.companies)},
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "risk"
            args = [
                "risk",
                "--workspace",
                tmp,
                "--labels",
                tmp,
                "--seal",
                "a" * 64,
                "--seed",
                str(SETTINGS.seed),
                "--repeats",
                "1",
                "--tables-only",
            ]
            with (
                patch("market.pipeline.audit", return_value=checked),
                patch("market.pipeline.input_hashes", return_value={"mock": "v2"}),
                patch("market.pipeline.read_assisted", return_value=labels),
                patch("market.pipeline.verify_release") as verify,
                patch.object(control_features, "build", return_value=(self.extra, {})),
                patch.object(control_features, "source_digest", return_value="mock"),
                patch.object(theme_risk, "read_weights", return_value=self.weights),
                patch.object(risk, "load_panel", return_value=self.panel),
                patch.object(risk, "digest", side_effect=["initial", "changed", "same", "same"]),
                patch.object(study, "run", return_value=self.tables),
                redirect_stdout(StringIO()),
            ):
                with self.assertRaisesRegex(SystemExit, "长期行情或持仓发生变化"):
                    main(args)
                self.assertFalse(out.exists())
                self.assertEqual(main(args), 0)
                verify.assert_called_once_with(Path(tmp), "a" * 64)
            metadata = json.loads((out / "运行记录.json").read_text(encoding="utf8"))
            self.assertEqual(metadata["长期风险"]["行情SHA256"], "same")
            self.assertEqual(metadata["辅助分析"]["估计受限行数"], 0)
            self.assertEqual(metadata["输出行数"][study.RUNS], 14)
            self.assertFalse((Path(tmp) / "controls").exists())
            self.assertFalse((out / "图表").exists())
            report = (out / "报告.html").read_text(encoding="utf8")
            self.assertNotIn("demo-", report)
            self.assertIn("AI 辅助标签", report)


if __name__ == "__main__":
    unittest.main()
