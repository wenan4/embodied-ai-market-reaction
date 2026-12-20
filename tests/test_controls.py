"""Entirely synthetic checks of the controls experiment and its offline command."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from market import control_features as features
from market import controls, dml, nuisance, samples
from market.assisted_study import select_stages
from market.control_charts import control_charts, overview
from market.inference import InsufficientData
from run import main
from tests.test_assisted import sample_data

SETTINGS = dml.Settings(seed=321, trees=3)


def inputs():
    companies, _ = sample_data()
    companies["行业参考"] = np.repeat(np.arange(12).astype(str), 10)
    sample = select_stages(companies, samples.PRIMARY)
    columns = features.TRADES + features.FINANCIALS + features.MARKET + features.INNOVATION
    values = np.random.default_rng(42).normal(size=(len(sample), len(columns)))
    return companies, sample, pd.DataFrame(values, columns=columns, index=sample.index)


class PairedControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.sample, cls.extra = inputs()
        cls.study = controls.prepare(cls.sample, cls.extra)
        cls.tables = controls.run(cls.study, SETTINGS, 2)

    def test_complete_cases_and_fixed_feature_blocks(self):
        extra = self.extra.copy()
        extra.iloc[0, -1] = np.nan
        study = controls.prepare(self.sample, extra)
        base = study.designs[controls.BASE]
        self.assertEqual(study.sizes["样本量"], len(self.sample) - 1)
        for name, frame in study.designs.items():
            self.assertTrue(frame.index.equals(self.sample.index[1:]), name)
            pd.testing.assert_frame_equal(frame[list(base)], base)
        full = study.designs[controls.FULL]
        self.assertEqual(full.shape[1] - base.shape[1], 14)
        np.testing.assert_allclose(full["词频对数"], np.log1p(base[samples.KEYWORD]))
        np.testing.assert_allclose(full["收益与波动交互"], base[samples.TRADING].prod(axis=1))
        self.assertEqual(
            list(study.designs["加五项"]), list(base) + features.TRADES + features.FINANCIALS
        )
        self.assertTrue(self.extra.notna().all().all())

    def test_refuse_injected_labels_changed_rows_and_missing_industries(self):
        for extra in [
            self.extra.iloc[::-1],
            self.extra.assign(公告后收益=1),
            self.extra.iloc[:, :-1],
        ]:
            with self.assertRaises(ValueError):
                controls.prepare(self.sample, extra)
        with self.assertRaisesRegex(InsufficientData, "行业"):
            controls.prepare(self.sample.assign(行业参考=""), self.extra)
        with self.assertRaisesRegex(InsufficientData, "无变异"):
            controls.prepare(self.sample.assign(**{samples.MAIN: 0}), self.extra)

    def test_folds_metrics_and_paired_comparison(self):
        runs = self.tables[controls.RUNS]
        self.assertEqual(runs.shape[0], 26)
        self.assertFalse(runs.duplicated(["方案", "种子"]).any())
        self.assertTrue(runs["限制"].eq("").all())
        audit = self.tables[controls.FOLDS]
        self.assertEqual(len(audit), 10)
        self.assertTrue(audit["交叉行业"].eq(0).all())
        self.assertTrue(audit.groupby("种子")["验证公司"].sum().eq(len(self.sample)).all())
        self.assertTrue(audit.groupby("种子")["验证行业"].sum().eq(12).all())
        choices = self.tables[controls.CHOICES]
        self.assertEqual(len(choices), 100)
        blocks = choices[choices["方法"].eq(nuisance.BLOCKS)]
        self.assertEqual(len(blocks), 20)
        self.assertTrue(blocks["控制项"].isin(self.study.designs).all())
        self.assertFalse(blocks.duplicated(["种子", "外折", "任务"]).any())
        self.assertFalse(choices.duplicated(["种子", "控制项", "外折", "任务", "方法"]).any())
        sparse = choices[choices["方法"].eq(nuisance.SPARSE)]
        self.assertTrue(sparse["学习器"].eq("L1").all())
        self.assertTrue(sparse["非零列数"].notna().all())
        summary = self.tables[controls.SUMMARY].set_index("方案")
        for metric in ["收益RMSE", "Brier"]:
            pivot = runs.pivot(index="种子", columns="方案", values=metric)
            for name in pivot:
                self.assertAlmostEqual(summary.loc[name, metric], pivot[name].median())
                delta = pivot[name] - pivot[controls.BASE]
                self.assertEqual(summary.loc[name, metric + "改善次数"], (delta < 0).sum())
                self.assertAlmostEqual(summary.loc[name, metric + "配对差中位数"], delta.median())
        self.assertTrue(runs.loc[runs.方案.eq(controls.MEAN), "估计值"].isna().all())
        self.assertEqual(len(self.tables[controls.OLS]), 2)
        self.assertTrue(self.tables[controls.BALANCE]["有效次数"].eq(2).all())

    def test_support_failure_keeps_seed_and_scheme(self):
        small = self.sample.copy()
        small["行业参考"] = np.arange(len(small)) % 6
        study = controls.prepare(small, self.extra.iloc[:, :5])
        tables = controls.run(study, SETTINGS, 2)
        self.assertEqual(len(tables[controls.RUNS]), 22)
        self.assertTrue(tables[controls.RUNS].限制.str.contains("行业簇").all())
        self.assertTrue(tables[controls.SUMMARY]["估计次数"].eq(0).all())
        self.assertIn("没有可配对", overview(tables, SETTINGS.seed))
        self.assertTrue(tables[controls.CHOICES].empty)
        with self.assertRaises(ValueError):
            controls.run(study, SETTINGS, 0)

    def test_report_contains_only_summaries(self):
        html = overview(self.tables, SETTINGS.seed)
        self.assertIn("配对比较", html)
        self.assertIn("/2 次误差更小", html)
        self.assertIn("95% 区间", html)
        self.assertNotIn("/2.0", html)
        self.assertNotIn("demo-", html)
        figures = dict(control_charts(self.tables, SETTINGS.seed))
        self.assertEqual(
            set(figures),
            {"预测误差对照", "业务阶段与区间", "两项任务的模型选择", "两项任务的变量选择"},
        )
        for fig in figures.values():
            fig.clear()


class ControlsCommand(unittest.TestCase):
    def test_label_and_source_checks_before_writing(self):
        companies, sample, extra = inputs()
        labels = companies[["标注状态", "广义阶段", "广义严格交付", samples.KEYWORD]]
        audit = SimpleNamespace(
            companies=companies.drop(columns=labels.columns),
            features=labels,
            counts={"候选": len(companies)},
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "controls"
            args = [
                "controls",
                "--workspace",
                tmp,
                "--labels",
                tmp,
                "--seal",
                "a" * 64,
                "--seed",
                "321",
                "--repeats",
                "1",
                "--tables-only",
            ]
            with (
                patch("market.pipeline.audit", return_value=audit),
                patch("market.pipeline.input_hashes", return_value={"mock": "v2"}),
                patch("market.pipeline.read_assisted", return_value=labels),
                patch("market.pipeline.verify_release") as verify,
                patch("market.pipeline.Settings", return_value=SETTINGS),
                patch.object(features, "build", return_value=(extra.iloc[:, :5], {})) as build,
                patch.object(
                    features, "source_digest", side_effect=["old", "changed", "fixed", "fixed"]
                ),
                redirect_stdout(StringIO()),
            ):
                with self.assertRaisesRegex(SystemExit, "原始输入变动"):
                    main(args)
                self.assertFalse(out.exists())
                self.assertEqual(main(args), 0)
                verify.assert_called_once_with(Path(tmp), "a" * 64)
                self.assertIsNone(build.call_args.args[-1])
            meta = json.loads((out / "运行记录.json").read_text(encoding="utf8"))
            self.assertEqual(meta["辅助分析"]["控制项原始输入SHA256"], "fixed")
            self.assertEqual(meta["辅助分析"]["样本量"], len(sample))
            self.assertEqual(meta["输出行数"][controls.RUNS], 11)
            self.assertEqual(len(meta["本次产物SHA256"]), 7)
            self.assertFalse((Path(tmp) / "assisted").exists())
            self.assertFalse((out / "图表").exists())
            report = (out / "报告.html").read_text(encoding="utf8")
            self.assertNotIn("demo-", report)
            self.assertIn("本次未使用额外行情", report)


if __name__ == "__main__":
    unittest.main()
