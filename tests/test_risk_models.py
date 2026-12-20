"""Synthetic prices, public-data response contracts and analytic exposure checks."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import statsmodels.api as sm

from market import price_history as source
from market import risk_models as risk
from market import theme_risk
from market.events import CALENDAR, CUTOFF, PRE, WINDOWS
from market.samples import MAIN
from market.snapshot import load_json, save_json


def simulated_panel(codes, seed=147):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=CUTOFF, periods=250).strftime("%Y-%m-%d")
    factors = pd.DataFrame(
        rng.normal(size=(250, 2)), index=dates, columns=[source.MARKET, source.ROBOT]
    )
    r = factors.to_numpy() @ rng.normal(size=(2, len(codes))) + rng.normal(size=(250, len(codes)))
    return risk.Panel(pd.DataFrame(r, index=dates, columns=codes), factors, 0.5, -3)


class InputTests(unittest.TestCase):
    def test_bad_responses_and_extra_pages_fail_closed(self):
        session = Mock()
        response = session.get.return_value.json
        row = dict(SECUCODE="100000.SH", TRADE_DATE=CUTOFF + " 00:00:00", CHANGE_RATE=1.2)
        response.return_value = {"success": True, "result": {"count": 1, "data": [row]}}
        self.assertEqual(source.stock_history(session, "100000.SH")["returns"], {CUTOFF: 1.2})
        with self.assertRaisesRegex(ValueError, "代码"):
            source.stock_history(session, "100001.SH")
        for result in [None, {"count": 1}, {"count": 2, "data": [row]}]:
            response.return_value = {"success": True, "result": result}
            with self.assertRaisesRegex(ValueError, "分页"):
                source.stock_history(session, "100000.SH")
        response.return_value = {
            "success": True,
            "data": [{"indexCode": source.MARKET, "tradeDate": "20261109", "close": 110}],
        }
        self.assertEqual(source.index_history(session, source.MARKET)["close"], {CUTOFF: 110})
        with self.assertRaisesRegex(ValueError, "代码"):
            source.index_history(session, source.ROBOT)

    def test_capture_can_resume_and_validates_cached_files(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root = Path(tmp)
            code = "100000.SH"
            data = source._series(code, "CHANGE_RATE", [(CUTOFF, 1.5)])
            with (
                patch.object(source, "stock_history", return_value=data) as get,
                patch.object(source, "sleep"),
            ):
                source._capture(None, root, code)
                source._capture(None, root, code)
                get.assert_called_once()
            self.assertFalse(list(root.glob("*.part")))
            save_json(root / (code + ".json"), {**data, "field": "close"})
            with self.assertRaisesRegex(ValueError, "字段"):
                source._capture(None, root, code)

    def test_reject_duplicates_bounds_and_wrong_units(self):
        for observations in [
            [],
            [(CUTOFF, 1), (CUTOFF, 2)],
            [("2019-08-20", 5)],
            [(CUTOFF, np.inf)],
            [(CUTOFF, -100)],
            [(CUTOFF, None)],
            [("2026-11-31", 1)],
        ]:
            with self.assertRaises(ValueError):
                source._series("100000.SH", "CHANGE_RATE", observations)

    def test_no_future_information_and_no_return_across_a_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "history"
            stock = folder / "returns"
            stock.mkdir(parents=True)
            orig = root / "行情"
            orig.mkdir()
            ids = pd.Index(["100000.SH"])
            dates = pd.bdate_range(source.START, source.END).strftime("%Y-%m-%d")
            market = pd.Series(np.linspace(100, 120, len(dates)), index=dates)
            robot = market**1.3
            daily = pd.Series(np.full(len(dates), 1.0), index=dates)
            daily.iloc[70] = np.nan
            for code, values in [(source.MARKET, market), (source.ROBOT, robot)]:
                save_json(folder / f"{code}.json", source._series(code, "csindex", values.items()))
            for code, values, field in [
                (source.MARKET, market, "day"),
                ("100000", 12 * (1 + daily / 100).cumprod(), "qfqday"),
            ]:
                pd.DataFrame({"close": values, "field": field, "volume": 100}).loc[
                    CALENDAR[CALENDAR <= source.END]
                ].to_csv(orig / f"{code}.csv", index_label="date")
            file = stock / (ids[0] + ".json")
            save_json(file, source._series(ids[0], "CHANGE_RATE", daily.dropna().items()))
            first = risk.load_panel(folder, root, ids, ids)
            before = risk.digest(folder, ids)
            self.assertEqual(first.stocks.index.max(), CUTOFF)
            self.assertTrue(first.stocks.loc[dates[70:72]].isna().all().all())
            self.assertTrue(first.stocks.loc[dates[72]].notna().all())
            self.assertLess(first.overlap_max, 1e-8)
            daily.loc[daily.index > CUTOFF] = 99
            save_json(file, source._series(ids[0], "CHANGE_RATE", daily.dropna().items()))
            second = risk.load_panel(folder, root, ids, ids)
            self.assertNotEqual(risk.digest(folder, ids), before)
            pd.testing.assert_frame_equal(first.stocks, second.stocks)
            robot.loc[WINDOWS[MAIN]] *= 1.1
            save_json(
                folder / f"{source.ROBOT}.json",
                source._series(source.ROBOT, "csindex", robot.items()),
            )
            third = risk.load_panel(folder, root, ids, ids)
            pd.testing.assert_frame_equal(first.factors, third.factors)
            self.assertNotAlmostEqual(first.event_spread, third.event_spread)
            altered = load_json(file)
            altered["returns"][PRE[-1]] = 9
            save_json(file, altered)
            with self.assertRaisesRegex(ValueError, "复权收益"):
                risk.load_panel(folder, root, ids, ids)


class Exposures(unittest.TestCase):
    def setUp(self):
        self.codes = pd.Index(["a", "b", "c", "d", "e", "f"])
        self.panel = simulated_panel(self.codes)
        self.weights = pd.DataFrame(
            {"主题一": [8.0, 3.0, 3.0, 2.0, 1.0, 2.0], "主题二": [0.0, 1.0, 0.0, 2.0, 1.0, 0.0]},
            index=self.codes,
        )

    def test_one_and_two_factor_models_against_direct_ols(self):
        z = self.panel.factors
        market, spread = z.to_numpy().T
        returns = self.panel.stocks.copy()
        returns["a"] = 0.4 + 1.2 * market - 0.7 * spread
        result = risk.exposures(returns, z, 250)
        model = sm.OLS(returns["a"], sm.add_constant(market)).fit()
        np.testing.assert_allclose(result.loc["a"].iloc[:2], model.params)
        np.testing.assert_allclose(result.loc["a"].iloc[2:5], [0.4, 1.2, -0.7])
        self.assertAlmostEqual(result.loc["a", "特异波动率"], 0)
        self.assertAlmostEqual(result.loc["a", "双因子拟合优度"], 1)
        base = pd.Series(3.5, index=self.codes)
        adjusted = risk.alternative_car(base, result, self.panel)
        self.assertAlmostEqual(
            adjusted["市场与机器人"]["a"], 4 - 3 * 0.4 - 1.2 * 0.5 - (-0.7) * (-3)
        )
        self.assertAlmostEqual(
            adjusted["市场模型"]["a"], 4 - 3 * model.params.iloc[0] - 0.5 * model.params.iloc[1]
        )
        with self.assertRaises(ValueError):
            risk.alternative_car(base.iloc[::-1], result, self.panel)

    def test_effective_days_and_rank(self):
        r, z = self.panel.stocks.copy(), self.panel.factors
        r.loc[r.index[:51], "a"] = np.nan
        r.loc[r.index[:50], "b"] = np.nan
        r.loc[r.index[-21:], "c"] = np.nan
        r.loc[r.index[-20:], "d"] = np.nan
        table = risk.exposures(r, z, 250)
        self.assertTrue(table.loc["a"].isna().all())
        self.assertTrue(table.loc["b"].notna().all())
        table = risk.exposures(r, z, 120)
        self.assertTrue(table.loc["c"].isna().all())
        self.assertTrue(table.loc["d"].notna().all())
        singular = z.assign(**{risk.ROBOT: z[risk.MARKET]})
        self.assertTrue(risk.exposures(r, singular, 250).isna().all().all())
        with self.assertRaisesRegex(ValueError, "时间"):
            risk.exposures(r.iloc[::-1], z.iloc[::-1], 120)

    def test_self_exclusion_weights_and_missing_coverage(self):
        stocks = self.panel.stocks.copy()
        key = self.codes[:1]
        before = dict(theme_risk.peer_portfolios(stocks, self.weights, key))["a"]
        stocks["a"] += 100
        after = dict(theme_risk.peer_portfolios(stocks, self.weights, key))["a"]
        np.testing.assert_allclose(before, after, atol=1e-12)
        w = self.weights.iloc[1:, 0]
        np.testing.assert_allclose(before[:, 0], stocks.iloc[:, 1:] @ w / w.sum(), atol=1e-12)
        # Missing 1/11 of the first basket can be renormalized, missing 4/11 cannot.
        stocks.loc[stocks.index[:2], "e"] = np.nan
        stocks.loc[stocks.index[1], "b"] = np.nan
        current = dict(theme_risk.peer_portfolios(stocks, self.weights, key))["a"]
        self.assertAlmostEqual(current[0, 0], (stocks.iloc[0, 1:] * w).sum() / 10)
        self.assertTrue(np.isnan(current[1, 0]))
        with self.assertRaisesRegex(ValueError, "对齐"):
            dict(theme_risk.peer_portfolios(stocks, self.weights.iloc[::-1], key))

    def test_market_partial_slopes_match_separate_regressions(self):
        stocks = self.panel.stocks.copy()
        stocks.loc[stocks.index[-5:], "a"] = np.nan
        market = self.panel.factors[risk.MARKET]
        table = theme_risk.exposures(stocks, market, self.weights, self.codes, 250)
        for company in self.codes:
            for j, w in enumerate(self.weights.to_numpy().T):
                weights = w.copy()
                weights[self.codes.get_loc(company)] = 0
                y = stocks[company].to_numpy()
                available = stocks.notna().to_numpy() @ weights
                theme = (stocks.fillna(0).to_numpy() @ weights) / available
                ok = np.isfinite(y) & (available >= 0.8 * weights.sum())
                model = sm.OLS(y[ok], sm.add_constant(np.c_[market[ok], theme[ok]])).fit()
                self.assertAlmostEqual(table.loc[company].iloc[j], model.params[-1], places=11)
        with self.assertRaisesRegex(ValueError, "事前日历"):
            theme_risk.exposures(stocks, market.iloc[::-1], self.weights, self.codes, 250)

    def test_peers_exclude_the_entire_stage_sample(self):
        data = pd.DataFrame(
            {"主表可用": True, "行业参考": "one", MAIN: [-100.0, 80.0, 2.0, 4.0, 6.0, 10.0]},
            index=self.codes,
        )
        result = risk.industry_car(data, self.codes[:2])
        np.testing.assert_allclose(result, [-105.5, 74.5])
        data.loc[["e", "f"], "主表可用"] = False
        self.assertTrue(risk.industry_car(data, self.codes[:2]).isna().all())

    def test_weights_preserve_zeros_and_validate_membership(self):
        membership = pd.Series(
            ["甲、乙", "甲", "乙"], index=["000010.SZ", "000011.SZ", "600000.SH"]
        )
        entries = pd.DataFrame(
            {
                "代码": ["000010", "000010", "000011", "600000"],
                "基金主题": ["甲", "乙", "甲", "乙"],
                "权重百分比": [2, 3, 1, 4],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "holdings.csv"
            entries.to_csv(path, index=False)
            w = theme_risk.read_weights(path, membership)
            self.assertEqual(w.at["000011.SZ", "乙"], 0)
            self.assertEqual(w.at["000010.SZ", "甲"], 2)
            with self.assertRaisesRegex(ValueError, "清单"):
                theme_risk.read_weights(path, membership.replace("甲", "乙"))
            pd.concat([entries, entries.iloc[:1]]).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "重复"):
                theme_risk.read_weights(path, membership)


if __name__ == "__main__":
    unittest.main()
