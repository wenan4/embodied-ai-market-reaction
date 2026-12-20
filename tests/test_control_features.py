"""Synthetic point-in-time controls and offline tests of the opt-in fetcher."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from market import control_features as features, supplement as src
from market.events import CUTOFF, PRE
from market.snapshot import save_json


def example():
    common = {
        "SECURITY_CODE": "000001",
        "NOTICE_DATE": "2026-10-29",
        "REPORT_DATE": src.QUARTER,
        "UPDATE_DATE": CUTOFF,
    }
    return {
        src.VALUATION: {
            "SECURITY_CODE": "000001",
            "TRADE_DATE": CUTOFF,
            "CLOSE_PRICE": 10.0,
            "TOTAL_MARKET_CAP": 100000,
            "NOTLIMITED_MARKETCAP_A": 80000,
            "TOTAL_SHARES": 10000,
            "FREE_SHARES_A": 8000,
            "PB_MRQ": 2.0,
            "PE_TTM": -20.0,
        },
        src.INCOME: {**common, "TOTAL_OPERATE_INCOME": 400, "RESEARCH_EXPENSE": 20},
        src.CASHFLOW: {**common, "NETCASH_OPERATE": -7},
        src.VOLUME: {"SECURITY_CODE": "000001", "day": CUTOFF, "close": "10", "volume": "200"},
    }


class ExtraFeatures(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.extra = self.folder / "supplement"
        self.extra.mkdir()
        (self.folder / "行情").mkdir()
        self.codes = pd.Index(["000001.SZ"])
        save_json(self.folder / "balance.json", {"000001": {"TOTAL_ASSETS": 1000}})
        save_json(
            self.folder / "profit.json",
            {"000001": {"TOTAL_OPERATE_INCOME": 400, "PARENT_NETPROFIT": -15}},
        )
        for name, row in example().items():
            save_json(self.extra / f"{name}.json", {"000001": row})
        self.input = pd.DataFrame(
            {
                "date": list(PRE) + ["2026-11-10"],
                "close": np.linspace(9, 11, 22),
                "volume": [1.0] * 16 + [2.0] * 6,
                "field": "qfqday",
            }
        )
        for code in ("000001", "000300"):
            self.input.to_csv(self.folder / f"行情/{code}.csv", index=False)

    def test_formulas_and_exclusion_of_future_quotes(self):
        table, reasons = features.build(self.folder, self.codes, self.extra)
        self.assertEqual(reasons, {})
        self.assertEqual(table.shape, (1, 12))
        expected = [
            1.0,
            (self.input.close[20] / self.input.close[15] - 1) * 100,
            np.log(2),
            np.log(0.4),
            np.arcsinh(-15 / 400),
            np.log(100000),
            0.8,
            np.log(2),
            -0.05,
            np.log1p(2.5),
            0.05,
            -0.007,
        ]
        np.testing.assert_allclose(table.iloc[0], expected)
        self.input.loc[21, ["volume", "close"]] = [1e8, 1e9]
        self.input.to_csv(self.folder / "行情/000001.csv", index=False)
        newer, _ = features.build(self.folder, self.codes, self.extra)
        pd.testing.assert_frame_equal(table, newer)
        basic, _ = features.build(self.folder, self.codes, None)
        pd.testing.assert_frame_equal(basic, table.iloc[:, :5])

    def test_late_revision_not_used_and_hash_changes(self):
        before = features.source_digest(self.folder, self.codes, self.extra)
        late = dict(example()[src.INCOME], UPDATE_DATE="2026-11-10")
        save_json(self.extra / f"{src.INCOME}.json", {"000001": late})
        table, reasons = features.build(self.folder, self.codes, self.extra)
        self.assertEqual(sum(reasons.values()), 1)
        self.assertTrue(table[features.INNOVATION].isna().all().all())
        self.assertNotEqual(before, features.source_digest(self.folder, self.codes, self.extra))

    def test_structural_errors_fail_closed(self):
        for table, column, value in [
            (src.INCOME, "SECURITY_CODE", "000002"),
            (src.INCOME, "TOTAL_OPERATE_INCOME", 450),
            (src.CASHFLOW, "REPORT_DATE", "2026-06-30"),
            (src.VALUATION, "TOTAL_MARKET_CAP", 9999),
            (src.VOLUME, "day", "2026-11-10"),
            (src.VOLUME, "volume", "300"),
            (src.VOLUME, "close", "9.5"),
        ]:
            data = example()
            data[table][column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                features.extra_controls(
                    {k: {"000001": v} for k, v in data.items()}, "000001", 400, 1000, 2
                )

    def test_share_and_lot_inputs_yield_same_turnover(self):
        q, d = example()[src.VALUATION], example()[src.VOLUME]
        self.assertEqual(features.market_controls(q, d, 2), features.market_controls(q, d, 200))
        self.assertTrue(np.isnan(features.market_controls(dict(q, PE_TTM=0), d, 200)[3]))


class SourceTests(unittest.TestCase):
    def test_interrupted_batch_preserves_previous_file(self):
        # Exercise atomic replacement on the same volume as the project workspace.
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            path = Path(tmp) / "sample.json"
            src._checkpoint(path, {"known": 1})
            with patch.object(src, "save_json", side_effect=OSError("interrupted")):
                with self.assertRaises(OSError):
                    src._checkpoint(path, {"new": 2})
            self.assertEqual(src.load_json(path), {"known": 1})
            src._checkpoint(path, {"known": 1, "new": 2})
            self.assertEqual(src.load_json(path), {"known": 1, "new": 2})

    def test_collection_reuses_completed_records(self):
        data = example()
        with (
            tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp,
            patch.object(src, "sleep"),
            patch.object(src, "keyed", return_value=pd.DataFrame(index=["000001.SZ"])),
            patch.object(src.requests, "Session") as connect,
        ):

            def response(url, params, timeout):
                result = Mock()
                if url == src.CENTRE:
                    self.assertIn("000001", params["filter"])
                    row = data[params["reportName"]]
                    result.json.return_value = {
                        "success": True,
                        "result": {"count": 1, "data": [row]},
                    }
                else:
                    self.assertEqual(params["symbol"], "sz000001")
                    result.json.return_value = [data[src.VOLUME], {"day": "2026-11-17"}]
                return result

            session = connect.return_value.__enter__.return_value
            session.get.side_effect = response
            src.collect(Path(tmp))
            src.collect(Path(tmp))
            self.assertEqual(session.get.call_count, 4)
            self.assertEqual(len(list(Path(tmp).glob("*.json"))), 4)

    def test_duplicate_partial_and_wrong_period(self):
        row = example()[src.INCOME]
        for items, total in [([row, row], 2), ([row], 2), ([dict(row, REPORT_DATE=CUTOFF)], 1)]:
            session = Mock()
            session.get.return_value.json.return_value = {
                "success": True,
                "result": {"data": items, "count": total},
            }
            with self.assertRaises(ValueError):
                src.request_rows(session, src.INCOME, ["000001"])
