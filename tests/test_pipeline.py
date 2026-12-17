import unittest
from datetime import timedelta

import numpy as np
import pandas as pd

from src.data import DECEMBER, DECEMBER_COLUMNS, DEVELOPMENT, load_features, load_labels
from src.preprocessing import FeatureConfig, FreightPreprocessor, UNKNOWN
from src.splits import DEVELOPMENT_FOLDS, LOCKED_HOLDOUT, city_cold_start


def fixture():
    return pd.DataFrame({
        "load_id": ["TR-1", "TR-2", "TR-3"],
        "pickup": ["A", "A", "B"], "delivery": ["B", "B", "C"],
        "distance": [180, 190, 120], "equipment": ["Dry Van"] * 3,
        "weight": [20_000, -40_000, np.nan], "date": ["2025-01-01"] * 3,
        "pickup_lat": [40, 40, 41], "pickup_lon": [-85, -85, -83],
        "delivery_lat": [41, 41, 42], "delivery_lon": [-83, -83, -82],
        "market_index": [1.2, np.nan, 1.0], "quote_signal": [2, 3, 4],
        "posted_rate": [250, 400, 300],
    }, index=[10, 20, 30])


class PreprocessingTests(unittest.TestCase):
    def test_negative_missing_zero_and_fold_median(self):
        train = fixture()
        incoming = train.assign(weight=[0.0, -12_000.0, np.nan])
        default = FreightPreprocessor().fit(train)
        transformed = default.transform(incoming)
        self.assertEqual(transformed.weight.tolist(), [20_000] * 3)
        self.assertEqual(transformed.weight_missing.tolist(), [0, 0, 1])
        self.assertEqual(transformed.weight_nonpositive.tolist(), [1, 1, 0])
        absolute = FreightPreprocessor(FeatureConfig(negative_weight_policy="absolute")).fit(train)
        self.assertEqual(absolute.transform(incoming).weight.tolist(), [30_000, 12_000, 30_000])

    def test_unseen_city_and_known_cities_on_unseen_directional_lane(self):
        train = fixture()
        incoming = train.assign(pickup=["X", "B", "A"], delivery=["B", "A", "B"])
        features = FreightPreprocessor().fit(train).transform(incoming)
        self.assertEqual(features.pickup.tolist(), [UNKNOWN, "B", "A"])
        self.assertEqual(features.delivery.tolist(), ["B", UNKNOWN, "B"])
        self.assertEqual(features.lane.tolist(), [UNKNOWN, UNKNOWN, "1:AB"])
        self.assertTrue(np.isnan(features.loc[10, "haversine_miles"]))
        self.assertEqual(features.loc[20, "delivery_lat"], 40)
        reverse = pd.concat([train, train.iloc[[0]].assign(pickup="C", delivery="A",
            pickup_lat=42, pickup_lon=-82, delivery_lat=40, delivery_lon=-85)], ignore_index=True)
        known_cities = FreightPreprocessor().fit(reverse).transform(incoming)
        self.assertEqual(known_cities.loc[20, "delivery"], "A")
        self.assertEqual(known_cities.loc[20, "lane"], UNKNOWN)

    def test_optional_features_are_missing_when_unavailable(self):
        train = fixture()
        processor = FreightPreprocessor(FeatureConfig(include_market_index=True, include_quote_signal=True)).fit(train)
        self.assertEqual(processor.transform(train).market_index_missing.tolist(), [0, 1, 0])
        reduced = processor.transform(train.loc[:, list(DECEMBER_COLUMNS)])
        for column in ("market_index", "quote_signal"):
            self.assertTrue(reduced[column].isna().all())
            self.assertTrue(reduced[f"{column}_missing"].eq(1).all())
        self.assertNotIn("market_index", FreightPreprocessor().fit(train).transform(train))

    def test_feature_parity_and_holiday(self):
        train = fixture()
        processor = FreightPreprocessor().fit(train)
        expected = processor.transform(train)
        pd.testing.assert_frame_equal(expected, processor.transform(train.loc[:, list(DECEMBER_COLUMNS)]))
        self.assertEqual(expected.index.tolist(), train.index.tolist())
        self.assertNotIn("load_id", expected)
        self.assertNotIn("posted_rate", expected)
        self.assertTrue(expected.is_us_federal_holiday_observed.eq(1).all())
        self.assertTrue(expected.haversine_miles.gt(0).all())
        self.assertTrue(np.isfinite(expected.road_to_haversine).all())

    def test_actual_december_has_same_columns_and_all_rows(self):
        train, _ = DEVELOPMENT_FOLDS[0].partition(load_features(DEVELOPMENT))
        processor = FreightPreprocessor().fit(train)
        transformed = processor.transform(load_features(DECEMBER))
        self.assertEqual(len(transformed), 31)
        self.assertEqual(list(transformed), list(processor.transform(train.iloc[:1])))
        self.assertTrue(transformed.haversine_miles.notna().all())


class ChronologicalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full = load_features(DEVELOPMENT)

    def test_expanding_windows_and_locked_dates(self):
        sizes = [(19_110, 9_696), (28_806, 9_671), (38_477, 9_523)]
        for window, expected in zip((*DEVELOPMENT_FOLDS, LOCKED_HOLDOUT), sizes):
            train, evaluation = window.partition(self.full)
            self.assertEqual((len(train), len(evaluation)), expected)
            self.assertLess(train.date.max(), evaluation.date.min())
            self.assertEqual(evaluation.date.min(), pd.Timestamp(window.train_end))
            self.assertEqual(evaluation.date.max().date(),
                             pd.Timestamp(window.evaluation_end).date() - timedelta(days=1))
            self.assertFalse(set(train.date) & set(evaluation.date))
            self.assertFalse(set(train.load_id) & set(evaluation.load_id))
        with self.assertRaisesRegex(ValueError, "labels are locked"):
            load_labels(evaluation)

    def test_cold_start_is_deterministic_and_covers_both_roles(self):
        train, evaluation = DEVELOPMENT_FOLDS[-1].partition(self.full)
        cold_train, cold_eval, cities = city_cold_start(train, evaluation)
        _, _, repeated = city_cold_start(train, evaluation.iloc[::-1])
        self.assertEqual(cities, repeated)
        self.assertEqual(len(cities), 8)
        self.assertFalse(cold_train.pickup.isin(cities).any() or cold_train.delivery.isin(cities).any())
        self.assertTrue((cold_eval.pickup.isin(cities) | cold_eval.delivery.isin(cities)).all())
        self.assertLess(cold_train.date.max(), cold_eval.date.min())
