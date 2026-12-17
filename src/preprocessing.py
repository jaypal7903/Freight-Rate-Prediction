"""Fold-local feature transformation for full and reduced input schemas."""

from dataclasses import dataclass

import pandas as pd

from src.data import DECEMBER_COLUMNS
from src.features import calendar_features, distance_features, geographic_features, numeric, valid_coordinates


UNKNOWN = "__UNKNOWN__"
CATEGORY_COLUMNS = ("equipment", "pickup", "delivery")


@dataclass(frozen=True)
class FeatureConfig:
    negative_weight_policy: str = "missing"
    include_market_index: bool = False
    include_quote_signal: bool = False
    use_supplied_coordinates: bool = False

    def __post_init__(self):
        if self.negative_weight_policy not in {"missing", "absolute"}:
            raise ValueError("Unknown negative weight policy")


def directional_lane(frame):
    # Length-prefix the pickup to prevent collisions if a city contains a delimiter.
    pickup = frame.pickup.astype("string")
    return pickup.str.len().astype("string") + ":" + pickup + frame.delivery.astype("string")


class FreightPreprocessor:
    def __init__(self, config=None):
        self.config = FeatureConfig() if config is None else config

    def _weight(self, frame):
        raw = numeric(frame, "weight")
        candidate = raw.abs() if self.config.negative_weight_policy == "absolute" else raw
        return raw, candidate.where(candidate.gt(0))

    @staticmethod
    def _validate(frame):
        missing = set(DECEMBER_COLUMNS) - set(frame)
        if missing:
            raise ValueError(f"Required features missing: {sorted(missing)}")
        dates = pd.to_datetime(frame.date, errors="raise")
        if dates.isna().any() or frame.empty:
            raise ValueError("Feature input must have rows and valid dates")
        return dates

    def fit(self, train):
        self._validate(train)
        _, weight = self._weight(train)
        self.weight_median_ = weight.median() if weight.notna().any() else float("nan")
        self.categories_ = {name: set(train[name].dropna().astype(str)) for name in CATEGORY_COLUMNS}
        self.lanes_ = set(directional_lane(train).dropna())
        points = []
        for side in ("pickup", "delivery"):
            lat, lon = valid_coordinates(train, side)
            points.append(pd.DataFrame({"city": train[side], "lat": lat, "lon": lon}))
        points = pd.concat(points).dropna().drop_duplicates()
        unique = points.loc[~points.city.duplicated(keep=False)].set_index("city")
        self.city_coordinates_ = unique
        return self

    def _coordinates(self, frame, side):
        lat, lon = (frame[side].map(self.city_coordinates_[axis]) for axis in ("lat", "lon"))
        if self.config.use_supplied_coordinates:
            supplied_lat, supplied_lon = valid_coordinates(frame, side)
            return supplied_lat.combine_first(lat), supplied_lon.combine_first(lon)
        return lat, lon

    def transform(self, frame):
        if not hasattr(self, "categories_"):
            raise ValueError("Fit the preprocessor on the training partition first")
        dates = self._validate(frame)
        derived = distance_features(numeric(frame, "distance"))
        raw, weight = self._weight(frame)
        weight = weight.fillna(self.weight_median_)
        derived.update({
            "weight": weight, "weight_missing": raw.isna().astype("int8"),
            "weight_nonpositive": raw.le(0).astype("int8"),
            "weight_distance": weight * derived["distance"] / 1_000_000,
        })
        for name in CATEGORY_COLUMNS:
            values = frame[name].astype("string")
            derived[name] = values.where(values.isin(self.categories_[name]), UNKNOWN)
        lanes = directional_lane(frame)
        derived["lane"] = lanes.where(lanes.isin(self.lanes_), UNKNOWN)
        derived.update(geographic_features(
            *self._coordinates(frame, "pickup"), *self._coordinates(frame, "delivery"), derived["distance"]
        ))
        derived.update(calendar_features(dates))
        for name, enabled in (("market_index", self.config.include_market_index),
                              ("quote_signal", self.config.include_quote_signal)):
            if enabled:
                values = numeric(frame, name)
                derived[name] = values
                derived[f"{name}_missing"] = values.isna().astype("int8")
        return pd.DataFrame(derived, index=frame.index)
