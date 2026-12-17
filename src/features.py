"""Stateless freight feature calculations."""

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar


COORDINATES = ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon")


def numeric(frame, name):
    if name not in frame:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    return pd.to_numeric(frame[name], errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)


def valid_coordinates(frame, side):
    lat, lon = (numeric(frame, f"{side}_{axis}") for axis in ("lat", "lon"))
    valid = lat.abs().le(90) & lon.abs().le(180)
    return lat.where(valid), lon.where(valid)


def distance_features(distance):
    miles = distance.where(distance.gt(0))
    return {"distance": miles, "log_distance": np.log1p(miles), "sqrt_distance": np.sqrt(miles)}


def geographic_features(pickup_lat, pickup_lon, delivery_lat, delivery_lon, road_distance):
    delta_lat = delivery_lat - pickup_lat
    delta_lon = (delivery_lon - pickup_lon + 180) % 360 - 180
    a = (np.sin(np.deg2rad(delta_lat) / 2) ** 2 +
         np.cos(np.deg2rad(pickup_lat)) * np.cos(np.deg2rad(delivery_lat)) *
         np.sin(np.deg2rad(delta_lon) / 2) ** 2)
    direct = 2 * 3958.76 * np.arcsin(np.sqrt(a.clip(0, 1)))
    return dict(zip(COORDINATES, (pickup_lat, pickup_lon, delivery_lat, delivery_lon))) | {
        "delta_lat": delta_lat, "delta_lon": delta_lon, "haversine_miles": direct,
        "road_to_haversine": road_distance.where(road_distance.gt(0)) / direct.where(direct.gt(0)),
    }


def calendar_features(dates):
    dow = dates.dt.dayofweek
    day_angle = 2 * np.pi * dow / 7
    annual_angle = 2 * np.pi * (dates.dt.dayofyear - 1) / np.where(dates.dt.is_leap_year, 366, 365)
    holidays = USFederalHolidayCalendar().holidays(dates.min().normalize(), dates.max().normalize())
    return {
        "day_of_week": dow, "is_weekend": dow.ge(5).astype("int8"),
        "day_of_week_sin": np.sin(day_angle), "day_of_week_cos": np.cos(day_angle),
        "annual_sin": np.sin(annual_angle), "annual_cos": np.cos(annual_angle),
        "is_us_federal_holiday_observed": dates.dt.normalize().isin(holidays).astype("int8"),
    }
