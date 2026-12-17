"""Read-only integrity and shape checks for the local assessment bundle."""

import csv
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT_HASHES = {
    "december-chart-inputs.csv": "d4a0cba969e315eae3c967268914960547dc6589568e07bf6182551bdc267e6e",
    "freight-rate-ml-assessment-1-.pdf": "dff42fcc5715c5dc52fc5410453f61539a1347f679f9d311f1443dd7c8e292b2",
    "readme.md": "dfc6ccd4843ed1c07e9d9ad131e23e755039fbe2f6e644a92677979a08c04028",
    "requirements.txt": "38523b081dfb40d36c12b1af29e6029023dbf0ceab7c55bd01ced7be3cb0f9ac",
    "score.py": "8da8b6bf3e39078f34c9998d14dcca4f7aa64ad5ddea1ce4449cd362168d2a28",
    "train-test.csv": "892980fd20bac7ac0ca4ec31d3981fca48d52dec88e4f02642ab955f1efb40fe",
    "validation-predictions-template.csv": "79de15adabcf807b8636b9b47ebe964d451fbcb343056c44a2c4b54a219891c6",
    "validation.csv": "f6cdc7c367b397b90b319fc7ad30fd0e1893fd6a714816dda54c303b0fe71151",
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def summarize(rows: list[dict[str, str]]) -> dict:
    dates = [date.fromisoformat(row["date"]) for row in rows]
    weights = [float(row["weight"]) for row in rows if row["weight"]]
    return {
        "rows": len(rows),
        "first_date": min(dates).isoformat(),
        "last_date": max(dates).isoformat(),
        "missing_weight": len(rows) - len(weights),
        "nonpositive_weight": sum(weight <= 0 for weight in weights),
        "missing_market_index": sum(not row["market_index"] for row in rows),
    }


def inspect_bundle(bundle: Path = ROOT / "other") -> dict:
    for name, expected_hash in INPUT_HASHES.items():
        path = bundle / name
        if not path.is_file():
            raise ValueError(f"Missing supplied file: {path}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f"Supplied file differs from the recorded copy: {path}")

    development = read_rows(bundle / "train-test.csv")
    validation = read_rows(bundle / "validation.csv")
    template = read_rows(bundle / "validation-predictions-template.csv")
    december = read_rows(bundle / "december-chart-inputs.csv")
    expected_ids = {f"TE-{index:06d}" for index in range(1, 12_001)}
    for rows in (validation, template):
        if len(rows) != len(expected_ids) or {row["load_id"] for row in rows} != expected_ids:
            raise ValueError("Validation and template must each contain the exact scorer ID set.")

    expected_dates = {date(2025, 12, 1) + timedelta(days=day) for day in range(31)}
    if len(december) != 31 or {date.fromisoformat(row["date"]) for row in december} != expected_dates:
        raise ValueError("December inputs must contain one row per day.")
    if any(row["predicted_rate"] for row in template + december):
        raise ValueError("Supplied templates must have blank predictions.")

    city_coverage = {}
    for field in ("pickup", "delivery"):
        seen = {row[field] for row in development}
        unseen = [row[field] for row in validation if row[field] not in seen]
        city_coverage[field] = {"unseen_rows": len(unseen), "distinct_unseen": len(set(unseen))}
    return {
        "verified_source_files": len(INPUT_HASHES),
        "development": summarize(development),
        "validation": summarize(validation),
        "validation_city_coverage": city_coverage,
        "december_rows": len(december),
        "december_features": [key for key in december[0] if key != "predicted_rate"],
    }


if __name__ == "__main__":
    try:
        print(json.dumps(inspect_bundle(), indent=2))
    except ValueError as error:
        raise SystemExit(str(error)) from error
