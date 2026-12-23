"""Fast, clearly labelled synthetic demonstration of the modelling workflow."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.wrangle import clean_files  # noqa: I001


NEIGHBOURHOODS = ["Palermo", "Belgrano", "Recoleta", "Boca", "Once", "Caballito"]


def generate_synthetic_listings(n: int = 180, seed: int = 42) -> pd.DataFrame:
    """Create schema-compatible listings; values are fictional and not course data."""
    rng = np.random.default_rng(seed)
    neighbourhood = rng.choice(NEIGHBOURHOODS, size=n)
    surface = rng.uniform(35, 180, size=n).round(1)
    lat = rng.normal(-34.60, 0.06, size=n).round(6)
    lon = rng.normal(-58.42, 0.07, size=n).round(6)
    effects = (
        pd.Series(neighbourhood)
        .map(
            {
                name: effect
                for name, effect in zip(
                    NEIGHBOURHOODS, [40_000, 32_000, 36_000, -12_000, -8_000, 14_000]
                )
            }
        )
        .to_numpy()
    )
    price = 1_850 * surface + effects + rng.normal(0, 18_000, size=n)
    price = np.maximum(price, 20_000).round(2)

    frame = pd.DataFrame(
        {
            "place_with_parent_names": [
                f"|Argentina|Capital Federal|{name}|" for name in neighbourhood
            ],
            "property_type": "apartment",
            "price_aprox_usd": price,
            "surface_covered_in_m2": surface,
            "lat-lon": [f"{a},{o}" for a, o in zip(lat, lon)],
        }
    )
    for column in [
        "floor",
        "expenses",
        "rooms",
        "price",
        "price_aprox_local_currency",
        "price_usd_per_m2",
        "price_per_m2",
        "operation",
        "currency",
        "properati_url",
        "surface_total_in_m2",
    ]:
        frame[column] = 1
    return frame


def prepare_synthetic_data(seed: int = 42) -> pd.DataFrame:
    """Run the same cleaning logic used for the real listing files."""
    raw = generate_synthetic_listings(seed=seed)
    temp_dir = Path(__file__).resolve().parents[1] / ".synthetic_demo_tmp"
    temp_dir.mkdir(exist_ok=True)
    path = temp_dir / "synthetic_listings.csv"
    try:
        raw.to_csv(path, index=False)
        return clean_files(str(path))
    finally:
        path.unlink(missing_ok=True)
        try:
            temp_dir.rmdir()
        except OSError:
            pass


def make_pipeline(model) -> Pipeline:
    numeric = ["surface_covered_in_m2", "lat", "lon"]
    categorical = ["neighborhood"]
    preprocess = ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric),
            ("neighborhood", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def evaluate_demo(data: pd.DataFrame, seed: int = 42) -> dict[str, dict[str, float]]:
    features = ["surface_covered_in_m2", "lat", "lon", "neighborhood"]
    x_train, x_test, y_train, y_test = train_test_split(
        data[features], data["price_aprox_usd"], test_size=0.2, random_state=seed
    )
    scores: dict[str, dict[str, float]] = {}
    baseline = np.full(len(y_test), y_train.mean())
    scores["Mean baseline"] = _metrics(y_test, baseline)
    for name, model in [
        ("Linear", LinearRegression()),
        ("Ridge", Ridge(alpha=1.0)),
        ("Lasso", Lasso(alpha=0.05, max_iter=100_000)),
    ]:
        pipeline = make_pipeline(model)
        pipeline.fit(x_train, y_train)
        scores[name] = _metrics(y_test, pipeline.predict(x_test))
    return scores


def _metrics(actual, predicted) -> dict[str, float]:
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": mean_squared_error(actual, predicted) ** 0.5,
        "R2": r2_score(actual, predicted),
    }


def main() -> None:
    data = prepare_synthetic_data()
    scores = evaluate_demo(data)
    print("SYNTHETIC DEMO (fictional listings; not real course data)")
    print(f"Rows after clean_files: {len(data)}")
    for name, metrics in scores.items():
        print(
            f"{name}: MAE=${metrics['MAE']:,.0f} | "
            f"RMSE=${metrics['RMSE']:,.0f} | R2={metrics['R2']:.3f}"
        )


if __name__ == "__main__":
    main()
