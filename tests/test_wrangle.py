from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.wrangle import DROP_COLS, clean_files, filter_df, modify_cols, outliers_df


def listing_frame() -> pd.DataFrame:
    rows = []
    surfaces = [40, 60, 80, 100, 120]
    for index, surface in enumerate(surfaces):
        rows.append(
            {
                "place_with_parent_names": f"|Argentina|Capital Federal|Neighbourhood {index}|",
                "property_type": "apartment",
                "price_aprox_usd": 100_000 + index * 10_000,
                "surface_covered_in_m2": surface,
                "lat-lon": f"-34.{500 + index},-58.{400 + index}",
                "floor": index + 1,
                "expenses": 1000 + index,
                "rooms": 2,
                "price": 100_000 + index,
                "price_aprox_local_currency": 1_000_000 + index,
                "price_usd_per_m2": 2000 + index,
                "price_per_m2": 2100 + index,
                "operation": "sell",
                "currency": "USD",
                "properati_url": f"https://example.test/{index}",
                "surface_total_in_m2": surface + 5,
            }
        )
    return pd.DataFrame(rows)


def test_filter_df_keeps_only_capital_federal_apartments_below_price_limit():
    data = listing_frame()
    data.loc[0, "place_with_parent_names"] = "|Argentina|Buenos Aires|Palermo|"
    data.loc[1, "property_type"] = "house"
    data.loc[2, "price_aprox_usd"] = 400_000

    result = filter_df(data)

    assert len(result) == 2
    assert result["property_type"].eq("apartment").all()
    assert result["price_aprox_usd"].lt(400_000).all()
    assert result["place_with_parent_names"].str.contains("Capital Federal").all()


def test_filter_df_handles_missing_location_without_matching():
    data = listing_frame()
    data.loc[0, "place_with_parent_names"] = np.nan

    assert len(filter_df(data)) == len(data) - 1


def test_outliers_df_keeps_central_eighty_percent_by_surface():
    data = listing_frame()
    data.loc[:, "surface_covered_in_m2"] = [1, 40, 60, 80, 100]

    result = outliers_df(data)

    assert result["surface_covered_in_m2"].tolist() == [40, 60, 80]
    assert result["surface_covered_in_m2"].between(40, 80).all()


def test_outliers_df_uses_inclusive_quantile_bounds():
    data = listing_frame()
    data.loc[:, "surface_covered_in_m2"] = [10, 20, 30, 40, 50]

    result = outliers_df(data)

    assert result["surface_covered_in_m2"].tolist() == [20, 30, 40]
    assert result["surface_covered_in_m2"].between(14, 46).all()
    assert len(result) == 3


def test_modify_cols_extracts_coordinates_and_neighborhood():
    result = modify_cols(listing_frame().iloc[[0]])

    assert result.loc[0, "lat"] == pytest.approx(-34.5)
    assert result.loc[0, "lon"] == pytest.approx(-58.4)
    assert result.loc[0, "neighborhood"] == "Neighbourhood 0"


def test_modify_cols_preserves_original_columns_until_drop_stage():
    result = modify_cols(listing_frame())

    assert {
        "lat-lon",
        "place_with_parent_names",
        "lat",
        "lon",
        "neighborhood",
    }.issubset(result.columns)


def test_clean_files_merges_filters_and_returns_model_columns(tmp_path: Path):
    first = listing_frame().iloc[:3]
    second = listing_frame().iloc[3:]
    first.to_csv(tmp_path / "part-1.csv", index=False)
    second.to_csv(tmp_path / "part-2.csv", index=False)

    result = clean_files(str(tmp_path / "*.csv"))

    expected = {
        "price_aprox_usd",
        "surface_covered_in_m2",
        "lat",
        "lon",
        "neighborhood",
    }
    assert expected.issubset(result.columns)
    assert not set(DROP_COLS).intersection(result.columns)
    assert not result.isna().any().any()
    assert len(result) == 3


def test_clean_files_resets_index_after_filtering(tmp_path: Path):
    data = listing_frame()
    data.loc[0, "price_aprox_usd"] = 500_000
    data.to_csv(tmp_path / "listings.csv", index=False)

    result = clean_files(str(tmp_path / "*.csv"))

    assert result.index.tolist() == list(range(len(result)))


def test_clean_files_drops_rows_with_missing_values(tmp_path: Path):
    data = listing_frame()
    data.loc[2, "surface_covered_in_m2"] = np.nan
    data.to_csv(tmp_path / "listings.csv", index=False)

    result = clean_files(str(tmp_path / "*.csv"))

    assert not result.isna().any().any()
    assert len(result) < len(listing_frame())
