from src.demo_synthetic import (
    evaluate_demo,
    generate_synthetic_listings,
    prepare_synthetic_data,
)


def test_generate_synthetic_listings_matches_required_schema():
    data = generate_synthetic_listings(n=30)

    assert len(data) == 30
    assert data["property_type"].eq("apartment").all()
    assert data["place_with_parent_names"].str.contains("Capital Federal").all()
    assert data["price_aprox_usd"].gt(0).all()
    assert {"lat-lon", "surface_covered_in_m2", "price_aprox_usd"}.issubset(
        data.columns
    )


def test_prepare_synthetic_data_uses_cleaning_pipeline():
    data = prepare_synthetic_data()

    assert len(data) > 100
    assert {"lat", "lon", "neighborhood"}.issubset(data.columns)
    assert data["neighborhood"].notna().all()


def test_evaluate_demo_returns_all_models_and_metrics():
    scores = evaluate_demo(prepare_synthetic_data())

    assert set(scores) == {"Mean baseline", "Linear", "Ridge", "Lasso"}
    for metrics in scores.values():
        assert set(metrics) == {"MAE", "RMSE", "R2"}
        assert metrics["MAE"] >= 0
        assert metrics["RMSE"] >= 0
