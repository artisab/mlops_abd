import numpy as np
import pandas as pd

from src.train import FEATURES, build_pipeline, numeric_features, regression_metrics, target

def test_prediction_count_matches_rows(trained_pipeline, clean_listings):
    predictions = trained_pipeline.predict(clean_listings[FEATURES])

    assert predictions.shape == (len(clean_listings),)
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()  # expm1 возвращает цену в фунтах, а не логарифм

def test_missing_values_and_unknown_category_are_handled(trained_pipeline, listing_row):
    rows = pd.DataFrame([listing_row,
                         {**listing_row, 'bathrooms': np.nan, 'beds': np.nan},
                         {**listing_row, 'property_type': 'Houseboat', 'neighbourhood_cleansed': 'Atlantis'}])

    predictions = trained_pipeline.predict(rows)

    assert predictions.shape == (3,)
    assert np.isfinite(predictions).all()

def test_extra_columns_are_ignored(trained_pipeline, clean_listings):
    with_extra = clean_listings  # содержит listing_id, snapshot_date и price
    only_features = clean_listings[FEATURES]

    np.testing.assert_allclose(trained_pipeline.predict(with_extra),
                               trained_pipeline.predict(only_features))

def test_imputer_learns_medians_only_from_fit_data(clean_listings):
    train, other = clean_listings.iloc[:40], clean_listings.iloc[40:]
    pipeline = build_pipeline(n_estimators=5).fit(train[FEATURES], train[target])

    imputer = pipeline.named_steps['prepare'].named_transformers_['numbers'].named_steps['fill']

    np.testing.assert_allclose(imputer.statistics_, train[numeric_features].median())
    assert not np.allclose(imputer.statistics_, other[numeric_features].median())

def test_preprocessor_output_has_one_row_per_object(trained_pipeline, clean_listings):
    transformed = trained_pipeline.named_steps['prepare'].transform(clean_listings[FEATURES])

    assert transformed.shape[0] == len(clean_listings)
    assert not np.isnan(transformed).any()

def test_build_pipeline_passes_hyperparameters():
    pipeline = build_pipeline(n_estimators=7, min_samples_leaf=4, max_features=0.5)
    forest = pipeline.named_steps['model'].regressor

    assert (forest.n_estimators, forest.min_samples_leaf, forest.max_features) == (7, 4, 0.5)

def test_regression_metrics_on_perfect_prediction():
    y = np.array([100.0, 150.0, 200.0])
    metrics = regression_metrics(y, y)

    assert metrics == {'MAE': 0.0, 'MedAE': 0.0, 'RMSE': 0.0, 'R2': 1.0}