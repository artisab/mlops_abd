import pandas as pd

from src.analysis import PREDICTION_COLUMN
from src.make_predictions import add_predictions, select_new_rows
from src.train import FEATURES

def test_select_new_rows_excludes_records_from_train(raw_listings):
    train = raw_listings.iloc[:50]
    other_date = raw_listings.iloc[:10].assign(snapshot_date='2026-06-15') # те же объявления позже
    listings = pd.concat([raw_listings, other_date], ignore_index=True)
    result = select_new_rows(train, listings)

    train_keys = set(zip(train['listing_id'], train['snapshot_date']))
    assert not any(key in train_keys for key in zip(result['listing_id'], result['snapshot_date']))
    assert (result['snapshot_date'] == '2026-06-15').sum() == 10

def test_add_predictions_keeps_rows_and_adds_column(trained_pipeline, clean_listings):
    result = add_predictions(clean_listings, trained_pipeline)

    assert len(result) == len(clean_listings)
    assert PREDICTION_COLUMN in result.columns
    assert PREDICTION_COLUMN not in clean_listings.columns # исходная таблица не меняется
    assert (result[PREDICTION_COLUMN] > 0).all()
    assert set(FEATURES) <= set(result.columns)
