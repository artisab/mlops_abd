import numpy as np
import pandas as pd
import pytest

from src.train import FEATURES, build_pipeline, clean_data, target

NEIGHBOURHOODS = ['Westminster', 'Camden', 'Hackney', 'Croydon']
PROPERTY_TYPES = ['Entire rental unit', 'Private room in home', 'Entire condo']
ROOM_TYPES     = ['Entire home/apt', 'Private room']

@pytest.fixture
def raw_listings():
    rng = np.random.default_rng(0)
    n = 80
    listing_ids = np.r_[np.arange(1000, 1060), rng.choice(np.arange(1000, 1060), n - 60, replace=False)]
    data = pd.DataFrame({'listing_id': listing_ids,
                         'snapshot_date': '2026-03-21',
                         'latitude': rng.normal(51.5, 0.05, n).round(5),
                         'longitude': rng.normal(-0.12, 0.08, n).round(5),
                         'accommodates': rng.integers(1, 7, n),
                         'bathrooms': rng.choice([1.0, 1.5, 2.0], n),
                         'bedrooms': rng.choice([1.0, 2.0, 3.0], n),
                         'beds': rng.choice([1.0, 2.0, 3.0], n),
                         'minimum_nights': rng.choice([1.0, 2.0, 3.0, 30.0], n),
                         'neighbourhood_cleansed': rng.choice(NEIGHBOURHOODS, n),
                         'property_type': rng.choice(PROPERTY_TYPES, n),
                         'room_type': rng.choice(ROOM_TYPES, n)})
    data[target] = np.round(np.exp(3.8 + 0.25 * data['accommodates'] + rng.normal(0, 0.3, n)), 1)
    data.loc[[3, 17], 'bathrooms'] = np.nan
    data.loc[[5, 40], 'beds'] = np.nan
    data.loc[10, target] = np.nan
    data.loc[11, target] = 0.0
    return data

@pytest.fixture
def clean_listings(raw_listings):
    return clean_data(raw_listings)

@pytest.fixture(scope='session')
def trained_pipeline():
    rng = np.random.default_rng(1)
    n = 120
    data = pd.DataFrame({'latitude': rng.normal(51.5, 0.05, n),
                         'longitude': rng.normal(-0.12, 0.08, n),
                         'accommodates': rng.integers(1, 7, n),
                         'bathrooms': rng.choice([1.0, 2.0, np.nan], n, p=[0.6, 0.3, 0.1]),
                         'bedrooms': rng.choice([1.0, 2.0, 3.0], n),
                         'beds': rng.choice([1.0, 2.0, np.nan], n, p=[0.6, 0.3, 0.1]),
                         'minimum_nights': rng.choice([1.0, 2.0, 30.0], n),
                         'neighbourhood_cleansed': rng.choice(NEIGHBOURHOODS, n),
                         'property_type': rng.choice(PROPERTY_TYPES, n),
                         'room_type': rng.choice(ROOM_TYPES, n)})
    y = np.exp(3.8 + 0.25 * data['accommodates'] + rng.normal(0, 0.3, n))
    pipeline = build_pipeline(n_estimators=10, min_samples_leaf=2)
    pipeline.fit(data[FEATURES], y)
    return pipeline

@pytest.fixture
def listing_row():
    return {'latitude': 51.5141, 'longitude': -0.1768, 'accommodates': 4,
            'bathrooms': 1.0, 'bedrooms': 2.0, 'beds': 2.0, 'minimum_nights': 2.0,
            'neighbourhood_cleansed': 'Westminster', 'property_type': 'Entire rental unit',
            'room_type': 'Entire home/apt'}