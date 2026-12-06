import json
import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

MODEL_PATH = Path(os.getenv('MODEL_PATH', 'models/model.pkl'))
INFO_PATH = MODEL_PATH.with_name('metrics.json')

numeric_features = ['latitude', 'longitude', 'accommodates', 'bathrooms',
                    'bedrooms', 'beds', 'minimum_nights']
categorical_features = ['neighbourhood_cleansed', 'property_type', 'room_type']
FEATURES = numeric_features + categorical_features

EXAMPLE = {'latitude': 51.5141, 'longitude': -0.1768, 'accommodates': 4,
           'bathrooms': 1.0, 'bedrooms': 2.0, 'beds': 2.0, 'minimum_nights': 2.0,
           'neighbourhood_cleansed': 'Westminster', 'property_type': 'Entire rental unit',
           'room_type': 'Entire home/apt'}

@asynccontextmanager
async def lifespan(app):
    if not MODEL_PATH.is_file():
        raise RuntimeError(f'Модель не найдена: {MODEL_PATH}. Сначала выполните обучение (сервис train)')
    with MODEL_PATH.open('rb') as file:
        app.state.model = pickle.load(file)
    expected = list(app.state.model.feature_names_in_)
    if expected != FEATURES:
        raise RuntimeError(f'Признаки модели {expected} не совпадают со схемой API {FEATURES}')
    app.state.info = json.loads(INFO_PATH.read_text(encoding='utf-8')) if INFO_PATH.is_file() else {}
    print('Модель загружена:', MODEL_PATH)
    yield

app = FastAPI(title='Airbnb London price API', version='1.0', lifespan=lifespan)

class ListingInput(BaseModel):
    '''
    Одно объявление. Пропуски в bathrooms, bedrooms, beds, minimum_nights допустимы - 
    их Pipeline заполнит медианой train. Незнакомые категории уйдут в infrequent
    '''
    model_config = ConfigDict(extra='forbid',
                              strict=True,
                              json_schema_extra={'examples': [EXAMPLE]})
    latitude: FiniteFloat = Field(ge=-90, le=90)
    longitude: FiniteFloat = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1, le=50)
    bathrooms: FiniteFloat | None = Field(default=None, ge=0)
    bedrooms: FiniteFloat | None = Field(default=None, ge=0)
    beds: FiniteFloat | None = Field(default=None, ge=0)
    minimum_nights: FiniteFloat | None = Field(default=None, ge=1)
    neighbourhood_cleansed: str = Field(min_length=1, max_length=100)
    property_type: str = Field(min_length=1, max_length=100)
    room_type: str = Field(min_length=1, max_length=100)

class BatchInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    rows: list[ListingInput] = Field(min_length=1, max_length=100)

class PredictionOutput(BaseModel):
    price: float
    currency: str
    model_trained_at: str | None

class BatchOutput(BaseModel):
    predictions: list[float]
    count: int
    currency: str
    model_trained_at: str | None

def to_frame(rows):
    '''
    Список словарей -> DataFrame в порядке признаков модели, none становится nan
    '''
    frame = pd.DataFrame(rows, columns=FEATURES)
    frame[numeric_features] = frame[numeric_features].astype(float)
    return frame

def predict_prices(rows):
    prices = app.state.model.predict(to_frame(rows))
    return [round(float(price), 2) for price in prices]

@app.get('/health')
def health():
    return {'status': 'ok', 'model_loaded': hasattr(app.state, 'model')}

@app.get('/model')
def model_info():
    return {'features': FEATURES, **app.state.info}

@app.post('/predict', response_model=PredictionOutput)
def predict(listing: ListingInput):
    price = predict_prices([listing.model_dump()])[0]
    return {'price': price, 'currency': 'GBP',
            'model_trained_at': app.state.info.get('trained_at')}

@app.post('/predict-batch', response_model=BatchOutput)
def predict_batch(batch: BatchInput):
    prices = predict_prices([row.model_dump() for row in batch.rows])
    return {'predictions': prices, 'count': len(prices), 'currency': 'GBP',
            'model_trained_at': app.state.info.get('trained_at')}