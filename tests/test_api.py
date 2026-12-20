import json
import pandas as pd
import pytest
from fastapi.testclient import TestClient
import src.api as api
from src.train import save_pipeline

@pytest.fixture
def client(trained_pipeline, tmp_path, monkeypatch):
    model_path = tmp_path / 'model.pkl'
    save_pipeline(trained_pipeline, model_path)
    info_path = tmp_path / 'metrics.json'
    info_path.write_text(json.dumps({'trained_at': '2026-12-20T10:00:00+00:00'}), encoding='utf-8')

    monkeypatch.setattr(api, 'MODEL_PATH', model_path)
    monkeypatch.setattr(api, 'INFO_PATH', info_path)
    with TestClient(api.app) as test_client:
        yield test_client

def test_predict_returns_price(client, trained_pipeline, listing_row):
    response = client.post('/predict', json=listing_row)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {'price', 'currency', 'model_trained_at'}
    assert body['currency'] == 'GBP'
    assert body['model_trained_at'] == '2026-12-20T10:00:00+00:00'
    expected = trained_pipeline.predict(pd.DataFrame([listing_row]))[0]
    assert body['price'] == pytest.approx(expected, abs=0.01)

def test_predict_accepts_nulls_and_unknown_category(client, listing_row):
    row = {**listing_row, 'bathrooms': None, 'beds': None, 'property_type': 'Houseboat'}
    response = client.post('/predict', json=row)

    assert response.status_code == 200
    assert response.json()['price'] > 0

@pytest.mark.parametrize('change', [{'accommodates': '4'}, # строка вместо числа
                                    {'accommodates': 0},   # вне допустимого диапазона
                                    {'latitude': 120.0},   # невозможная широта
                                    {'price': 100.0},      # лишнее поле, цена модели не передаётся
                                    {'room_type': ''}])    # пустая категория
def test_predict_rejects_invalid_input(client, listing_row, change):
    response = client.post('/predict', json={**listing_row, **change})

    assert response.status_code == 422

def test_predict_rejects_missing_required_field(client, listing_row):
    row = {key: value for key, value in listing_row.items() if key != 'room_type'}

    assert client.post('/predict', json=row).status_code == 422

def test_predict_batch_returns_one_price_per_row(client, listing_row):
    rows = [listing_row, {**listing_row, 'accommodates': 2}, {**listing_row, 'beds': None}]
    response = client.post('/predict-batch', json={'rows': rows})

    assert response.status_code == 200
    assert response.json()['count'] == 3
    assert len(response.json()['predictions']) == 3

def test_health_and_model_info(client):
    assert client.get('/health').json() == {'status': 'ok', 'model_loaded': True}
    assert client.get('/model').json()['features'] == api.FEATURES

def test_api_does_not_start_without_model(tmp_path, monkeypatch):
    monkeypatch.setattr(api, 'MODEL_PATH', tmp_path / 'absent.pkl')
    monkeypatch.setattr(api, 'INFO_PATH', tmp_path / 'absent.json')

    with pytest.raises(RuntimeError, match='Модель не найдена'):
        with TestClient(api.app):
            pass