import json
import os
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (mean_absolute_error, median_absolute_error,
                             r2_score, root_mean_squared_error)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.s3_utils import get_s3_location, read_s3_csv

RANDOM_STATE = 42
target = 'price'
numeric_features = ['latitude', 'longitude', 'accommodates', 'bathrooms',
                    'bedrooms', 'beds', 'minimum_nights']
categorical_features = ['neighbourhood_cleansed', 'property_type', 'room_type']
FEATURES = numeric_features + categorical_features


def regression_metrics(y_true, y_pred):
    return {'MAE': float(mean_absolute_error(y_true, y_pred)),
            'MedAE': float(median_absolute_error(y_true, y_pred)),
            'RMSE': float(root_mean_squared_error(y_true, y_pred)),
            'R2': float(r2_score(y_true, y_pred))}


def main():
    load_dotenv('.env')
    MODEL_PATH = Path(os.getenv('MODEL_PATH', 'models/model.pkl'))
    S3_BUCKET, S3_KEY = get_s3_location()
    print(f'Источник: s3://{S3_BUCKET}/{S3_KEY}')
    print(f'Артефакт: {MODEL_PATH}')

    # 1. Данные, признаки и разбиение
    # в отличие от ноутбука, тут без запасного локального файла, ибо контейнер обязан читать из S3
    df_raw = read_s3_csv(S3_BUCKET, S3_KEY)
    missing_columns = [c for c in FEATURES + [target, 'listing_id'] if c not in df_raw.columns]
    if missing_columns:
        raise ValueError(f'В данных нет колонок: {missing_columns}')
    df = df_raw[df_raw[target].notna() & (df_raw[target] > 0)].reset_index(drop=True)
    print(f'Прочитано строк: {len(df_raw)}, после очистки цены: {len(df)}')

    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_val_idx, test_idx = next(outer.split(df, groups=df['listing_id']))
    train_val, test = df.iloc[train_val_idx], df.iloc[test_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RANDOM_STATE)
    train_idx, val_idx = next(inner.split(train_val, groups=train_val['listing_id']))
    train, val = train_val.iloc[train_idx], train_val.iloc[val_idx]

    X_train, y_train = train[FEATURES], train[target]
    X_test, y_test = test[FEATURES], test[target]
    print('train:', len(train))
    print('validation:', len(val))
    print('test:', len(test))

    # 2. ColumnTransformer: разная обработка для разных типов признаков
    numeric_pipeline = Pipeline([('fill', SimpleImputer(strategy='median')),
                                 ('scale', StandardScaler())])
    categorical_pipeline = Pipeline([('fill', SimpleImputer(strategy='constant', fill_value='missing')),
                                     ('encode', OneHotEncoder(handle_unknown='infrequent_if_exist',
                                                              min_frequency=20,
                                                              sparse_output=False))])
    preprocessor = ColumnTransformer([('numbers', numeric_pipeline, numeric_features),
                                      ('categories', categorical_pipeline, categorical_features)],
                                     remainder='drop')

    # 3. Целевая переменная внутри Pipeline
    model = TransformedTargetRegressor(regressor=RandomForestRegressor(n_estimators=300,
                                                                       min_samples_leaf=3,
                                                                       n_jobs=-1,
                                                                       random_state=RANDOM_STATE),
                                       func=np.log1p,
                                       inverse_func=np.expm1)
    pipeline = Pipeline([('prepare', preprocessor),
                         ('model', model)])

    # 4. Обучаем одной командой только на train
    pipeline.fit(X_train, y_train)

    fitted_imputer = pipeline.named_steps['prepare'].named_transformers_['numbers'].named_steps['fill']
    assert np.allclose(fitted_imputer.statistics_, X_train[numeric_features].median())
    print('Медианы imputer совпадают с медианами X_train')

    # 5. Метрики на test
    test_pred = pipeline.predict(X_test)
    test_metrics = regression_metrics(y_test, test_pred)
    print('test:', {name: round(value, 3) for name, value in test_metrics.items()})

    # 6. Сохраняем Pipeline в model.pkl
    # пишем во временный файл и переименовываем: API никогда не увидит недописанную модель
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = MODEL_PATH.with_name(MODEL_PATH.name + '.tmp')
    with tmp_path.open('wb') as file:
        pickle.dump(pipeline, file)
    os.replace(tmp_path, MODEL_PATH)
    print('Объект сохранён в:', MODEL_PATH)

    # сведения о модели рядом с model.pkl (пригодятся для API в части 5)
    info = {'trained_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'source': f's3://{S3_BUCKET}/{S3_KEY}',
            'model': 'RandomForestRegressor + log1p target',
            'features': FEATURES,
            'rows': {'train': len(train), 'validation': len(val), 'test': len(test)},
            'test_metrics': {name: round(value, 3) for name, value in test_metrics.items()},
            'sklearn_version': sklearn.__version__}
    info_path = MODEL_PATH.with_name('metrics.json')
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Сведения о модели сохранены в:', info_path)


if __name__ == '__main__':
    main()