# Проект ML/DLOps - Inside Airbnb
![tests](https://github.com/artisab/mlops_abd/actions/workflows/tests.yaml/badge.svg)

Чтение данных из S3, обучение и сохранение sklearn Pipeline, затем два Docker-контейнера (обучение и API), объединённых Docker Compose и общим volume.

## Задача

Задачи регрессии - предсказание цены размещения за ночь (`price`, фунтов стерлингов) в Лондоне в объявлении Airbnb на основе его характеристик.

- **Признаки:** координаты (`latitude`, `longitude`), `accommodates`, `bathrooms`, `bedrooms`, `beds`, `minimum_nights`, район `neighbourhood_cleansed`, `property_type`, `room_type`.
- **Не используются:** `listing_id` (идентификатор) и `snapshot_date` (дата выгрузки).
- **Цель при обучении:** `log1p(price)`, прогноз переводится обратно в фунты.
- **Метрики:** основная MAE, дополнительно MedAE, RMSE, R^2. Baseline - медиана цены train.
- **Разбиение:** train / validation / test = 60 / 20 / 20, с группировкой по `listing_id`.

## Данные

Источник - объявления [Inside Airbnb](https://insideairbnb.com/get-the-data/) по Лондону. Подготовленная выгрузка лежит в S3-совместимом хранилище Yandex Object Storage:

| Параметр | Значение |
|---|---|
| endpoint | `https://storage.yandexcloud.net` |
| bucket | `mlops26-course-bucket` |
| key | `prepared/train.csv` |
| URI | `s3://mlops26-course-bucket/prepared/train.csv` |

Ключи доступа выдаёт преподаватель курса. Код читает данные напрямую из S3 через boto3, скачивать файл вручную не нужно. Локальная копия `data/train.csv` необязательна: она используется только как запасной вариант, если S3 недоступен. Данные в Git не хранятся.

## Структура

```
.
├── 01_read_data.ipynb      # чтение CSV из S3 с запасным локальным файлом
├── 02_training.ipynb       # проверка данных, преобразования, обучение, метрики
├── 03_pipeline.ipynb       # единый sklearn-пайплайн, сохранение и загрузка model.pkl
├── 04_mlflow.ipynb         # эксперименты с MLflow (параметры, метрики, пайплайн, сравнение запусков)
├── src/
│   ├── __init__.py
│   ├── s3_utils.py         # чтение из S3 по bucket/key или S3:// URI
│   ├── train.py            # batch-обучение (S3 -> Pipeline -> model.pkl)
│   ├── make_predictions.py # CSV-файл с прогнозами для Streamlit
│   ├── analysis.py         # статистики и распределения для app.py
│   └── api.py              # FastAPI
├── tests/                  # pytest
├── .github/workflows/
│   └── tests.yaml          # CI
├── docker/
│   ├── train.Dockerfile    # образ для обучения
│   └── api.Dockerfile      # образ для API
├── examples/               # примеры запросов к API
├── sample_predictions/     # base.csv, new.csv для app.py
├── app.py                  # Streamlit-приложение для анализа прогнозов
├── compose.yaml            # сервис train и volume model_data
├── data/                   # локальная копия CSV (не в Git, необязательна)
├── models/                 # model.pkl создаётся при запуске (не в Git)
├── .env.example            # шаблон переменных окружения
├── requirements.txt        # зависимости для обучения и инференса
├── requirements-api.txt    # + FastAPI, Uvicorn
├── requirements-app.txt    # + Streamlit
├── requirements-test.txt   # + APT, Streamlit, pytest, httpx
├── requirements-dev.txt    # + Jupyter, MLflow
├── pytest.ini              # настройки pytest
├── .gitignore
├── .dockerignore
├── LICENSE
└── README.md
```

## Окружение

Python 3.12. Ноутбуки запускаются в Jupyter Notebook из корня репозитория.

```bash
conda create -n mlops26 python=3.12 -y
conda activate mlops26
pip install -r requirements-dev.txt
```

Вариант с venv:

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

## Настройка S3

Параметры доступа передаются через переменные окружения. Ключи не хранятся ни в коде, ни в Git, ни в Docker-образах.

| Переменная | Назначение | Значение по умолчанию |
|---|---|---|
| `AWS_ACCESS_KEY_ID` | идентификатор ключа | - (обязательна) |
| `AWS_SECRET_ACCESS_KEY` | секретный ключ | - (обязательна) |
| `AWS_DEFAULT_REGION` | регион | `ru-central1` |
| `S3_ENDPOINT_URL` | адрес S3-совместимого хранилища | `https://storage.yandexcloud.net` |
| `S3_BUCKET` | бакет с данными | `mlops26-course-bucket` |
| `S3_KEY` | ключ объекта | `prepared/train.csv` |
| `MODEL_PATH` | путь для сохранения и загрузки пайплайна в Docker | `models/model.pkl` |

Проще всего создать файл `.env` из шаблона и вписать ключи:

```bash
cp .env.example .env
```

Ноутбуки подхватывают `.env` через `python-dotenv`. Переменные, заданные в окружении явно (`export AWS_ACCESS_KEY_ID=...`), имеют приоритет над `.env`.

## Запуск

### Ноутбуки

```bash
jupyter notebook
```

Нужно открыть и выполнить ячейки сверху вниз в ноутбуках:
- `01_read_data.ipynb`
- `02_training.ipynb`
- `03_pipeline.ipynb`
- `04_mlflow.ipynb`

### MLflow

Эксперименты записываются локально, без отдельного сервера. Метаданные в `mlflow.db`, артефакты в `mlruns/`. Оба пути в `.gitignore`. Ноутбук `04_mlflow.ipynb` выполняет несколько запусков с разными гиперпараметрами леса и сравнивает их через `mlflow.search_runs()`.

### Тесты

Тесты работают без S3, Docker и полного обучения - на синтетических данных, с фальшивым S3-клиентом и маленьким Pipeline. API проверяется через FastAPI `TestClient`.

```bash
pip install -r requirements-test.txt
pytest
```

| Файл | Что проверяет |
|---|---|
| `tests/test_data.py` | Чтение из S3 и запасной локальный файл, разбор `s3://` URI, очистку цены, разбиение без пересечения `listing_id` |
| `tests/test_pipeline.py` | Число и правильность предсказаний, пропуски и незнакомые категории, обучение преобразований только на train |
| `tests/test_persistence.py` | Сохранение и загрузку Pipeline с совпадением прогнозов |
| `tests/test_api.py` | `POST /predict` и `/predict-batch`, ответы 422 на некорректный вход, отказ запускаться без модели |

### CI

GitHub Actions (`.github/workflows/tests.yaml`) запускает `pytest` на каждый push и pull request. CI не требует Docker, S3-секретов, MLflow-сервера или полного обучения модели. Результаты запусков доступны во вкладке Actions.

### Streamlit

Локальное приложение для анализа реузльтатов инференса по CSV

```bash
pip install -r requirements-app.txt
streamlit run app.py
```

Примеры можно найти в `sample_predictions/`, S3 и API приложение не требует:
- `base.csv` - базовая выборка (test-часть `prepared/train.csv`)
- `new.csv` - новая выборка (записи `prepared/listings.csv`, которых нет в `train.csv`)

Для их пересоздания нужны ключи S3 и `models/model.pkl`:
```bash
python -m src.make_predictions
```

Свои файлы можно загрузить в боковой панели приложения - нужна числовая колонка с прогнозом (по умолчанию стоит `predicted_price`), колонка `price` с истинной ценой не требуется.

### Docker

Нужны Docker Desktop и файл `.env` с ключами S3 (см. "Настройка S3").

```bash
docker compose up --build
```

Сначала сервис `train` читает данные из S3, обучает Pipeline и сохраняет `model.pkl` с `metrics.json` в volume `model_data`, после чего завершается с кодом 0. Затем `api` подключает тот же volume только на чтение и загружает готовую модель без обучения. Ключи S3 есть только у `train`.

Запуск в фоне с ожиданием готовности API:

```bash
docker compose up -d --build --wait
docker compose ps -a
docker compose logs train
```

Документация API: http://localhost:8000/docs

### Пример запроса

```bash
curl http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  --data-binary @examples/request.json
```

PowerShell на Windows:

```powershell
curl.exe http://localhost:8000/predict -H "Content-Type: application/json" --data-binary "@examples/request.json"
```

Ответ:

```json
{"price":361.31,"currency":"GBP","model_trained_at":"2026-12-06T20:22:37+00:00"}
```

Пакетный прогноз (до 100 объектов): `POST /predict-batch` с телом из `examples/batch.json`. Пропуски в `bathrooms`, `bedrooms`, `beds`, `minimum_nights` можно передавать как `null`.

### Остановка и повторное обучение

```bash
docker compose down
docker compose up -d --build --wait
docker compose down --volumes
```

Без Docker: `python -m src.train`, затем `uvicorn src.api:app --port 8000`.

## Порядок разработки

Каждая часть разрабатывается в отдельной ветке от актуального `main` и вливается через Pull Request:

`feature/repo-setup` -> `feature/training` -> `feature/pipeline` -> `feature/docker-batch` -> `feature/docker-api`