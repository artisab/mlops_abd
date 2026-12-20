import os
import pickle
from pathlib import Path

from dotenv import load_dotenv

from src.analysis import PREDICTION_COLUMN
from src.s3_utils import get_s3_location, read_s3_csv
from src.train import FEATURES, RANDOM_STATE, clean_data, split_data

OUTPUT_DIR = Path('sample_predictions')
NEW_SAMPLE_SIZE = 3000  # ограничиваем размер файла в репозитории

def select_new_rows(train_raw, listings_raw):
    keys = ['listing_id', 'snapshot_date']
    seen = train_raw[keys].drop_duplicates()
    merged = listings_raw.merge(seen, on=keys, how='left', indicator=True)
    return merged[merged['_merge'] == 'left_only'].drop(columns='_merge').reset_index(drop=True)

def add_predictions(df, model):
    result = df.copy()
    result[PREDICTION_COLUMN] = model.predict(result[FEATURES]).round(2)
    return result

def main():
    load_dotenv('.env')
    model_path = Path(os.getenv('MODEL_PATH', 'models/model.pkl'))
    with model_path.open('rb') as file:
        model = pickle.load(file)
    print('Модель:', model_path)

    bucket, train_key = get_s3_location()
    new_key = os.getenv('S3_NEW_KEY', 'prepared/listings.csv')
    train_raw = read_s3_csv(bucket, train_key)
    listings_raw = read_s3_csv(bucket, new_key)
    print(f'train: {len(train_raw)} строк | listings: {len(listings_raw)} строк')
    print('Даты в listings:', listings_raw['snapshot_date'].value_counts().to_dict())

    _, _, test = split_data(clean_data(train_raw))
    new = clean_data(select_new_rows(train_raw, listings_raw))
    if len(new) > NEW_SAMPLE_SIZE:
        new = new.sample(NEW_SAMPLE_SIZE, random_state=RANDOM_STATE).reset_index(drop=True)
    if new.empty:
        raise ValueError('В listings.csv нет записей, которых не было бы в train.csv')

    OUTPUT_DIR.mkdir(exist_ok=True)
    columns = ['listing_id', 'snapshot_date'] + FEATURES + ['price']
    for name, frame in (('base', test), ('new', new)):
        path = OUTPUT_DIR / f'{name}.csv'
        add_predictions(frame[columns], model).to_csv(path, index=False)
        print(f'{path}: {len(frame)} строк')

if __name__ == '__main__':
    main()