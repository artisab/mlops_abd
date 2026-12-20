import io

import pandas as pd
import pytest
from botocore.exceptions import ClientError

from src.s3_utils import get_s3_location, parse_s3_uri, read_data, read_s3_csv
from src.train import FEATURES, clean_data, split_data, target


class FakeS3:
    '''
    Вместо boto3 отдаёт CSV из памяти и запоминает, что у него запросили.
    '''
    def __init__(self, csv_text=None, error=None):
        self.csv_text = csv_text
        self.error = error
        self.calls = []

    def get_object(self, Bucket, Key):
        self.calls.append((Bucket, Key))
        if self.error is not None:
            raise self.error
        return {'Body': io.BytesIO(self.csv_text.encode('utf-8'))}


def no_such_key():
    return ClientError({'Error': {'Code': 'NoSuchKey', 'Message': 'not found'}}, 'GetObject')


# читаем из S3
def test_read_s3_csv_returns_dataframe(raw_listings):
    client = FakeS3(csv_text=raw_listings.to_csv(index=False))

    result = read_s3_csv('course-bucket', 'prepared/train.csv', client=client)

    assert client.calls == [('course-bucket', 'prepared/train.csv')]
    assert result.shape == raw_listings.shape
    assert list(result.columns) == list(raw_listings.columns)

def test_read_data_falls_back_to_local_file(raw_listings, tmp_path, capsys):
    local_path = tmp_path / 'train.csv'
    raw_listings.to_csv(local_path, index=False)

    result = read_data('course-bucket', 'missing.csv', local_path, client=FakeS3(error=no_such_key()))

    assert len(result) == len(raw_listings)
    assert 'Читаю локальный файл' in capsys.readouterr().out

def test_read_data_without_local_file_reraises_s3_error():
    with pytest.raises(ClientError):
        read_data('course-bucket', 'missing.csv', client=FakeS3(error=no_such_key()))

@pytest.mark.parametrize('uri, expected',
                         [('s3://mlops26-course-bucket/prepared/train.csv', ('mlops26-course-bucket', 'prepared/train.csv')),
                          ('s3://bucket/file.csv', ('bucket', 'file.csv'))])
def test_parse_s3_uri(uri, expected):
    assert parse_s3_uri(uri) == expected

@pytest.mark.parametrize('uri', ['https://bucket/file.csv', 's3://bucket', 's3:///file.csv'])
def test_parse_s3_uri_rejects_invalid(uri):
    with pytest.raises(ValueError):
        parse_s3_uri(uri)

def test_s3_uri_has_priority_over_bucket_and_key(monkeypatch):
    monkeypatch.setenv('S3_BUCKET', 'other-bucket')
    monkeypatch.setenv('S3_KEY', 'other.csv')
    monkeypatch.setenv('S3_URI', 's3://uri-bucket/data/train.csv')

    assert get_s3_location() == ('uri-bucket', 'data/train.csv')

# готовим данные
def test_clean_data_drops_rows_without_valid_price(raw_listings):
    result = clean_data(raw_listings)

    assert len(result) == len(raw_listings) - 2
    assert (result[target] > 0).all()
    assert result.index.equals(pd.RangeIndex(len(result)))

def test_clean_data_keeps_missing_features_for_pipeline(raw_listings):
    result = clean_data(raw_listings)

    assert result['bathrooms'].isna().sum() == 2
    assert result['beds'].isna().sum() == 2

def test_clean_data_requires_all_columns(raw_listings):
    with pytest.raises(ValueError, match='room_type'):
        clean_data(raw_listings.drop(columns='room_type'))

def test_split_data_keeps_listings_in_one_part(clean_listings):
    train, val, test = split_data(clean_listings)
    train_ids, val_ids, test_ids = (set(part['listing_id']) for part in (train, val, test))

    assert len(train) + len(val) + len(test) == len(clean_listings)
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert set(FEATURES) <= set(train.columns)

def test_split_data_is_reproducible(clean_listings):
    first = split_data(clean_listings)
    second = split_data(clean_listings)

    for part_first, part_second in zip(first, second):
        assert part_first.index.equals(part_second.index)