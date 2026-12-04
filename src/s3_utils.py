import os
from urllib.parse import urlparse

import boto3
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError

DEFAULT_ENDPOINT = 'https://storage.yandexcloud.net'
DEFAULT_REGION = 'ru-central1'
DEFAULT_BUCKET = 'mlops26-course-bucket'
DEFAULT_KEY = 'prepared/train.csv'


def parse_s3_uri(uri):
    parsed = urlparse(uri)
    key = parsed.path.lstrip('/')
    if parsed.scheme != 's3' or not parsed.netloc or not key:
        raise ValueError(f'Ожидается URI вида s3://bucket/key, получено: {uri!r}')
    return parsed.netloc, key


def get_s3_location(uri=None, bucket=None, key=None):
    if uri:
        return parse_s3_uri(uri)
    if bucket and key:
        return bucket, key
    env_uri = os.getenv('S3_URI')
    if env_uri:
        return parse_s3_uri(env_uri)
    return os.getenv('S3_BUCKET', DEFAULT_BUCKET), os.getenv('S3_KEY', DEFAULT_KEY)


def make_s3_client():
    return boto3.client(
        's3',
        endpoint_url=os.getenv('S3_ENDPOINT_URL', DEFAULT_ENDPOINT),
        region_name=os.getenv('AWS_DEFAULT_REGION', DEFAULT_REGION),
    )


def read_s3_csv(bucket, key, client=None):
    client = client or make_s3_client()
    response = client.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(response['Body'])


def read_data(bucket, key, local_path=None, client=None):
    try:
        return read_s3_csv(bucket, key, client)
    except (BotoCoreError, ClientError, OSError) as error:
        if local_path is None:
            raise
        print(f'S3 недоступен ({type(error).__name__}: {error}). '
              f'Читаю локальный файл: {local_path}')
    return pd.read_csv(local_path)