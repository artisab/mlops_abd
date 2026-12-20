import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

PREDICTION_COLUMN = 'predicted_price'
TRUE_COLUMN = 'price'
SEGMENT_COLUMNS = ['room_type', 'neighbourhood_cleansed', 'property_type']

STAT_NAMES = {'count': 'Объектов', 'mean': 'Среднее', 'std': 'Ст. отклонение', 'min': 'Минимум',
              'p05': '5-й перцентиль', 'p25': '25-й перцентиль', 'median': 'Медиана',
              'p75': '75-й перцентиль', 'p95': '95-й перцентиль', 'max': 'Максимум'}

def validate_predictions(df, column=PREDICTION_COLUMN):
    if column not in df.columns:
        raise ValueError(f'В CSV нет колонки "{column}", колонки файла: {list(df.columns)}')
    cleaned = df.copy()
    cleaned[column] = pd.to_numeric(cleaned[column], errors='coerce')
    cleaned = cleaned[np.isfinite(cleaned[column])].reset_index(drop=True)
    if cleaned.empty:
        raise ValueError(f'В колонке "{column}" нет числовых значений')
    return cleaned, len(df) - len(cleaned)

def describe_predictions(values):
    values = pd.Series(values, dtype=float)
    quantiles = values.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    return {'count': int(values.size), 'mean': values.mean(), 'std': values.std(),
            'min': values.min(), 'p05': quantiles[0.05], 'p25': quantiles[0.25],
            'median': quantiles[0.5], 'p75': quantiles[0.75], 'p95': quantiles[0.95],
            'max': values.max()}

def compare_stats(base, new):
    table = pd.DataFrame({'Базовая': describe_predictions(base), 'Новая': describe_predictions(new)})
    table['Разница'] = table['Новая'] - table['Базовая']
    table['Разница, %'] = table['Разница'] / table['Базовая'].replace(0, np.nan) * 100
    return table.rename(index=STAT_NAMES)

def histogram_shares(base, new, bins=30, upper_quantile=0.99):
    base = np.asarray(base, dtype=float)
    new = np.asarray(new, dtype=float)
    combined = np.concatenate([base, new])
    low, high = combined.min(), np.quantile(combined, upper_quantile)
    if high <= low:
        high = low + 1.0
    edges = np.append(np.linspace(low, high, bins), np.inf)
    base_counts, _ = np.histogram(base, bins=edges)
    new_counts, _ = np.histogram(new, bins=edges)
    decimals = 0 if high - low >= 50 else 2  # для цен - целые фунты
    return pd.DataFrame({'Базовая': base_counts / base.size, 'Новая': new_counts / new.size},
                        index=pd.Index(np.round(edges[:-1], decimals), name='Прогноз, от'))

def psi(base, new, bins=10, eps=1e-4):
    base = np.asarray(base, dtype=float)
    new = np.asarray(new, dtype=float)
    edges = np.unique(np.quantile(base, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    base_share = np.histogram(base, bins=edges)[0] / base.size
    new_share = np.histogram(new, bins=edges)[0] / new.size
    base_share = np.clip(base_share, eps, None)
    new_share = np.clip(new_share, eps, None)
    return float(np.sum((new_share - base_share) * np.log(new_share / base_share)))

def psi_level(value):
    if value < 0.1:
        return 'распределение стабильно'
    if value < 0.25:
        return 'умеренный сдвиг'
    return 'значительный сдвиг'

# двухвыборочный тест Колмогорова-Смирнова: статистика и p-value
def ks_test(base, new):
    result = ks_2samp(np.asarray(base, dtype=float), np.asarray(new, dtype=float))
    return float(result.statistic), float(result.pvalue)

def quantile_comparison(base, new, quantiles=None):
    if quantiles is None:
        quantiles = np.round(np.linspace(0.05, 0.95, 19), 2)
    return pd.DataFrame({'Базовая': np.quantile(np.asarray(base, dtype=float), quantiles),
                         'Новая': np.quantile(np.asarray(new, dtype=float), quantiles)},
                        index=pd.Index(quantiles, name='Уровень квантиля'))

def segment_summary(base_df, new_df, column, prediction_column=PREDICTION_COLUMN, top=10):
    parts = []
    for name, frame in (('Базовая', base_df), ('Новая', new_df)):
        grouped = frame.groupby(column)[prediction_column]
        parts.append(pd.DataFrame({f'Доля, {name}': grouped.size() / len(frame),
                                   f'Медиана прогноза, {name}': grouped.median()}))
    table = pd.concat(parts, axis=1).fillna(0)
    table['_order'] = table['Доля, Базовая'] + table['Доля, Новая']
    return table.sort_values('_order', ascending=False).drop(columns='_order').head(top)

def quality_metrics(df, prediction_column=PREDICTION_COLUMN, true_column=TRUE_COLUMN):
    if true_column not in df.columns:
        return None
    pairs = df[[true_column, prediction_column]].apply(pd.to_numeric, errors='coerce').dropna()
    if pairs.empty:
        return None
    errors = (pairs[true_column] - pairs[prediction_column]).abs()
    return {'rows': int(len(pairs)), 'MAE': float(errors.mean()), 'MedAE': float(errors.median())}