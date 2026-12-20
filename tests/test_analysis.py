import numpy as np
import pandas as pd
import pytest
from src.analysis import (compare_stats, describe_predictions, histogram_shares, ks_test, psi,
                          psi_level, quality_metrics, quantile_comparison, segment_summary,
                          validate_predictions)

@pytest.fixture
def base_values():
    return np.random.default_rng(0).lognormal(5.0, 0.6, 2000)

def test_validate_predictions_drops_non_numeric_rows():
    df = pd.DataFrame({'predicted_price': [100.0, 'abc', None, 250.5], 'room_type': list('abcd')})
    cleaned, dropped = validate_predictions(df)

    assert dropped == 2
    assert cleaned['predicted_price'].tolist() == [100.0, 250.5]

def test_validate_predictions_requires_column():
    with pytest.raises(ValueError, match='predicted_price'):
        validate_predictions(pd.DataFrame({'price': [1.0]}))

def test_describe_predictions():
    stats = describe_predictions([10.0, 20.0, 30.0, 40.0])

    assert stats['count'] == 4
    assert stats['mean'] == pytest.approx(25.0)
    assert stats['median'] == pytest.approx(25.0)
    assert stats['min'] == 10.0 and stats['max'] == 40.0

def test_compare_stats_shows_difference():
    table = compare_stats([10.0, 20.0, 30.0], [20.0, 30.0, 40.0])

    assert table.loc['Среднее', 'Разница'] == pytest.approx(10.0)
    assert table.loc['Среднее', 'Разница, %'] == pytest.approx(50.0)

def test_histogram_shares_use_common_bins_and_sum_to_one(base_values):
    new_values = base_values * 1.3

    hist = histogram_shares(base_values, new_values, bins=20)

    assert list(hist.columns) == ['Базовая', 'Новая']
    assert len(hist) == 20
    np.testing.assert_allclose(hist.sum(), [1.0, 1.0])
    assert hist.index.is_monotonic_increasing

@pytest.mark.parametrize('scale, expected_level', [
    (1.0, 'распределение стабильно'),
    (1.6, 'значительный сдвиг'),
])
def test_psi_detects_shift(base_values, scale, expected_level):
    new_values = np.random.default_rng(1).lognormal(5.0, 0.6, 2000) * scale

    assert psi_level(psi(base_values, new_values)) == expected_level

def test_psi_of_identical_samples_is_zero(base_values):
    assert psi(base_values, base_values) == pytest.approx(0.0, abs=1e-9)

def test_ks_test_identical_and_shifted(base_values):
    same_stat, same_p = ks_test(base_values, base_values)
    shifted_stat, shifted_p = ks_test(base_values, base_values + 100)

    assert same_stat == 0.0 and same_p == pytest.approx(1.0)
    assert shifted_stat > 0.3 and shifted_p < 0.001

def test_quantile_comparison_is_monotonic(base_values):
    table = quantile_comparison(base_values, base_values * 2)

    assert table['Базовая'].is_monotonic_increasing
    np.testing.assert_allclose(table['Новая'], table['Базовая'] * 2)

def test_segment_summary_shares_and_medians():
    base = pd.DataFrame({'room_type': ['A', 'A', 'B', 'B'], 'predicted_price': [100, 200, 50, 70]})
    new = pd.DataFrame({'room_type': ['A', 'C'], 'predicted_price': [300, 90]})
    summary = segment_summary(base, new, 'room_type')

    assert summary.loc['A', 'Доля, Базовая'] == pytest.approx(0.5)
    assert summary.loc['A', 'Медиана прогноза, Новая'] == 300
    assert summary.loc['C', 'Доля, Базовая'] == 0  # сегмента нет в базовой выборке
    assert summary.index[0] == 'A'  # самый крупный сегмент первым

def test_quality_metrics_with_and_without_true_price():
    with_price = pd.DataFrame({'price': [100.0, 200.0, None], 'predicted_price': [110.0, 180.0, 50.0]})
    metrics = quality_metrics(with_price)

    assert metrics == {'rows': 2, 'MAE': pytest.approx(15.0), 'MedAE': pytest.approx(15.0)}
    assert quality_metrics(with_price.drop(columns='price')) is None