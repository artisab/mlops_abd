import io
from pathlib import Path
import pandas as pd
import streamlit as st

from src.analysis import (PREDICTION_COLUMN, SEGMENT_COLUMNS, compare_stats, describe_predictions,
                          histogram_shares, ks_test, psi, psi_level, quality_metrics,
                          quantile_comparison, segment_summary, validate_predictions)

SAMPLE_DIR = Path(__file__).resolve().parent / 'sample_predictions'

st.set_page_config(page_title='Анализ прогнозов цены Airbnb', layout='wide')
st.title('Анализ прогнозов цены Airbnb в Лондоне')
st.caption('Offline-анализ результатов инференса по CSV-файлам')

@st.cache_data
def read_csv(data: bytes):
    return pd.read_csv(io.BytesIO(data))

def load(source, label):
    try:
        data = source.getvalue() if hasattr(source, 'getvalue') else Path(source).read_bytes()
        return read_csv(data)
    except (ValueError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        st.error(f'Не удалось прочитать CSV "{label}": {error}')
        st.stop()

def pounds(value):
    return f'{value:,.0f}'.replace(',', ' ')

# источник данных
st.sidebar.header('Данные')
source = st.sidebar.radio('Источник', ['Примеры из репозитория', 'Загрузить свои CSV'])

if source == 'Примеры из репозитория':
    base_path, new_path = SAMPLE_DIR / 'base.csv', SAMPLE_DIR / 'new.csv'
    if not base_path.is_file():
        st.error('Нет файлов в sample_predictions/. Создайте их командой python -m src.make_predictions')
        st.stop()
    base_raw = load(base_path, 'base.csv')
    new_raw = load(new_path, 'new.csv') if new_path.is_file() else None
    st.sidebar.caption('Базовая выборка - test из train.csv. '
                       'Новая - записи listings.csv, которых нет в train.csv.')
else:
    base_file = st.sidebar.file_uploader('Базовая выборка', type=['csv'])
    new_file = st.sidebar.file_uploader('Новая выборка (для сравнения)', type=['csv'])
    if base_file is None:
        st.info('Загрузите CSV с прогнозами в боковой панели. '
                f'Нужна числовая колонка с прогнозом, по умолчанию "{PREDICTION_COLUMN}".')
        st.stop()
    base_raw = load(base_file, base_file.name)
    new_raw = load(new_file, new_file.name) if new_file is not None else None

numeric_columns = list(base_raw.select_dtypes('number').columns)
if not numeric_columns:
    st.error('В базовой выборке нет числовых колонок')
    st.stop()
prediction_column = st.sidebar.selectbox('Колонка с прогнозом', numeric_columns,
                                         index=numeric_columns.index(PREDICTION_COLUMN) if PREDICTION_COLUMN in numeric_columns else 0)

try:
    base, base_dropped = validate_predictions(base_raw, prediction_column)
    new, new_dropped = (validate_predictions(new_raw, prediction_column)
                        if new_raw is not None else (None, 0))
except ValueError as error:
    st.error(str(error))
    st.stop()
if base_dropped or new_dropped:
    st.warning(f'Пропущено строк без числового прогноза - базовая {base_dropped}, новая {new_dropped}.')

# к обеим выборкам применяется фильтр по типу жилья
if 'room_type' in base.columns:
    options = sorted(set(base['room_type'].dropna())
                     | (set(new['room_type'].dropna()) if new is not None and 'room_type' in new else set()))
    selected = st.sidebar.multiselect('Тип жилья (room_type)', options, default=options)
    base = base[base['room_type'].isin(selected)]
    if new is not None and 'room_type' in new:
        new = new[new['room_type'].isin(selected)]
    if base.empty or (new is not None and new.empty):
        st.warning('После фильтра в одной из выборок не осталось объектов, выберите другие типы жилья')
        st.stop()

# ключевые показатели
def show_kpis(title, stats, reference=None):
    def delta(key, fmt='{:+.1f} к базовой'):
        return None if reference is None else fmt.format(stats[key] - reference[key]).replace(',', ' ')

    st.subheader(title)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Объектов', f'{stats["count"]:,}'.replace(',', ' '), delta('count', '{:+,.0f}'),
              delta_color='off')
    c2.metric('Медиана прогноза, фунтов', pounds(stats['median']), delta('median'), delta_color='off')
    c3.metric('Средний прогноз, фунтов', pounds(stats['mean']), delta('mean'), delta_color='off')
    c4.metric('95-й перцентиль, фунтов', pounds(stats['p95']), delta('p95'), delta_color='off')

base_stats = describe_predictions(base[prediction_column])
show_kpis('Базовая выборка', base_stats)
if new is not None:
    show_kpis('Новая выборка', describe_predictions(new[prediction_column]), base_stats)

if new is None:
    st.info('Загрузите новую выборку, чтобы сравнить распределения прогнозов')

tab_dist, tab_shift, tab_segments, tab_quality, tab_data = st.tabs(
    ['Распределение', 'Сдвиг распределения', 'Сегменты', 'Качество', 'Данные'])

# распределение прогнозов
with tab_dist:
    st.subheader('Распределение прогнозов')
    if new is not None:
        hist = histogram_shares(base[prediction_column], new[prediction_column])
    else:
        hist = histogram_shares(base[prediction_column], base[prediction_column])[['Базовая']]
    st.bar_chart(hist, stack=False, x_label='Прогноз цены, фунтов стерлингов за ночь (нижняя граница интервала)',
                 y_label='Доля объектов')
    st.caption('Интервалы общие для обеих выборок и построены до 99-го перцентиля: '
               'дорогие объявления из длинного хвоста собраны в последнем интервале.')
    st.subheader('Статистики')
    stats_table = (compare_stats(base[prediction_column], new[prediction_column])
                   if new is not None else
                   pd.DataFrame({'Базовая': describe_predictions(base[prediction_column])}))
    st.dataframe(stats_table.style.format('{:,.1f}', na_rep='-'), use_container_width=True)

# сдвиг распределения
with tab_shift:
    if new is None:
        st.info('Для сравнения нужна новая выборка')
    else:
        psi_value = psi(base[prediction_column], new[prediction_column])
        ks_stat, ks_pvalue = ks_test(base[prediction_column], new[prediction_column])
        c1, c2, c3 = st.columns(3)
        c1.metric('PSI', f'{psi_value:.3f}')
        c1.caption(f'Оценка: {psi_level(psi_value)}')
        c2.metric('KS-статистика', f'{ks_stat:.3f}')
        c3.metric('KS p-value', f'{ks_pvalue:.3g}')
        st.subheader('Квантили прогнозов')
        st.line_chart(quantile_comparison(base[prediction_column], new[prediction_column]),
                      x_label='Уровень квантиля', y_label='Прогноз цены, фунтов стерлингов')
        st.caption('Если линии совпадают, распределения похожи. '
                   'Линия новой выборки выше - прогнозы в ней в целом выше')

# сегменты
with tab_segments:
    segments = [c for c in SEGMENT_COLUMNS
                if c in base.columns and (new is None or c in new.columns)]
    if not segments:
        st.info(f'В CSV нет колонок для следующих сегментов: {SEGMENT_COLUMNS}')
    else:
        segment = st.selectbox('Сегмент', segments)
        compare_with = new if new is not None else base.iloc[:0]
        summary = segment_summary(base, compare_with, segment, prediction_column)
        st.subheader('Медианный прогноз по сегментам')
        medians = summary[['Медиана прогноза, Базовая', 'Медиана прогноза, Новая']]
        medians.columns = ['Базовая', 'Новая']
        if new is None:
            medians = medians[['Базовая']]
        st.bar_chart(medians, stack=False, horizontal=True, x_label=segment,
                     y_label='Медиана прогноза, фунтов стерлингов')
        st.dataframe(summary.style.format({c: '{:.1%}' for c in summary.columns if c.startswith('Доля')}
                                          | {c: '{:,.0f}' for c in summary.columns if c.startswith('Медиана')}),
                     use_container_width=True)

# качество (при наличии истинной цены)
with tab_quality:
    rows = {name: quality_metrics(frame, prediction_column)
            for name, frame in (('Базовая', base), ('Новая', new)) if frame is not None}
    rows = {name: values for name, values in rows.items() if values is not None}
    if not rows:
        st.info('В CSV нет колонки "price" с истинной ценой, метрики качества не считаются')
    else:
        st.subheader('Ошибка прогноза по истинной цене')
        st.dataframe(pd.DataFrame(rows).T.rename(columns={'rows': 'Объектов с ценой',
                                                          'MAE': 'MAE, фунтов стерлингов',
                                                          'MedAE': 'MedAE, фунтов стерлингов'})
                                       .style.format({'Объектов с ценой': '{:,.0f}',
                                                      'MAE, фунтов стерлингов': '{:.2f}',
                                                      'MedAE, фунтов стерлингов': '{:.2f}'}),
                     use_container_width=True)
        st.caption('MAE на базовой выборке совпадает с MAE модели на test при обучении. '
                   'Метрики чувствительны к редким объявлениям с экстремальной ценой')

# данные
with tab_data:
    choice = st.radio('Выборка', ['Базовая', 'Новая'] if new is not None else ['Базовая'],
                      horizontal=True)
    frame = base if choice == 'Базовая' else new
    st.dataframe(frame, use_container_width=True)
    st.download_button('Скачать CSV (с учётом фильтра)', frame.to_csv(index=False).encode('utf-8'),
                       file_name=f'predictions_{"base" if choice == "Базовая" else "new"}.csv',
                       mime='text/csv')