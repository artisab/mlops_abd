from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / 'app.py'
SAMPLES = Path(__file__).resolve().parents[1] / 'sample_predictions'

@pytest.mark.skipif(not (SAMPLES / 'base.csv').is_file(), reason='нет sample_predictions/base.csv')
def test_app_runs_on_sample_predictions():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()

    assert not app.exception
    assert not app.error
    assert len(app.tabs) == 5
    assert app.metric[0].label == 'Объектов'

@pytest.mark.skipif(not (SAMPLES / 'base.csv').is_file(), reason='нет sample_predictions/base.csv')
def test_app_room_type_filter():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
    room_types = app.sidebar.multiselect[0]
    app = room_types.set_value(room_types.options[:1]).run()

    assert not app.exception
