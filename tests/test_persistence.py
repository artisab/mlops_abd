import pickle
import numpy as np
from src.train import FEATURES, save_pipeline

def test_saved_pipeline_gives_same_predictions(trained_pipeline, clean_listings, tmp_path):
    path = tmp_path / 'models' / 'model.pkl'  # папка models создаётся save_pipeline

    save_pipeline(trained_pipeline, path)
    with path.open('rb') as file:
        restored = pickle.load(file)

    assert path.is_file()
    np.testing.assert_allclose(restored.predict(clean_listings[FEATURES]),
                               trained_pipeline.predict(clean_listings[FEATURES]),
                               rtol=0,
                               atol=1e-10)
    assert list(restored.feature_names_in_) == FEATURES

def test_save_leaves_no_temporary_file(trained_pipeline, tmp_path):
    path = tmp_path / 'model.pkl'
    save_pipeline(trained_pipeline, path)

    assert [p.name for p in tmp_path.iterdir()] == ['model.pkl']

def test_save_overwrites_existing_model(trained_pipeline, tmp_path):
    path = tmp_path / 'model.pkl'
    path.write_bytes(b'old model')

    save_pipeline(trained_pipeline, path)

    with path.open('rb') as file:
        assert hasattr(pickle.load(file), 'predict')