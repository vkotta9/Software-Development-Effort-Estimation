import numpy as np
import pandas as pd
import pytest

import app as webapp
from effort.config import DATASETS, MODEL_DIR
from effort.genetic import select_features

REPORT_TABLE_3_1 = {          # rows, min, max, mean effort
    "china": (499, 26, 54620, 3921.04),
    "cocomo81": (60, 8.4, 3240, 406.41),
    "maxwell": (62, 583, 63694, 8223.21),
    "desharnais": (81, 546, 23940, 5046.31),
}


@pytest.mark.parametrize("key", DATASETS)
def test_data_matches_report(key):
    ds = DATASETS[key]
    y = pd.read_csv(ds.csv)[ds.target]
    rows, low, high, mean = REPORT_TABLE_3_1[key]
    assert (len(y), y.min(), y.max()) == (rows, low, high)
    assert y.mean() == pytest.approx(mean, abs=0.02)


@pytest.mark.parametrize("key", DATASETS)
def test_form_choices_cover_the_data(key):
    ds = DATASETS[key]
    df = pd.read_csv(ds.csv)
    for f in ds.fields:
        if f.choices:
            assert set(df[f.name]) <= {c[0] for c in f.choices}


def test_genetic_algorithm_finds_the_useful_feature():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(80, 5)), columns=list("abcde"))
    res = select_features(X, 10 * X["c"], population=12, generations=4, n_jobs=1)
    assert "c" in res.features
    assert res.history == sorted(res.history, reverse=True)


@pytest.fixture
def client():
    return webapp.app.test_client()


def sample(key, row=0):
    ds = DATASETS[key]
    return {f: str(v) for f, v in pd.read_csv(ds.csv)[ds.features].iloc[row].items()}


@pytest.mark.parametrize("key", DATASETS)
def test_prediction_page(client, key):
    if not (MODEL_DIR / f"{key}.joblib").exists():
        pytest.skip("run python train.py first")
    assert client.get(f"/predict/{key}").status_code == 200
    res = client.post(f"/predict/{key}", data=sample(key))
    assert res.status_code == 200 and DATASETS[key].unit in res.text


@pytest.mark.parametrize("bad", ["", "abc", "-5", "nan", "inf"])
def test_bad_input_is_rejected(client, bad):
    res = client.post("/predict/china", data={**sample("china"), "AFP": bad})
    assert res.status_code == 400 and "Enter a number" in res.text


def test_unknown_dataset(client):
    assert client.get("/predict/nope").status_code == 404
