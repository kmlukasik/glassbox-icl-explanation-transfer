import numpy as np
import pandas as pd
import pytest

from xai_transfer.data import (
    check_seed_split,
    check_split,
    load_seed_split,
    make_seed_split,
    save_seed_split,
)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    n = 200
    X = pd.DataFrame({
        "num": rng.normal(size=n),
        "int": pd.Series(rng.integers(0, 50, n), dtype="uint8"),
        "cat": pd.Series(rng.choice(["a", "b", "c"], n), dtype="category"),
    })
    y = pd.Series(rng.integers(0, 2, n), name="target", dtype="int8")
    return X, y


def test_row_id_disjoint_and_complete(data):
    X, y = data
    s = make_seed_split(X, y, 0.2, seed=0)
    check_seed_split(s, n_total=len(X))
    assert s.X_train.index.name == "row_id"
    assert sorted(s.X_train.index.union(s.X_test.index)) == list(range(len(X)))


def test_row_id_points_to_original_row(data):
    X, y = data
    s = make_seed_split(X, y, 0.2, seed=3)
    pd.testing.assert_series_equal(
        s.X_test["num"], X.loc[s.X_test.index.to_numpy(), "num"].rename_axis("row_id"),
    )


def test_same_seed_same_split_other_seed_other_split(data):
    X, y = data
    a, b, c = (make_seed_split(X, y, 0.2, seed=k) for k in (0, 0, 1))
    assert a.X_test.index.equals(b.X_test.index)
    assert not a.X_test.index.equals(c.X_test.index)


def test_stratified(data):
    X, y = data
    s = make_seed_split(X, y, 0.2, seed=1)
    assert abs(s.y_test.mean() - y.mean()) < 0.03


def test_overlap_detected(data):
    X, y = data
    s = make_seed_split(X, y, 0.2, seed=0)
    s.X_test = pd.concat([s.X_test, s.X_train.iloc[:1]])
    s.y_test = pd.concat([s.y_test, s.y_train.iloc[:1]])
    with pytest.raises(ValueError, match="row_id"):
        check_seed_split(s)


def test_save_load_roundtrip(data, tmp_path):
    pytest.importorskip("pyarrow")
    X, y = data
    s = make_seed_split(X, y, 0.2, seed=2)
    meta = {"n_samples": len(X), "n_features": X.shape[1],
            "train_samples": len(s.X_train), "test_samples": len(s.X_test),
            "train_positive": int(s.y_train.sum()), "test_positive": int(s.y_test.sum())}
    save_seed_split(s, "toy", 2, meta, tmp_path)
    loaded, meta2 = load_seed_split("toy", 2, tmp_path)

    assert (tmp_path / "toy" / "seed_2" / "X_test.parquet").exists()
    assert loaded.X_test.index.equals(s.X_test.index)
    assert loaded.y_train.index.equals(s.y_train.index)
    assert isinstance(loaded.X_train["cat"].dtype, pd.CategoricalDtype)
    assert loaded.X_train["int"].dtype == np.uint8
    check_split(loaded, meta2)