import numpy as np
import pandas as pd
import pytest

from xai_transfer.data import (
    Split,
    check_split,
    load_split,
    save_split,
    unify_categories,
)
from xai_transfer.io import save_table
from xai_transfer.metrics import auc_with_ci
from xai_transfer.models import proba
from xai_transfer.preprocessing import preprocess_xgboost

CATS = ["<0", "0<=X<200", ">=200"]


def toy_split(with_nan: bool = False) -> Split:
    rng = np.random.default_rng(0)
    X = pd.DataFrame({
        "num": rng.normal(size=100),
        "cat": pd.Categorical(rng.choice(CATS, size=100)),
    })
    if with_nan:
        X.loc[::10, "num"] = np.nan  # 8 braków w części treningowej, 2 w testowej
    y = pd.Series((np.arange(100) % 3 == 0).astype("int8"), name="target")
    cut = lambda d, a, b: d.iloc[a:b].reset_index(drop=True)  # noqa: E731 (jak make_split)
    return Split(cut(X, 0, 80), cut(X, 80, 100), cut(y, 0, 80), cut(y, 80, 100))


def test_check_split_summary():
    info = check_split(toy_split())
    assert (info["n_train"], info["n_test"], info["n_features"]) == (80, 20, 2)
    assert (info["n_numeric"], info["n_categorical"], info["missing_cells"]) == (1, 1, 0)
    assert 0 < info["pos_rate_train"] < 1 and 0 < info["pos_rate_test"] < 1


def test_check_split_rejects_missing_values_unless_allowed():
    s = toy_split(with_nan=True)
    with pytest.raises(ValueError, match="brakujące wartości"):
        check_split(s)
    assert check_split(s, allow_missing=True)["missing_cells"] == 10


def test_check_split_detects_single_class():
    s = toy_split()
    s.y_test = s.y_test * 0
    with pytest.raises(ValueError, match="tylko jedną klasę"):
        check_split(s)


def test_check_split_rejects_non_binary_labels():
    s = toy_split()
    s.y_train = s.y_train * 2
    with pytest.raises(ValueError, match="nie są z"):
        check_split(s)


def test_check_split_rejects_text_columns():
    s = toy_split()
    s.X_train = s.X_train.assign(txt=["x"] * len(s.X_train))
    s.X_test = s.X_test.assign(txt=["x"] * len(s.X_test))
    with pytest.raises(ValueError, match="nieoczekiwanym typie"):
        check_split(s)


def test_check_split_detects_category_mismatch_and_unify_fixes_it():
    s = toy_split()
    s.X_test = s.X_test.assign(cat=s.X_test["cat"].cat.add_categories(["nowa"]))  # inny typ, bez braków
    with pytest.raises(ValueError, match="różnią się między train i test"):
        check_split(s)
    s.X_train, s.X_test = unify_categories(s.X_train, s.X_test)
    check_split(s)


def test_check_split_compares_with_metadata():
    meta = {"n_features": 2, "train_samples": 80, "test_samples": 20}
    check_split(toy_split(), meta)
    with pytest.raises(ValueError, match="train_samples=800"):
        check_split(toy_split(), {**meta, "train_samples": 800})


def test_unify_categories_shares_dtype_and_keeps_values():
    a = pd.DataFrame({"c": pd.Categorical(["x", "y"]), "n": [1, 2]})
    b = pd.DataFrame({"c": pd.Categorical(["z", "x"]), "n": [3, 4]})
    a2, b2 = unify_categories(a, b)
    assert a2["c"].dtype == b2["c"].dtype
    assert list(a2["c"].cat.categories) == ["x", "y", "z"]
    assert a2["c"].astype(str).tolist() == ["x", "y"]
    assert b2["c"].astype(str).tolist() == ["z", "x"]


def test_load_split_roundtrip_and_missing_files(tmp_path):
    pytest.importorskip("pyarrow")
    s = toy_split()
    save_split(s, "toy", {"train_samples": 80}, output_dir=tmp_path)
    loaded, meta = load_split("toy", tmp_path)
    pd.testing.assert_frame_equal(loaded.X_train, s.X_train)
    pd.testing.assert_frame_equal(loaded.X_test, s.X_test)
    pd.testing.assert_series_equal(loaded.y_train, s.y_train)
    assert meta["train_samples"] == 80
    with pytest.raises(FileNotFoundError, match="prepare_data"):
        load_split("nie-ma-takiego", tmp_path)


def test_preprocess_xgboost_names_are_xgboost_safe():
    s = toy_split()
    X_tr, X_te, _ = preprocess_xgboost(s.X_train, s.X_test)
    forbidden = set("[]<")
    assert not any(set(c) & forbidden for c in X_tr.columns)
    assert X_tr.columns.is_unique and list(X_tr.columns) == list(X_te.columns)
    assert "remainder__num" in X_tr.columns


def test_train_xgboost_on_preprocessed_data():
    pytest.importorskip("xgboost")
    from xai_transfer.models import proba, train_xgboost

    s = toy_split()
    X_tr, X_te, _ = preprocess_xgboost(s.X_train, s.X_test)
    model = train_xgboost(X_tr, s.y_train, seed=0, n_estimators=10)
    p = proba(model, X_te)
    assert p.shape == (len(X_te),)
    assert ((p >= 0) & (p <= 1)).all()


def test_auc_with_ci_contains_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=300)
    score = y + rng.normal(size=300)  # teoretyczne AUC ok. 0.76
    res = auc_with_ci(y, score, n_resamples=200, seed=0)
    assert res["auc_ci_low"] <= res["auc"] <= res["auc_ci_high"]
    assert 0.65 < res["auc"] < 0.9


def test_auc_with_ci_random_scores_near_half():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, size=2000)
    res = auc_with_ci(y, rng.random(2000), n_resamples=200, seed=0)
    assert res["auc_ci_low"] < 0.5 < res["auc_ci_high"]


def test_auc_with_ci_reproducible():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, size=200)
    score = y + rng.normal(size=200)
    assert auc_with_ci(y, score, 100, seed=3) == auc_with_ci(y, score, 100, seed=3)


def test_save_table_writes_parquet_and_config(tmp_path):
    pytest.importorskip("pyarrow")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("seed: 0\n")
    df = pd.DataFrame({"a": [1, 2]})
    out = save_table(df, cfg, "x", out_dir=tmp_path / "out")
    pd.testing.assert_frame_equal(pd.read_parquet(out), df)
    assert (tmp_path / "out" / "x.config.yaml").exists()


class FakeModel:
    def __init__(self):
        self.calls = []

    def predict_proba(self, X):
        self.calls.append(len(X))
        p = X["a"].to_numpy() / 100
        return np.column_stack([1 - p, p])


def test_proba_batching_gives_same_result_in_chunks():
    X = pd.DataFrame({"a": np.arange(95)})
    whole, chunked = FakeModel(), FakeModel()
    np.testing.assert_array_equal(proba(whole, X), proba(chunked, X, batch_size=30))
    assert whole.calls == [95]
    assert chunked.calls == [30, 30, 30, 5]
    assert proba(FakeModel(), X, batch_size=500).shape == (95,)  # porcja większa niż dane
    np.testing.assert_array_equal(proba(whole, X), proba(FakeModel(), X, batch_size=30, progress=True))
