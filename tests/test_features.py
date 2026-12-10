import numpy as np
import pandas as pd
import pytest

from xai_transfer.features import (
    add_support_flags,
    bin_support,
    is_well_populated,
    load_feature_selection,
    min_support_from_cfg,
    save_feature_selection,
    select_features,
    well_populated_mask,
)
from xai_transfer.generator import generate_perturbations
from xai_transfer.shape import ShapeFunction

LEVELS = pd.CategoricalDtype(["a", "b", "rare"])
CFG = {
    "exclude_features": {"toy": ["dup"]},
    "features": {"top_k_numeric": 1, "top_k_categorical": 1, "selection_seed": 0,
                 "flat_max_rel_importance": 0.05, "min_support": {"abs": 20, "frac": 0.01}},
}


def make_train():
    # x: przedział [0, 10) ma 5 próbek (rzadki), [10, 20) i [20, 30] po 100
    x = np.r_[np.full(5, 5.0), np.full(100, 15.0), np.full(100, 25.0)]
    job = np.r_[np.repeat(["a", "b", "rare"], [120, 75, 10])]
    return pd.DataFrame({"x": x, "job": pd.Series(job, dtype=LEVELS)})


def make_shapes():
    return {
        "x": ShapeFunction("x", "continuous", np.array([2.0, 0.0, -1.0]),
                           edges=np.array([0.0, 10.0, 20.0, 30.0]), importance=0.8),
        "job": ShapeFunction("job", "nominal", np.array([0.5, -0.5, 3.0]),
                             categories=("a", "b", "rare"), importance=0.6),
        "dup": ShapeFunction("dup", "continuous", np.array([0.1, 0.1]),
                             edges=np.array([0.0, 1.0, 2.0]), importance=0.9),
        "flat": ShapeFunction("flat", "continuous", np.array([0.0, 0.01]),
                              edges=np.array([0.0, 1.0, 2.0]), importance=0.01),
    }


def test_select_features_excludes_and_assigns_roles():
    ranking = select_features(make_shapes(), CFG, "toy")
    assert "dup" not in set(ranking["feature"])
    roles = dict(zip(ranking["feature"], ranking["role"]))
    assert roles == {"x": "top", "job": "top", "flat": "flat"}
    assert bool(ranking.loc[ranking["feature"] == "flat", "flat_ok"].item())
    assert (ranking["dataset"] == "toy").all()


def test_select_features_unknown_exclude_raises():
    cfg = {**CFG, "exclude_features": {"toy": ["nope"]}}
    with pytest.raises(ValueError, match="nope"):
        select_features(make_shapes(), cfg, "toy")


def test_feature_selection_roundtrip(tmp_path):
    pytest.importorskip("pyarrow")
    ranking = select_features(make_shapes(), CFG, "toy")
    save_feature_selection(ranking, "toy", tmp_path)
    loaded, roles = load_feature_selection("toy", tmp_path)
    assert roles == {"x": "top", "job": "top", "flat": "flat"}
    assert list(loaded["feature"]) == list(ranking["feature"])


def test_min_support_from_cfg():
    assert min_support_from_cfg(CFG, 1000) == 20
    assert min_support_from_cfg(CFG, 39073) == pytest.approx(390.73)


def test_bin_support_counts():
    shapes, train = make_shapes(), make_train()
    num = bin_support(shapes["x"], train, 20)
    assert num["n_train"].tolist() == [5, 100, 100]
    assert num["well_populated"].tolist() == [False, True, True]
    cat = bin_support(shapes["job"], train, 20)
    assert cat["n_train"].tolist() == [120, 75, 10]
    assert cat["well_populated"].tolist() == [True, True, False]


def test_is_well_populated_values():
    shapes, train = make_shapes(), make_train()
    assert is_well_populated(shapes["x"], [1.0, 12.0, 29.0], train, 20).tolist() == [False, True, True]
    # wartość poza krawędziami trafia do skrajnego przedziału, jak w ShapeFunction.evaluate
    assert is_well_populated(shapes["x"], [-5.0, 100.0], train, 20).tolist() == [False, True]
    assert is_well_populated(shapes["job"], ["a", "rare", "nieznany"], train, 20).tolist() == [True, False, False]


def test_well_populated_mask_shape_and_index():
    shapes, train = make_shapes(), make_train()
    X = train.iloc[[0, 10, 200]].copy()
    X.index = pd.Index([7, 8, 9], name="row_id")
    mask = well_populated_mask(X, shapes, train, 20, features=["x", "job"])
    assert mask.index.equals(X.index)
    assert mask["x"].tolist() == [False, True, True]
    assert mask["job"].tolist() == [True, True, False]


def test_add_support_flags_on_generator_table():
    shapes, train = make_shapes(), make_train()
    X = train.iloc[::7].reset_index(drop=True)  # zawiera wiersz 0 (x=5, rzadki) i 203 (job=rare)
    roles = {"x": "top", "job": "top"}
    table = generate_perturbations(X, train, {f: shapes[f] for f in roles}, roles)
    flagged = add_support_flags(table, shapes, train, 20)
    assert len(flagged) == len(table)
    # shape-guided wybiera tylko dobrze obsadzone wartości docelowe
    guided = flagged[flagged["strategy"] == "shape_guided"]
    assert not guided.empty and guided["new_supported"].all()
    # stara wartość z rzadkiego przedziału / poziomu jest oznaczona
    rare_old = flagged[(flagged["feature"] == "job") & (flagged["level_old"] == "rare")]
    assert not rare_old.empty and (~rare_old["old_supported"]).all()
    rare_x = flagged[(flagged["feature"] == "x") & (flagged["value_old"] == 5.0)]
    assert not rare_x.empty and (~rare_x["old_supported"]).all()