import numpy as np
import pandas as pd
import pytest

from xai_transfer.shape import (
    extract_shape_functions,
    shapes_to_frame,
    verify_shape_functions,
)


class FakeExplanation:
    def __init__(self, data):
        self._data = data

    def data(self, i):
        return self._data[i]


class FakeEBM:
    """Atrapa EBM-a z tymi atrybutami interpret, z których korzysta shape.py"""

    term_names_ = ["duration", "purpose", "duration & purpose"]
    term_features_ = [(0,), (1,), (0, 1)]
    feature_types_in_ = ["continuous", "nominal"]

    def __init__(self, duration_scores):
        self._data = [
            {
                "type": "univariate",
                "names": [0.0, 10.0, 20.0, 40.0],
                "scores": duration_scores,
                "lower_bounds": None,
                "upper_bounds": None,
            },
            {"type": "univariate", "names": ["car", "radio"], "scores": [0.5, -0.5]},
            {"type": "interaction"},
        ]

    def term_importances(self):
        return [0.8, 0.2, 0.0]

    def explain_global(self):
        return FakeExplanation(self._data)


def make_shapes(duration_scores=(0.4, 0.0, -0.6)):
    return extract_shape_functions(FakeEBM(list(duration_scores)))


def test_interaction_terms_are_skipped():
    assert set(make_shapes()) == {"duration", "purpose"}


def test_step_plot_layout_gives_same_result():
    # interpret może powtarzać ostatnią wartość, żeby narysować wykres schodkowy
    a = make_shapes((0.4, 0.0, -0.6))["duration"]
    b = make_shapes((0.4, 0.0, -0.6, -0.6))["duration"]
    np.testing.assert_array_equal(a.scores, b.scores)
    np.testing.assert_array_equal(a.edges, b.edges)


def test_importance_is_attached():
    shapes = make_shapes()
    assert shapes["duration"].importance == 0.8
    assert shapes["purpose"].importance == 0.2


def test_continuous_evaluate_bins_and_edges():
    f = make_shapes()["duration"]
    values = [-5.0, 0.0, 9.99, 10.0, 25.0, 40.0, 100.0, np.nan]
    out = f.evaluate(values)
    # wartość równa krawędzi trafia do przedziału po prawej, poza zakresem do skrajnych
    np.testing.assert_array_equal(out[:7], [0.4, 0.4, 0.4, 0.0, -0.6, -0.6, -0.6])
    assert np.isnan(out[7])


def test_nominal_evaluate_and_unknown_category():
    f = make_shapes()["purpose"]
    out = f.evaluate(pd.Series(pd.Categorical(["radio", "car", "education"])))
    assert out[0] == -0.5 and out[1] == 0.5
    assert np.isnan(out[2])


def test_delta_is_difference_of_evaluations():
    f = make_shapes()["duration"]
    np.testing.assert_allclose(f.delta([5.0, 15.0], [25.0, 5.0]), [-1.0, 0.4])


def test_best_worst_and_trend():
    f = make_shapes()["duration"]
    assert f.best() == 5.0 and f.worst() == 30.0
    assert f.trend() == -1.0
    g = make_shapes()["purpose"]
    assert g.best() == "car" and g.worst() == "radio"
    assert np.isnan(g.trend())


def test_frames_have_expected_columns():
    shapes = make_shapes()
    df = shapes["duration"].to_frame()
    assert list(df.columns) == ["feature", "kind", "bin_low", "bin_high", "score"]
    assert len(df) == 3
    all_df = shapes_to_frame(shapes)
    assert set(all_df["feature"]) == {"duration", "purpose"}


def test_real_ebm_shape_functions_match_ebm_contributions():
    """Test integracyjny: wymaga biblioteki interpret"""
    pytest.importorskip("interpret")
    from interpret.glassbox import ExplainableBoostingClassifier

    rng = np.random.default_rng(0)
    n = 600
    X = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "cat": pd.Categorical(rng.choice(["a", "b", "c"], n)),
            "noise": rng.normal(size=n),
        }
    )
    logit = -1.5 * X["x"] + np.where(X["cat"] == "a", 1.0, -0.5)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    ebm = ExplainableBoostingClassifier(
        interactions=0, outer_bags=2, max_rounds=200, random_state=0
    ).fit(X, y)

    shapes = extract_shape_functions(ebm)
    assert set(shapes) == {"x", "cat", "noise"}

    errors = verify_shape_functions(ebm, X, shapes)
    assert max(errors.values()) < 1e-6, errors
    assert shapes["x"].trend() < -0.5  # wkład maleje wraz z x
    assert shapes["x"].importance > shapes["noise"].importance
