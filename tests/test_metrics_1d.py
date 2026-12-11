import numpy as np
import pandas as pd
import pytest

from xai_transfer.generator import apply_perturbation, generate_perturbations
from xai_transfer.metrics import (
    LONG_COLUMNS,
    MetricsConfig,
    aggregate_seeds,
    c0_noise,
    check_long_table,
    clipped_logit,
    control_comparison,
    model_deltas,
    seed_metrics,
)
from xai_transfer.shape import ShapeFunction

LEVELS = pd.CategoricalDtype(["a", "b", "c"])
ROLES = {"x": "top", "job": "top", "flat": "flat"}


def make_data(n_train=400, n_eval=120):
    rng = np.random.default_rng(0)
    train = pd.DataFrame({
        "x": rng.uniform(0, 30, n_train),
        "job": pd.Series(rng.choice(["a", "b", "c"], n_train), dtype=LEVELS),
        "flat": rng.uniform(0, 2, n_train),
    })
    X = train.sample(n_eval, random_state=1)
    X.index = pd.Index(np.arange(5000, 5000 + n_eval), name="row_id")
    return train, X


def make_shapes():
    return {
        "x": ShapeFunction("x", "continuous", np.array([-1.0, -0.2, 0.4, 1.2]),
                           edges=np.array([0.0, 7.5, 15.0, 22.5, 30.0]), importance=0.8),
        "job": ShapeFunction("job", "nominal", np.array([0.6, -0.4, 0.1]),
                             categories=("a", "b", "c"), importance=0.5),
        "flat": ShapeFunction("flat", "continuous", np.array([0.0, 0.01]),
                              edges=np.array([0.0, 1.0, 2.0]), importance=0.005),
    }


def ebm_logit(X, shapes):
    return 0.1 + sum(shapes[f].evaluate(X[f]) for f in shapes)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def make_long(pfn_logit, n_eval=120, seed=0, dataset="toy"):
    """Tabela długa z generatora + atrapy modeli (EBM addytywny, 'TabPFN' = funkcja logitu EBM)."""
    train, X = make_data(n_eval=n_eval)
    shapes = make_shapes()
    table = generate_perturbations(X, train, shapes, ROLES)
    y = pd.Series(np.random.default_rng(seed).integers(0, 2, len(X)), index=X.index)

    base_ebm = ebm_logit(X, shapes)
    base_pfn = pfn_logit(base_ebm)
    frames = []
    for _, rows in table.groupby(["feature", "strategy", "variant"], observed=True):
        X_pert = apply_perturbation(X, rows)
        pos = X.index.get_indexer(rows["sample_idx"])
        pert_ebm = ebm_logit(X_pert, shapes)
        pert_pfn = pfn_logit(pert_ebm)
        frames.append(rows.assign(
            dataset=dataset, seed=seed, y_true=y.to_numpy()[pos],
            p_ebm_base=sigmoid(base_ebm[pos]), p_ebm_pert=sigmoid(pert_ebm[pos]),
            logit_ebm_base=base_ebm[pos], logit_ebm_pert=pert_ebm[pos],
            p_pfn_base=sigmoid(base_pfn[pos]), p_pfn_pert=sigmoid(pert_pfn[pos]),
            logit_pfn_base=base_pfn[pos], logit_pfn_pert=pert_pfn[pos],
        ))
    long = pd.concat(frames, ignore_index=True)[LONG_COLUMNS]
    return long, shapes, table


def row(metrics, feature, strategy):
    out = metrics[(metrics["feature"] == feature) & (metrics["strategy"] == strategy)]
    assert len(out) == 1
    return out.iloc[0]


# --- skala porównania -------------------------------------------------------

def test_clipped_logit_clips_to_1e4():
    out = clipped_logit([0.0, 1.0, 0.5], 1e-4)
    np.testing.assert_allclose(out, [np.log(1e-4 / (1 - 1e-4)), np.log((1 - 1e-4) / 1e-4), 0.0])


def test_delta_ebm_equals_shape_delta():
    long, shapes, _ = make_long(lambda z: z)
    d_ebm, _ = model_deltas(long)
    for feature, g in long.groupby("feature"):
        shape = shapes[feature]
        old, new = (g["value_old"], g["value_new"]) if shape.kind == "continuous" else (g["level_old"], g["level_new"])
        np.testing.assert_allclose(d_ebm[g.index], shape.delta(old.to_numpy(), new.to_numpy()), atol=1e-12)


# --- metryki jednego seeda --------------------------------------------------

def test_one_row_per_feature_and_strategy():
    long, shapes, _ = make_long(lambda z: z)
    m = seed_metrics(long, shapes)
    pairs = set(zip(m["feature"], m["strategy"]))
    assert pairs == set(zip(long["feature"], long["strategy"]))
    assert len(m) == len(pairs)


def test_model_identical_to_ebm_agrees_perfectly():
    long, shapes, _ = make_long(lambda z: z)
    m = seed_metrics(long, shapes)
    x = row(m, "x", "sweep")
    assert x["sign_agreement"] == 1.0 and x["sign_ci_low"] == 1.0
    # ~1, nie dokładnie 1: przejście logit -> p -> logit daje błędy rzędu 1e-16, które rozbijają remisy rang
    assert x["spearman"] == pytest.approx(1.0, abs=0.01)
    assert x["shape_spearman"] == pytest.approx(1.0)
    assert row(m, "job", "sweep")["shape_spearman"] == pytest.approx(1.0)
    assert x["flip_ebm"] == x["flip_pfn"]


def test_model_opposite_to_ebm_disagrees():
    long, shapes, _ = make_long(lambda z: -z)
    m = seed_metrics(long, shapes)
    x = row(m, "x", "shape_guided")
    assert x["sign_agreement"] == 0.0 and x["sign_ci_high"] == 0.0
    assert x["spearman"] == pytest.approx(-1.0, abs=0.01)
    assert row(m, "x", "sweep")["shape_spearman"] == pytest.approx(-1.0)


def test_unchanged_rows_are_excluded():
    long, shapes, _ = make_long(lambda z: z)
    m = seed_metrics(long, shapes)
    expected = long[long["changed"]].groupby(["feature", "strategy"]).size()
    for r in m.itertuples():
        assert r.n_changed == expected[(r.feature, r.strategy)]


def test_sign_filter_on_flat_feature_gives_na_but_magnitudes():
    long, shapes, _ = make_long(lambda z: z)
    flat = row(seed_metrics(long, shapes), "flat", "sweep")
    assert flat["n_sign"] == 0 and flat["frac_sign"] == 0.0   # |ΔEBM| <= 0,01 < 0,05
    assert np.isnan(flat["sign_agreement"])
    assert flat["mean_abs_d_ebm"] <= 0.01 + 1e-12


def test_constant_delta_gives_na_spearman():
    long, shapes, _ = make_long(lambda z: np.zeros_like(z))  # TabPFN nie reaguje: ΔTabPFN = 0
    m = seed_metrics(long, shapes)
    x = row(m, "x", "sweep")
    assert np.isnan(x["spearman"]) and np.isnan(x["shape_spearman"])
    assert x["mean_abs_d_pfn"] == 0.0


def test_too_few_samples_gives_na():
    long, shapes, _ = make_long(lambda z: z, n_eval=6)
    m = seed_metrics(long, shapes)  # min_samples = 30; shift: 4 warianty × 6 próbek = max 24
    shift = m[m["strategy"] == "shift"]
    assert (shift["n_changed"] < 30).all()
    assert shift[["sign_agreement", "spearman", "mean_abs_d_pfn", "flip_pfn"]].isna().all().all()


def test_bootstrap_ci_is_deterministic_and_contains_estimate():
    rng = np.random.default_rng(3)
    long, shapes, _ = make_long(lambda z: z + rng.normal(0, 0.8, len(z)))
    a, b = seed_metrics(long, shapes), seed_metrics(long, shapes)
    pd.testing.assert_frame_equal(a, b)
    x = row(a, "x", "sweep")
    assert 0.0 <= x["sign_ci_low"] <= x["sign_agreement"] <= x["sign_ci_high"] <= 1.0
    assert x["sign_ci_low"] < x["sign_ci_high"]


def test_seed_metrics_rejects_several_seeds():
    long, shapes, _ = make_long(lambda z: z)
    two = pd.concat([long, long.assign(seed=1)])
    with pytest.raises(ValueError, match="seed"):
        seed_metrics(two, shapes)


def test_missing_long_column_raises():
    long, _, _ = make_long(lambda z: z)
    with pytest.raises(ValueError, match="p_pfn_pert"):
        check_long_table(long.drop(columns="p_pfn_pert"))


def test_config_reads_yaml_layout():
    cfg = {"metrics": {"sign_eps": 0.1, "min_samples": 10, "bootstrap": {"n_resamples": 200}, "logit_clip": 1e-3}}
    c = MetricsConfig.from_cfg(cfg)
    assert (c.sign_eps, c.min_samples, c.n_resamples, c.logit_clip) == (0.1, 10, 200, 1e-3)


# --- kontrola H3 i agregacja ------------------------------------------------

def test_c0_noise():
    p = np.array([0.2, 0.5, 0.9])
    assert c0_noise(p, p) == 0.0
    assert c0_noise(p, 1 - p) > 0


def test_control_comparison_flat_vs_top_and_c0():
    long, shapes, _ = make_long(lambda z: z)
    m = seed_metrics(long, shapes)
    c0 = pd.DataFrame({"dataset": ["toy"], "seed": [0], "c0_mean_abs_d_pfn": [0.02]})
    h3 = control_comparison(m, c0)
    sweep = h3[h3["strategy"] == "sweep"].iloc[0]
    assert sweep["flat_feature"] == "flat"
    assert sweep["flat_mean_abs_d_pfn"] < sweep["top_mean_abs_d_pfn"]
    assert sweep["flat_to_top"] < 0.2
    assert sweep["c0_mean_abs_d_pfn"] == 0.02


def test_aggregate_over_seeds():
    long0, shapes, _ = make_long(lambda z: z, seed=0)
    long1, _, _ = make_long(lambda z: 0.5 * z, seed=1)
    m = pd.concat([seed_metrics(long0, shapes), seed_metrics(long1, shapes)], ignore_index=True)
    agg = aggregate_seeds(m)
    x = agg[(agg["feature"] == "x") & (agg["strategy"] == "sweep")].iloc[0]
    assert x["n_seeds"] == 2
    expected = m[(m["feature"] == "x") & (m["strategy"] == "sweep")]["mean_abs_d_pfn"]
    assert x["mean_abs_d_pfn_mean"] == pytest.approx(expected.mean())
    assert x["mean_abs_d_pfn_std"] == pytest.approx(expected.std())
    assert "seed_mean" not in agg.columns