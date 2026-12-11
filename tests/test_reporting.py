import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from test_metrics_1d import make_long  # wspólny generator tabeli długiej z testów metryk
from xai_transfer.metrics import aggregate_seeds, control_comparison, seed_metrics
from xai_transfer.reporting import (
    control_report_table,
    feature_label,
    format_mean_std,
    metrics_report_table,
    plot_control,
    plot_delta_scatter,
    plot_shape_profile,
    plot_sign_agreement,
    save_figure,
    save_report_table,
)


@pytest.fixture(scope="module")
def results():
    rng = np.random.default_rng(0)
    longs, metrics = [], []
    for seed in (0, 1, 2):
        long, shapes, _ = make_long(lambda z: z + rng.normal(0, 0.5, len(z)), seed=seed)
        longs.append(long)
        metrics.append(seed_metrics(long, shapes))
    metrics = pd.concat(metrics, ignore_index=True)
    c0 = pd.DataFrame({"dataset": "toy", "seed": [0, 1, 2], "c0_mean_abs_d_pfn": [0.02, 0.03, 0.025]})
    return longs[0], shapes, metrics, control_comparison(metrics, c0)


def test_feature_label_strips_openml_colon():
    assert feature_label("fAlpha:") == "fAlpha"
    assert feature_label("age") == "age"


def test_format_mean_std():
    assert format_mean_std(0.81234, 0.0312) == "0.812 ± 0.031"
    assert format_mean_std(float("nan"), 0.1) == "NA"
    assert format_mean_std(0.5, float("nan")) == "0.500"


def test_metrics_report_table(results, tmp_path):
    _, _, metrics, _ = results
    table = metrics_report_table(aggregate_seeds(metrics))
    assert list(table.columns[:6]) == ["dataset", "feature", "kind", "role", "strategy", "n_seeds"]
    assert (table["n_seeds"] == 3).all()
    assert table["role"].tolist().index("flat") > table["role"].tolist().index("top")  # najpierw cechy ważne
    assert " ± " in table.loc[0, "sign_agreement"]
    assert (table.loc[table["feature"] == "flat", "sign_agreement"] == "NA").all()  # |ΔEBM| < sign_eps

    path = save_report_table(table, "metrics_1d", tmp_path)
    assert path.suffix == ".csv"
    pd.testing.assert_frame_equal(pd.read_csv(path, keep_default_na=False), table.astype({"n_seeds": "int64"}),
                                  check_dtype=False)


def test_control_report_table(results):
    _, _, _, control = results
    table = control_report_table(control)
    assert set(table["strategy"]) == set(control["strategy"])
    assert (table["flat_feature"] == "flat").all() and (table["n_seeds"] == 3).all()
    assert table.loc[0, "c0_mean_abs_d_pfn"] == "0.025 ± 0.005"


@pytest.mark.parametrize("make", ["sign", "scatter", "shape_num", "shape_cat", "control"])
def test_plots_are_created_and_saved(results, tmp_path, make):
    long, shapes, metrics, control = results
    fig = {
        "sign": lambda: plot_sign_agreement(metrics, "toy"),
        "scatter": lambda: plot_delta_scatter(long, "x"),
        "shape_num": lambda: plot_shape_profile(long, shapes["x"]),
        "shape_cat": lambda: plot_shape_profile(long, shapes["job"]),
        "control": lambda: plot_control(control, "toy"),
    }[make]()
    assert isinstance(fig, Figure) and fig.axes
    path = save_figure(fig, make, tmp_path)
    assert path.exists() and path.stat().st_size > 1000


def test_plot_errors_on_missing_feature(results):
    long, shapes, _, _ = results
    with pytest.raises(ValueError, match="nope"):
        plot_delta_scatter(long, "nope")