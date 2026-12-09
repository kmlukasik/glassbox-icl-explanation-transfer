import warnings

import numpy as np
import pandas as pd
import pytest

from xai_transfer.generator import (
    COLUMNS,
    PerturbationConfig,
    apply_perturbation,
    assert_same_schema,
    generate_perturbations,
    rank_features,
    roles_from_ranking,
    validate_shape_guided,
    _merge_adjacent_bins,
    _shape_guided_numeric,
)
from xai_transfer.shape import ShapeFunction

LEVELS = ["a", "b", "c", "not-specified", "rare"]
LEVEL_DTYPE = pd.CategoricalDtype(LEVELS)


def make_data(n_eval=60):
    """Zbiór treningowy (400 wierszy) i ewaluacyjny z cechami: age (uint8), kids (uint8, mało wartości),
    income (float), job (kategoria z poziomem rzadkim i not-specified). Próg obsadzenia = 20."""
    rng = np.random.default_rng(0)
    n = 400
    age = np.r_[np.full(8, 18), rng.integers(20, 71, n - 8)]  # przedział [17, 20) ma tylko 8 próbek
    kids = np.r_[np.zeros(300), np.ones(80), np.full(20, 2)]
    job = np.r_[np.repeat(["a", "b", "c", "not-specified", "rare"], [150, 120, 80, 40, 10])]
    train = pd.DataFrame({
        "age": pd.Series(age, dtype="uint8"),
        "kids": pd.Series(kids, dtype="uint8"),
        "income": rng.normal(3000, 800, n),
        "job": pd.Series(job, dtype=LEVEL_DTYPE),
    })
    ev = train.sample(n_eval, random_state=1).reset_index(drop=True)
    return train, ev


def make_shapes():
    return {
        # przedział 0 jest rzadki (8 próbek) i ma skrajnie wysoki wkład: shape-guided nie może go wybrać
        "age": ShapeFunction("age", "continuous", scores=np.array([5.0, 0.3, -0.4, 0.9]),
                             edges=np.array([17.0, 20.0, 30.0, 45.0, 71.0]), importance=0.9),
        "kids": ShapeFunction("kids", "continuous", scores=np.array([0.1, -0.2, 0.0]),
                              edges=np.array([0.0, 0.5, 1.5, 2.5]), importance=0.01),
        "income": ShapeFunction("income", "continuous", scores=np.array([-0.5, -0.1, 0.2, 0.6]),
                                edges=np.array([500.0, 2400.0, 3000.0, 3600.0, 6000.0]), importance=0.5),
        # not-specified ma najwyższy, a rare najniższy wkład: oba mają być pominięte w shape-guided
        "job": ShapeFunction("job", "nominal", scores=np.array([0.2, -0.1, 0.4, 1.5, -2.0]),
                             categories=tuple(LEVELS), importance=0.7),
    }


ROLES = {"age": "top", "income": "top", "job": "top", "kids": "flat"}


def generate(**kwargs):
    train, ev = make_data()
    return train, ev, generate_perturbations(ev, train, make_shapes(), ROLES, **kwargs)


def part(table, feature, strategy):
    return table[(table["feature"] == feature) & (table["strategy"] == strategy)]


def test_min_support_is_max_of_absolute_and_fraction():
    cfg = PerturbationConfig()
    assert cfg.min_support(800) == 20 and cfg.min_support(5000) == 50 and cfg.min_support(39073) > 390


def test_merge_adjacent_bins_builds_supported_contiguous_segments_and_merges_tail():
    counts = np.array([4, 6, 3, 7, 5, 2])
    assert _merge_adjacent_bins(counts, threshold=10) == [
        (0, 1, 10),
        (2, 5, 17),  # końcowy fragment z licznością 7 jest dołączony do poprzedniego
    ]


def test_merge_adjacent_bins_returns_empty_when_total_support_is_too_small():
    assert _merge_adjacent_bins(np.array([2, 3, 4]), threshold=10) == []


def test_numeric_shape_guided_uses_weighted_segment_scores_and_segment_median():
    counts = np.array([4, 6, 3, 7, 5, 2])
    train = np.repeat(np.arange(6, dtype=float), counts)
    shape = ShapeFunction(
        "x", "continuous", scores=np.array([5.0, 1.0, -1.0, -0.5, 0.0, 0.5]),
        edges=np.arange(7, dtype=float),
    )

    targets, reason, diagnostics = _shape_guided_numeric(shape, train, integer=True, threshold=10)

    assert reason is None
    assert targets == {"up": 1.0, "down": 3.0}
    by_variant = {row["variant"]: row for row in diagnostics}
    assert (by_variant["up"]["bin_start"], by_variant["up"]["bin_end"]) == (0, 1)
    assert (by_variant["down"]["bin_start"], by_variant["down"]["bin_end"]) == (2, 5)
    assert by_variant["up"]["support"] == 10
    assert by_variant["down"]["support"] == 17
    assert by_variant["up"]["segment_score"] == pytest.approx(2.6)
    assert by_variant["down"]["segment_score"] == pytest.approx(-5.5 / 17)
    # Wkład konkretnej mediany nie musi być równy średniemu wkładowi segmentu.
    assert by_variant["down"]["target_score"] != pytest.approx(by_variant["down"]["segment_score"])


def test_shape_guided_validation_does_not_require_positive_mean_delta_on_eval_rows():
    # Segment up ma najwyższy średni wkład, ale jego mediana leży w binie o niższym score.
    # Wszystkie próbki ewaluacyjne zaczynają w binie o score=10, więc delta dla up jest ujemna.
    train = pd.DataFrame({
        "x": np.r_[np.full(12, 0.5), np.full(8, 1.5), np.full(20, 2.5), np.full(20, 3.5)]
    })
    X = pd.DataFrame({"x": np.full(5, 1.5)})
    shape = ShapeFunction(
        "x", "continuous", scores=np.array([0.0, 10.0, -1.0, 1.0]),
        edges=np.arange(5, dtype=float),
    )
    table = generate_perturbations(
        X, train, {"x": shape}, {"x": "top"},
        PerturbationConfig(strategies=("shape_guided",), min_support_abs=20, min_support_frac=0.0),
    )

    up = table[table["variant"] == "up"]
    delta_up = shape.delta(up["value_old"].to_numpy(), up["value_new"].to_numpy())
    assert np.mean(delta_up) < 0  # nie jest błędem: wybór dotyczy średniego wkładu segmentu
    validate_shape_guided(table, {"x": shape})


def test_numeric_shape_guided_skips_when_merging_leaves_only_one_segment():
    train = np.repeat(np.arange(3, dtype=float), 10)
    shape = ShapeFunction(
        "x", "continuous", scores=np.array([-1.0, 0.0, 1.0]),
        edges=np.arange(4, dtype=float),
    )
    targets, reason, diagnostics = _shape_guided_numeric(shape, train, integer=False, threshold=20)
    assert targets is None
    assert "mniej niż 2 segmenty" in reason
    assert diagnostics == []


def test_table_has_required_columns_roles_and_kinds():
    _, ev, table = generate()
    assert list(table.columns) == COLUMNS
    assert dict(table.drop_duplicates("feature").set_index("feature")["role"].astype(str)) == ROLES
    kinds = table.drop_duplicates("feature").set_index("feature")["kind"].astype(str)
    assert kinds["job"] == "nominal" and kinds["age"] == "continuous"
    assert set(table["sample_idx"]) == set(ev.index)


def test_sweep_numeric_uses_eleven_training_quantiles_between_q05_and_q95():
    train, _, table = generate()
    rows = part(table, "income", "sweep")
    grid = rows.drop_duplicates("variant")
    expected = np.quantile(train["income"], np.linspace(0.05, 0.95, 11))
    assert list(grid["variant"].astype(str)) == [f"q{q:02d}" for q in (5, 14, 23, 32, 41, 50, 59, 68, 77, 86, 95)]
    np.testing.assert_allclose(grid["value_new"].to_numpy(), expected)
    lo, hi = np.quantile(train["income"], [0.05, 0.95])
    assert rows["value_new"].between(lo, hi).all()


def test_sweep_integer_feature_has_no_duplicate_points():
    _, _, table = generate()
    grid = part(table, "kids", "sweep").drop_duplicates("variant")["value_new"].to_numpy()
    assert len(grid) == len(set(grid)) < 11
    assert np.array_equal(grid, np.round(grid))


def test_sweep_nominal_covers_only_well_supported_levels():
    _, ev, table = generate()
    rows = part(table, "job", "sweep")
    assert set(rows["variant"].astype(str)) == {"a", "b", "c", "not-specified"}  # rare (10 < 20) odpada
    one = rows[rows["variant"] == "a"]
    np.testing.assert_array_equal(one["changed"].to_numpy(), (ev["job"].astype(str) != "a").to_numpy())
    assert (one["level_new"] == "a").all() and one["value_new"].isna().all()


def test_shape_guided_numeric_merges_rare_bins_and_uses_train_median_of_selected_segment():
    train, _, table = generate()
    shape = make_shapes()["age"]
    bins = np.searchsorted(shape.edges[1:-1], train["age"].to_numpy(float), side="right")
    assert np.bincount(bins)[0] < 20 and (np.bincount(bins)[1:] >= 20).all()
    rows = part(table, "age", "shape_guided")
    up = rows[rows["variant"] == "up"]["value_new"].unique()
    down = rows[rows["variant"] == "down"]["value_new"].unique()
    assert len(up) == 1 and len(down) == 1
    assert up[0] == np.round(np.median(train["age"][bins == 3])) and down[0] == np.round(np.median(train["age"][bins == 2]))
    assert np.searchsorted(shape.edges[1:-1], up[0], side="right") == 3  # wartość pozostaje w wybranym segmencie
    diagnostics = pd.DataFrame(table.attrs["shape_guided_selection"])
    age_diagnostics = diagnostics[diagnostics["feature"] == "age"].set_index("variant")
    assert age_diagnostics.loc["up", "support"] >= 20
    assert age_diagnostics.loc["down", "support"] >= 20


def test_shape_guided_nominal_excludes_not_specified_and_rare_levels():
    _, _, table = generate()
    rows = part(table, "job", "shape_guided")
    assert (rows[rows["variant"] == "up"]["level_new"] == "c").all()
    assert (rows[rows["variant"] == "down"]["level_new"] == "b").all()


def test_shift_clips_to_q05_q95_and_rounds_integer_features():
    train, ev, table = generate()
    rows = part(table, "income", "shift")
    assert list(rows.drop_duplicates("variant")["variant"].astype(str)) == ["-1", "-0.5", "+0.5", "+1"]
    std = train["income"].std()
    lo, hi = np.quantile(train["income"], [0.05, 0.95])
    plus = rows[rows["variant"] == "+0.5"]
    np.testing.assert_allclose(plus["value_new"].to_numpy(), np.clip(ev["income"].to_numpy() + 0.5 * std, lo, hi))
    age = part(table, "age", "shift")["value_new"].to_numpy()
    q05, q95 = np.quantile(train["age"], [0.05, 0.95])
    assert np.array_equal(age, np.round(age)) and age.min() >= round(q05) and age.max() <= round(q95)
    assert part(table, "job", "shift").empty  # cechy kategoryczne: nie dotyczy


def test_unchanged_rows_are_flagged_and_rest_differs():
    _, _, table = generate()
    same = table[~table["changed"]]
    assert len(same) > 0
    numeric = same[same["kind"] == "continuous"]
    assert (numeric["value_old"] == numeric["value_new"]).all()
    moved = table[table["changed"] & (table["kind"] == "continuous")]
    assert (moved["value_old"] != moved["value_new"]).all()


def test_generator_is_deterministic():
    _, _, a = generate()
    _, _, b = generate()
    pd.testing.assert_frame_equal(a, b)


def test_apply_perturbation_sets_new_values_and_keeps_schema():
    train, ev, table = generate()
    rows = table[(table["feature"] == "age") & (table["strategy"] == "shift") & (table["variant"] == "+1")]
    out = apply_perturbation(ev, rows)
    np.testing.assert_array_equal(out["age"].to_numpy(), rows["value_new"].to_numpy().astype("uint8"))
    pd.testing.assert_frame_equal(out.drop(columns="age"), ev.drop(columns="age"))
    assert out["age"].dtype == ev["age"].dtype
    cat = table[(table["feature"] == "job") & (table["strategy"] == "sweep") & (table["variant"] == "b")]
    out = apply_perturbation(ev, cat)
    assert (out["job"] == "b").all() and out["job"].dtype == ev["job"].dtype


def test_apply_perturbation_requires_exactly_one_variant():
    _, ev, table = generate()
    with pytest.raises(ValueError, match="dokładnie jednego"):
        apply_perturbation(ev, part(table, "job", "sweep"))


def test_assert_same_schema_detects_type_category_and_order_changes():
    _, ev, _ = generate()
    assert_same_schema(ev, ev.copy())
    with pytest.raises(ValueError, match="typy lub kategorie"):
        assert_same_schema(ev, ev.assign(age=ev["age"].astype(float)))
    with pytest.raises(ValueError, match="typy lub kategorie"):
        assert_same_schema(ev, ev.assign(job=ev["job"].cat.add_categories(["nowy"])))
    with pytest.raises(ValueError, match="kolejności"):
        assert_same_schema(ev, ev[list(reversed(ev.columns))])


def test_validate_shape_guided_detects_swapped_up_and_down():
    _, _, table = generate()
    validate_shape_guided(table, make_shapes())  # generator robi to sam, tu wprost
    swapped = table.copy()
    guided = swapped["strategy"] == "shape_guided"
    swapped.loc[guided, "variant"] = swapped.loc[guided, "variant"].astype(str).map({"up": "down", "down": "up"})
    with pytest.raises(ValueError, match="Niepoprawny wybór segmentów"):
        validate_shape_guided(swapped, make_shapes())


def test_feature_without_two_supported_targets_is_skipped_with_reason():
    train, ev = make_data()
    train["job"] = pd.Series(["a"] * 395 + ["rare"] * 5, dtype=LEVEL_DTYPE)  # tylko jeden dobrze obsadzony poziom
    ev["job"] = pd.Series(["a"] * len(ev), dtype=LEVEL_DTYPE)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        table = generate_perturbations(ev, train, make_shapes(), ROLES)
    assert any("shape_guided" in str(w.message) and "job" in str(w.message) for w in caught)
    skipped = table.attrs["skipped"]
    assert {"feature": "job", "strategy": "shape_guided"}.items() <= skipped[0].items()
    assert part(table, "job", "shape_guided").empty and not part(table, "job", "sweep").empty


def test_generator_rejects_bad_inputs():
    train, ev = make_data()
    shapes = make_shapes()
    with pytest.raises(ValueError, match="unikalny"):
        generate_perturbations(pd.concat([ev, ev]), train, shapes, ROLES)
    with pytest.raises(ValueError, match="Brak funkcji kształtu"):
        generate_perturbations(ev, train, {k: v for k, v in shapes.items() if k != "age"}, ROLES)
    with pytest.raises(ValueError, match="nie zgadza się z typem kolumny"):
        generate_perturbations(ev.assign(job=ev["job"].astype(str)), train, shapes, ROLES)
    with pytest.raises(ValueError, match="braki danych"):
        generate_perturbations(ev.assign(income=np.where(ev.index == 0, np.nan, ev["income"])), train, shapes, ROLES)
    with pytest.raises(ValueError, match="Nieznane strategie"):
        PerturbationConfig(strategies=("sweep", "nie_ma"))


def test_config_is_read_from_the_yaml_layout_of_the_spec():
    cfg = PerturbationConfig.from_cfg({
        "perturbation": {
            "strategies": ["sweep", "shift"], "value_range": {"q_min": 0.1, "q_max": 0.9},
            "grid": {"n_points": 5}, "shift_std": [-1.0, 1.0],
        },
        "features": {"min_support": {"abs": 30, "frac": 0.02}},
    })
    assert cfg.strategies == ("sweep", "shift") and (cfg.q_min, cfg.q_max, cfg.n_points) == (0.1, 0.9, 5)
    assert cfg.shift_std == (-1.0, 1.0) and cfg.min_support(1000) == 30
    assert PerturbationConfig.from_cfg({}) == PerturbationConfig()


def make_ranking_shapes():
    def shape(name, kind, importance):
        if kind == "continuous":
            return ShapeFunction(name, kind, scores=np.zeros(1), edges=np.array([0.0, 1.0]), importance=importance)
        return ShapeFunction(name, kind, scores=np.zeros(1), categories=("x",), importance=importance)

    spec = {"n1": ("continuous", 1.0), "n2": ("continuous", 0.8), "n3": ("continuous", 0.6), "n4": ("continuous", 0.4),
            "c1": ("nominal", 0.9), "c2": ("nominal", 0.5), "c3": ("nominal", 0.3), "c4": ("nominal", 0.2),
            "tiny": ("nominal", 0.02), "education": ("nominal", 0.95)}
    return {name: shape(name, *v) for name, v in spec.items()}


def test_rank_features_picks_top_numeric_and_categorical_plus_one_flat():
    ranking = rank_features(make_ranking_shapes(), exclude=["education"])
    roles = roles_from_ranking(ranking)
    assert [f for f, r in roles.items() if r == "top"] == ["n1", "c1", "n2", "n3", "c2", "c3"]  # kolejność rankingu
    assert roles["tiny"] == "flat" and list(roles)[-1] == "tiny"
    assert "education" not in set(ranking["feature"])
    assert ranking.loc[ranking["role"] == "flat", "flat_ok"].iloc[0]  # 0.02 <= 5% z 1.0


def test_rank_features_flags_flat_that_is_not_flat_enough():
    shapes = {k: v for k, v in make_ranking_shapes().items() if k != "tiny"}
    ranking = rank_features(shapes, exclude=["education"])
    flat = ranking[ranking["role"] == "flat"]
    assert list(flat["feature"]) == ["n4"] or list(flat["feature"]) == ["c4"]
    assert not flat["flat_ok"].iloc[0]  # najmniej ważna (0.2) to 20% z 1.0, więc flat_ok = False


def test_rank_features_takes_all_when_a_type_has_fewer_than_k():
    shapes = {k: v for k, v in make_ranking_shapes().items() if k in ("n1", "c1", "c2", "c4", "tiny")}
    roles = roles_from_ranking(rank_features(shapes, top_k_numeric=3, top_k_categorical=3))
    assert roles == {"n1": "top", "c1": "top", "c2": "top", "c4": "top", "tiny": "flat"}  # 1 numeryczna < 3


def test_rank_features_warns_when_no_feature_is_left_for_the_flat_role():
    shapes = {k: v for k, v in make_ranking_shapes().items() if k in ("n1", "c1")}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        roles = roles_from_ranking(rank_features(shapes))
    assert roles == {"n1": "top", "c1": "top"}
    assert any("płaską" in str(w.message) for w in caught)



def _make_single_numeric_feature_case(train_values):
    """Buduje minimalne dane do testów brzegowych strategii shift."""
    train = pd.DataFrame({"x": train_values}, dtype=float)
    evaluation = pd.DataFrame({"x": [1.0, 2.0]})
    shapes = {
        "x": ShapeFunction(
            "x", "continuous", scores=np.array([0.0]),
            edges=np.array([-10.0, 10.0]), importance=1.0,
        )
    }
    return train, evaluation, shapes


def _assert_shift_is_skipped_without_numpy_runtime_warnings(train_values, expected_reason):
    train, evaluation, shapes = _make_single_numeric_feature_case(train_values)

    # Generator powinien zgłosić własne ostrzeżenie o pominięciu shift,
    # ale nie powinien wywoływać ostrzeżeń NumPy podczas obliczania std.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        table = generate_perturbations(
            evaluation,
            train,
            shapes,
            {"x": "top"},
            PerturbationConfig(strategies=("shift",)),
        )

    assert table.empty
    assert table.attrs["skipped"] == [
        {"feature": "x", "strategy": "shift", "reason": expected_reason}
    ]
    assert any(
        issubclass(item.category, UserWarning) and expected_reason in str(item.message)
        for item in caught
    )
    assert not any(issubclass(item.category, RuntimeWarning) for item in caught)


def test_shift_is_skipped_when_training_has_only_one_sample():
    """Przy jednej próbce std(ddof=1) nie jest określone; skip bez ostrzeżeń NumPy."""
    _assert_shift_is_skipped_without_numpy_runtime_warnings(
        [1.0],
        "za mało próbek treningowych do obliczenia odchylenia standardowego",
    )


def test_shift_is_skipped_for_constant_training_feature():
    """Cecha stała ma std=0, więc przesunięcie o std nie zmieniłoby wartości."""
    _assert_shift_is_skipped_without_numpy_runtime_warnings(
        [5.0, 5.0, 5.0],
        "cecha stała w zbiorze treningowym",
    )

def test_delta_from_shape_function_matches_ebm_decision_function():
    """ShapeFunction.delta musi zgadzać się z różnicą decision_function EBM na zaburzonych danych"""
    interpret = pytest.importorskip("interpret.glassbox")
    from xai_transfer.shape import extract_shape_functions

    rng = np.random.default_rng(0)
    n = 600
    num = rng.normal(size=n)
    cnt = rng.integers(0, 6, n)
    cat = rng.choice(["a", "b", "c", "d"], n, p=[0.4, 0.3, 0.2, 0.1])
    logit = 1.2 * num - 0.4 * cnt + np.select([cat == "a", cat == "b"], [0.8, -0.5], 0.0)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    X = pd.DataFrame({
        "num": num, "cnt": pd.Series(cnt, dtype="uint8"),
        "cat": pd.Series(cat, dtype=pd.CategoricalDtype(["a", "b", "c", "d"])),
    })
    X_train, X_test, y_train = X.iloc[:450], X.iloc[450:].reset_index(drop=True), y[:450]
    ebm = interpret.ExplainableBoostingClassifier(interactions=0, max_rounds=100, outer_bags=2, random_state=0)
    ebm.fit(X_train, y_train)
    shapes = extract_shape_functions(ebm)
    roles = roles_from_ranking(rank_features(shapes, top_k_numeric=2, top_k_categorical=1))
    assert set(roles) == {"num", "cnt", "cat"}

    table = generate_perturbations(X_test, X_train, shapes, roles, PerturbationConfig(min_support_abs=5, min_support_frac=0.0))
    base = ebm.decision_function(X_test)
    for _, rows in table.groupby(["feature", "strategy", "variant"], observed=True):
        feature, shape = str(rows["feature"].iloc[0]), shapes[str(rows["feature"].iloc[0])]
        expected = ebm.decision_function(apply_perturbation(X_test, rows)) - base
        old, new = (rows["value_old"], rows["value_new"]) if shape.kind == "continuous" else (rows["level_old"], rows["level_new"])
        np.testing.assert_allclose(shape.delta(old.to_numpy(), new.to_numpy()), expected, atol=1e-8)
