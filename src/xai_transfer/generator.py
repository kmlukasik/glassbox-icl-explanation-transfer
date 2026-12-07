"""Główny generator perturbacji jednowymiarowych.

Przyjmuje dane treningowe i ewaluacyjne, funkcje kształtu EBM oraz role cech.
Zwraca tabelę instrukcji zmian; predykcje modeli i metryki są liczone osobno.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

# Re-eksportujemy dotychczasowy interfejs, aby istniejące skrypty i testy
# nadal mogły importować funkcje z xai_transfer.generator.
from xai_transfer.perturbation_setup import (
    PerturbationConfig,
    rank_features,
    roles_from_ranking,
)
from xai_transfer.perturbation_strategies import (
    COLUMNS,
    _bin_index,
    _merge_adjacent_bins,
    _rows,
    _shape_guided_nominal,
    _shape_guided_numeric,
    _supported_levels,
    _sweep_numeric,
)
from xai_transfer.perturbation_validation import (
    _validate_numeric_values,
    apply_perturbation,
    assert_same_schema,
    validate_shape_guided,
)


def _check_inputs(X, X_train, shapes, roles) -> None:
    """Sprawdza, czy dane pasują do funkcji kształtu i wybranych cech."""
    if not X.index.is_unique:
        raise ValueError("Indeks X musi być unikalny (jest używany jako sample_idx)")

    for feature in roles:
        if feature not in shapes:
            raise ValueError(f"Brak funkcji kształtu dla cechy '{feature}'")
        if feature not in X.columns or feature not in X_train.columns:
            missing_in = "X" if feature not in X.columns else "X_train"
            raise ValueError(f"Cechy '{feature}' nie ma w {missing_in}")

        categorical = isinstance(X[feature].dtype, pd.CategoricalDtype)
        if (shapes[feature].kind == "nominal") != categorical:
            raise ValueError(
                f"Cecha '{feature}': typ funkcji kształtu ({shapes[feature].kind}) "
                f"nie zgadza się z typem kolumny ({X[feature].dtype})"
            )
        if X[feature].isna().any() or X_train[feature].isna().any():
            raise ValueError(f"Cecha '{feature}' ma braki danych, a generator ich nie obsługuje")


def generate_perturbations(
    X: pd.DataFrame,
    X_train: pd.DataFrame,
    shapes: dict,
    roles: dict[str, str],
    config: PerturbationConfig | None = None,
    validate: bool = True,
) -> pd.DataFrame:
    """Generuje po jednym wierszu na próbkę, cechę, strategię i wariant."""
    config = config or PerturbationConfig()
    _check_inputs(X, X_train, shapes, roles)

    min_support = config.min_support(len(X_train))
    sample_indices = X.index.to_numpy()
    frames, skipped, selections = [], [], []

    def skip(feature, strategy, reason):
        skipped.append({"feature": feature, "strategy": strategy, "reason": reason})
        warnings.warn(f"Pominięto {strategy} dla '{feature}': {reason}", stacklevel=3)

    for feature, role in roles.items():
        shape = shapes[feature]
        is_numeric = shape.kind == "continuous"

        if is_numeric:
            integer = pd.api.types.is_integer_dtype(X[feature].dtype)
            old = X[feature].to_numpy(dtype=float)
            train = X_train[feature].to_numpy(dtype=float)
            levels = None
        else:
            integer = False
            old = X[feature].astype(str).to_numpy(dtype=object)
            train = None
            levels = _supported_levels(shape, X, X_train, min_support)

        def add(strategy, variant, new_values):
            frames.append(_rows(
                feature, shape.kind, role, strategy, variant,
                sample_indices, old, new_values,
            ))

        for strategy in config.strategies:
            if strategy == "sweep":
                if is_numeric:
                    for variant, value in _sweep_numeric(train, integer, config):
                        add("sweep", variant, value)
                elif levels:
                    for level in levels:
                        add("sweep", level, level)
                else:
                    skip(feature, "sweep", f"żaden poziom nie ma {min_support:g} próbek treningowych")

            elif strategy == "shape_guided":
                if is_numeric:
                    targets, reason, diagnostics = _shape_guided_numeric(
                        shape, train, integer, min_support
                    )
                    selections.extend({"feature": feature, **item} for item in diagnostics)
                else:
                    targets, reason = _shape_guided_nominal(
                        shape, levels, config.exclude_levels
                    )
                    if targets is not None:
                        category_counts = X_train[feature].astype(str).value_counts()
                        category_scores = dict(zip(shape.categories, shape.scores))
                        for variant, target in targets.items():
                            score = float(category_scores[target])
                            selections.append({
                                "feature": feature, "variant": variant,
                                "bin_start": None, "bin_end": None,
                                "support": int(category_counts.get(target, 0)),
                                "segment_score": score,
                                "target_value": target, "target_score": score,
                            })

                if targets is None:
                    skip(feature, "shape_guided", reason)
                else:
                    for variant in ("up", "down"):
                        add("shape_guided", variant, targets[variant])

            elif strategy == "shift" and is_numeric:
                # Odchylenie standardowe z ddof=1 wymaga co najmniej dwóch obserwacji.
                # Sprawdzamy to przed wywołaniem pandas, żeby uniknąć ostrzeżeń NumPy
                # i jawnie opisać powód pominięcia perturbacji.
                if len(train) < 2:
                    skip(
                        feature,
                        "shift",
                        "za mało próbek treningowych do obliczenia odchylenia standardowego",
                    )
                    continue

                std = float(train.std(ddof=1))
                if not np.isfinite(std):
                    skip(feature, "shift", "odchylenie standardowe nie jest skończone")
                    continue
                if std <= 0:
                    skip(feature, "shift", "cecha stała w zbiorze treningowym")
                    continue

                lower, upper = np.quantile(train, [config.q_min, config.q_max])
                for amount in config.shift_std:
                    new_values = np.clip(old + amount * std, lower, upper)
                    if integer:
                        new_values = np.round(new_values)
                    add("shift", f"{amount:+g}", new_values)

    table = (
        pd.concat(frames, ignore_index=True)
        if frames else pd.DataFrame({column: [] for column in COLUMNS})
    )
    if not frames:
        table = table.astype({"changed": bool, "sample_idx": "int64"})

    for column in ("feature", "kind", "role", "strategy", "variant"):
        table[column] = table[column].astype("category")
    for column in ("level_old", "level_new"):
        table[column] = table[column].astype("string")

    table = table[COLUMNS]
    # Metadane pozwalają walidatorowi sprawdzić, jaki segment został wybrany.
    table.attrs["skipped"] = skipped
    table.attrs["shape_guided_selection"] = selections

    numeric_rows = table[table["kind"] == "continuous"]
    for feature, rows in numeric_rows.groupby("feature", observed=True):
        _validate_numeric_values(rows["value_new"].to_numpy(), X[feature].dtype, str(feature))

    if validate:
        validate_shape_guided(table, shapes)
    return table
