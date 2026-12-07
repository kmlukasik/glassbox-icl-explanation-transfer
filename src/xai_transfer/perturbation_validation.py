"""Walidacja tabeli perturbacji i nakładanie zmian na dane."""

from __future__ import annotations

import numpy as np
import pandas as pd

from xai_transfer.shape import ShapeFunction
from xai_transfer.perturbation_strategies import _bin_index


def _validate_numeric_values(values, dtype, feature: str) -> None:
    """Pilnuje zakresu typu i całkowitości nowych wartości liczbowych."""
    values = np.asarray(values, dtype=float)
    if pd.api.types.is_integer_dtype(dtype):
        limits = np.iinfo(dtype)
        if values.min() < limits.min or values.max() > limits.max:
            raise ValueError(f"Wartości cechy '{feature}' wychodzą poza zakres typu {dtype}")
        if not np.array_equal(values, np.round(values)):
            raise ValueError(f"Cecha całkowita '{feature}' dostała wartości niecałkowite")


def validate_shape_guided(table: pd.DataFrame, shapes: dict[str, ShapeFunction]) -> None:
    """Sprawdza mediany/poziomy docelowe oraz kolejność wkładów up i down."""
    guided = table[table["strategy"] == "shape_guided"]
    if guided.empty:
        return

    selection = table.attrs.get("shape_guided_selection")
    if selection is None:
        raise ValueError(
            "Brak diagnostyki shape_guided_selection; nie można zweryfikować wyboru segmentów. "
            "Uruchom walidację na tabeli bezpośrednio zwróconej przez generate_perturbations."
        )

    diagnostics = pd.DataFrame(selection)
    problems = []
    for feature, feature_rows in guided.groupby("feature", observed=True):
        shape = shapes[str(feature)]
        selected = diagnostics[diagnostics["feature"] == str(feature)]
        expected = {str(row.variant): row for row in selected.itertuples(index=False)}
        if set(expected) != {"up", "down"}:
            problems.append(f"{feature}: brak diagnostyki dla wariantów up/down")
            continue

        for variant in ("up", "down"):
            rows = feature_rows[feature_rows["variant"].astype(str) == variant]
            info = expected[variant]
            if rows.empty:
                problems.append(f"{feature}: brak wierszy wariantu {variant}")
                continue

            if shape.kind == "continuous":
                values = rows["value_new"].to_numpy(dtype=float)
                if not np.allclose(values, float(info.target_value), rtol=0, atol=1e-12):
                    problems.append(f"{feature}: wariant {variant} nie używa mediany wybranego segmentu")
                bins = _bin_index(shape, values)
                if not np.all((bins >= int(info.bin_start)) & (bins <= int(info.bin_end))):
                    problems.append(f"{feature}: wartość wariantu {variant} leży poza wybranym segmentem")
            else:
                values = rows["level_new"].astype(str).unique()
                if len(values) != 1 or values[0] != str(info.target_value):
                    problems.append(f"{feature}: wariant {variant} nie używa wybranego poziomu")

        if float(expected["up"].segment_score) <= float(expected["down"].segment_score):
            problems.append(
                f"{feature}: wkład segmentu up ({expected['up'].segment_score:.4g}) "
                f"nie jest większy niż down ({expected['down'].segment_score:.4g})"
            )

    if problems:
        raise ValueError("Niepoprawny wybór segmentów shape-guided: " + "; ".join(problems))


def assert_same_schema(X: pd.DataFrame, X_perturbed: pd.DataFrame) -> None:
    """Sprawdza nazwy, kolejność i typy kolumn oraz indeks po perturbacji."""
    problems = []
    if list(X.columns) != list(X_perturbed.columns):
        problems.append("kolumny różnią się nazwami lub kolejnością")
    else:
        different_types = [
            col for col in X.columns if X[col].dtype != X_perturbed[col].dtype
        ]
        if different_types:
            problems.append(f"różne typy lub kategorie kolumn: {different_types}")

    if not X.index.equals(X_perturbed.index):
        problems.append("indeks się różni")
    if problems:
        raise ValueError(
            "Schemat danych po perturbacji różni się od oryginału: " + "; ".join(problems)
        )


def apply_perturbation(X: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Nakłada dokładnie jeden wariant perturbacji na kopię danych X."""
    keys = rows[["feature", "strategy", "variant"]].drop_duplicates()
    if len(keys) != 1:
        raise ValueError(f"Oczekiwano dokładnie jednego wariantu, jest {len(keys)}")

    feature = str(keys.iloc[0]["feature"])
    kind = str(rows["kind"].iloc[0])
    indexed = rows.set_index("sample_idx")
    if not indexed.index.is_unique or not X.index.isin(indexed.index).all():
        raise ValueError("Wiersze wariantu nie pokrywają wszystkich próbek X")

    ordered_rows = indexed.reindex(X.index)
    dtype = X[feature].dtype
    if kind == "nominal":
        values = pd.Categorical(
            ordered_rows["level_new"].to_numpy(dtype=object), dtype=dtype
        )
        if pd.isna(values).any():
            raise ValueError(f"Poziom spoza kategorii cechy '{feature}'")
    else:
        numeric_values = ordered_rows["value_new"].to_numpy(dtype=float)
        _validate_numeric_values(numeric_values, dtype, feature)
        values = numeric_values.astype(dtype)

    result = X.copy()
    result[feature] = values
    assert_same_schema(X, result)
    return result
