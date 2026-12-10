"""Wybór cech do eksperymentu 1D i maska dobrze obsadzonych wartości.

Zgodnie ze specyfikacją (docs/specifications/1D-perturbations.md):
- zestaw cech wyznaczamy raz na zbiór, na EBM z seeda `features.selection_seed`,
  i używamy go we wszystkich seedach,
- wartość jest "dobrze obsadzona", gdy jej przedział (cecha numeryczna) lub poziom
  (cecha kategoryczna) ma co najmniej max(20, 1% próbek treningowych) próbek.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from xai_transfer.perturbation_setup import PerturbationConfig, rank_features, roles_from_ranking
from xai_transfer.perturbation_strategies import _bin_index
from xai_transfer.shape import ShapeFunction


# ---------------------------------------------------------------------------
# Wybór cech
# ---------------------------------------------------------------------------

def select_features(shapes: dict[str, ShapeFunction], cfg: dict, dataset: str) -> pd.DataFrame:
    """Ranking cech z rolami top / flat / other według sekcji `features` configu.

    Cechy z `exclude_features[dataset]` (np. education w adult) nie biorą udziału.
    """
    fc = cfg.get("features", {})
    exclude = list(cfg.get("exclude_features", {}).get(dataset, []))
    unknown = sorted(set(exclude) - set(shapes))
    if unknown:
        raise ValueError(f"{dataset}: exclude_features zawiera nieznane cechy {unknown}")

    ranking = rank_features(
        shapes,
        top_k_numeric=fc.get("top_k_numeric", 3),
        top_k_categorical=fc.get("top_k_categorical", 3),
        flat_max_rel_importance=fc.get("flat_max_rel_importance", 0.05),
        exclude=exclude,
    )
    ranking.insert(0, "dataset", dataset)
    ranking["selection_seed"] = int(fc.get("selection_seed", 0))
    return ranking


def feature_selection_path(dataset: str, data_dir: str | Path = "data/processed") -> Path:
    return Path(data_dir) / dataset / "feature_selection.parquet"


def save_feature_selection(ranking: pd.DataFrame, dataset: str, data_dir: str | Path = "data/processed") -> Path:
    path = feature_selection_path(dataset, data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    ranking.to_parquet(path, index=False)
    return path


def load_feature_selection(dataset: str, data_dir: str | Path = "data/processed") -> tuple[pd.DataFrame, dict[str, str]]:
    """Zwraca ranking i słownik ról {cecha: "top" | "flat"} gotowy dla generatora."""
    path = feature_selection_path(dataset, data_dir)
    if not path.exists():
        raise FileNotFoundError(f"Brak {path}. Uruchom najpierw scripts/select_features.py")
    ranking = pd.read_parquet(path)
    return ranking, roles_from_ranking(ranking)


# ---------------------------------------------------------------------------
# Dobrze obsadzone wartości
# ---------------------------------------------------------------------------

def min_support_from_cfg(cfg: dict, n_train: int) -> float:
    """Próg obsadzenia z configu: max(abs, frac * n_train)."""
    return PerturbationConfig.from_cfg(cfg).min_support(n_train)


def _train_counts(shape: ShapeFunction, X_train: pd.DataFrame) -> np.ndarray:
    """Liczba próbek treningowych w każdym przedziale / poziomie funkcji kształtu."""
    if shape.kind == "continuous":
        bins = _bin_index(shape, X_train[shape.feature].to_numpy(dtype=float))
        return np.bincount(bins, minlength=len(shape.scores))
    counts = X_train[shape.feature].astype(str).value_counts()
    return np.array([int(counts.get(c, 0)) for c in shape.categories])


def bin_support(shape: ShapeFunction, X_train: pd.DataFrame, min_support: float) -> pd.DataFrame:
    """Tabela przedziałów / poziomów: wkład EBM, liczność w treningu i flaga obsadzenia."""
    table = shape.to_frame()
    table["n_train"] = _train_counts(shape, X_train)
    table["well_populated"] = table["n_train"] >= min_support
    return table


def is_well_populated(
    shape: ShapeFunction, values, X_train: pd.DataFrame, min_support: float
) -> np.ndarray:
    """Dla każdej wartości: czy leży w dobrze obsadzonym przedziale / poziomie."""
    counts = _train_counts(shape, X_train)
    if shape.kind == "continuous":
        bins = _bin_index(shape, np.asarray(values, dtype=float))
        return counts[bins] >= min_support
    lookup = dict(zip(shape.categories, counts))
    support = pd.Series(values).astype(str).map(lookup).fillna(0).to_numpy()
    return support >= min_support


def well_populated_mask(
    X: pd.DataFrame,
    shapes: dict[str, ShapeFunction],
    X_train: pd.DataFrame,
    min_support: float,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """Maska bool (próbki × cechy): czy obecna wartość próbki jest dobrze obsadzona."""
    features = list(shapes) if features is None else features
    return pd.DataFrame(
        {f: is_well_populated(shapes[f], X[f], X_train, min_support) for f in features},
        index=X.index,
    )


def add_support_flags(
    table: pd.DataFrame,
    shapes: dict[str, ShapeFunction],
    X_train: pd.DataFrame,
    min_support: float,
) -> pd.DataFrame:
    """Dodaje do tabeli perturbacji kolumny old_supported i new_supported."""
    table = table.copy()
    table["old_supported"] = False
    table["new_supported"] = False
    for feature, rows in table.groupby("feature", observed=True):
        shape = shapes[str(feature)]
        cols = ("value_old", "value_new") if shape.kind == "continuous" else ("level_old", "level_new")
        for col, flag in zip(cols, ("old_supported", "new_supported")):
            table.loc[rows.index, flag] = is_well_populated(shape, rows[col], X_train, min_support)
    return table