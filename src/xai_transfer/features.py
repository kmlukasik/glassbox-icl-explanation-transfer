"""Wybór cech do perturbacji i maska dobrze obsadzonych wartości."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from xai_transfer.perturbation_setup import rank_features, roles_from_ranking
from xai_transfer.perturbation_strategies import _bin_index
from xai_transfer.shape import ShapeFunction


def select_features(shapes: dict[str, ShapeFunction], cfg: dict, dataset: str) -> pd.DataFrame:
    """Zwraca ranking cech z rolami według sekcji features i exclude_features configu."""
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
    """Wczytuje ranking i zwraca go razem ze słownikiem ról dla generatora."""
    path = feature_selection_path(dataset, data_dir)
    if not path.exists():
        raise FileNotFoundError(f"Brak {path}. Uruchom najpierw scripts/select_features.py")
    ranking = pd.read_parquet(path)
    return ranking, roles_from_ranking(ranking)


def _train_counts(shape: ShapeFunction, X_train: pd.DataFrame) -> np.ndarray:
    """Zwraca liczbę próbek treningowych w każdym binie lub poziomie funkcji kształtu."""
    if shape.kind == "continuous":
        bins = _bin_index(shape, X_train[shape.feature].to_numpy(dtype=float))
        return np.bincount(bins, minlength=len(shape.scores))
    counts = X_train[shape.feature].astype(str).value_counts()
    return np.array([int(counts.get(c, 0)) for c in shape.categories])


def is_well_populated(
    shape: ShapeFunction, values, X_train: pd.DataFrame, min_support: float
) -> np.ndarray:
    """Sprawdza, czy wartości leżą w binach lub poziomach z co najmniej min_support próbkami."""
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
    """Zwraca maskę próbki × cechy: czy wartość próbki jest dobrze obsadzona."""
    features = list(shapes) if features is None else features
    return pd.DataFrame(
        {f: is_well_populated(shapes[f], X[f], X_train, min_support) for f in features},
        index=X.index,
    )