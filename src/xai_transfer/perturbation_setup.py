"""Konfiguracja generatora i wybór cech do eksperymentu 1D."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from xai_transfer.shape import ShapeFunction


STRATEGY_NAMES = ("sweep", "shape_guided", "shift")


@dataclass(frozen=True)
class PerturbationConfig:
    """Parametry strategii perturbacji."""

    strategies: tuple[str, ...] = STRATEGY_NAMES
    q_min: float = 0.05
    q_max: float = 0.95
    n_points: int = 11
    shift_std: tuple[float, ...] = (-1.0, -0.5, 0.5, 1.0)
    min_support_abs: int = 20
    min_support_frac: float = 0.01
    exclude_levels: tuple[str, ...] = ("not-specified",)

    def __post_init__(self):
        unknown = set(self.strategies) - set(STRATEGY_NAMES)
        if unknown:
            raise ValueError(
                f"Nieznane strategie {sorted(unknown)}. Dostępne: {list(STRATEGY_NAMES)}"
            )
        if not 0 <= self.q_min < self.q_max <= 1:
            raise ValueError(
                f"Wymagane 0 <= q_min < q_max <= 1, jest {self.q_min}, {self.q_max}"
            )
        if self.n_points < 2:
            raise ValueError("n_points musi wynosić co najmniej 2")

    @classmethod
    def from_cfg(cls, cfg: dict) -> PerturbationConfig:
        """Wczytuje ustawienia z sekcji perturbation oraz features.min_support."""
        perturbation = cfg.get("perturbation", {})
        support = cfg.get("features", {}).get("min_support", {})
        defaults = cls()
        value_range = perturbation.get("value_range", {})

        return cls(
            strategies=tuple(perturbation.get("strategies", defaults.strategies)),
            q_min=value_range.get("q_min", defaults.q_min),
            q_max=value_range.get("q_max", defaults.q_max),
            n_points=perturbation.get("grid", {}).get("n_points", defaults.n_points),
            shift_std=tuple(perturbation.get("shift_std", defaults.shift_std)),
            min_support_abs=support.get("abs", defaults.min_support_abs),
            min_support_frac=support.get("frac", defaults.min_support_frac),
            exclude_levels=tuple(
                perturbation.get("exclude_levels", defaults.exclude_levels)
            ),
        )

    def min_support(self, n_train: int) -> float:
        """Próg wsparcia: większa z wartości 20 i 1% zbioru treningowego."""
        return max(self.min_support_abs, self.min_support_frac * n_train)


def rank_features(
    shapes: dict[str, ShapeFunction],
    top_k_numeric: int = 3,
    top_k_categorical: int = 3,
    flat_max_rel_importance: float = 0.05,
    exclude: tuple[str, ...] | list[str] = (),
) -> pd.DataFrame:
    """Tworzy ranking cech i przypisuje role top, flat oraz other."""
    excluded = set(exclude)
    selected = {name: shape for name, shape in shapes.items() if name not in excluded}
    if not selected:
        raise ValueError("Pusta pula cech po wykluczeniu")

    ranking = pd.DataFrame({
        "feature": list(selected),
        "kind": [shape.kind for shape in selected.values()],
        "importance": [shape.importance for shape in selected.values()],
    }).sort_values("importance", ascending=False, kind="stable", ignore_index=True)
    ranking["rank"] = np.arange(1, len(ranking) + 1)
    ranking["role"] = "other"

    for kind, count in (("continuous", top_k_numeric), ("nominal", top_k_categorical)):
        indices = ranking.index[ranking["kind"] == kind][:count]
        ranking.loc[indices, "role"] = "top"

    ranking["flat_ok"] = pd.array([pd.NA] * len(ranking), dtype="boolean")
    remaining = ranking.index[ranking["role"] == "other"]
    if len(remaining) == 0:
        warnings.warn(
            "Wszystkie cechy z puli są ważne, więc nie ma kandydatki na cechę płaską (brak kontroli C1)",
            stacklevel=2,
        )
    else:
        flat_index = remaining[-1]
        ranking.loc[flat_index, "role"] = "flat"
        ranking.loc[flat_index, "flat_ok"] = (
            ranking.loc[flat_index, "importance"]
            <= flat_max_rel_importance * ranking.loc[0, "importance"]
        )

    return ranking


def roles_from_ranking(ranking: pd.DataFrame) -> dict[str, str]:
    """Zwraca role cech wybranych do perturbowania (top, a następnie flat)."""
    chosen = ranking[ranking["role"].isin(["top", "flat"])]
    chosen = chosen.sort_values(
        "role", key=lambda roles: roles.map({"top": 0, "flat": 1}), kind="stable"
    )
    return dict(zip(chosen["feature"], chosen["role"]))
