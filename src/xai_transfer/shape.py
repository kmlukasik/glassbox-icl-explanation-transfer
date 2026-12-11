from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


@dataclass(frozen=True, eq=False)
class ShapeFunction:
    feature: str
    kind: str
    scores: np.ndarray
    edges: np.ndarray | None = None
    categories: tuple[str, ...] | None = None
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None
    importance: float = float("nan")

    def evaluate(self, values) -> np.ndarray:
        if self.kind == "continuous":
            v = np.asarray(values, dtype=float)
            idx = np.searchsorted(self.edges[1:-1], v, side="right")
            return np.where(np.isnan(v), np.nan, self.scores[idx])
        lookup = dict(zip(self.categories, self.scores))
        mapped = pd.Series(values).astype(str).map(lookup)
        return mapped.to_numpy(dtype=float)

    def delta(self, old, new) -> np.ndarray:
        return self.evaluate(new) - self.evaluate(old)

    def best(self):
        return self._representative(int(np.argmax(self.scores)))

    def worst(self):
        return self._representative(int(np.argmin(self.scores)))

    def trend(self) -> float:
        # Nieważona korelacja rangowa po binach; brak sensu dla zmiennych kategorycznych
        if self.kind != "continuous" or len(self.scores) < 3 or np.ptp(self.scores) == 0:
            return float("nan")
        rho, _ = spearmanr(np.arange(len(self.scores)), self.scores)
        return float(rho)

    def to_frame(self) -> pd.DataFrame:
        if self.kind == "continuous":
            df = pd.DataFrame({"bin_low": self.edges[:-1], "bin_high": self.edges[1:]})
        else:
            df = pd.DataFrame({"category": list(self.categories)})
        df.insert(0, "feature", self.feature)
        df.insert(1, "kind", self.kind)
        df["score"] = self.scores
        if self.lower is not None and self.upper is not None:
            df["lower"] = self.lower
            df["upper"] = self.upper
        return df

    def _representative(self, idx: int):
        if self.kind == "continuous":
            return float((self.edges[idx] + self.edges[idx + 1]) / 2)
        return self.categories[idx]


def _trim(arr, n: int) -> np.ndarray | None:
    # Wykres schodkowy w interpret powtarza ostatnią wartość, żeby dopasować długość do krawędzi (n + 1)
    if arr is None:
        return None
    arr = np.asarray(arr, dtype=float)
    return arr[:n] if len(arr) == n + 1 else arr


def _parse_term(name: str, kind: str, data: dict, importance: float) -> ShapeFunction:
    scores = np.asarray(data["scores"], dtype=float)
    lower, upper = data.get("lower_bounds"), data.get("upper_bounds")

    if kind == "continuous":
        try:
            edges = np.asarray(data["names"], dtype=float)
        except (TypeError, ValueError) as err:
            raise ValueError(
                f"Nieoczekiwany format przedziałów cechy '{name}': {list(data['names'])[:5]}"
            ) from err
        n = len(edges) - 1
        scores = _trim(scores, n)
        if len(scores) != n:
            raise ValueError(f"Cecha '{name}': {len(edges)} krawędzi, ale {len(scores)} wartości")
        return ShapeFunction(
            name, kind, scores, edges=edges,
            lower=_trim(lower, n), upper=_trim(upper, n), importance=importance,
        )

    categories = tuple(str(c) for c in data["names"])
    if len(categories) != len(scores):
        raise ValueError(f"Cecha '{name}': {len(categories)} kategorii, ale {len(scores)} wartości")
    return ShapeFunction(
        name, kind, scores, categories=categories,
        lower=None if lower is None else np.asarray(lower, dtype=float),
        upper=None if upper is None else np.asarray(upper, dtype=float),
        importance=importance,
    )


def extract_shape_functions(ebm) -> dict[str, ShapeFunction]:
    """Wyciąga główne funkcje kształtu (1D) z modelu EBM; pomija interakcje."""
    explanation = ebm.explain_global()
    importance = dict(zip(ebm.term_names_, np.asarray(ebm.term_importances(), dtype=float)))

    shapes = {}
    for i, (name, feats) in enumerate(zip(ebm.term_names_, ebm.term_features_)):
        if len(feats) != 1:
            continue
        kind = "continuous" if ebm.feature_types_in_[feats[0]] == "continuous" else "nominal"
        shapes[name] = _parse_term(name, kind, explanation.data(i), importance[name])
    return shapes


def shapes_to_frame(shapes: dict[str, ShapeFunction]) -> pd.DataFrame:
    return pd.concat([s.to_frame() for s in shapes.values()], ignore_index=True)


def verify_shape_functions(
    ebm, X: pd.DataFrame, shapes: dict[str, ShapeFunction] | None = None
) -> dict[str, float]:
    """Maks. różnica względem ebm.eval_terms(X) na danych bez braków (sanity check, oczekujemy ~1e-10)."""
    shapes = shapes if shapes is not None else extract_shape_functions(ebm)
    contributions = ebm.eval_terms(X)
    col = {name: j for j, name in enumerate(ebm.term_names_)}
    return {
        name: float(np.max(np.abs(shape.evaluate(X[name]) - contributions[:, col[name]])))
        for name, shape in shapes.items()
    }


SHAPE_TOL = 1e-8


class ShapeExtractionError(ValueError):
    """Funkcje kształtu nie odtwarzają wkładów EBM; przebieg eksperymentu trzeba przerwać."""


def check_shape_extraction(
    ebm, X: pd.DataFrame, shapes: dict[str, ShapeFunction], tol: float = SHAPE_TOL
) -> dict[str, float]:
    """verify_shape_functions, które przerywa przebieg, gdy błąd którejś cechy >= tol (spec: 1e-8).

    Zwraca maksymalny błąd na cechę (do zapisania w logach przebiegu).
    """
    errors = verify_shape_functions(ebm, X, shapes)
    bad = [f"{name}: {err:.2e}" for name, err in errors.items() if not err < tol]  # NaN też jest błędem
    if bad:
        raise ShapeExtractionError(
            f"Funkcje kształtu niezgodne z EBM (tolerancja {tol:g}): " + "; ".join(bad)
        )
    return errors