"""Obliczanie wartości docelowych i budowanie wierszy perturbacji."""

from __future__ import annotations

import numpy as np
import pandas as pd

from xai_transfer.shape import ShapeFunction
from xai_transfer.perturbation_setup import PerturbationConfig


COLUMNS = [
    "feature", "kind", "role", "strategy", "variant", "sample_idx",
    "value_old", "value_new", "level_old", "level_new", "changed",
]


def _bin_index(shape: ShapeFunction, values) -> np.ndarray:
    """Zwraca indeks binu zgodnie z regułą używaną przez ShapeFunction.evaluate."""
    return np.searchsorted(shape.edges[1:-1], np.asarray(values, dtype=float), side="right")


def _supported_levels(
    shape: ShapeFunction, X: pd.DataFrame, X_train: pd.DataFrame, threshold: float
) -> list[str]:
    """Zwraca znane EBM kategorie z odpowiednią licznością w treningu."""
    counts = X_train[shape.feature].astype(str).value_counts()
    column_levels = [str(level) for level in X[shape.feature].dtype.categories]
    known_levels = set(shape.categories)
    return [
        level for level in column_levels
        if level in known_levels and counts.get(level, 0) >= threshold
    ]


def _merge_adjacent_bins(counts: np.ndarray, threshold: float) -> list[tuple[int, int, int]]:
    """Łączy kolejne biny aż do osiągnięcia progu, a końcową resztę dokleja.

    Wynik zawiera krotki (pierwszy_bin, ostatni_bin, liczność). Segmenty są
    ciągłe, rozłączne i pokrywają wszystkie biny.
    """
    counts = np.asarray(counts, dtype=np.int64)
    if counts.ndim != 1:
        raise ValueError("counts musi być tablicą jednowymiarową")
    if threshold <= 0:
        raise ValueError("threshold musi być dodatni")

    segments, start, support = [], 0, 0
    for bin_index, count in enumerate(counts):
        support += int(count)
        if support >= threshold:
            segments.append((start, bin_index, support))
            start, support = bin_index + 1, 0

    if start < len(counts):
        if not segments:
            return []
        first_bin, _, previous_support = segments[-1]
        segments[-1] = (first_bin, len(counts) - 1, previous_support + support)

    return segments


def _sweep_numeric(
    train: np.ndarray, integer: bool, config: PerturbationConfig
) -> list[tuple[str, float]]:
    """Tworzy unikalne wartości w kwantylach treningowych 5–95%."""
    quantiles = np.linspace(config.q_min, config.q_max, config.n_points)
    values = np.quantile(train, quantiles)
    if integer:
        values = np.round(values)

    grid, seen = [], set()
    for quantile, value in zip(quantiles, values):
        if value in seen:
            continue
        seen.add(value)
        grid.append((f"q{round(quantile * 100):02d}", float(value)))
    return grid


def _shape_guided_numeric(
    shape: ShapeFunction, train: np.ndarray, integer: bool, threshold: float
):
    """Zwraca mediany z segmentów o najwyższym i najniższym wkładzie EBM.

    Wynik: (wartości_docelowe, powód_pominięcia, diagnostyka_segmentów).
    """
    bins = _bin_index(shape, train)
    counts = np.bincount(bins, minlength=len(shape.scores))
    segments = _merge_adjacent_bins(counts, threshold)
    if len(segments) < 2:
        return None, f"mniej niż 2 segmenty po połączeniu sąsiednich przedziałów (próg {threshold:g} próbek)", []

    # Wkład segmentu jest średnią wkładów binów ważoną ich licznościami.
    segment_scores = []
    for start, end, _ in segments:
        segment_counts = counts[start:end + 1]
        observed = segment_counts > 0
        scores = np.asarray(shape.scores[start:end + 1], dtype=float)[observed]
        weights = segment_counts[observed]
        if not np.isfinite(scores).all():
            raise ValueError("Nie można agregować niefinitywnych wkładów EBM w obsadzonych binach")
        segment_scores.append(float(np.average(scores, weights=weights)))

    up_index = int(np.argmax(segment_scores))
    down_index = int(np.argmin(segment_scores))
    if up_index == down_index or np.isclose(segment_scores[up_index], segment_scores[down_index]):
        return None, "wszystkie segmenty mają taki sam wkład EBM", []

    targets, diagnostics = {}, []
    for variant, segment_index in (("up", up_index), ("down", down_index)):
        start, end, support = segments[segment_index]
        in_segment = train[(bins >= start) & (bins <= end)]
        if len(in_segment) != support:
            raise AssertionError("Liczność segmentu nie zgadza się z liczbą próbek treningowych")

        target = float(np.median(in_segment))
        if integer:
            rounded = float(np.round(target))
            rounded_bin = int(_bin_index(shape, [rounded])[0])
            target = (
                rounded if start <= rounded_bin <= end
                else float(in_segment[np.argmin(np.abs(in_segment - target))])
            )

        targets[variant] = target
        diagnostics.append({
            "variant": variant,
            "bin_start": int(start),
            "bin_end": int(end),
            "support": int(support),
            "segment_score": segment_scores[segment_index],
            "target_value": target,
            "target_score": float(shape.evaluate([target])[0]),
        })

    return targets, None, diagnostics


def _shape_guided_nominal(
    shape: ShapeFunction, levels: list[str], exclude_levels: tuple[str, ...]
):
    """Wybiera dobrze obsadzone kategorie o największym i najmniejszym wkładzie."""
    excluded = set(exclude_levels)
    candidates = [level for level in levels if level not in excluded]
    if len(candidates) < 2:
        return None, "mniej niż 2 dobrze obsadzone poziomy"

    scores = dict(zip(shape.categories, shape.scores))
    up = max(candidates, key=lambda level: scores[level])
    down = min(candidates, key=lambda level: scores[level])
    if up == down:
        return None, "wszystkie dobrze obsadzone poziomy mają ten sam wkład"
    return {"up": up, "down": down}, None


def _rows(feature, kind, role, strategy, variant, sample_idx, old, new) -> pd.DataFrame:
    """Buduje wiersze wynikowe dla jednego wariantu i wszystkich próbek."""
    n = len(sample_idx)
    empty_levels = np.full(n, None, dtype=object)

    if kind == "continuous":
        value_old = old
        value_new = np.broadcast_to(np.asarray(new, dtype=float), (n,))
        level_old = level_new = empty_levels
    else:
        value_old = value_new = np.full(n, np.nan)
        level_old = old
        level_new = np.broadcast_to(np.asarray(new, dtype=object), (n,))

    return pd.DataFrame({
        "feature": feature, "kind": kind, "role": role,
        "strategy": strategy, "variant": variant, "sample_idx": sample_idx,
        "value_old": value_old, "value_new": value_new,
        "level_old": level_old, "level_new": level_new,
        "changed": old != new,
    })
