"""Tabele (CSV) i wykresy wyników eksperymentu 1D."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from xai_transfer.metrics import model_deltas, sweep_profile
from xai_transfer.shape import ShapeFunction

REPORT_METRICS = [
    "n_changed", "frac_sign", "sign_agreement", "sign_ci_low", "sign_ci_high",
    "spearman", "shape_spearman", "mean_abs_d_ebm", "mean_abs_d_pfn", "flip_ebm", "flip_pfn",
]
CONTROL_METRICS = ["flat_mean_abs_d_pfn", "top_mean_abs_d_pfn", "flat_to_top", "c0_mean_abs_d_pfn"]
ROLE_ORDER = {"top": 0, "flat": 1}
STRATEGY_ORDER = {"sweep": 0, "shape_guided": 1, "shift": 2}


def feature_label(name) -> str:
    """Zwraca nazwę cechy bez końcowego dwukropka (nazwy z OpenML w magic)."""
    return str(name).rstrip(":")


def format_mean_std(mean: float, std: float, digits: int = 3) -> str:
    """Formatuje 'średnia ± std'; 'NA' dla brakującej średniej."""
    if pd.isna(mean):
        return "NA"
    if pd.isna(std):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _sorted(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    order = df.assign(
        _role=df["role"].map(ROLE_ORDER) if "role" in df else 0,
        _strategy=df["strategy"].map(STRATEGY_ORDER),
    )
    return order.sort_values(["dataset", "_role", *keys, "_strategy"]).drop(columns=["_role", "_strategy"])


def metrics_report_table(aggregated: pd.DataFrame, digits: int = 3) -> pd.DataFrame:
    """Zwraca wynik aggregate_seeds jako tabelę 'średnia ± std'."""
    out = aggregated[["dataset", "feature", "kind", "role", "strategy", "n_seeds"]].copy()
    for metric in REPORT_METRICS:
        if f"{metric}_mean" in aggregated:
            d = 1 if metric == "n_changed" else digits
            out[metric] = [
                format_mean_std(m, s, d)
                for m, s in zip(aggregated[f"{metric}_mean"], aggregated[f"{metric}_std"])
            ]
    out["feature"] = out["feature"].map(feature_label)
    return _sorted(out, ["feature"]).reset_index(drop=True)


def control_report_table(control: pd.DataFrame, digits: int = 3) -> pd.DataFrame:
    """Zwraca wynik control_comparison uśredniony po seedach jako tabelę 'średnia ± std'."""
    metrics = [m for m in CONTROL_METRICS if m in control]
    grouped = control.groupby(["dataset", "strategy"], observed=True, sort=True)
    out = grouped.agg(flat_feature=("flat_feature", "first"), n_seeds=("seed", "nunique"))
    mean, std = grouped[metrics].mean(), grouped[metrics].std()
    for metric in metrics:
        out[metric] = [format_mean_std(m, s, digits) for m, s in zip(mean[metric], std[metric])]
    out = out.reset_index()
    out["flat_feature"] = out["flat_feature"].map(feature_label)
    return _sorted(out, []).reset_index(drop=True)


def save_report_table(table: pd.DataFrame, name: str, out_dir: str | Path = "reports") -> Path:
    path = Path(out_dir) / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, encoding="utf-8")
    return path


def plot_sign_agreement(metrics: pd.DataFrame, dataset: str) -> Figure:
    """Rysuje zgodność znaku z przedziałem ufności dla każdej cechy, strategii i seeda (H1)."""
    data = _sorted(metrics[metrics["dataset"] == dataset].copy(), ["feature"])
    data = data.dropna(subset=["sign_agreement"])
    labels = list(dict.fromkeys(f"{feature_label(f)} / {s}" for f, s in zip(data["feature"], data["strategy"])))
    seeds = sorted(data["seed"].unique())

    fig = Figure(figsize=(8, 0.45 * max(len(labels), 3) + 1.2), layout="constrained")
    ax = fig.subplots()
    offsets = np.linspace(-0.25, 0.25, len(seeds)) if len(seeds) > 1 else [0.0]
    pos = {label: i for i, label in enumerate(labels)}
    for offset, seed in zip(offsets, seeds):
        d = data[data["seed"] == seed]
        y = [pos[f"{feature_label(f)} / {s}"] + offset for f, s in zip(d["feature"], d["strategy"])]
        x = d["sign_agreement"].to_numpy()
        err = np.vstack([x - d["sign_ci_low"].to_numpy(), d["sign_ci_high"].to_numpy() - x])
        ax.errorbar(x, y, xerr=err, fmt="o", ms=4, capsize=2, label=f"seed {seed}")
    ax.axvline(0.5, color="grey", ls="--", lw=1)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("zgodność znaku ΔEBM i ΔTabPFN (|ΔEBM| > sign_eps)")
    ax.set_title(f"{dataset}: H1 – kierunek")
    if len(seeds) > 1:
        ax.legend(loc="lower left", fontsize="small")
    return fig


def plot_delta_scatter(long: pd.DataFrame, feature: str, clip: float = 1e-4) -> Figure:
    """Rysuje ΔEBM względem ΔTabPFN dla jednej cechy (H2, wielkość)."""
    rows = long[(long["feature"] == feature) & long["changed"].to_numpy(dtype=bool)]
    if rows.empty:
        raise ValueError(f"Brak zmienionych wierszy dla cechy '{feature}'")
    d_ebm, d_pfn = model_deltas(rows, clip)

    fig = Figure(figsize=(5.5, 5), layout="constrained")
    ax = fig.subplots()
    strategies = rows["strategy"].astype(str).to_numpy()
    for strategy in sorted(set(strategies), key=lambda s: STRATEGY_ORDER.get(s, 9)):
        mask = strategies == strategy
        ax.scatter(d_ebm[mask], d_pfn[mask], s=6, alpha=0.4, label=strategy)
    ax.axhline(0, color="grey", lw=0.8)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("ΔEBM (logit)")
    ax.set_ylabel("ΔTabPFN (logit)")
    ax.set_title(f"{rows['dataset'].iloc[0]}, seed {rows['seed'].iloc[0]}: {feature_label(feature)} – H2 wielkość")
    ax.legend(fontsize="small", markerscale=2)
    return fig


def plot_shape_profile(long: pd.DataFrame, shape: ShapeFunction, clip: float = 1e-4) -> Figure:
    """Rysuje profil TabPFN wzdłuż siatki sweep na tle funkcji kształtu EBM (H2, kształt)."""
    rows = long[long["feature"] == shape.feature]
    profile = sweep_profile(rows, shape, clip)
    if profile.empty:
        raise ValueError(f"Brak wierszy sweep dla cechy '{shape.feature}'")

    fig = Figure(figsize=(6.5, 4), layout="constrained")
    ax = fig.subplots()
    if shape.kind == "continuous":
        x = profile["point"].to_numpy(dtype=float)
        ax.set_xlabel(f"{feature_label(shape.feature)} (punkty siatki sweep)")
        styles = ("o-", "s--")
    else:
        x = np.arange(len(profile))
        ax.set_xticks(x, profile["point"].astype(str), rotation=30, ha="right")
        ax.set_xlabel(feature_label(shape.feature))
        styles = ("o", "s")  # kategorie bez linii między punktami
    ax.plot(x, profile["ebm_centered"], styles[0], label="EBM: funkcja kształtu")
    ax.plot(x, profile["pfn_centered"], styles[1], label="TabPFN: średni logit po perturbacji")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylabel("logit (wycentrowany)")
    ax.set_title(f"{rows['dataset'].iloc[0]}, seed {rows['seed'].iloc[0]}: {feature_label(shape.feature)} – H2 kształt")
    ax.legend(fontsize="small")
    return fig


def plot_control(control: pd.DataFrame, dataset: str) -> Figure:
    """Rysuje średnie |ΔTabPFN| cechy płaskiej, cech ważnych i szum C0 (H3)."""
    data = control[control["dataset"] == dataset]
    grouped = data.groupby("strategy", observed=True)
    strategies = sorted(grouped.groups, key=lambda s: STRATEGY_ORDER.get(s, 9))
    mean, std = grouped.mean(numeric_only=True).loc[strategies], grouped.std(numeric_only=True).loc[strategies]

    fig = Figure(figsize=(6.5, 4), layout="constrained")
    ax = fig.subplots()
    x, width = np.arange(len(strategies)), 0.38
    flat_name = feature_label(data["flat_feature"].iloc[0])
    ax.bar(x - width / 2, mean["top_mean_abs_d_pfn"], width, yerr=std["top_mean_abs_d_pfn"], capsize=3,
           label="cechy ważne (średnia)")
    ax.bar(x + width / 2, mean["flat_mean_abs_d_pfn"], width, yerr=std["flat_mean_abs_d_pfn"], capsize=3,
           label=f"cecha płaska: {flat_name}")
    if "c0_mean_abs_d_pfn" in data and data["c0_mean_abs_d_pfn"].notna().any():
        ax.axhline(data["c0_mean_abs_d_pfn"].mean(), color="black", ls="--", lw=1, label="szum C0")
    ax.set_xticks(x, strategies)
    ax.set_ylabel("średnie |ΔTabPFN| (logit)")
    ax.set_title(f"{dataset}: H3 – kontrola")
    ax.legend(fontsize="small")
    return fig


def save_figure(fig: Figure, name: str, out_dir: str | Path = "reports/figures", dpi: int = 150) -> Path:
    path = Path(out_dir) / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    return path