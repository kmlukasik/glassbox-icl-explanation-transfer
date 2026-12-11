from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import bootstrap, spearmanr
from sklearn.metrics import roc_auc_score

from xai_transfer.shape import ShapeFunction


def summarize(d_ebm, d_pfn, n_resamples=1000, seed=0) -> dict:
    """Podsumowanie różnic w predykcjach po perturbacji cechy"""
    d_ebm, d_pfn = np.asarray(d_ebm), np.asarray(d_pfn)

    match = (np.sign(d_ebm) == np.sign(d_pfn)).astype(float)
    ci = bootstrap(
        (match,), np.mean,
        n_resamples=n_resamples, random_state=seed, method="percentile",
    ).confidence_interval

    rho, p = spearmanr(d_ebm, d_pfn)

    return {
        "sign_agreement": float(match.mean()),
        "sign_ci_low": float(ci.low),
        "sign_ci_high": float(ci.high),
        "spearman": float(rho),
        "spearman_p": float(p),
        "mean_d_ebm": float(d_ebm.mean()),
        "mean_d_pfn": float(d_pfn.mean()),
    }


def auc_with_ci(y_true, y_score, n_resamples=1000, seed=0, confidence_level=0.95) -> dict:
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    ci = bootstrap(
        (y_true, y_score), roc_auc_score, paired=True, vectorized=False,
        n_resamples=n_resamples, confidence_level=confidence_level,
        random_state=seed, method="percentile",
    ).confidence_interval
    return {
        "auc": float(roc_auc_score(y_true, y_score)),
        "auc_ci_low": float(ci.low),
        "auc_ci_high": float(ci.high),
    }




# ---------------------------------------------------------------------------
# Eksperyment 1D: metryki z tabeli długiej (spec: "Skala porównania", "Metryki")
# ---------------------------------------------------------------------------

# Tabela długa: jeden wiersz na próbkę × cechę × strategię × wariant × seed.
# Kolumny ze specyfikacji ("Zapisywane dane") + level_old/level_new z generatora (cechy kategoryczne).
LONG_COLUMNS = [
    "dataset", "seed", "feature", "kind", "role", "strategy", "variant", "sample_idx", "y_true",
    "value_old", "value_new", "level_old", "level_new", "changed",
    "p_ebm_base", "p_ebm_pert", "logit_ebm_base", "logit_ebm_pert",
    "p_pfn_base", "p_pfn_pert", "logit_pfn_base", "logit_pfn_pert",
]

GROUP_KEYS = ["dataset", "seed", "feature", "kind", "role", "strategy"]


@dataclass(frozen=True)
class MetricsConfig:
    sign_eps: float = 0.05
    min_samples: int = 30
    n_resamples: int = 1000
    logit_clip: float = 1e-4
    confidence_level: float = 0.95

    @classmethod
    def from_cfg(cls, cfg: dict) -> "MetricsConfig":
        m = cfg.get("metrics", {})
        d = cls()
        return cls(
            sign_eps=float(m.get("sign_eps", d.sign_eps)),
            min_samples=int(m.get("min_samples", d.min_samples)),
            n_resamples=int(m.get("bootstrap", {}).get("n_resamples", d.n_resamples)),
            logit_clip=float(m.get("logit_clip", d.logit_clip)),
        )


def clipped_logit(p, clip: float = 1e-4) -> np.ndarray:
    """logit(p) z p przyciętym do [clip, 1 - clip] (spec: 1e-4)."""
    p = np.clip(np.asarray(p, dtype=float), clip, 1.0 - clip)
    return np.log(p) - np.log1p(-p)


def model_deltas(long: pd.DataFrame, clip: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """ΔEBM = różnica logitów EBM (== ShapeFunction.delta), ΔTabPFN = różnica przyciętych logitów."""
    d_ebm = long["logit_ebm_pert"].to_numpy(dtype=float) - long["logit_ebm_base"].to_numpy(dtype=float)
    d_pfn = clipped_logit(long["p_pfn_pert"], clip) - clipped_logit(long["p_pfn_base"], clip)
    return d_ebm, d_pfn


def check_long_table(long: pd.DataFrame) -> None:
    missing = [c for c in LONG_COLUMNS if c not in long.columns]
    if missing:
        raise ValueError(f"Tabela długa nie ma kolumn {missing}")


def _bootstrap_mean_ci(hits: np.ndarray, n_resamples: int, confidence_level: float, seed: int):
    """Percentylowy bootstrap średniej z wektora 0/1.

    Średnia z próby bootstrapowej wektora 0/1 ma rozkład Binomial(n, p̂) / n, więc losujemy
    od razu z rozkładu dwumianowego (to samo co klasyczny bootstrap, bez macierzy n × B).
    """
    n, p_hat = len(hits), float(hits.mean())
    means = np.random.default_rng(seed).binomial(n, p_hat, size=n_resamples) / n
    alpha = (1.0 - confidence_level) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return float(low), float(high)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman; NA, gdy któryś wektor jest stały (spec: wtedy patrzymy na średnie |Δ|)."""
    if len(a) < 2 or np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    return float(spearmanr(a, b).statistic)


def sweep_profile(rows: pd.DataFrame, shape: ShapeFunction, clip: float = 1e-4) -> pd.DataFrame:
    """Profil kształtu jednej cechy: w każdym punkcie siatki sweep średni logit TabPFN po perturbacji
    i wkład EBM z funkcji kształtu; oba wycentrowane (spec: metryka "Kształt (H2)").

    Bierze tylko wiersze strategii sweep z changed = True.
    """
    sweep = rows[(rows["strategy"] == "sweep") & rows["changed"].to_numpy(dtype=bool)]
    col = "value_new" if shape.kind == "continuous" else "level_new"
    profile = (
        pd.DataFrame({"point": sweep[col].to_numpy(), "pfn": clipped_logit(sweep["p_pfn_pert"], clip)})
        .groupby("point", sort=True)["pfn"].agg(["mean", "size"])
    )
    ebm = shape.evaluate(profile.index.to_numpy())
    pfn = profile["mean"].to_numpy()
    return pd.DataFrame({
        "point": profile.index.to_numpy(),
        "n": profile["size"].to_numpy(),
        "ebm_centered": ebm - ebm.mean(),
        "pfn_centered": pfn - pfn.mean(),
    })


def seed_metrics(
    long: pd.DataFrame,
    shapes: dict[str, ShapeFunction],
    config: MetricsConfig | None = None,
    bootstrap_seed: int = 0,
) -> pd.DataFrame:
    """Metryki dla jednego zbioru i jednego seeda: jeden wiersz na cechę × strategię.

    shapes to funkcje kształtu EBM z tego samego seeda (potrzebne tylko do metryki kształtu).
    Wiersze z changed = False nie wchodzą do metryk; przy < min_samples próbkach metryka = NA.
    """
    config = config or MetricsConfig()
    check_long_table(long)
    for key in ("dataset", "seed"):
        if long[key].nunique() != 1:
            raise ValueError(f"seed_metrics liczy jeden zbiór i jeden seed, a '{key}' ma kilka wartości")

    changed = long[long["changed"].to_numpy(dtype=bool)].reset_index(drop=True)
    d_ebm_all, d_pfn_all = model_deltas(changed, config.logit_clip)
    na = float("nan")

    rows = []
    for key, group in changed.groupby(GROUP_KEYS, observed=True, sort=True):
        idx = group.index.to_numpy()
        d_ebm, d_pfn = d_ebm_all[idx], d_pfn_all[idx]
        n = len(idx)
        enough = n >= config.min_samples

        # Kierunek (H1): tylko |ΔEBM| > sign_eps
        passed = np.abs(d_ebm) > config.sign_eps
        n_sign = int(passed.sum())
        if n_sign >= config.min_samples:
            hits = (np.sign(d_ebm[passed]) == np.sign(d_pfn[passed])).astype(float)
            sign_agreement = float(hits.mean())
            ci_low, ci_high = _bootstrap_mean_ci(
                hits, config.n_resamples, config.confidence_level, bootstrap_seed
            )
        else:
            sign_agreement = ci_low = ci_high = na

        # Decyzje: próg 0,5 (klasa pozytywna, gdy p > 0,5)
        def flips(model):
            base = group[f"p_{model}_base"].to_numpy(dtype=float) > 0.5
            pert = group[f"p_{model}_pert"].to_numpy(dtype=float) > 0.5
            return float(np.mean(base != pert))

        record = dict(zip(GROUP_KEYS, key))
        strategy, feature = record["strategy"], str(record["feature"])
        shape_rho = na
        if enough and strategy == "sweep" and feature in shapes:
            profile = sweep_profile(group, shapes[feature], config.logit_clip)
            shape_rho = _spearman(profile["ebm_centered"].to_numpy(), profile["pfn_centered"].to_numpy())

        record.update({
            "n_changed": n,
            "n_sign": n_sign,
            "frac_sign": n_sign / n,
            "sign_agreement": sign_agreement,
            "sign_ci_low": ci_low,
            "sign_ci_high": ci_high,
            "spearman": _spearman(d_ebm, d_pfn) if enough else na,
            "mean_abs_d_ebm": float(np.abs(d_ebm).mean()) if enough else na,
            "mean_abs_d_pfn": float(np.abs(d_pfn).mean()) if enough else na,
            "shape_spearman": shape_rho,
            "flip_ebm": flips("ebm") if enough else na,
            "flip_pfn": flips("pfn") if enough else na,
        })
        rows.append(record)

    return pd.DataFrame(rows)


def c0_noise(p_pfn_seed_a, p_pfn_seed_b, clip: float = 1e-4) -> float:
    """C0: średnie |różnicy logitów| TabPFN z dwóch seedów na niezmienionych danych."""
    return float(np.mean(np.abs(clipped_logit(p_pfn_seed_a, clip) - clipped_logit(p_pfn_seed_b, clip))))


def control_comparison(metrics: pd.DataFrame, c0: pd.DataFrame | None = None) -> pd.DataFrame:
    """Kontrola (H3): średnie |ΔTabPFN| cechy płaskiej vs cechy ważne i vs szum C0.

    metrics: wynik seed_metrics (jeden lub wiele seedów / zbiorów),
    c0: opcjonalnie tabela z kolumnami dataset, seed, c0_mean_abs_d_pfn.
    Jeden wiersz na zbiór × seed × strategię.
    """
    keys = ["dataset", "seed", "strategy"]
    flat = metrics[metrics["role"] == "flat"].groupby(keys, observed=True).agg(
        flat_feature=("feature", "first"), flat_mean_abs_d_pfn=("mean_abs_d_pfn", "mean")
    )
    top = metrics[metrics["role"] == "top"].groupby(keys, observed=True).agg(
        top_mean_abs_d_pfn=("mean_abs_d_pfn", "mean")
    )
    out = flat.join(top, how="left").reset_index()
    out["flat_to_top"] = out["flat_mean_abs_d_pfn"] / out["top_mean_abs_d_pfn"]
    if c0 is not None:
        out = out.merge(c0[["dataset", "seed", "c0_mean_abs_d_pfn"]], on=["dataset", "seed"], how="left")
    return out


def aggregate_seeds(metrics: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Średnia i odchylenie standardowe metryk po seedach (spec: raportujemy mean ± std z 5 seedów)."""
    by = by or ["dataset", "feature", "kind", "role", "strategy"]
    values = [c for c in metrics.columns if c not in by + ["seed"] and pd.api.types.is_numeric_dtype(metrics[c])]
    grouped = metrics.groupby(by, observed=True, sort=True)[values]
    out = grouped.agg(["mean", "std"])
    out.columns = [f"{col}_{stat}" for col, stat in out.columns]
    out.insert(0, "n_seeds", metrics.groupby(by, observed=True, sort=True)["seed"].nunique())
    return out.reset_index()