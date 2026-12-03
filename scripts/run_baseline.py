"""Eksperyment 1: sprawdzenie początkowej jakości (EBM, XGBoost, TabPFN)
Uruchomienie:  uv run --no-sync python scripts/run_baseline.py --config configs/baseline.yaml
Jeden zbiór:   uv run --no-sync python scripts/run_baseline.py --dataset credit-g
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from xai_transfer.data import check_split, load_split
from xai_transfer.io import save_table
from xai_transfer.metrics import auc_with_ci
from xai_transfer.models import fit_tabpfn, proba, train_ebm, train_xgboost
from xai_transfer.preprocessing import preprocess_ebm, preprocess_tabpfn, preprocess_xgboost
from xai_transfer.tracking import log_baseline


def subsample(X, y, n, seed):
    if n is None or len(X) <= n:
        return X, y
    X_s, _, y_s, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=seed)
    return X_s, y_s


def make_models(cfg: dict) -> dict:
    seed = cfg["seed"]
    own = ("max_train_samples", "predict_batch_size")  # opcje skryptu, nie TabPFNClassifier
    pfn_cfg = {k: v for k, v in cfg["tabpfn"].items() if k not in own}
    return {
        "ebm": (
            preprocess_ebm,
            lambda X, y: train_ebm(X, y, seed=seed, **cfg["ebm"]),
        ),
        "xgboost": (
            lambda a, b: preprocess_xgboost(a, b)[:2],
            lambda X, y: train_xgboost(X, y, seed=seed, **cfg["xgboost"]),
        ),
        "tabpfn": (
            preprocess_tabpfn,
            lambda X, y: fit_tabpfn(X, y, seed=seed, **pfn_cfg),
        ),
    }


def main(cfg_path: str, only: str | None = None):
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    available = list(yaml.safe_load(Path(cfg["datasets_config"]).read_text())["datasets"])
    names = cfg.get("datasets") or available
    if only:
        if only not in available:
            raise SystemExit(f"Nieznany zbiór '{only}'. Dostępne: {available}")
        names = [only]

    n_boot = cfg["bootstrap"]["n_resamples"]
    max_pfn = cfg["tabpfn"].get("max_train_samples")
    pfn_batch = cfg["tabpfn"].get("predict_batch_size")
    seed = cfg["seed"]

    rows, data_rows = [], []
    for name in names:
        print(f"\n== {name} ==")
        s, meta = load_split(name, cfg["data_dir"])
        try:
            info = check_split(s, meta)
        except ValueError as err:
            raise ValueError(f"{name}: {err}") from err
        data_rows.append({"dataset": name, **info})
        print(info)

        min_auc = cfg.get("min_auc", {}).get(name)
        for model_name, (prep, make) in make_models(cfg).items():
            X_tr, X_te = prep(s.X_train, s.X_test)
            y_tr = s.y_train
            if model_name == "tabpfn":
                X_tr, y_tr = subsample(X_tr, y_tr, max_pfn, seed)
                if len(X_tr) < len(s.X_train):
                    print(f"  (TabPFN dostaje {len(X_tr)} z {len(s.X_train)} wierszy treningowych)")

            print(f"  [{model_name}] trening...", flush=True)
            t0 = time.perf_counter()
            model = make(X_tr, y_tr)
            fit_s = time.perf_counter() - t0
            print(f"  [{model_name}] fit gotowy po {fit_s:.1f}s, predykcja...", flush=True)
            t0 = time.perf_counter()
            is_pfn = model_name == "tabpfn"
            p = proba(model, X_te, batch_size=pfn_batch if is_pfn else None, progress=is_pfn)
            predict_s = time.perf_counter() - t0 

            row = {
                "dataset": name, "model": model_name,
                "n_train": len(X_tr), "n_test": len(X_te), "n_features_in": X_tr.shape[1],
                "fit_s": fit_s, "predict_s": predict_s,
            }
            row.update(auc_with_ci(s.y_test, p, n_boot, seed))
            row["min_auc"] = float("nan") if min_auc is None else float(min_auc)
            row["status"] = "n/a" if min_auc is None else "ok" if row["auc"] >= min_auc else "LOW"
            rows.append(row)
            print(
                f"  {model_name:8s} AUC={row['auc']:.4f} [{row['auc_ci_low']:.4f}, {row['auc_ci_high']:.4f}]"
                f"  cech={row['n_features_in']}  fit={fit_s:.1f}s  predict={predict_s:.1f}s  {row['status']}"
            )

    results, datasets = pd.DataFrame(rows), pd.DataFrame(data_rows)
    show = results.assign(
        auc_ci=results.apply(
            lambda r: f"{r['auc']:.3f} [{r['auc_ci_low']:.3f}, {r['auc_ci_high']:.3f}]", axis=1
        )
    )
    print("\nROC-AUC na zbiorze testowym (95% CI z bootstrapu):")
    print(show.pivot(index="dataset", columns="model", values="auc_ci").to_string())

    low = results[results["status"] == "LOW"]
    if not low.empty:
        print("\nUWAGA: AUC poniżej progu min_auc, sprawdź dane i konfigurację:")
        print(low[["dataset", "model", "auc", "min_auc"]].to_string(index=False))

    save_table(results, cfg_path, "baseline")
    save_table(datasets, cfg_path, "baseline_datasets", copy_config=False)
    log_baseline(cfg, results, datasets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--dataset", default=None, help="uruchom tylko ten zbiór")
    args = parser.parse_args()
    main(args.config, args.dataset)
