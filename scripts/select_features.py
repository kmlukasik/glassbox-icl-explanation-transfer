"""Wybór cech do eksperymentu 1D: raz na zbiór, na EBM z seeda features.selection_seed.

Uruchomienie: uv run --no-sync python scripts/select_features.py --config configs/experiment_1d.yaml
Wynik:        data/processed/<zbiór>/feature_selection.parquet (+ shapes_seed<k>.parquet, support_seed<k>.parquet)
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml

from xai_transfer.data import load_seed_split
from xai_transfer.features import bin_support, min_support_from_cfg, save_feature_selection, select_features
from xai_transfer.models import train_ebm
from xai_transfer.shape import extract_shape_functions, shapes_to_frame, verify_shape_functions


def main(cfg_path: str) -> None:
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    seed = cfg["features"]["selection_seed"]

    for name in cfg["datasets"]:
        split, _ = load_seed_split(name, seed, cfg["data_dir"])
        print(f"\n== {name} (seed {seed}) == trening EBM...", flush=True)
        ebm = train_ebm(split.X_train, split.y_train, seed=seed, **cfg["ebm"])

        shapes = extract_shape_functions(ebm)
        err = max(verify_shape_functions(ebm, split.X_test, shapes).values())
        if err >= 1e-8:
            raise RuntimeError(f"{name}: funkcje kształtu niezgodne z EBM (max błąd {err:.2e})")

        ranking = select_features(shapes, cfg, name)
        path = save_feature_selection(ranking, name, cfg["data_dir"])

        threshold = min_support_from_cfg(cfg, len(split.X_train))
        support = pd.concat([bin_support(shapes[f], split.X_train, threshold) for f in shapes], ignore_index=True)
        out = Path(cfg["data_dir"]) / name
        shapes_to_frame(shapes).to_parquet(out / f"shapes_seed{seed}.parquet", index=False)
        support.to_parquet(out / f"support_seed{seed}.parquet", index=False)

        chosen = ranking[ranking["role"] != "other"]
        print(chosen[["rank", "feature", "kind", "importance", "role", "flat_ok"]].to_string(index=False))
        print(f"próg obsadzenia = {threshold:g}, max błąd ekstrakcji = {err:.1e} -> {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment_1d.yaml")
    main(parser.parse_args().config)