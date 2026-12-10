"""Tworzy osobny podział train/test dla każdego seeda z danych w data/interim.

Uruchomienie: uv run --no-sync python scripts/prepare_seed_splits.py --config configs/experiment_1d.yaml
Wynik:        data/processed/<zbiór>/seed_<k>/{X,y}_{train,test}.parquet + metadata.json
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml

from xai_transfer.data import encode_target, make_seed_split, save_seed_split


def main(cfg_path: str) -> None:
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    ds_cfg = yaml.safe_load(Path(cfg["datasets_config"]).read_text())["datasets"]

    for name in cfg["datasets"]:
        dc = ds_cfg[name]
        data = pd.read_parquet(Path(cfg["interim_dir"]) / name / "data.parquet")
        y = encode_target(data.pop(dc["target"]), str(dc["positive_class"]), str(dc["negative_class"]))
        X = data

        for seed in cfg["seeds"]:
            split = make_seed_split(X, y, cfg["test_size"], seed)
            metadata = {
                "dataset": name,
                "seed": seed,
                "test_size": cfg["test_size"],
                "n_samples": len(X),
                "n_features": X.shape[1],
                "train_samples": len(split.X_train),
                "test_samples": len(split.X_test),
                "train_positive": int(split.y_train.sum()),
                "test_positive": int(split.y_test.sum()),
                "feature_types": {str(c): str(t) for c, t in X.dtypes.items()},
            }
            path = save_seed_split(split, name, seed, metadata, cfg["data_dir"])
            print(f"{name} seed={seed}: train={len(split.X_train)} test={len(split.X_test)} -> {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment_1d.yaml")
    main(parser.parse_args().config)