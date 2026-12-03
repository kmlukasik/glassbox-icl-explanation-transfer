import time

import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from tabpfn import TabPFNClassifier
from xgboost import XGBClassifier


def train_ebm(X: pd.DataFrame, y: pd.Series, seed: int, **kwargs):
    return ExplainableBoostingClassifier(random_state=seed, **kwargs).fit(X, y)


def train_xgboost(X: pd.DataFrame, y: pd.Series, seed: int, **kwargs):
    return XGBClassifier(random_state=seed, **kwargs).fit(X, y)


def fit_tabpfn(X: pd.DataFrame, y: pd.Series, seed: int, device: str = "auto", **kwargs):
    return TabPFNClassifier(device=device, random_state=seed, **kwargs).fit(X, y)


def proba(model, X: pd.DataFrame, batch_size: int | None = None, progress: bool = False):
    if batch_size is None or len(X) <= batch_size:
        return model.predict_proba(X)[:, 1]
    starts = range(0, len(X), batch_size)
    parts, t0 = [], time.perf_counter()
    for k, i in enumerate(starts, 1):
        parts.append(model.predict_proba(X.iloc[i : i + batch_size])[:, 1])
        if progress:
            el = time.perf_counter() - t0
            eta = el / k * (len(starts) - k)
            print(f"    porcja {k}/{len(starts)} gotowa, minęło {el:.0f}s, do końca ok. {eta:.0f}s", flush=True)
    return np.concatenate(parts)
