from dataclasses import dataclass
from importlib.resources import path
from pathlib import Path    
import json

import openml
import pandas as pd
from sklearn.model_selection import train_test_split

ROW_ID = "row_id"

@dataclass
class Split:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series

def load_openml(dataset_name: str, dataset_id: int, target: str, output_dir: str | Path = "data/raw") -> tuple[pd.DataFrame, pd.Series]:

    raw_dir = Path(output_dir) / str(dataset_name)
    raw_file = raw_dir / "data.parquet"

    if raw_file.exists():
        print(f"Znaleziono dane niezmienione w {raw_file}. Wczytywanie...")
        raw = pd.read_parquet(raw_file)
        if target not in raw.columns:
            raise ValueError(f"Brak kolumny docelowej '{target}' w danych niezmienionych.")
        y = raw.pop(target)
        X = raw

        return X, y

    print(f"Pobieranie zbioru danych {dataset_id} z OpenML...")

    ds = openml.datasets.get_dataset(dataset_id)
    actual_target = ds.default_target_attribute
    if actual_target != target:
        raise ValueError(f"Zbiór danych {dataset_id} ma inną kolumnę docelową: {actual_target}. Oczekiwano: {target}")
    X, y, _, _ = ds.get_data(target=target, dataset_format="dataframe")

    if X is None or y is None:
        raise ValueError(f"OpenML zwrócił puste dane dla zbioru {dataset_id}")

    X = X.copy().reset_index(drop=True)
    y = y.copy().reset_index(drop=True)

    if X.columns.duplicated().any():
        raise ValueError(f"Zbiór danych {dataset_id} zawiera zduplikowane nazwy kolumn: {X.columns[X.columns.duplicated()].tolist()}")

    y.name = target

    save_raw(X, y, dataset_name, output_dir)

    return X, y

def clean_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X.columns = X.columns.astype(str)

    for col in X.columns:
        series = X[col]

        if (
            isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
        ):
            series = (
                series.astype("string")
                .str.strip()
                .replace(r"^\s*\?\s*$", pd.NA, regex=True)
            )

            if series.isna().any():
                print(f"Kolumna '{col}' zawiera {series.isna().sum()} brakujących wartości. Zastępowanie brakujących wartości kategorią 'not-specified'.")
                series = series.fillna("not-specified")

            X[col] = series.astype("category")

    return X

def encode_target(
    y: pd.Series,
    positive_class: str,
    negative_class: str,
) -> pd.Series:

    y = y.astype("string").str.strip()

    if y.isna().any():
        raise ValueError("Brakujące wartości w kolumnie docelowej")

    classes = set(y.unique())
    expected = {positive_class, negative_class}

    if classes != expected:
        raise ValueError(
            f"Nieprawidłowe klasy w kolumnie docelowej: {classes}. Oczekiwano: {expected}."
        )

    encoded = (y == positive_class).astype("int8")
    encoded.name = "target"

    return encoded

def make_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float,
    seed: int,
) -> Split:
    """Create reproducible stratified train/test split."""

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )

    return Split(
        X_train=X_train.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
    )

def save_raw(
    X: pd.DataFrame,
    y: pd.Series,
    dataset_name: str,
    output_dir: str | Path = "data/raw",
) -> Path:

    path = Path(output_dir) / dataset_name
    path.mkdir(parents=True, exist_ok=True)

    raw = X.copy()
    raw[y.name] = y
    raw.to_parquet(path / "data.parquet", index=False)

    return path

def save_interim(
    X: pd.DataFrame,
    y: pd.Series,
    dataset_name: str,
    output_dir: str | Path = "data/interim",
) -> Path:

    path = Path(output_dir) / dataset_name
    path.mkdir(parents=True, exist_ok=True)

    interim = X.copy()
    interim[y.name] = y

    interim.to_parquet(path / "data.parquet", index=False)

    return path


def save_split(
    split: Split,
    dataset_name: str,
    metadata: dict,
    output_dir: str | Path = "data/processed",
) -> Path:

    path = Path(output_dir) / dataset_name
    path.mkdir(parents=True, exist_ok=True)

    split.X_train.to_parquet(
        path / "X_train.parquet", index=False
    )
    split.X_test.to_parquet(
        path / "X_test.parquet", index=False
    )
    split.y_train.to_frame().to_parquet(
        path / "y_train.parquet", index=False
    )
    split.y_test.to_frame().to_parquet(
        path / "y_test.parquet", index=False
    )

    with (path / "metadata.json").open("w") as file:
        json.dump(metadata, file, indent=4)

    return path


def unify_categories(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    X_train, X_test = X_train.copy(), X_test.copy()
    for col in X_train.columns:
        if col not in X_test.columns:
            continue
        both_cat = isinstance(X_train[col].dtype, pd.CategoricalDtype) and isinstance(
            X_test[col].dtype, pd.CategoricalDtype
        )
        if both_cat:
            cats = set(X_train[col].cat.categories) | set(X_test[col].cat.categories)
            dtype = pd.CategoricalDtype(sorted(cats, key=str))
            X_train[col] = X_train[col].astype(dtype)
            X_test[col] = X_test[col].astype(dtype)
    return X_train, X_test


def load_split(
    dataset_name: str, input_dir: str | Path = "data/processed"
) -> tuple[Split, dict]:
    path = Path(input_dir) / dataset_name
    files = ["X_train.parquet", "X_test.parquet", "y_train.parquet", "y_test.parquet", "metadata.json"]
    missing = [f for f in files if not (path / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Brak plików {missing} w {path}. Uruchom najpierw scripts/prepare_data.py"
        )

    X_train, X_test = unify_categories(
        pd.read_parquet(path / "X_train.parquet"), pd.read_parquet(path / "X_test.parquet")
    )
    y_train = pd.read_parquet(path / "y_train.parquet").iloc[:, 0]
    y_test = pd.read_parquet(path / "y_test.parquet").iloc[:, 0]
    metadata = json.loads((path / "metadata.json").read_text())
    return Split(X_train, X_test, y_train, y_test), metadata


def check_split(s: Split, metadata: dict | None = None, allow_missing: bool = False) -> dict:
    X, problems = s.X_train, []
    if list(X.columns) != list(s.X_test.columns):
        problems.append("kolumny w zbiorze treningowym i testowym się różnią")
    elif X.dtypes.tolist() != s.X_test.dtypes.tolist():
        diff = [c for c in X.columns if X[c].dtype != s.X_test[c].dtype]
        problems.append(f"typy lub kategorie kolumn różnią się między train i test: {diff}")
    if len(X) != len(s.y_train) or len(s.X_test) != len(s.y_test):
        problems.append("liczba wierszy cech i etykiet się nie zgadza")
    for part, y in (("treningowy", s.y_train), ("testowy", s.y_test)):
        if not set(y.unique()) <= {0, 1}:
            problems.append(f"etykiety w zbiorze {part} nie są z {{0, 1}}: {sorted(y.unique())}")
        elif y.nunique() < 2:
            problems.append(f"zbiór {part} zawiera tylko jedną klasę")
    bad = X.select_dtypes(exclude=["number", "category", "bool"]).columns.tolist()
    if bad:
        problems.append(f"kolumny o nieoczekiwanym typie (oczekiwano liczb lub category): {bad}")
    if not allow_missing:
        with_nan = [c for c in X.columns if X[c].isna().any() or s.X_test[c].isna().any()]
        if with_nan:
            problems.append(f"brakujące wartości w kolumnach (miały zostać wypełnione): {with_nan}")
    if metadata:
        actual = {
            "n_features": X.shape[1],
            "train_samples": len(X),
            "test_samples": len(s.X_test),
            "train_positive": int(s.y_train.sum()),
            "test_positive": int(s.y_test.sum()),
        }
        for key, value in actual.items():
            if key in metadata and metadata[key] != value:
                problems.append(f"metadata.json: {key}={metadata[key]}, a w plikach jest {value}")
    if problems:
        raise ValueError("; ".join(problems))

    n_num = X.select_dtypes("number").shape[1]
    return {
        "n_train": len(X),
        "n_test": len(s.X_test),
        "n_features": X.shape[1],
        "n_numeric": n_num,
        "n_categorical": X.shape[1] - n_num,
        "missing_cells": int(X.isna().sum().sum() + s.X_test.isna().sum().sum()),
        "constant_features": int((X.nunique(dropna=True) <= 1).sum()),
        "pos_rate_train": float(s.y_train.mean()),
        "pos_rate_test": float(s.y_test.mean()),
    }


def seed_dir(dataset_name: str, seed: int, root: str | Path = "data/processed") -> Path:
    """Katalog podziału dla danego seeda: data/processed/<zbiór>/seed_<k>/"""
    return Path(root) / dataset_name / f"seed_{seed}"


def make_seed_split(X: pd.DataFrame, y: pd.Series, test_size: float, seed: int) -> Split:
    """Stratyfikowany podział, w którym indeks każdej ramki to row_id.

    row_id to numer wiersza w data/interim, więc ta sama próbka ma ten sam
    identyfikator we wszystkich seedach (inaczej niż w make_split, który
    resetuje indeks).
    """
    if len(X) != len(y):
        raise ValueError("X i y mają różną liczbę wierszy")
    if not 0 < test_size < 1:
        raise ValueError("test_size musi być w przedziale (0, 1)")

    X = X.copy()
    y = y.copy()
    X.index = pd.RangeIndex(len(X), name=ROW_ID)
    y.index = X.index

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    return Split(X_train, X_test, y_train, y_test)


def check_seed_split(split: Split, n_total: int | None = None) -> None:
    """Sprawdza row_id: unikalne, rozłączne między train i test, zgodne z y."""
    problems = []
    tr, te = split.X_train.index, split.X_test.index
    if tr.name != ROW_ID or te.name != ROW_ID:
        problems.append(f"indeks musi nazywać się '{ROW_ID}'")
    if not tr.is_unique or not te.is_unique:
        problems.append("row_id nie są unikalne")
    if len(tr.intersection(te)) > 0:
        problems.append("te same row_id są w train i w test")
    if not tr.equals(split.y_train.index) or not te.equals(split.y_test.index):
        problems.append("indeksy X i y się nie zgadzają")
    if n_total is not None and len(tr) + len(te) != n_total:
        problems.append(f"train + test = {len(tr) + len(te)}, oczekiwano {n_total}")
    if problems:
        raise ValueError("Niepoprawny podział seedowy: " + "; ".join(problems))


def save_seed_split(
    split: Split,
    dataset_name: str,
    seed: int,
    metadata: dict,
    output_dir: str | Path = "data/processed",
) -> Path:
    """Zapisuje podział razem z indeksem row_id (index=True)."""
    check_seed_split(split)
    path = seed_dir(dataset_name, seed, output_dir)
    path.mkdir(parents=True, exist_ok=True)

    split.X_train.to_parquet(path / "X_train.parquet", index=True)
    split.X_test.to_parquet(path / "X_test.parquet", index=True)
    split.y_train.to_frame().to_parquet(path / "y_train.parquet", index=True)
    split.y_test.to_frame().to_parquet(path / "y_test.parquet", index=True)
    (path / "metadata.json").write_text(json.dumps(metadata, indent=4))
    return path


def load_seed_split(
    dataset_name: str, seed: int, input_dir: str | Path = "data/processed"
) -> tuple[Split, dict]:
    """Wczytuje podział dla seeda; kategorie train/test są ujednolicone."""
    path = seed_dir(dataset_name, seed, input_dir)
    files = ["X_train.parquet", "X_test.parquet", "y_train.parquet", "y_test.parquet", "metadata.json"]
    missing = [f for f in files if not (path / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Brak plików {missing} w {path}. Uruchom najpierw scripts/prepare_seed_splits.py"
        )

    X_train, X_test = unify_categories(
        pd.read_parquet(path / "X_train.parquet"), pd.read_parquet(path / "X_test.parquet")
    )
    y_train = pd.read_parquet(path / "y_train.parquet").iloc[:, 0]
    y_test = pd.read_parquet(path / "y_test.parquet").iloc[:, 0]
    metadata = json.loads((path / "metadata.json").read_text())

    split = Split(X_train, X_test, y_train, y_test)
    check_seed_split(split, metadata.get("n_samples"))
    return split, metadata