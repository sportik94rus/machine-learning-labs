"""UCI HAR: общие пути и чтение готовых 561 признаков."""
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
RESULTS = BASE / "results"
RESULTS.mkdir(exist_ok=True)
SEED = 42
KS = [4, 5, 6, 7, 8]


def load_data():
    X_parts, y_parts, subjects = [], [], []
    for part in ["train", "test"]:
        X = np.loadtxt(DATA / part / f"X_{part}.txt")
        y = np.loadtxt(DATA / part / f"y_{part}.txt", dtype=int)
        person = np.loadtxt(DATA / part / f"subject_{part}.txt", dtype=int)
        if X.shape != (len(y), 561) or len(person) != len(y):
            raise ValueError(f"Неверные размеры данных {part}")
        if not np.isfinite(X).all() or not np.isin(y, np.arange(1, 7)).all():
            raise ValueError(f"Неверные числа или метки {part}")
        X_parts.append(X)
        y_parts.append(y)
        subjects.append(person)
    return np.vstack(X_parts), np.concatenate(y_parts), np.concatenate(subjects)


def activity_names():
    rows = (DATA / "activity_labels.txt").read_text().splitlines()
    return {int(row.split()[0]): row.split()[1] for row in rows if row.strip()}


def load_scaled():
    path = RESULTS / "X_scaled.npy"
    if not path.exists():
        raise FileNotFoundError("Сначала запустите p1_scaling.py")
    return np.load(path)
