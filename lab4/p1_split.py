"""Пункт 1. Сохраняем официальный test, делим только исходный train."""
import numpy as np
import pandas as pd

from common import RESULTS, SEED, read_data


def get_split():
    X, y = read_data("segmentation.data")
    X_test, y_test = read_data("segmentation.test")
    rng = np.random.default_rng(SEED)
    train_idx, val_idx = [], []
    for label in np.unique(y):
        indices = rng.permutation(np.flatnonzero(y == label))
        n_val = round(len(indices) * 0.2)
        val_idx.extend(indices[:n_val])
        train_idx.extend(indices[n_val:])
    assert not set(train_idx) & set(val_idx)
    assert sorted(train_idx + val_idx) == list(range(len(y)))
    return dict(X_train=X[train_idx], y_train=y[train_idx],
                X_val=X[val_idx], y_val=y[val_idx],
                X_test=X_test, y_test=y_test)


def main():
    data = get_split()
    np.savez(RESULTS / "split.npz", **data)
    counts = pd.DataFrame({part: pd.Series(data[f"y_{part}"]).value_counts()
                           for part in ["train", "val", "test"]}).sort_index()
    counts.to_csv(RESULTS / "class_counts.csv", encoding="utf-8-sig")
    print(counts)
    print("Размеры выборок:", {p: len(data[f"y_{p}"]) for p in counts.columns})


if __name__ == "__main__":
    main()
