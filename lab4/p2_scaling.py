"""Пункт 2. StandardScaler обучается только на train."""
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from common import RESULTS


def main():
    with np.load(RESULTS / "split.npz") as saved:
        data = {key: saved[key] for key in saved.files}
    scaler = StandardScaler().fit(data["X_train"])
    pd.DataFrame({"feature": range(1, 20), "train_mean": scaler.mean_,
                  "train_scale": scaler.scale_}).to_csv(
                      RESULTS / "scaling.csv", index=False)
    for part in ["train", "val", "test"]:
        data[f"X_{part}"] = scaler.transform(data[f"X_{part}"])
    assert np.allclose(data["X_train"].mean(axis=0), 0, atol=1e-12)
    assert np.isfinite(data["X_test"]).all()
    np.savez(RESULTS / "scaled.npz", **data)
    joblib.dump(scaler, RESULTS / "scaler.joblib")
    print("Масштабирование выполнено. Средние train близки к 0.")


if __name__ == "__main__":
    main()
