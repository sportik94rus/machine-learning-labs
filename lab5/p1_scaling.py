"""Пункт 1. StandardScaler по всему исследуемому набору без меток классов."""
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from common import RESULTS, activity_names, load_data


def main():
    X, y, subjects = load_data()
    scaler = StandardScaler()
    scaled = scaler.fit_transform(X)
    assert scaled.shape == (10299, 561)
    assert np.allclose(scaled.mean(axis=0), 0, atol=1e-10)
    assert np.isfinite(scaled).all()
    np.save(RESULTS / "X_scaled.npy", scaled)
    np.save(RESULTS / "y_true.npy", y)
    np.save(RESULTS / "subjects.npy", subjects)
    joblib.dump(scaler, RESULTS / "scaler.joblib")
    pd.DataFrame({"feature": np.arange(1, 562), "mean": scaler.mean_,
                  "scale": scaler.scale_}).to_csv(RESULTS / "scaling.csv", index=False)
    names = activity_names()
    counts = pd.Series(y).value_counts().sort_index()
    pd.DataFrame({"activity": [names[i] for i in counts.index],
                  "count": counts.values}).to_csv(RESULTS / "class_counts.csv", index=False)
    print(f"Объектов: {len(X)}, признаков: {X.shape[1]}, участников: {len(np.unique(subjects))}")
    print("StandardScaler обучен по всем объектам для кластеризации этого набора.")


if __name__ == "__main__":
    main()
