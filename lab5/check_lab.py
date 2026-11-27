"""Проверка данных, масштабирования, результатов и инвариантности номеров кластеров."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from common import RESULTS, load_data, load_scaled

X, y, subjects = load_data()
scaled = load_scaled()
scaler = joblib.load(RESULTS / "scaler.joblib")
assert X.shape == scaled.shape == (10299, 561)
assert len(np.unique(y)) == 6 and len(np.unique(subjects)) == 30
assert np.allclose(scaler.mean_, X.mean(axis=0))
assert np.allclose(scaled[:20], scaler.transform(X[:20]))
assert np.allclose(scaled.mean(axis=0), 0, atol=1e-10)
frame = pd.read_csv(RESULTS / "experiments.csv")
assert len(frame) == 20 and frame.algorithm.nunique() == 3
with np.load(RESULTS / "all_labels.npz") as saved:
    for row in frame.itertuples():
        labels = saved[f"run_{row.run_id}"]
        assert len(labels) == len(X) and len(np.unique(labels)) == row.k
        sizes = np.unique(labels, return_counts=True)[1]
        assert sizes.min() == row.min_cluster_size and sizes.max() == row.max_cluster_size
        assert np.isclose(adjusted_rand_score(y, labels), row.ari)
        assert np.isclose(adjusted_rand_score(y, labels + 100), row.ari)
best = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))["best_six_by_ari"]
assert np.isclose(best["ari"], frame[frame.k == 6].ari.max())
assert pd.read_csv(RESULTS / "contingency.csv", index_col=0).to_numpy().sum() == 10299
labels = pd.read_csv(RESULTS / "best_clusters.csv").cluster.to_numpy()
model = joblib.load(RESULTS / "best_model.joblib")
if hasattr(model, "labels_"):
    assert np.array_equal(labels, model.labels_)
else:
    assert np.array_equal(labels, model.predict(scaled))
print("Проверки пройдены: данные, scaler, все 20 опытов, ARI и выбранная модель.")
