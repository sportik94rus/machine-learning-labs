"""Небольшая проверка разбиения, масштаба и сохранённой итоговой модели."""
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

from common import RESULTS, read_data
from p1_split import get_split

data = get_split()
again = get_split()
assert all(np.array_equal(data[k], again[k]) for k in data)
assert [len(data[f"y_{p}"]) for p in ["train", "val", "test"]] == [168, 42, 2100]
for part, count in [("train", 24), ("val", 6), ("test", 300)]:
    assert np.all(np.unique(data[f"y_{part}"], return_counts=True)[1] == count)
X_test, y_test = read_data("segmentation.test")
assert np.array_equal(X_test, data["X_test"])
scaler = joblib.load(RESULTS / "scaler.joblib")
assert np.allclose(scaler.mean_, data["X_train"].mean(axis=0))
expected = StandardScaler().fit_transform(data["X_train"])
with np.load(RESULTS / "scaled.npz") as scaled:
    assert np.allclose(expected, scaled["X_train"])
assert np.allclose(expected[:, 2], 0)  # REGION-PIXEL-COUNT всегда равен 9.
for name in ["Perceptron", "MLPClassifier"]:
    model = joblib.load(RESULTS / f"{name}_final.joblib")
    assert model.predict(X_test).shape == y_test.shape
print("Проверки пройдены: разбиение, классы, scaler, предсказания.")
