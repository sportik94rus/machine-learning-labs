"""Общие настройки и чтение UCI Image Segmentation."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
RESULTS = BASE / "results"
RESULTS.mkdir(exist_ok=True)
SEED = 42
RATES = [0.0001, 0.001, 0.01, 0.1]
ALPHAS = [0.0001, 0.001, 0.01, 0.1]


def read_data(filename):
    # В исходном файле 5 строк служебного заголовка, затем класс и 19 чисел.
    frame = pd.read_csv(DATA / filename, skiprows=5, header=None)
    X = frame.iloc[:, 1:].to_numpy(dtype=float)
    y = frame.iloc[:, 0].to_numpy(dtype=str)
    if X.shape[1] != 19 or not np.isfinite(X).all() or len(np.unique(y)) != 7:
        raise ValueError(f"Некорректные данные в {filename}")
    return X, y


def perceptron(eta0=0.01, alpha=0.0001):
    return Perceptron(penalty="l2", eta0=eta0, alpha=alpha,
                      max_iter=2000, tol=1e-4, random_state=SEED)


def mlp(solver="adam", learning_rate_init=0.001, alpha=0.0001):
    return MLPClassifier(hidden_layer_sizes=(50,), activation="relu",
                         solver=solver, learning_rate_init=learning_rate_init,
                         learning_rate="constant", alpha=alpha,
                         max_iter=2000, max_fun=20000, tol=1e-4,
                         random_state=SEED)


def load_scaled():
    path = RESULTS / "scaled.npz"
    if not path.exists():
        raise FileNotFoundError("Сначала выполните p1_split.py и p2_scaling.py")
    with np.load(path) as data:
        return {key: data[key] for key in data.files}
