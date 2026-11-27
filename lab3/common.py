"""Общий модуль лабораторной №3: настройки, загрузка датасета, метрики.

Датасет YearPredictionMSD (UCI): 515 345 песен.
Столбец 0 — год выпуска (цель, 1922–2011),
столбцы 1–12 — средние значения тембра, 13–90 — ковариации тембра.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------- Пути: всё ищется рядом со скриптами ----------
BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "YearPredictionMSD.txt"
CACHE_PATH = BASE / "YearPredictionMSD_cache.npy"   # быстрый бинарный кэш
MODEL_PATH = BASE / "linear_model.joblib"

# ---------- Настройки эксперимента ----------
SEED = 42            # зерно генератора: разбиение одинаковое при каждом запуске
TEST_SIZE = 0.2      # доля тестовой выборки

# Для полиномов и регуляризации используется подвыборка (см. пояснение в p4)
N_FEATURES_SMALL = 12    # только 12 средних значений тембра
N_TRAIN_SMALL = 3000     # строк из обучающей выборки
N_TEST_SMALL = 5000      # строк из тестовой выборки
MAX_DEGREE = 5           # максимальная степень полинома в p4
REG_DEGREE = 2           # степень полинома, к которой применяем регуляризацию в p5


def load_data():
    """Возвращает X (признаки) и y (год). Первый раз читает txt, дальше — кэш."""
    if CACHE_PATH.exists():
        data = np.load(CACHE_PATH)
    else:
        if not DATA_PATH.exists():
            raise FileNotFoundError(
                f"Не найден {DATA_PATH.name}. Положите его в папку {BASE}"
            )
        print("Первое чтение YearPredictionMSD.txt (около 30 с)...")
        data = pd.read_csv(DATA_PATH, header=None, dtype=np.float32).to_numpy()
        np.save(CACHE_PATH, data)
        print(f"Сохранён кэш {CACHE_PATH.name}, следующие запуски будут быстрыми")

    y = data[:, 0].astype(np.float64)
    X = data[:, 1:].astype(np.float64)
    return X, y


def metrics(y_true, y_pred):
    """Словарь метрик точности регрессии."""
    return {
        "R2": r2_score(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAE": mean_absolute_error(y_true, y_pred),
    }


def print_metrics(title, y_true, y_pred):
    m = metrics(y_true, y_pred)
    print(f"{title:<22} R² = {m['R2']:.4f}   RMSE = {m['RMSE']:.3f} лет   "
          f"MAE = {m['MAE']:.3f} лет")
    return m
