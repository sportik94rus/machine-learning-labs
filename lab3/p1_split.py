"""Пункт 1. Разделение выборки на обучающую и тестовую без train_test_split.

Функции get_split() и get_small_split() используются всеми остальными скриптами.
"""
import numpy as np
from matplotlib import pyplot as plt

from common import (N_FEATURES_SMALL, N_TEST_SMALL, N_TRAIN_SMALL, SEED,
                    TEST_SIZE, load_data)


def split_data(X, y, test_size=TEST_SIZE, seed=SEED):
    """Собственная реализация разбиения на обучающую и тестовую выборки.

    1) перемешиваем номера строк случайной перестановкой;
    2) первые test_size·N номеров отдаём в тест, остальные — в обучение.
    """
    n = len(X)
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n)              # номера 0..n-1 в случайном порядке

    n_test = int(round(n * test_size))
    test_idx = indices[:n_test]
    train_idx = indices[n_test:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def get_split():
    """Полный датасет, разбитый на train/test."""
    X, y = load_data()
    return split_data(X, y)


def get_small_split():
    """Подвыборка для полиномов и регуляризации: 12 признаков, меньше строк.

    Строки берутся из уже готовых train и test, поэтому тест остаётся
    независимым от обучения.
    """
    X_train, X_test, y_train, y_test = get_split()
    rng = np.random.default_rng(SEED)
    tr = rng.choice(len(X_train), min(N_TRAIN_SMALL, len(X_train)), replace=False)
    te = rng.choice(len(X_test), min(N_TEST_SMALL, len(X_test)), replace=False)
    return (X_train[tr, :N_FEATURES_SMALL], X_test[te, :N_FEATURES_SMALL],
            y_train[tr], y_test[te])


if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    print(f"Всего объектов:      {len(X)}, признаков: {X.shape[1]}")
    print(f"Обучающая выборка:   {len(X_train)} ({len(X_train) / len(X):.0%})")
    print(f"Тестовая выборка:    {len(X_test)} ({len(X_test) / len(X):.0%})")
    print(f"Сумма совпадает:     {len(X_train) + len(X_test) == len(X)}")
    print(f"Средний год (train): {y_train.mean():.2f}")
    print(f"Средний год (test):  {y_test.mean():.2f}")

    # Распределение годов в обеих выборках: должны совпадать по форме
    bins = np.arange(y.min(), y.max() + 2)
    plt.figure("Распределение годов")
    plt.hist(y_train, bins=bins, density=True, alpha=0.6, label="обучающая")
    plt.hist(y_test, bins=bins, density=True, alpha=0.6, label="тестовая")
    plt.xlabel("Год выпуска")
    plt.ylabel("Доля песен")
    plt.title("Распределение годов в обучающей и тестовой выборках")
    plt.legend()
    plt.grid(True)
    plt.show()
