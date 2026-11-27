"""Пункт 4. Полиномиальная регрессия: точность от степени полинома.

Почему подвыборка: число полиномиальных признаков растёт очень быстро.
Для 90 признаков уже степень 2 даёт 4185 столбцов, степень 3 — ~140 000,
что на 400 000+ строк не поместится в память. Поэтому берём 12 средних
значений тембра и несколько тысяч строк (настройки в common.py).
"""
import numpy as np
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from common import MAX_DEGREE, metrics
from p1_split import get_small_split

X_train, X_test, y_train, y_test = get_small_split()
print(f"Подвыборка: train {X_train.shape}, test {X_test.shape}\n")

degrees = range(1, MAX_DEGREE + 1)
r2_train, r2_test = [], []

print(f"{'степень':>7} {'признаков':>10} {'R² train':>9} {'R² test':>9} {'RMSE test':>10}")
for d in degrees:
    model = make_pipeline(
        StandardScaler(),                             # приводим признаки к одному масштабу
        PolynomialFeatures(degree=d, include_bias=False),
        LinearRegression(),
    )
    model.fit(X_train, y_train)

    m_tr = metrics(y_train, model.predict(X_train))
    m_te = metrics(y_test, model.predict(X_test))
    r2_train.append(m_tr["R2"])
    r2_test.append(m_te["R2"])

    n_feat = model.named_steps["polynomialfeatures"].n_output_features_
    print(f"{d:>7} {n_feat:>10} {m_tr['R2']:>9.4f} {m_te['R2']:>9.4f} {m_te['RMSE']:>10.3f}")

best = int(np.argmax(r2_test))
print(f"\nЛучшая степень по тесту: {degrees[best]} (R² test = {r2_test[best]:.4f})")

# ---------- График ----------
plt.figure("Полиномиальная регрессия")
plt.plot(degrees, r2_train, "o-", label="обучающая выборка")
plt.plot(degrees, r2_test, "s-", label="тестовая выборка")
bottom = max(min(r2_test) - 0.05, -0.5)   # очень плохие значения обрезаем снизу
for d, v in zip(degrees, r2_test):
    if v >= bottom:
        # значение в пределах графика — подпись под точкой
        plt.annotate(f"{v:.3f}", (d, v), textcoords="offset points",
                     xytext=(0, -15), ha="center", fontsize=8)
    else:
        # значение ниже края — стрелка и число внутри области графика
        plt.annotate(f"↓ {v:.4g}", (d, bottom), textcoords="offset points",
                     xytext=(0, 8), ha="center", fontsize=9, color="tab:orange",
                     bbox=dict(boxstyle="round", fc="white", ec="tab:orange"))
plt.axvline(degrees[best], color="gray", linestyle="--", label=f"лучшая степень = {degrees[best]}")
plt.ylim(bottom, 1.05)
plt.xticks(list(degrees))
plt.xlabel("Степень полинома")
plt.ylabel("R² (коэффициент детерминации)")
plt.title("Точность от степени полинома")
plt.legend()
plt.grid(True)
plt.show()
