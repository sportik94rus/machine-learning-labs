"""Пункт 5 (а). Регуляризация L2 (Ridge): подбор коэффициента alpha.

Регуляризацию применяем к полиному степени REG_DEGREE — модели,
которая в пункте 4 переобучается. Alpha подбираем на валидационной
выборке (отрезана от обучающей нашей же функцией split_data),
а тест используем только для итоговой оценки.
"""
import numpy as np
from matplotlib import pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from common import REG_DEGREE, metrics
from p1_split import get_small_split, split_data

X_train_full, X_test, y_train_full, y_test = get_small_split()
X_train, X_val, y_train, y_val = split_data(X_train_full, y_train_full, test_size=0.2)


def make_model(alpha):
    return make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=REG_DEGREE, include_bias=False),
        StandardScaler(),        # штраф одинаково «честный» для всех признаков
        Ridge(alpha=alpha),
    )


alphas = np.logspace(-2, 5, 29)      # от 0.01 до 100 000
r2_train, r2_val, r2_test = [], [], []

print(f"Ridge, полином степени {REG_DEGREE}")
print(f"{'alpha':>10} {'R² train':>9} {'R² val':>9} {'R² test':>9}")
for a in alphas:
    model = make_model(a).fit(X_train, y_train)
    r2_train.append(metrics(y_train, model.predict(X_train))["R2"])
    r2_val.append(metrics(y_val, model.predict(X_val))["R2"])
    r2_test.append(metrics(y_test, model.predict(X_test))["R2"])
    print(f"{a:>10.3g} {r2_train[-1]:>9.4f} {r2_val[-1]:>9.4f} {r2_test[-1]:>9.4f}")

best_alpha = alphas[int(np.argmax(r2_val))]

# Итог: переобучаем на всей обучающей подвыборке с лучшим alpha
final = make_model(best_alpha).fit(X_train_full, y_train_full)
no_reg = make_model(1e-8).fit(X_train_full, y_train_full)   # практически без регуляризации
print(f"\nЛучший alpha по валидации: {best_alpha:.3g}")
print(f"R² test без регуляризации:  {metrics(y_test, no_reg.predict(X_test))['R2']:.4f}")
print(f"R² test с Ridge:            {metrics(y_test, final.predict(X_test))['R2']:.4f}")

# ---------- График ----------
plt.figure("Ridge-регуляризация")
plt.semilogx(alphas, r2_train, "o-", markersize=4, label="обучающая выборка")
plt.semilogx(alphas, r2_test, "s-", markersize=4, label="тестовая выборка")
plt.semilogx(alphas, r2_val, "^--", markersize=4, alpha=0.6, label="валидационная (подбор alpha)")
plt.axvline(best_alpha, color="gray", linestyle="--", label=f"лучший alpha = {best_alpha:.3g}")
plt.ylim(max(min(r2_test + r2_val) - 0.05, -0.5), 1.05)
plt.xlabel("Коэффициент регуляризации alpha (логарифмическая шкала)")
plt.ylabel("R²")
plt.title(f"Ridge (L2), полином степени {REG_DEGREE}")
plt.legend()
plt.grid(True, which="both", alpha=0.4)
plt.show()
