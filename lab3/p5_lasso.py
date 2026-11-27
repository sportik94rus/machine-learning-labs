"""Пункт 5 (б). Регуляризация L1 (Lasso): подбор коэффициента alpha.

Lasso не только уменьшает коэффициенты, но и обнуляет лишние —
на графике справа видно, сколько признаков осталось в модели.
"""
import warnings

import numpy as np
from matplotlib import pyplot as plt
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from common import REG_DEGREE, metrics
from p1_split import get_small_split, split_data

# При очень малых alpha Lasso сходится медленно — предупреждения не влияют на вывод
warnings.filterwarnings("ignore", category=ConvergenceWarning)

X_train_full, X_test, y_train_full, y_test = get_small_split()
X_train, X_val, y_train, y_val = split_data(X_train_full, y_train_full, test_size=0.2)


def make_model(alpha):
    return make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=REG_DEGREE, include_bias=False),
        StandardScaler(),
        Lasso(alpha=alpha, max_iter=5000, precompute=True),
    )


alphas = np.logspace(-3, 1, 17)      # от 0.001 до 10
r2_train, r2_val, r2_test, n_nonzero = [], [], [], []

print(f"Lasso, полином степени {REG_DEGREE}")
print(f"{'alpha':>8} {'R² train':>9} {'R² val':>9} {'R² test':>9} {'ненулевых':>10}")
for a in alphas:
    model = make_model(a).fit(X_train, y_train)
    r2_train.append(metrics(y_train, model.predict(X_train))["R2"])
    r2_val.append(metrics(y_val, model.predict(X_val))["R2"])
    r2_test.append(metrics(y_test, model.predict(X_test))["R2"])
    n_nonzero.append(int(np.sum(model.named_steps["lasso"].coef_ != 0)))
    print(f"{a:>8.3g} {r2_train[-1]:>9.4f} {r2_val[-1]:>9.4f} {r2_test[-1]:>9.4f} {n_nonzero[-1]:>10}")

best_i = int(np.argmax(r2_val))
best_alpha = alphas[best_i]
final = make_model(best_alpha).fit(X_train_full, y_train_full)
print(f"\nЛучший alpha по валидации: {best_alpha:.3g}")
print(f"R² test с Lasso: {metrics(y_test, final.predict(X_test))['R2']:.4f}, "
      f"ненулевых коэффициентов: {np.sum(final.named_steps['lasso'].coef_ != 0)} "
      f"из {len(final.named_steps['lasso'].coef_)}")

# ---------- Графики ----------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), num="Lasso-регуляризация")

ax1.semilogx(alphas, r2_train, "o-", markersize=4, label="обучающая выборка")
ax1.semilogx(alphas, r2_test, "s-", markersize=4, label="тестовая выборка")
ax1.semilogx(alphas, r2_val, "^--", markersize=4, alpha=0.6, label="валидационная (подбор alpha)")
ax1.axvline(best_alpha, color="gray", linestyle="--", label=f"лучший alpha = {best_alpha:.3g}")
ax1.set_ylim(max(min(r2_test + r2_val) - 0.05, -0.5), 1.05)
ax1.set_xlabel("alpha (логарифмическая шкала)")
ax1.set_ylabel("R²")
ax1.set_title(f"Lasso (L1), полином степени {REG_DEGREE}")
ax1.legend()
ax1.grid(True, which="both", alpha=0.4)

ax2.semilogx(alphas, n_nonzero, "o-", color="purple")
ax2.axvline(best_alpha, color="gray", linestyle="--")
ax2.set_xlabel("alpha (логарифмическая шкала)")
ax2.set_ylabel("Число ненулевых коэффициентов")
ax2.set_title("Отбор признаков Lasso")
ax2.grid(True, which="both", alpha=0.4)

plt.tight_layout()
plt.show()
