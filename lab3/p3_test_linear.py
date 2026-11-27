"""Пункт 3. Проверка точности линейной регрессии на тестовой выборке."""
import joblib
import numpy as np
from matplotlib import pyplot as plt

from common import MODEL_PATH, SEED, print_metrics
from p1_split import get_split
from p2_train_linear import train_linear

X_train, X_test, y_train, y_test = get_split()

if MODEL_PATH.exists():
    model = joblib.load(MODEL_PATH)
else:
    print("Модель не найдена, обучаю (p2)...")
    model = train_linear()[0]

y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

print("Линейная регрессия:")
print_metrics("  обучающая выборка:", y_train, y_pred_train)
print_metrics("  тестовая выборка:", y_test, y_pred_test)

# Базовая модель для сравнения: всегда предсказывать средний год обучающей выборки
baseline = np.full_like(y_test, y_train.mean())
print("Базовая модель (средний год):")
print_metrics("  тестовая выборка:", y_test, baseline)

# ---------- Графики ----------
rng = np.random.default_rng(SEED)
idx = rng.choice(len(y_test), min(5000, len(y_test)), replace=False)  # 5000 точек, чтобы не тормозило

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), num="Линейная регрессия: тест")

ax1.scatter(y_test[idx], y_pred_test[idx], s=4, alpha=0.3)
lims = [y_test.min(), y_test.max()]
ax1.plot(lims, lims, color="red", label="идеальный прогноз")
ax1.set_xlabel("Истинный год")
ax1.set_ylabel("Предсказанный год")
ax1.set_title("Прогноз против истинного значения (тест)")
ax1.legend()
ax1.grid(True)

ax2.hist(y_pred_test - y_test, bins=80)
ax2.set_xlabel("Ошибка прогноза, лет")
ax2.set_ylabel("Количество песен")
ax2.set_title("Распределение ошибок (тест)")
ax2.grid(True)

plt.tight_layout()
plt.show()
