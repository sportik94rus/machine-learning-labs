"""Пункт 2. Обучение линейной регрессии (scikit-learn) на обучающей выборке."""
import joblib
from sklearn.linear_model import LinearRegression

from common import MODEL_PATH, print_metrics
from p1_split import get_split


def train_linear():
    X_train, X_test, y_train, y_test = get_split()

    model = LinearRegression()
    model.fit(X_train, y_train)          # метод наименьших квадратов

    joblib.dump(model, MODEL_PATH)       # сохраняем, чтобы p3 не обучал заново
    return model, X_train, y_train


if __name__ == "__main__":
    model, X_train, y_train = train_linear()

    print(f"Обучено на {len(X_train)} объектах, признаков: {X_train.shape[1]}")
    print(f"Свободный член (intercept): {model.intercept_:.3f}")
    print(f"Число коэффициентов:        {len(model.coef_)}")
    print_metrics("Обучающая выборка:", y_train, model.predict(X_train))
    print(f"Модель сохранена в {MODEL_PATH.name}")
