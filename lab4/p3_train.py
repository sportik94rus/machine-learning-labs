"""Пункт 3. Обучение двух моделей с исходными параметрами."""
import joblib

from common import RESULTS, load_scaled, mlp, perceptron


def main():
    data = load_scaled()
    for name, model in [("Perceptron", perceptron()), ("MLPClassifier", mlp())]:
        model.fit(data["X_train"], data["y_train"])
        joblib.dump(model, RESULTS / f"{name}_baseline.joblib")
        print(f"{name}: обучено, итераций {model.n_iter_}")


if __name__ == "__main__":
    main()
