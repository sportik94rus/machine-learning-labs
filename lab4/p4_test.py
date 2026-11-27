"""Пункт 4. Оценка исходных моделей; параметры по тесту не выбираются."""
import joblib
import pandas as pd

from common import RESULTS, load_scaled


def main():
    data = load_scaled()
    rows = []
    for name in ["Perceptron", "MLPClassifier"]:
        model = joblib.load(RESULTS / f"{name}_baseline.joblib")
        rows.append({"model": name, **{p: model.score(data[f"X_{p}"], data[f"y_{p}"])
                                      for p in ["train", "val", "test"]}})
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "baseline.csv", index=False)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
