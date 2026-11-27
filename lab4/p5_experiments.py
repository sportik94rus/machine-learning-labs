"""Пункт 5. Полный перебор небольшой сетки, выбор только по validation."""
import json
import warnings
from itertools import product

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import ALPHAS, RATES, RESULTS, load_scaled, mlp, perceptron
from p1_split import get_split


def evaluate(model, params, data):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(data["X_train"], data["y_train"])
    return {**params, "train": model.score(data["X_train"], data["y_train"]),
            "val": model.score(data["X_val"], data["y_val"]),
            "iterations": model.n_iter_,
            "convergence_warning": any(issubclass(w.category, ConvergenceWarning)
                                       for w in caught)}


def curves(frame, parameter, title, filename):
    fig, ax = plt.subplots(figsize=(7, 4))
    for part, label in [("train", "Обучение"), ("val", "Валидация")]:
        ax.semilogx(frame[parameter], frame[part], "o-", label=label)
    ax.set(xlabel=parameter, ylabel="Accuracy", title=title, ylim=(0, 1.03))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / filename, dpi=180)
    plt.close(fig)


def main():
    data = load_scaled()
    p_rows = [evaluate(perceptron(rate, alpha), {"eta0": rate, "alpha": alpha}, data)
              for rate, alpha in product(RATES, ALPHAS)]
    m_rows = []
    for solver in ["sgd", "adam", "lbfgs"]:
        # lbfgs не использует learning_rate_init, поэтому не повторяем один опыт.
        rates = RATES if solver != "lbfgs" else [0.001]
        for rate, alpha in product(rates, ALPHAS):
            row = evaluate(mlp(solver, rate, alpha),
                           dict(solver=solver, learning_rate_init=rate, alpha=alpha), data)
            m_rows.append(row)
        print(f"Завершён MLP solver={solver}", flush=True)
    p_frame, m_frame = pd.DataFrame(p_rows), pd.DataFrame(m_rows)
    p_frame.to_csv(RESULTS / "perceptron_experiments.csv", index=False)
    m_frame.to_csv(RESULTS / "mlp_experiments.csv", index=False)
    # При равной accuracy берём первый вариант в заранее заданном порядке сетки.
    p_best = p_rows[int(p_frame.val.argmax())]
    m_best = m_rows[int(m_frame.val.argmax())]
    curves(p_frame[p_frame.alpha == p_best["alpha"]], "eta0",
           f"Perceptron при alpha={p_best['alpha']}", "perceptron_rate.png")
    curves(p_frame[p_frame.eta0 == p_best["eta0"]], "alpha",
           f"Perceptron при eta0={p_best['eta0']}", "perceptron_alpha.png")
    for solver in ["sgd", "adam", "lbfgs"]:
        part = m_frame[m_frame.solver == solver]
        best = part.loc[part.val.idxmax()]
        curves(part[part.learning_rate_init == best.learning_rate_init], "alpha",
               f"MLP {solver}, rate={best.learning_rate_init}", f"mlp_alpha_{solver}.png")
        if solver != "lbfgs":
            curves(part[part.alpha == best.alpha], "learning_rate_init",
                   f"MLP {solver}, alpha={best.alpha}", f"mlp_rate_{solver}.png")
    fig, ax = plt.subplots(figsize=(7, 4))
    best_by_solver = m_frame.groupby("solver", sort=False).val.max()
    ax.bar(best_by_solver.index, best_by_solver.values)
    ax.set(ylabel="Лучшая validation accuracy", ylim=(0, 1.05),
           title="MLP — сравнение оптимизаторов после подбора параметров")
    for i, value in enumerate(best_by_solver):
        ax.text(i, value + 0.015, f"{value:.4f}", ha="center")
    fig.tight_layout()
    fig.savefig(RESULTS / "solvers.png", dpi=180)
    plt.close(fig)

    raw = get_split()
    X_full = np.vstack([raw["X_train"], raw["X_val"]])
    y_full = np.concatenate([raw["y_train"], raw["y_val"]])
    configs = [("Perceptron", perceptron(p_best["eta0"], p_best["alpha"]), p_best),
               ("MLPClassifier", mlp(m_best["solver"], m_best["learning_rate_init"],
                                      m_best["alpha"]), m_best)]
    summary = []
    for name, model, best in configs:
        # При финальном обучении scaler заново оценивается по всем 210 объектам.
        pipeline = make_pipeline(StandardScaler(), model)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            pipeline.fit(X_full, y_full)
        pred = pipeline.predict(raw["X_test"])
        score = float(np.mean(pred == raw["y_test"]))
        assert len(pred) == 2100 and 0 <= score <= 1
        joblib.dump(pipeline, RESULTS / f"{name}_final.joblib")
        (RESULTS / f"{name}_report.txt").write_text(
            classification_report(raw["y_test"], pred, digits=4, zero_division=0),
            encoding="utf-8")
        fig, ax = plt.subplots(figsize=(8, 7))
        ConfusionMatrixDisplay.from_predictions(raw["y_test"], pred, ax=ax,
                                                xticks_rotation=45, colorbar=False)
        ax.set_title(f"{name} — тест после обучения на 210 объектах")
        fig.tight_layout()
        fig.savefig(RESULTS / f"{name}_confusion.png", dpi=160)
        plt.close(fig)
        summary.append(dict(model=name, selected=best, final_train_size=len(y_full),
                            final_train_accuracy=pipeline.score(X_full, y_full),
                            test_accuracy=score, test_correct=int(np.sum(pred == raw["y_test"])),
                            final_convergence_warning=any(issubclass(w.category, ConvergenceWarning)
                                                          for w in caught)))
        print(f"{name}: лучшие параметры {best}; итоговая test accuracy={score:.4f}")
    (RESULTS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    print("Число опытов:", len(p_rows) + len(m_rows))


if __name__ == "__main__":
    main()
