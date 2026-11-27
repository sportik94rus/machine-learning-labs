"""Пункт 3. Сравнение параметров; метки активности служат внешним критерием ARI."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from common import KS, RESULTS, SEED, activity_names, load_scaled
from p2_clustering import fit_and_score


def main():
    X = load_scaled()
    y = np.load(RESULTS / "y_true.npy")
    configs = [(algorithm, k, setting)
               for algorithm, setting in [("KMeans", "10"), ("Agglomerative", "ward"), ("GMM", "diag")]
               for k in KS]
    configs += [("KMeans", 6, "1"), ("KMeans", 6, "20"),
                ("Agglomerative", 6, "average"), ("Agglomerative", 6, "complete"),
                ("GMM", 6, "spherical")]
    rows, labels_by_id = [], {}
    best_ari = -np.inf
    for run_id, (algorithm, k, setting) in enumerate(configs, 1):
        row, labels, model = fit_and_score(X, y, algorithm, k, setting)
        row["run_id"] = run_id
        rows.append(row)
        labels_by_id[run_id] = labels
        if k == 6 and row["ari"] > best_ari:
            best_ari = row["ari"]
            joblib.dump(model, RESULTS / "best_model.joblib")
        print(f"Опыт {run_id}/20: {algorithm} k={k} setting={setting} "
              f"ARI={row['ari']:.4f} silhouette={row['silhouette']:.4f}", flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / "experiments.csv", index=False)
    frame = pd.DataFrame(rows)
    six = frame[frame.k == 6]
    best = six.loc[six.ari.idxmax()]
    internal = six.loc[six.silhouette.idxmax()]
    exploratory = frame.loc[frame.ari.idxmax()]
    best_labels = labels_by_id[int(best.run_id)]
    np.savez_compressed(RESULTS / "all_labels.npz",
                        **{f"run_{i}": labels for i, labels in labels_by_id.items()})
    pd.DataFrame({"row": np.arange(1, len(y) + 1), "activity_id": y,
                  "cluster": best_labels}).to_csv(RESULTS / "best_clusters.csv", index=False)
    names = activity_names()
    contingency = pd.crosstab(pd.Series([names[i] for i in y], name="activity"),
                              pd.Series(best_labels, name="cluster"))
    contingency.to_csv(RESULTS / "contingency.csv")
    summary = dict(n_objects=len(X), n_features=X.shape[1], n_experiments=len(frame),
                   best_six_by_ari=best.to_dict(), best_six_by_silhouette=internal.to_dict(),
                   exploratory_best_ari=exploratory.to_dict(),
                   warnings=int(frame.convergence_warning.sum()),
                   internal_best_cluster_sizes=np.unique(labels_by_id[int(internal.run_id)],
                                                         return_counts=True)[1].tolist())

    main_grid = frame.iloc[:15]
    for metric, title in [("ari", "Совпадение кластеров с активностями — ARI"),
                          ("silhouette", "Компактность и разделимость — silhouette")]:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for algorithm, part in main_grid.groupby("algorithm", sort=False):
            ax.plot(part.k, part[metric], "o-", label=algorithm)
        ax.set(xlabel="Число кластеров", ylabel=metric, title=title, xticks=KS)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(RESULTS / f"{metric}_by_k.png", dpi=170)
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, algorithm in zip(axes, ["KMeans", "Agglomerative", "GMM"]):
        part = six[six.algorithm == algorithm]
        ax.bar(part.setting, part.ari)
        ax.set(title=algorithm, xlabel="Параметр", ylabel="ARI", ylim=(-0.05, 1))
        ax.tick_params(axis="x", labelrotation=20)
        for i, score in enumerate(part.ari):
            ax.text(i, score + 0.02, f"{score:.3f}", ha="center")
    fig.suptitle("Дополнительные настройки при шести кластерах")
    fig.tight_layout()
    fig.savefig(RESULTS / "parameters.png", dpi=170)
    plt.close(fig)

    # PCA используется только для рисунка; кластеризация выполняется по всем 561 признакам.
    with threadpool_limits(limits=4):
        pca = PCA(n_components=2, svd_solver="full")
        coords = pca.fit_transform(X)
    summary["pca_variance_ratio"] = pca.explained_variance_ratio_.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for label in np.unique(y):
        idx = y == label
        axes[0].scatter(coords[idx, 0], coords[idx, 1], s=3, alpha=0.35, label=names[label])
    for label in np.unique(best_labels):
        idx = best_labels == label
        axes[1].scatter(coords[idx, 0], coords[idx, 1], s=3, alpha=0.35, label=str(label))
    for ax in axes:
        ax.set(xlabel=f"PC1 — {pca.explained_variance_ratio_[0]:.1%} дисперсии",
               ylabel=f"PC2 — {pca.explained_variance_ratio_[1]:.1%} дисперсии")
        ax.legend(fontsize=7, markerscale=3)
    axes[0].set_title("Известные виды активности")
    axes[1].set_title(f"Кластеры {best.algorithm}, {best.setting}")
    fig.tight_layout()
    fig.savefig(RESULTS / "pca_clusters.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(contingency.values, cmap="Blues")
    for (i, j), value in np.ndenumerate(contingency.values):
        ax.text(j, i, str(value), ha="center", va="center",
                color="white" if value > contingency.values.max() / 2 else "black")
    ax.set(xticks=np.arange(6), xticklabels=contingency.columns,
           yticks=np.arange(6), yticklabels=contingency.index,
           xlabel="Номер кластера", ylabel="Известная активность",
           title="Состав выбранных кластеров")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(RESULTS / "contingency.png", dpi=180)
    plt.close(fig)
    (RESULTS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Лучший ARI при k=6:", best.to_dict())
    print("Лучший silhouette при k=6:", internal.to_dict())


if __name__ == "__main__":
    main()
