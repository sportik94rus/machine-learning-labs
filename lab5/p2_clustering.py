"""Пункт 2. Три алгоритма; fit_predict получает только признаки X."""
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             silhouette_score, davies_bouldin_score)
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from common import RESULTS, SEED, load_scaled


def make_model(algorithm, k, setting):
    if algorithm == "KMeans":
        return KMeans(n_clusters=k, n_init=int(setting), max_iter=300, random_state=SEED)
    if algorithm == "Agglomerative":
        # Дерево одинаково для разных k: sklearn сохраняет его, чтобы не считать заново.
        return AgglomerativeClustering(n_clusters=k, linkage=setting,
                                       compute_full_tree=True, memory=str(RESULTS / "cache"))
    if algorithm == "GMM":
        return GaussianMixture(n_components=k, covariance_type=setting, n_init=3,
                               max_iter=300, tol=1e-3, reg_covar=1e-6, random_state=SEED)
    raise ValueError(f"Неизвестный алгоритм: {algorithm}")


def fit_and_score(X, y, algorithm, k, setting):
    model = make_model(algorithm, k, setting)
    start = perf_counter()
    with threadpool_limits(limits=4), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        labels = model.fit_predict(X)
    fit_seconds = perf_counter() - start
    # shortcut: silhouette считается на 1500 объектах; для точного значения убрать sample_size.
    with threadpool_limits(limits=4):
        sil = silhouette_score(X, labels, sample_size=min(1500, len(X)), random_state=SEED)
        db = davies_bouldin_score(X, labels)
    sizes = np.unique(labels, return_counts=True)[1]
    row = dict(algorithm=algorithm, k=k, setting=str(setting),
               ari=adjusted_rand_score(y, labels),
               nmi=normalized_mutual_info_score(y, labels), silhouette=sil,
               davies_bouldin=db, fit_seconds=fit_seconds,
               min_cluster_size=int(sizes.min()), max_cluster_size=int(sizes.max()),
               iterations=int(getattr(model, "n_iter_", 0)),
               convergence_warning=any(issubclass(w.category, ConvergenceWarning)
                                       for w in caught))
    assert len(labels) == len(X) and len(np.unique(labels)) == k
    return row, labels, model


def main():
    X = load_scaled()
    y = np.load(RESULTS / "y_true.npy")
    rows = []
    for algorithm, setting in [("KMeans", "10"), ("Agglomerative", "ward"), ("GMM", "diag")]:
        row, labels, model = fit_and_score(X, y, algorithm, 6, setting)
        rows.append(row)
        np.save(RESULTS / f"{algorithm}_baseline_labels.npy", labels)
        print(row, flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "baseline.csv", index=False)


if __name__ == "__main__":
    main()
