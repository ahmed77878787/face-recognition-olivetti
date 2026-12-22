"""Build the artifacts the dashboard loads.

Run once (or whenever the data or the settings change):

    python train.py

It writes:

    artifacts/model_bundle.joblib   scaler, PCA, the four models, K-Means, thresholds
    artifacts/results_table.csv     the test-set table
    artifacts/metrics.json          everything the README quotes

The app never trains. It loads this file, which is why a slider change on the
dashboard is instant instead of re-running PCA and five models.
"""

from __future__ import annotations

import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    completeness_score,
    confusion_matrix,
    f1_score,
    homogeneity_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src import pipeline as P

SEED = 42
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# Search grids: the same values the report used, plus the neighbours that were
# previously invisible (KNN 2 and 4, LR 1 vs 10).
N_COMPONENT_GRID = [30, 50, 80, 100, 120, 150]
SVM_C_GRID = [0.1, 1, 5, 10, 50]
KNN_K_GRID = [1, 2, 3, 5, 7, 9]
NB_SMOOTH_GRID = [1e-9, 1e-5, 1e-3, 0.01, 0.1]
LR_C_GRID = [0.01, 0.1, 1, 10, 50]


def make_model(name: str, **params):
    if name == "Logistic Regression":
        return LogisticRegression(C=params["C"], max_iter=5000, random_state=SEED)
    if name == "SVM (RBF)":
        return SVC(kernel="rbf", C=params["C"], probability=True, random_state=SEED)
    if name == "Gaussian NB":
        return GaussianNB(var_smoothing=params["var_smoothing"])
    if name == "KNN":
        return KNeighborsClassifier(n_neighbors=params["k"], weights="distance")
    raise KeyError(name)


def cv_mean_std(estimator, X, y):
    scores = cross_val_score(estimator, X, y, cv=CV, scoring="accuracy")
    return float(scores.mean() * 100), float(scores.std() * 100)


def choose_components(X_train, y_train):
    """Pick PCA size with the scaler and PCA *inside* the CV loop.

    The original notebook fitted PCA on the whole training set and then
    cross-validated on those components, which makes every fold's validation
    part slightly known to the projection. A Pipeline refits both per fold.
    """
    rows = []
    for n in N_COMPONENT_GRID:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=n, random_state=SEED)),
            ("clf", SVC(kernel="rbf", C=5, random_state=SEED)),
        ])
        mean, std = cv_mean_std(pipe, X_train, y_train)
        rows.append({"n_components": n, "cv_mean": mean, "cv_std": std})
        print(f"  {n:3d} components -> {mean:.2f} +- {std:.2f}")

    best = max(rows, key=lambda r: r["cv_mean"])
    return best["n_components"], rows


def tune_classifier(name, grid, X_train_pca, y_train):
    rows = []
    for value in grid:
        key = {"Logistic Regression": "C", "SVM (RBF)": "C",
               "Gaussian NB": "var_smoothing", "KNN": "k"}[name]
        model = make_model(name, **{key: value})
        mean, std = cv_mean_std(model, X_train_pca, y_train)
        rows.append({"value": value, "cv_mean": mean, "cv_std": std})
        print(f"  {name} {key}={value:<8} -> {mean:.2f} +- {std:.2f}")

    # Ties are common here (C = 5, 10 and 50 all score the same). Break them
    # towards the simpler model: smaller C, more neighbours, more smoothing.
    prefer_smaller = name in ("Logistic Regression", "SVM (RBF)")
    best = max(rows, key=lambda r: (r["cv_mean"],
                                    -grid.index(r["value"]) if prefer_smaller
                                    else grid.index(r["value"])))
    return best["value"], rows


def main():
    t0 = time.time()
    os.makedirs(P.ARTIFACT_DIR, exist_ok=True)

    print("Loading data")
    images, y = P.load_dataset()
    X = P.flatten(images)
    train_idx, test_idx = P.make_split(y)
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    print(f"  train {X_train.shape}, test {X_test.shape}")

    print("Choosing PCA size (scaler+PCA inside CV)")
    n_components, component_rows = choose_components(X_train, y_train)
    print(f"  chosen: {n_components}")

    scaler = StandardScaler().fit(X_train)
    pca = PCA(n_components=n_components, random_state=SEED).fit(scaler.transform(X_train))
    train_pca = pca.transform(scaler.transform(X_train))
    test_pca = pca.transform(scaler.transform(X_test))
    variance_kept = float(pca.explained_variance_ratio_.sum() * 100)

    print("Tuning the four classifiers")
    grids = {
        "Logistic Regression": (LR_C_GRID, "C"),
        "SVM (RBF)": (SVM_C_GRID, "C"),
        "Gaussian NB": (NB_SMOOTH_GRID, "var_smoothing"),
        "KNN": (KNN_K_GRID, "k"),
    }
    chosen, tuning_rows = {}, {}
    for name, (grid, key) in grids.items():
        value, rows = tune_classifier(name, grid, train_pca, y_train)
        chosen[name] = {key: value}
        tuning_rows[name] = rows

    models = {name: make_model(name, **chosen[name]).fit(train_pca, y_train)
              for name in P.MODEL_NAMES}

    print("Scoring the test set once")
    rows = []
    for name in P.MODEL_NAMES:
        pred = models[name].predict(test_pca)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred) * 100,
            "Precision": precision_score(y_test, pred, average="macro", zero_division=0) * 100,
            "Recall": recall_score(y_test, pred, average="macro", zero_division=0) * 100,
            "F1": f1_score(y_test, pred, average="macro", zero_division=0) * 100,
            "Errors": int((pred != y_test).sum()),
        })
    results = pd.DataFrame(rows)

    cv_best = max(P.MODEL_NAMES, key=lambda n: max(r["cv_mean"] for r in tuning_rows[n]))
    cm = confusion_matrix(y_test, models[cv_best].predict(test_pca))

    print("K-Means")
    kmeans = KMeans(n_clusters=40, n_init=10, random_state=SEED).fit(train_pca)
    train_clusters = kmeans.predict(train_pca)
    cluster_to_person = {}
    for c in range(kmeans.n_clusters):
        labels = y_train[train_clusters == c]
        if len(labels):  # an empty cluster has no majority, so no name
            values, counts = np.unique(labels, return_counts=True)
            cluster_to_person[int(c)] = int(values[np.argmax(counts)])

    test_clusters = kmeans.predict(test_pca)
    mapped = np.array([cluster_to_person.get(int(c), -1) for c in test_clusters])
    cluster_scores = {
        "naming_accuracy": float(accuracy_score(y_test, mapped) * 100),
        "silhouette": float(silhouette_score(train_pca, train_clusters)),
        "adjusted_rand": float(adjusted_rand_score(y_train, train_clusters)),
        "homogeneity": float(homogeneity_score(y_train, train_clusters)),
        "completeness": float(completeness_score(y_train, train_clusters)),
        "inertia": float(kmeans.inertia_),
        "empty_clusters": int((np.bincount(train_clusters, minlength=40) == 0).sum()),
        "smallest_cluster": int(np.bincount(train_clusters, minlength=40).min()),
        "largest_cluster": int(np.bincount(train_clusters, minlength=40).max()),
    }

    bundle = {
        "scaler": scaler,
        "pca": pca,
        "models": models,
        "kmeans": kmeans,
        "cluster_to_person": cluster_to_person,
        "train_pca": train_pca,
        "test_pca": test_pca,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "n_components": n_components,
        "chosen": chosen,
        "cv_best_model": cv_best,
        "confidence_thresholds": dict(P.CONFIDENCE_THRESHOLDS),
        "distance_threshold": P.DISTANCE_THRESHOLD,
        "reconstruction_threshold": P.RECONSTRUCTION_THRESHOLD,
        "metrics": {"results": results.to_dict(orient="records"),
                    "clusters": cluster_scores,
                    "variance_kept": variance_kept},
    }

    print("Calibrating the rejection limits from the training set")
    bundle.update(P.calibrate_thresholds(bundle, X_train, y_train))
    print(f"  distance to nearest training face <= {bundle['distance_threshold']} "
          f"(largest leave-one-out distance on the 320 training faces)")
    print(f"  rebuild error <= {bundle['reconstruction_threshold']} "
          f"(twice the worst training residual)")

    joblib.dump(bundle, P.BUNDLE_PATH, compress=3)
    results.round(2).to_csv(os.path.join(P.ARTIFACT_DIR, "results_table.csv"), index=False)

    metrics = {
        "n_components": n_components,
        "variance_kept": round(variance_kept, 2),
        "chosen_hyperparameters": chosen,
        "cv_component_grid": component_rows,
        "cv_tuning": tuning_rows,
        "test_results": results.round(2).to_dict(orient="records"),
        "cv_best_model": cv_best,
        "confusion_matrix": cm.tolist(),
        "clusters": {k: round(v, 4) if isinstance(v, float) else v
                     for k, v in cluster_scores.items()},
        "thresholds": {
            "confidence_per_model": bundle["confidence_thresholds"],
            "confidence_detail": bundle["confidence_detail"],
            "distance": bundle["distance_threshold"],
            "reconstruction": bundle["reconstruction_threshold"],
            "cv_confidence_p2": round(bundle["cv_confidence_p2"], 4),
            "loo_distance_max": round(bundle["loo_distance_max"], 2),
            "loo_distance_p99": round(bundle["loo_distance_p99"], 2),
            "train_residual_max": round(bundle["train_residual_max"], 4),
            "train_residual_p99": round(bundle["train_residual_p99"], 4),
        },
    }
    with open(os.path.join(P.ARTIFACT_DIR, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)

    print(results.round(2).to_string(index=False))
    print(f"\nSaved {P.BUNDLE_PATH} "
          f"({os.path.getsize(P.BUNDLE_PATH) / 1e6:.1f} MB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
