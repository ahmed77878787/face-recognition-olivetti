"""Streamlit dashboard for the Olivetti face-recognition project.

This app does not train anything. It loads ``artifacts/model_bundle.joblib``,
which ``train.py`` builds, so opening a tab or changing a dropdown costs
milliseconds instead of a PCA refit plus four models.

Run locally:  streamlit run app.py
Rebuild:      python train.py
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")  # no display on a server; must be set before pyplot
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix

from src import pipeline as P

st.set_page_config(page_title="Face Recognition: Olivetti Faces",
                   page_icon="🙂", layout="wide")

MODEL_NOTE = {
    "Logistic Regression": "Linear, fast, honest probabilities.",
    "SVM (RBF)": "Non-linear; probabilities come from Platt scaling.",
    "Gaussian NB": "Naive Bayes; assumes independent pixels, so it is the weakest fit here.",
    "KNN": "Distance-weighted votes; probability is the share of the nearest neighbours.",
}


# ------------------------------------------------------------------ loading


@st.cache_resource(show_spinner="Loading trained models...")
def load_bundle(path: str = P.BUNDLE_PATH) -> dict:
    import joblib

    if not os.path.exists(path):
        st.error(
            "The trained models are missing. Run `python train.py` once to create "
            f"`{path}`, then reload this page."
        )
        st.stop()
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_faces():
    return P.load_dataset()


def close(fig):
    """Render a figure and release it, so reruns do not pile up in memory."""
    st.pyplot(fig)
    plt.close(fig)


bundle = load_bundle()
images, y = load_faces()
X = P.flatten(images)
train_idx = bundle["train_idx"]
test_idx = bundle["test_idx"]
X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]
train_pca = bundle["train_pca"]
test_pca = bundle["test_pca"]
metrics = bundle["metrics"]
results = pd.DataFrame(metrics["results"])

st.title("Face Recognition: Olivetti Faces")
st.caption(
    "PCA eigenfaces + SVM / KNN / Gaussian NB / Logistic Regression, "
    "with K-Means for comparison. 400 images, 40 people, 64x64."
)

tab_data, tab_pca, tab_models, tab_clusters, tab_predict = st.tabs(
    ["Data", "PCA", "Models", "Clusters", "Try an image"]
)


# --------------------------------------------------------------------- data
with tab_data:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Images", len(images))
    c2.metric("People", len(np.unique(y)))
    c3.metric("Image size", "64x64")
    c4.metric("Train / test", f"{len(X_train)} / {len(X_test)}")

    st.subheader("Sample images")
    fig, axes = plt.subplots(2, 5, figsize=(11, 4.6))
    for ax, i in zip(np.array(axes).flat, range(10)):
        ax.imshow(images[i], cmap="gray")
        ax.set_title(f"person {y[i]}", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    close(fig)

    st.subheader("Images per person")
    counts = np.bincount(y)
    st.write(f"Fewest: {counts.min()} · Most: {counts.max()} · "
             f"so the split can be stratified and every person appears in both halves.")
    st.bar_chart(pd.DataFrame({"person": np.arange(len(counts)),
                               "images": counts}).set_index("person"))


# ---------------------------------------------------------------------- PCA
with tab_pca:
    pca = bundle["pca"]
    n_components = bundle["n_components"]
    st.write(f"**{n_components} components** keep "
             f"**{pca.explained_variance_ratio_.sum() * 100:.2f}%** of the variance "
             f"(chosen by 5-fold CV, with the scaler and PCA refitted inside each fold).")

    st.subheader("Cumulative variance")
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(range(1, n_components + 1), np.cumsum(pca.explained_variance_ratio_) * 100)
    ax.axhline(95, color="red", linestyle="--", linewidth=1)
    ax.set_xlabel("components")
    ax.set_ylabel("cumulative variance %")
    fig.tight_layout()
    close(fig)

    st.subheader("First 10 eigenfaces")
    eigen = np.array([pca.components_[i].reshape(64, 64) for i in range(min(10, n_components))])
    fig, axes = plt.subplots(2, 5, figsize=(11, 4.6))
    for ax, img, i in zip(np.array(axes).flat, eigen, range(len(eigen))):
        ax.imshow(img, cmap="gray")
        ax.set_title(f"PC {i + 1}", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    close(fig)

    st.info("Eigenfaces are differences between faces, not faces: they show what "
            "varies across the training set, mostly lighting and pose.")


# ------------------------------------------------------------------- models
with tab_models:
    st.subheader("Test set, scored once")
    st.dataframe(results.round(2), hide_index=True, use_container_width=True)
    st.caption(
        f"{len(y_test)} test images, so one image is {100 / len(y_test):.2f} accuracy points. "
        "A gap smaller than about 2.5 points is inside the noise of this split."
    )

    st.download_button("Download results CSV",
                       results.round(2).to_csv(index=False).encode("utf-8"),
                       file_name="results_table.csv", mime="text/csv")

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(results["Model"], results["Accuracy"], color="teal")
    ax.set_ylabel("accuracy %")
    ax.set_ylim(0, 105)
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    close(fig)

    st.subheader("Confusion matrix")
    chosen = st.selectbox("Model", list(bundle["models"]),
                          help="Pick any of the four trained models.")
    preds = bundle["models"][chosen].predict(test_pca)
    cm = confusion_matrix(y_test, preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{chosen}: correct {np.trace(cm)} of {cm.sum()}")
    fig.tight_layout()
    close(fig)

    st.caption(MODEL_NOTE[chosen])

    st.subheader("Chosen settings")
    rows = [{"Model": name, **{k: str(v) for k, v in params.items()}}
            for name, params in bundle["chosen"].items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True)


# ----------------------------------------------------------------- clusters
with tab_clusters:
    km = bundle["kmeans"]
    train_clusters = km.predict(train_pca)
    c = metrics["clusters"]

    st.write(f"**k = {km.n_clusters}**, fitted on the {len(X_train)} training faces with no labels.")
    a, b, cc = st.columns(3)
    a.metric("Silhouette", f"{c['silhouette']:.3f}")
    b.metric("Adjusted Rand index", f"{c['adjusted_rand']:.2f}")
    cc.metric("Majority-name agreement", f"{c['naming_accuracy']:.1f}%")

    st.warning(
        "K-Means is not a classifier. It never sees the labels, and the clusters "
        "track lighting and pose as much as identity. The percentage above is what "
        "you get after naming each cluster with its most common person on the "
        "training set, then scoring the test faces. It is not comparable to the "
        "supervised numbers. k = 40 was chosen from the number of people, so even "
        "that figure is helped by label knowledge."
    )
    st.write(f"Cluster sizes run from {c['smallest_cluster']} to {c['largest_cluster']} "
             f"images, so some people are split across clusters. Homogeneity "
             f"{c['homogeneity']:.2f} means each cluster is mostly one person; "
             f"completeness {c['completeness']:.2f} means each person is mostly one cluster.")

    st.subheader("First 4 clusters")
    pics, titles = [], []
    for cl in range(min(4, km.n_clusters)):
        for i in np.where(train_clusters == cl)[0][:5]:
            pics.append(X_train[i])
            titles.append(f"c{cl} · person {y_train[i]}")
    if pics:
        cols = 5
        rows_ = int(np.ceil(len(pics) / cols))
        fig, axes = plt.subplots(rows_, cols, figsize=(11, 2.2 * rows_))
        for ax in np.array(axes).flat:
            ax.axis("off")
        for ax, img, title in zip(np.array(axes).flat, pics, titles):
            ax.imshow(img.reshape(64, 64), cmap="gray")
            ax.set_title(title, fontsize=8)
        fig.tight_layout()
        close(fig)


# ------------------------------------------------------------------ predict
with tab_predict:
    st.subheader("This demo knows 40 people, and only these 40")
    st.write(
        "The model was trained on the Olivetti Faces set: 40 people, 10 aligned "
        "64x64 photos each, taken in the early 1990s. It cannot recognise a new "
        "person, and it will not recognise you. What it can do is show how the "
        "pipeline behaves on an image: it picks one of the 40, then measures the "
        "photo against the training faces and says plainly when it is not one of them."
    )
    st.caption("Best results with a tight, frontal, evenly lit face crop, like the "
               "sample images in the Data tab.")

    uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "bmp", "webp", "pgm"])
    left, right = st.columns([1, 2])

    with left:
        model_name = st.selectbox("Model", list(bundle["models"]),
                                  index=list(bundle["models"]).index(bundle["cv_best_model"]))
        crop = st.slider("Zoom into the middle", 0.4, 1.0, 1.0, step=0.1,
                         help="The app has no face detector. Reduce this to crop "
                              "towards the face before it is resized to 64x64.")

    with right:
        if uploaded is None:
            st.info("No image yet. Upload one, or export a sample from the Data tab.")
        else:
            try:
                pixels, gray = P.prepare_upload(uploaded, crop=crop)
            except ValueError as exc:
                st.error(str(exc))
                st.stop()

            out = P.predict(bundle, pixels, model_name)
            uploaded.seek(0)  # prepare_upload already read it once

            c1, c2 = st.columns([1, 1])
            with c1:
                # No sizing keyword: st.image gained use_container_width after the
                # pinned Streamlit 1.39, and use_column_width is deprecated there.
                st.image(uploaded, caption="Uploaded")
            with c2:
                st.image(gray, caption="What the model sees", width=160)

            if out["unknown"]:
                st.error(
                    "**This face is not one of the 40 Olivetti people.** "
                    + " ".join(out["unknown_reasons"])
                )
                st.write(
                    f"The nearest of the 320 training faces is person "
                    f"{out['nearest_person']}, at distance {out['distance']:.1f}. "
                    f"{model_name} still names person {out['person']} with "
                    f"{out['confidence'] * 100:.0f}% confidence, which is why the "
                    "decision below does not use confidence."
                )
            else:
                st.success(f"Closest match: **person {out['person']}** "
                           f"({out['confidence'] * 100:.0f}% confidence)")

            # The decision in the open: each measurement, its limit, and whether
            # it passed. Nothing hidden between the photo and the verdict.
            decision = pd.DataFrame([
                {"Measurement": "Distance to nearest training face",
                 "Value": f"{out['distance']:.1f}",
                 "Limit": f"<= {out['distance_limit']:.1f}",
                 "Passes": "yes" if out["distance_ok"] else "no"},
                {"Measurement": "Rebuild error from the 80 components",
                 "Value": f"{out['residual']:.3f}",
                 "Limit": f"<= {out['residual_limit']:.3f}",
                 "Passes": "yes" if out["residual_ok"] else "no"},
                {"Measurement": f"{model_name} confidence (shown, not used)",
                 "Value": f"{out['confidence'] * 100:.1f}%",
                 "Limit": "no limit",
                 "Passes": "—"},
            ])
            st.dataframe(decision, hide_index=True, use_container_width=True)
            st.caption(
                "Both limits are calibrated on the 320 training faces only. The distance "
                f"limit is the furthest any training face sits from its nearest neighbour "
                f"({out['distance_limit']:.1f}); the rebuild limit is twice the worst rebuild "
                f"error on a training face ({out['residual_limit']:.3f}). A photo has to pass "
                "both, whichever model you pick."
            )

            n1, n2 = st.columns([1, 3])
            with n1:
                st.image(X_train[out["nearest_index"]].reshape(P.IMAGE_SIZE, P.IMAGE_SIZE),
                         caption=f"nearest training face: person {out['nearest_person']}",
                         width=140)
            with n2:
                st.metric("Cluster", out["cluster"],
                          help="K-Means group" + (f", mostly person {out['cluster_person']}"
                                                  if out["cluster_person"] is not None else ""))

            proba = pd.DataFrame({"person": out["classes"], "probability": out["proba"]})
            proba = proba.sort_values("probability", ascending=False).head(5)
            st.bar_chart(proba.set_index("person"))

            st.caption(
                "The bar chart is the model's own probability. KNN with k = 2 returns 100% "
                "whenever both nearest neighbours share a person, however far away the photo "
                "is, so it is not evidence that the face is known. The distance and rebuild "
                "numbers above are."
            )

st.divider()
st.caption(
    f"Models trained with scikit-learn · {bundle['n_components']} PCA components · "
    f"CV-best model: {bundle['cv_best_model']} · "
    f"built by `train.py`, loaded here, never retrained on page load."
)
