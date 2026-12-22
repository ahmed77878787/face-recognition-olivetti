"""Shared pipeline for the Olivetti face-recognition project.

Used by both ``train.py`` (builds the artifacts) and ``app.py`` (loads them).
Keeping one copy of the steps means the dashboard can never drift from the
notebook the way it could when every step was duplicated in both files.

Nothing here trains anything at import time.
"""

from __future__ import annotations

import io
import os

import numpy as np
from PIL import Image, ImageOps

IMAGE_SIZE = 64
N_PIXELS = IMAGE_SIZE * IMAGE_SIZE
DATA_DIR = "data"
ARTIFACT_DIR = "artifacts"
BUNDLE_PATH = os.path.join(ARTIFACT_DIR, "model_bundle.joblib")

# The four supervised models, in the order the report lists them.
MODEL_NAMES = ("Logistic Regression", "SVM (RBF)", "Gaussian NB", "KNN")

# Thresholds for the "is this one of the 40 people at all" decision.
# Calibrated on the training set only by train.py; the values here are the
# fallbacks a bundle written before the calibration would fall back to.
#
# The decision is deliberately not based on model confidence. KNN with k = 2
# and distance weights returns probability 1.0 whenever both neighbours share
# a class, however far away the image actually is, and Gaussian NB sits at 1.0
# for almost everything. Confidence answers "which of the 40 is nearest"; it
# cannot answer "is this one of the 40", which is the question that matters for
# a photo of someone else.
DISTANCE_THRESHOLD = 61.8
RECONSTRUCTION_THRESHOLD = 0.102
BLANK_STD = 0.02


# --------------------------------------------------------------------- data


def load_dataset(data_dir: str = DATA_DIR):
    """Return (images, y) as uint-free float32 arrays, 400 x 64 x 64 and 400.

    Reads the two .npy files that ship with the repo. If they are missing it
    falls back to scikit-learn's download, but it does not write into the repo
    at runtime, so a read-only deploy still works.
    """
    img_path = os.path.join(data_dir, "olivetti_faces.npy")
    tgt_path = os.path.join(data_dir, "olivetti_faces_target.npy")

    if os.path.exists(img_path) and os.path.exists(tgt_path):
        images = np.load(img_path)
        y = np.load(tgt_path)
    else:
        from sklearn.datasets import fetch_olivetti_faces

        data = fetch_olivetti_faces()
        images = data.images
        y = data.target

    return np.asarray(images, dtype=np.float32), np.asarray(y)


def flatten(images: np.ndarray) -> np.ndarray:
    """(n, 64, 64) -> (n, 4096) float32."""
    return np.asarray(images, dtype=np.float32).reshape(len(images), N_PIXELS)


def make_split(y: np.ndarray, test_size: float = 0.2, random_state: int = 42):
    """Stratified 80/20 split, returned as index arrays.

    Indices rather than copied arrays: the bundle stores 80 + 320 integers
    instead of another 6 MB of pixels, and the app rebuilds the same split.
    """
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(y))
    train_idx, test_idx = train_test_split(
        idx, test_size=test_size, random_state=random_state, stratify=y
    )
    # Order is kept exactly as train_test_split returns it. Sorting these looks
    # tidier but reorders the rows, and the randomized SVD behind PCA is
    # sensitive to row order: the K-Means naming accuracy moved by 14 points
    # between a sorted and an unsorted copy of the same split.
    return train_idx, test_idx


# ------------------------------------------------------- uploaded-image path


def prepare_upload(file_or_bytes, crop: float = 1.0):
    """Turn an uploaded photo into the 4096-vector the model expects.

    Four things the original app.py did not do:

    * apply the EXIF orientation, so phone photos are not sideways;
    * crop to a square before resizing, so faces are not stretched;
    * resize with LANCZOS instead of the default filter;
    * reject files that are not readable images.

    ``crop`` is the fraction of the frame kept before resizing (1.0 = whole
    image, 0.6 = zoom into the middle), which is the manual stand-in for face
    detection.

    Returns (pixels, gray_preview) where pixels is (1, 4096) float32 in 0..1.
    """
    if hasattr(file_or_bytes, "read"):
        raw = file_or_bytes.read()
    else:
        raw = file_or_bytes

    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except Exception as exc:  # unreadable, truncated, not an image
        raise ValueError(f"Could not read this file as an image: {exc}") from exc

    img = ImageOps.exif_transpose(img)
    if img.mode != "L":
        img = img.convert("L")

    if crop and crop < 1.0:
        w, h = img.size
        side = int(round(min(w, h) * float(crop)))
        left = (w - side) // 2
        top = (h - side) // 2
        img = img.crop((left, top, left + side, top + side))
    else:
        # centre square crop, so nothing is stretched
        w, h = img.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        img = img.crop((left, top, left + side, top + side))

    gray = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float32).reshape(1, N_PIXELS) / 255.0
    return pixels, gray


# ------------------------------------------------------------------ predict


def project(bundle: dict, pixels: np.ndarray) -> np.ndarray:
    """scaler -> PCA for one or more 4096-vectors."""
    scaled = bundle["scaler"].transform(pixels)
    return bundle["pca"].transform(scaled)


def nearest_training_face(bundle: dict, projected: np.ndarray):
    """Distance in PCA space to the closest of the 320 training faces, and its row.

    This is the primary "is this one of the 40 people" signal. Unlike a model's
    probability it keeps growing as the image moves away from the training
    cloud, so it can reject a stranger that every classifier still names with
    confidence. The threshold it is compared against is calibrated on the
    training set alone (see ``calibrate_thresholds``).

    Returns (distance, index) arrays; index points into ``bundle["y_train"]``.
    """
    train_pca = bundle["train_pca"]
    diff = projected[:, None, :] - train_pca[None, :, :]
    dist = np.sqrt((diff**2).sum(-1))
    idx = dist.argmin(axis=1)
    return dist[np.arange(len(dist)), idx], idx


def nearest_training_distance(bundle: dict, projected: np.ndarray) -> np.ndarray:
    """Just the distances from ``nearest_training_face``."""
    return nearest_training_face(bundle, projected)[0]


def reconstruction_error(bundle: dict, pixels: np.ndarray, projected: np.ndarray) -> np.ndarray:
    """How badly the components rebuild the input, in 0-1 pixel units.

    Catches inputs that are not faces at all (noise, text, a landscape): they
    project somewhere plausible but cannot be rebuilt from face-like
    components. A blank grey image still rebuilds cheaply, so this is one
    signal among three, not a detector.
    """
    rebuilt = bundle["scaler"].inverse_transform(bundle["pca"].inverse_transform(projected))
    return np.sqrt(((rebuilt - pixels) ** 2).mean(axis=1))


def predict(bundle: dict, pixels: np.ndarray, model_name: str = "Logistic Regression") -> dict:
    """Class probabilities, the K-Means cluster, and an explicit verdict.

    The verdict comes from two measurements, not from the model's probability:

    * the distance in PCA space to the nearest of the 320 training faces;
    * the reconstruction residual, how badly the 80 components rebuild the
      image.

    Both are compared with limits calibrated on the training set only. The
    model's own confidence is returned for display, and is what the results
    table is built from, but it is not a gate: with KNN k = 2 it is 1.0 for a
    photo of anyone, which is the bug this guard exists to fix.
    """
    if model_name not in bundle["models"]:
        raise KeyError(f"Unknown model {model_name!r}")

    projected = project(bundle, pixels)
    model = bundle["models"][model_name]

    # The label comes from predict(), so a single uploaded image is scored by
    # exactly the rule that produced the accuracy in the results table. For the
    # SVM that differs from argmax(probability) now and then, because its
    # probabilities are Platt-scaled; the app says so under the bar chart.
    label = int(model.predict(projected)[0])
    proba = model.predict_proba(projected)[0]
    classes = list(model.classes_)
    order = np.argsort(proba)[::-1]
    top = [(int(model.classes_[i]), float(proba[i])) for i in order[:3]]

    confidence = float(proba[classes.index(label)])
    distances, nearest = nearest_training_face(bundle, projected)
    distance, nearest_index = float(distances[0]), int(nearest[0])
    residual = float(reconstruction_error(bundle, pixels, projected)[0])

    distance_limit = float(bundle.get("distance_threshold", DISTANCE_THRESHOLD))
    residual_limit = float(bundle.get("reconstruction_threshold", RECONSTRUCTION_THRESHOLD))

    y_train = np.asarray(bundle.get("y_train", []), dtype=int)
    nearest_person = int(y_train[nearest_index]) if len(y_train) else None

    reasons = []
    if distance > distance_limit:
        reasons.append(
            f"The nearest training face is {distance:.1f} away, past the "
            f"{distance_limit:.1f} limit."
        )
    if residual > residual_limit:
        reasons.append(
            f"The rebuild error is {residual:.3f}, past the {residual_limit:.3f} limit."
        )
    if float(pixels.std()) < BLANK_STD:
        reasons.append("The image is almost blank.")

    cluster = int(bundle["kmeans"].predict(projected)[0])
    cluster_name = bundle["cluster_to_person"].get(cluster)

    return {
        "person": label,
        "confidence": confidence,
        "top3": top,
        "classes": model.classes_,
        "proba": proba,
        "cluster": cluster,
        "cluster_person": cluster_name,
        # the two measurements the verdict is made from, and their limits
        "distance": distance,
        "distance_limit": distance_limit,
        "distance_ok": bool(distance <= distance_limit),
        "residual": residual,
        "residual_limit": residual_limit,
        "residual_ok": bool(residual <= residual_limit),
        "nearest_index": nearest_index,
        "nearest_person": nearest_person,
        "nearest_agrees": bool(nearest_person == label) if nearest_person is not None else None,
        "unknown": bool(reasons),
        "unknown_reasons": reasons,
    }


# -------------------------------------------------------------- calibration


def calibrate_thresholds(bundle: dict, X_train: np.ndarray, y_train: np.ndarray) -> dict:
    """Pick the two rejection limits from the training set only.

    No test image and no uploaded image is used to choose them, so the test
    score in the results table stays an honest number.

    * distance limit: the largest leave-one-out nearest-face distance among the
      320 training faces. Inside the training cloud no face is further than
      that from its nearest neighbour, so the limit is exactly the edge of the
      cloud the scaler and PCA were fitted to. A photo outside it is not a
      photograph of one of the 40 people as this pipeline sees them.
    * residual limit: twice the largest reconstruction error any training face
      produced. It catches inputs that are not faces at all (noise, text, a
      checkerboard), which can still land close to a training face in the 80
      components but cannot be rebuilt from them.

    Confidence thresholds are still recorded, because the README quotes them,
    but nothing gates on them any more: see ``predict``.
    """
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    projected = bundle["train_pca"]

    # Kept for the report only: how sure each model is on its own correct
    # cross-validated predictions.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    confidence_thresholds, detail = {}, {}
    for name, model in bundle["models"].items():
        proba = cross_val_predict(model, projected, y_train, cv=cv, method="predict_proba")
        pred = model.classes_[proba.argmax(axis=1)]
        right = pred == y_train
        conf = proba.max(axis=1)[right] if right.any() else proba.max(axis=1)
        p2 = float(np.percentile(conf, 2))
        confidence_thresholds[name] = round(p2, 3)
        detail[name] = {"cv_accuracy": float(right.mean() * 100), "p2": p2}

    # leave-one-out nearest-face distance on the training set
    diff = projected[:, None, :] - projected[None, :, :]
    dist = np.sqrt((diff**2).sum(-1))
    np.fill_diagonal(dist, np.inf)
    loo = dist.min(axis=1)
    distance_threshold = float(round(float(loo.max()), 1))

    residuals = reconstruction_error(bundle, X_train, projected)
    reconstruction_threshold = float(round(2.0 * float(residuals.max()), 3))

    return {
        "y_train": np.asarray(y_train),
        "confidence_thresholds": confidence_thresholds,
        "confidence_detail": detail,
        "distance_threshold": distance_threshold,
        "reconstruction_threshold": reconstruction_threshold,
        "cv_confidence_p2": float(np.percentile(conf, 2)),
        "loo_distance_max": float(loo.max()),
        "loo_distance_p99": float(np.percentile(loo, 99)),
        "train_residual_max": float(residuals.max()),
        "train_residual_p99": float(np.percentile(residuals, 99)),
    }
