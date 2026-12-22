# Face Recognition on Olivetti Faces

PCA eigenfaces, then four classifiers (Logistic Regression, SVM RBF, Gaussian NB, KNN)
and K-Means, on the Olivetti Faces dataset: 400 grayscale 64x64 images, 40 people,
10 images each.

The repo ships a Streamlit dashboard that **loads trained models** instead of
retraining, so it starts in a second and stays responsive.

---

## Results

Test set: 80 images (2 per person), scored once. Cross-validation ran on the
320 training images only.

| Model | Best setting (by CV) | CV mean ± std | Test accuracy | Precision | Recall | F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | `C = 0.1` | 96.56 ± 1.82 | **97.50** | 98.33 | 97.50 | 97.33 |
| SVM (RBF) | `C = 5` | 94.38 ± 2.54 | **97.50** | 98.33 | 97.50 | 97.33 |
| Gaussian NB | `var_smoothing = 0.01` | 93.44 ± 1.82 | 95.00 | 97.08 | 95.00 | 94.83 |
| KNN (distance-weighted) | `k = 2` | 91.88 ± 1.53 | 92.50 | 93.50 | 92.50 | 91.60 |
| K-Means + majority naming | `k = 40` | — | 48.75 | — | — | — |

- **80 PCA components** keep **92.37%** of the variance (95% is reached at 111).
- **Two errors** for the best model: person 9 read as person 7, person 4 as person 5.
- One test image is **1.25 accuracy points**, so the gap between the top two models
  is not a real ranking.
- Repeating the whole pipeline on 5 different 80/20 splits gives
  **97.25% ± 1.84** (range 93.75–98.75). Quote the range, not the decimal.

K-Means is unsupervised and is not a classifier. Its 48.75% is the agreement after
naming each cluster with its most common person on the training set. Adjusted Rand
index is 0.47, homogeneity 0.79, completeness 0.81, and cluster sizes run from 2 to 17
images. k = 40 was chosen from the number of people, which is label knowledge, so even
that figure is a semi-supervised check, not a clean unsupervised result.

---

## What the model actually is, and is not

It knows the 40 Olivetti people. It cannot recognise anyone else, including you.
The scaler and PCA were fitted on aligned Olivetti faces, so an ordinary phone photo
lands far outside the training cloud: the dashboard answers, then decides whether to
believe itself, and says "this face is not one of the 40 Olivetti people" when it
should not.

Two measurements make that decision, and neither of them is the model's confidence:

| Measurement | Limit | Catches |
| :--- | :---: | :--- |
| Distance to the nearest of the 320 training faces, in PCA space | 61.8 | anyone who is not one of the 40 |
| Rebuild error from the 80 components, RMSE in 0-1 pixel units | 0.102 | inputs that are not faces: noise, text, a checkerboard |

Both limits come from the training set alone. **61.8** is the furthest any training
face sits from its nearest neighbour, so it is the edge of the cloud the scaler and
PCA were fitted to. **0.102** is twice the worst rebuild error any training face
produced. No test image and no uploaded photo was used to choose either one.

Confidence is shown and is not a gate. That is deliberate. KNN with `k = 2` and
distance weights returns probability 1.0 whenever both nearest neighbours share a
person, however far away the photo is, and Gaussian NB sits at 1.0 for almost
everything. Before this change a photo of a footballer came back as
"person 38 (100% confidence)" with a distance of 67.3, comfortably inside the old
limit of 92.7.

Measured with the limits above:

- **All 80 Olivetti test images pass**, so no correct answer is thrown away, and the
  per-model accuracy is unchanged (97.50 / 97.50 / 95.00 / 92.50).
- **Four photos of people who are not in the set** (Messi, Ronaldo, Mbappé, Emma
  Watson, each at two crops) land at distance 67-95 and are rejected by all four
  models.
- **Noise, a blank grey frame, a checkerboard, a screenshot of text and a drawn
  cartoon face** are rejected by all four models.

### What the guard does not do

- It is not a face detector. It compares a 64x64 crop against 320 aligned portraits
  from the early 1990s; it does not find a face inside a photo. The zoom slider is
  the manual stand-in for a detector.
- It does not check that the nearest of the 40 is the right person. It only decides
  whether the photo is close enough to the training set to be answered at all.
- The margin is real but not wide. The furthest real test image sits at 47.9 and the
  closest stranger tried at 67.3; a stranger closer than 61.8 to a training face
  would still be given a name. With 8 training images per person, that is the honest
  limit of what this dataset supports.
- The limits are a property of this dataset and this preprocessing, not of faces in
  general. Change the crop, the alignment or the number of components and they have
  to be recalibrated by `train.py`.

---

## Layout

```
face-recognition-olivetti/
├── app.py                     # Streamlit dashboard, loads artifacts/, never trains
├── train.py                   # builds artifacts/ (CV tuning, metrics, thresholds)
├── src/
│   ├── pipeline.py            # data, split, upload preprocessing, predict, thresholds
│   └── __init__.py
├── artifacts/
│   ├── model_bundle.joblib    # scaler, PCA, 4 models, KMeans, thresholds, split
│   ├── results_table.csv
│   └── metrics.json
├── data/
│   ├── olivetti_faces.npy
│   └── olivetti_faces_target.npy
├── notebooks/
│   └── face_re.ipynb          # the full study, cell by cell, with outputs
├── .streamlit/config.toml
├── requirements.txt           # pinned
├── .gitignore
└── README.md
```

`app.py` and the notebook share one copy of the steps (`src/pipeline.py`), so the
dashboard cannot drift from the numbers in the report.

---

## Run it locally

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py               # http://localhost:8501
```

Rebuild the models after changing the data or the search grids:

```bash
python train.py                    # ~25 s, rewrites artifacts/
```

The notebook is self-contained; open `notebooks/face_re.ipynb` and run the cells from
top to bottom (about 30 s). It reads `data/`, and if those files are missing it
downloads Olivetti through scikit-learn.

---

## Deploy on Streamlit Community Cloud (free)

1. Create a GitHub account if you do not have one, then a **new public repository**
   named `face-recognition-olivetti`. Do not initialise it with a README.
2. Upload this folder's contents to the repository root. The easiest way is the
   GitHub web upload: **Add file → Upload files**, drag the files in, commit.
   `app.py` must sit at the top level, not inside a subfolder.
3. Go to <https://share.streamlit.io>, sign in with GitHub, and authorise Streamlit
   to read your repositories.
4. **New app → Deploy a public app from GitHub**, pick the repository, branch `main`,
   main file path `app.py`, and choose **Python 3.11** under Advanced settings.
5. Deploy. First build takes 2–4 minutes; later pushes to `main` redeploy themselves.

Two things to know about the free tier:

- The filesystem resets on reboot, so nothing written at runtime survives. This app
  only reads `artifacts/` and `data/`, so it is fine.
- The app sleeps after a period of inactivity and takes a few seconds to wake.

If Streamlit Community Cloud is blocked or the account cannot be created:

- **Hugging Face Spaces** (free): new Space → SDK **Streamlit** → upload the same files.
  Same `app.py`, same `requirements.txt`.
- **Render** (free web service, sleeps sooner): start command
  `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`.
- **Any machine or a cheap VPS**: `streamlit run app.py --server.port 8501` behind a
  reverse proxy, or `streamlit run app.py --server.headless true` in a container.

---

## What was fixed compared with the submitted version

Blockers and quick wins, in the order they matter:

1. **PCA was fitted before cross-validation.** The number of components and every
   hyperparameter were scored on components that had already seen the validation fold.
   Now a `Pipeline` refits scaler + PCA inside each fold. The chosen size moved from
   150 to 80, and the CV numbers moved with it. The test score was never affected.
2. **The app retrained everything on every slider move.** Six sliders, a PCA refit,
   four models and K-Means with up to 100 clusters, on every rerun. Models are now
   built once by `train.py`, saved, and loaded.
3. **The uploaded-image path had no unknown handling.** A blank white image returned
   "person 5, 100% confidence". The decision is now made from the distance to the
   nearest training face and the rebuild error, both calibrated on the training set,
   and the app prints both numbers and both limits next to the verdict. Confidence is
   displayed but is no longer a gate: KNN returns 1.0 for anyone.
4. **Upload preprocessing.** EXIF orientation was ignored (phone photos arrived
   sideways), non-square images were stretched, and unreadable files crashed the app.
   Now: EXIF transpose, centre square crop, LANCZOS resize, a zoom slider, and a clear
   error for files that are not images.
5. **K-Means naming could crash.** An empty cluster made `np.unique` return nothing and
   `argmax` raise. Guarded in both the notebook and the app.
6. **Blanket warning suppression** (`warnings.filterwarnings("ignore")`) hid
   `ConvergenceWarning`. Only the two known-harmless messages are silenced now.
7. **Ties in the hyperparameter grid were broken by grid order.** Ties are common
   (`C = 5, 10, 50` all score 94.38). They now break towards the simpler model.
8. **KNN was unweighted with `k = 1`**, so its probabilities were 0 or 1. Now
   distance-weighted, and `k = 2` on a tie.
9. **The K-Means section claimed an elbow that does not exist.** The inertia curve is
   smooth and the silhouette rises monotonically. The text now says so, reports
   Adjusted Rand and homogeneity, and explains that k = 40 came from the label count.
10. **`IsolationForest(contamination=0.05)` reporting "16 of 320 unusual images"** is
    the parameter echoed back, not a finding. The notebook now says that.
11. **README named the wrong folder** (`face_re_lab_style/`). Fixed, and it gained the
    local-run and deploy sections.
12. **Unpinned requirements.** Pinned exactly, because the saved models are pickled
    with scikit-learn 1.5.2 and will warn or break on another version.
13. **Hardcoded `400`** in the cleaning cell, and a `results_table.csv` that could
    drift from the notebook. Both fixed: one writer (`train.py` / the last cell).

---

## Dataset and citation

**Olivetti Faces**: 400 grayscale images, 64 × 64, 40 people, 10 images each. Pixel
values are already scaled to 0.0 – 1.0. The two `.npy` files in `data/` are the arrays
`sklearn.datasets.fetch_olivetti_faces()` returns.

Citation: Sam Roweis, *Olivetti Faces* dataset, AT&T Laboratories Cambridge / Olivetti
Research Laboratory (1992–1994); distributed with scikit-learn
(`sklearn.datasets.fetch_olivetti_faces`) and derived from *The ORL Database of Faces*.

---

## Reproducing the numbers

Everything uses `random_state = 42` and `StratifiedKFold(5, shuffle=True,
random_state=42)`. `python train.py` rewrites `artifacts/metrics.json`, which is the
source for the table above.

One caveat worth stating in a report: with 8 training images per person, this dataset
is small enough that the exact accuracy moves by a point or two between runs and
splits. The honest claim is "around 96–97%, with SVM and Logistic Regression
indistinguishable", not "SVM wins by 0.5 points".
