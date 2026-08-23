# Cats vs Dogs MLOps Pipeline

End-to-end MLOps pipeline for a binary image classifier (Cats vs Dogs) for a
pet adoption platform. Built for BITS Pilani MLOps (S1‑25_AIMLCZG523),
Assignment 2.

Repository: [github.com/ParagSG/Binary-image-classification](https://github.com/ParagSG/Binary-image-classification)
Demo recording: [Google Drive folder](https://drive.google.com/drive/folders/1Au4i4ZrXH2tPSDreHzxLquBDx5sS-34Z)

Dataset: [Dog and Cat Classification Dataset](https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset)
(Kaggle). `src/data/download_data.py` downloads it by default from Microsoft's original,
unauthenticated mirror of the same images (no Kaggle account/API key needed - see M1 below);
pass `--source kaggle` if you'd rather use the Kaggle API with your own credentials.

## Project layout

```
.
├── src/
│   ├── data/
│   │   ├── download_data.py   # dataset download: Microsoft mirror by default, Kaggle API optional (M1.1)
│   │   └── preprocess.py      # resize/augment/split (M1.1, M1.2)
│   └── models/
│       ├── model.py           # SimpleCNN architecture (M1.2)
│       ├── train.py           # training loop + MLflow logging (M1.2, M1.3)
│       └── predict.py         # load_model / preprocess_image_bytes / predict (M2.1, M3.1)
├── app/
│   ├── main.py                 # FastAPI service: /health, /predict, /metrics (M2.1, M5.1)
│   └── schemas.py
├── tests/                      # pytest unit + API tests (M3.1)
├── scripts/
│   ├── gen_sample_image.py
│   ├── smoke_test.sh            # post-deploy smoke test (M4.3)
│   └── track_performance.py     # post-deployment tracking (M5.2)
├── monitoring/
│   └── prometheus.yml           # example scrape config (M5.1)
├── .github/workflows/
│   ├── ci.yml                   # test + build + push to GHCR (M3.2, M3.3)
│   └── cd.yml                   # kind cluster + deploy + smoke test (M4.1, M4.2, M4.3)
├── k8s/
│   ├── kind-config.yaml          # local Kubernetes cluster config (M4.1)
│   ├── deployment.yaml           # Deployment manifest (M4.1)
│   └── service.yaml              # Service (NodePort) manifest (M4.1)
├── Dockerfile                   # M2.3
├── docker-compose.yml           # lightweight local alternative to k8s/
├── dvc.yaml                     # DVC pipeline: preprocess -> train (M1.1)
├── requirements.txt              # pinned runtime deps (M2.2)
└── requirements-dev.txt          # + mlflow, pytest, dvc, kaggle, etc.
```

## M1 — Model Development & Experiment Tracking

**1. Data & code versioning**

```bash
git init                                   # source/code versioning
pip install -r requirements-dev.txt
python -m src.data.download_data --dest data/raw       # Microsoft mirror by default, no credentials needed
# python -m src.data.download_data --dest data/raw --source kaggle   # alternative: needs ~/.kaggle/kaggle.json
python -m src.data.preprocess --raw-dir data/raw --processed-dir data/processed

dvc init
dvc remote add -d localremote ../dvc-storage           # or point at S3/GCS/Azure if available

# data/raw and data/processed start with a git-tracked .gitkeep placeholder each
# (so the empty folders exist on a fresh clone) - DVC can't manage a path git
# already tracks, so stop tracking those placeholders first:
git rm -r --cached data/raw data/processed
git commit -m "Stop tracking data/raw and data/processed in git so DVC can manage them"

dvc add data/raw
# data/processed is already declared as the `preprocess` stage's output in
# dvc.yaml, so snapshot it via the pipeline rather than a second `dvc add`:
dvc commit preprocess -f

git add data/raw.dvc dvc.lock .dvc .gitignore
git commit -m "Track raw and processed data with DVC"
```

`dvc repro` re-runs the full `preprocess -> train` pipeline defined in `dvc.yaml` from
scratch whenever code or data change; `dvc commit <stage> -f` instead snapshots a stage's
current output without re-running it, useful when the output already exists on disk.

> **Note on Python versions:** the pinned versions in `requirements-dev.txt` (mlflow,
> scikit-learn, kaggle, dvc) target Python 3.10/3.11. On a newer interpreter (e.g. 3.13)
> some of those exact pins won't have prebuilt wheels yet - install them unpinned instead
> (`pip install mlflow scikit-learn dvc kaggle`) for local dev; this doesn't affect the
> Docker image, which always uses Python 3.11 and the exact pins in `requirements.txt`.

**2. Model building** — `src/models/model.py` defines `SimpleCNN`, a 4-block conv net for
224x224x3 RGB input. Weights are saved as `models/model.pt` (`state_dict`, PyTorch's
standard serialization format).

**3. Experiment tracking (MLflow)**

```bash
mlflow ui --backend-store-uri ./mlruns     # view at http://localhost:5000
python -m src.models.train --data-dir data/processed --epochs 10
```

Each run logs params (epochs, batch size, lr, architecture), per-epoch train/val loss +
accuracy, final test accuracy, a confusion matrix image, a loss-curve image, and the model
itself (both via `mlflow.pytorch.log_model` and as a plain `model.pt`).

> **Known issue:** very new `mlflow` releases (3.x) have started deprecating the plain
> filesystem tracking backend (`./mlruns`) in favor of a database backend, and in testing
> this occasionally left an experiment's `meta.yaml`/`metrics` files unwritten even though
> the run's artifacts were saved correctly - so `mlflow ui` may show an empty experiment
> list despite real tracked data existing. If that happens, the run's actual artifacts
> (confusion matrix, loss curve, model) are still viewable directly under
> `mlruns/<experiment_id>/<run_id>/artifacts/`. Pinning `mlflow==2.14.1` (as in
> `requirements-dev.txt`) avoids this; it only surfaces if you install `mlflow` unpinned.

## M2 — Model Packaging & Containerization

```bash
uvicorn app.main:app --reload              # run locally
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -F "file=@data/processed/test/cat/100.jpg"

docker build -t catsdogs-inference:local .
docker run -p 8000:8000 catsdogs-inference:local
```

`/health` reports service + model-load status; `/predict` accepts a JPEG/PNG upload (5 MB
cap) and returns `{"label": "cat"|"dog", "probabilities": {"cat": 0.x, "dog": 0.y}}`. Two
extra endpoints beyond the required minimum: `/metrics` (Prometheus, see M5) and `/version`
(returns `{"version": "..."}`, handy for confirming a new deploy picked up a code change).
Runtime deps are pinned in `requirements.txt`; the Dockerfile installs the CPU-only PyTorch
wheel to keep the image small and runs as a non-root user.

## M3 — CI Pipeline

`pytest` covers data pre-processing functions (`resize_image`/`preprocess_image`/
`split_and_save` in `tests/test_preprocess.py`, 9 tests) and model utility/inference
functions (`load_model`, `preprocess_image_bytes`, `predict` in `tests/test_model_utils.py`,
7 tests), plus end-to-end API tests in `tests/test_api.py` (6 tests) - 22 total.

```bash
pytest -v
```

`.github/workflows/ci.yml` runs on every push/PR: checkout → install deps → `pytest` →
build the Docker image → (main branch only) push to
`ghcr.io/paragsg/binary-image-classification` (the registry name is lowercased
automatically in the workflow, since GHCR/Docker rejects uppercase repository names even
though GitHub usernames/repo names aren't guaranteed to be lowercase).

## M4 — CD Pipeline & Deployment

Deployment target: **local Kubernetes cluster via [kind](https://kind.sigs.k8s.io/)**
(`k8s/deployment.yaml` + `k8s/service.yaml`). `docker-compose.yml` is kept as a lighter
alternative for a quick sanity check, but the graded/CD-driven target is kind.

`.github/workflows/cd.yml` triggers after a successful CI run on `main`: pulls the image
just pushed to GHCR, spins up a kind cluster (`k8s/kind-config.yaml`, which maps NodePort
30080 to `localhost:8000`), loads the pulled image into the cluster (`kind load
docker-image`, so no registry pull secret is needed), applies the Deployment + Service,
points the Deployment at the exact image tag via `kubectl set image`, waits for the rollout,
then runs `scripts/smoke_test.sh` against `/health` and `/predict`. The job fails (blocking
the pipeline) if the rollout or either smoke check fails.

**Run it locally** (you have Docker installed - install `kind` and `kubectl` first: `brew
install kind kubectl` on macOS, or see kind's install docs for Windows/Linux):

```bash
docker build -t catsdogs-inference:local .

kind create cluster --name catsdogs --config k8s/kind-config.yaml
kind load docker-image catsdogs-inference:local --name catsdogs

kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml
kubectl set image deployment/catsdogs-inference catsdogs-inference=catsdogs-inference:local
kubectl rollout status deployment/catsdogs-inference

curl http://localhost:8000/health
./scripts/smoke_test.sh http://localhost:8000

# cleanup
kind delete cluster --name catsdogs
```

## M5 — Monitoring, Logs & Performance Tracking

- **Logging**: `app/main.py`'s middleware logs method/path/status/latency/correlation-id
  for every request (no image bytes, no PII) to stdout.
- **Metrics**: `prometheus_client` counters (`inference_requests_total`) and histograms
  (`inference_request_latency_seconds`) exposed at `/metrics`; `monitoring/prometheus.yml`
  is an example scrape config.
- **Post-deployment performance tracking**:

  ```bash
  # synthetic batch (pipeline smoke-check only, not a real accuracy signal)
  python -m scripts.track_performance --host http://localhost:8000

  # small real batch against held-out labeled images (default: 50 samples)
  python -m scripts.track_performance --data-dir data/processed/test --host http://localhost:8000
  ```

  Results are appended to `monitoring/performance_log.csv` for trend tracking.

## Security notes

This is a local-only academic deployment (runs on a developer machine / CI runner), so no
authentication is applied to the API — see the `# SECURITY-DEVIATION` comment in
`app/main.py`. Input validation (content-type allow-list, 5 MB size cap, image decode
verification), generic error responses (no stack traces to callers), non-root Docker user,
and pinned dependency versions are all applied regardless. Never commit `kaggle.json`,
`.env`, or `*.pt`/`*.pkl` model weights containing anything beyond this public dataset's
training run — see `.gitignore`.

## Deliverables checklist

- [x] Source code, DVC/CI/CD/Docker/deployment configs pushed to
      [GitHub](https://github.com/ParagSG/Binary-image-classification); trained
      `models/model.pt` (78.22% test accuracy) kept out of git, shipped separately in the
      submission zip
- [x] CI and CD both verified passing end-to-end on GitHub Actions (build/test/push, then
      kind deploy + smoke test)
- [ ] Screen recording: code change → CI (test/build/push) → CD (pull/deploy) →
      smoke test → live `/predict` call - to be uploaded to the
      [Google Drive folder](https://drive.google.com/drive/folders/1Au4i4ZrXH2tPSDreHzxLquBDx5sS-34Z)
      linked at the top of this README
- [x] Final zip assembled for submission (source + configs + `models/model.pt`)
