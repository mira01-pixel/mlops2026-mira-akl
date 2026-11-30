# Rental pricing: MLOps final project

Suggests a nightly price (in credits) for a new rental listing. The system goes from raw, dirty data to a served model: cleaning, features, training with MLflow, a champion / challenger promotion gate, batch scoring, an online API, and prediction logging to Postgres.

## Project structure

```
src/rental_pricing/      the package: one class per pipeline stage
  base.py                Stage: the shared interface (every stage has run())
  preprocess.py          Preprocessor: fixes spellings, impossible values, dates, duplicates
  features.py            FeatureBuilder: baths, distances to landmarks, amenities, review gaps
  train.py               Trainer: two model families (ridge, hgb), logged and registered in MLflow
  split.py               HoldoutSplitter: holdout = half of the listings that are new in drop 2
  promote.py             Promoter: moves champion to the challenger only if its MAE is lower
  batch.py               BatchScorer: scores a whole raw CSV
  service.py             PricingService: FastAPI app, one listing at a time
  model_loader.py        loads a model from the registry or a folder, with name / version / alias
  prediction_log.py      PredictionLogger: writes to the predictions table of the monitoring db
scripts/                 one CLI script per job, they only parse arguments and call the classes
notebooks/               exploration and tests of each stage before writing the classes
tests/data/              a 50 row sample used by CI
Dockerfile               Python 3.11 image, dependencies installed with uv
compose.yaml             db, adminer, mlflow, api, and one service per job
.github/workflows/       CI on every pull request, CD on every merge to main
listing.json             an example listing for the API
```

Data is not committed. Put it here:

```
data/drop-1/listings.csv
data/drop-2/listings.csv
data/landmarks.csv
```

## The metric

Graded metric: MAE in credits. I optimise it directly: the champion is a `HistGradientBoostingRegressor` with `loss="absolute_error"`, which minimises MAE during training.

Why: prices are skewed (median about 92, a few listings above 2000). A squared error loss would chase those expensive outliers. Absolute error is robust to them and matches exactly how the model is graded. The second family, Ridge, is trained on log(price) for the same reason.

Results on the drop 2 holdout (new listings only): champion trained on drop 1 MAE 30.85, challenger trained on drop 2 MAE 30.13, so the challenger was promoted. Baseline (always predict the median) is about 44 on new listings.

## Running with Docker Compose

Start the stack:

```powershell
docker compose up -d
```

* MLflow: http://localhost:5001
* Adminer: http://localhost:8080 (PostgreSQL, server `db`, user `mlflow`, password `mlflow`)
* API: http://localhost:8000

Once, create the log database in Adminer: `CREATE DATABASE monitoring;`

Run the jobs:

```powershell
docker compose run --rm preprocess --input data/drop-1/listings.csv --output data/processed/drop-1.csv
docker compose run --rm features --input data/processed/drop-1.csv --output data/features/drop-1.csv
docker compose run --rm preprocess --input data/drop-2/listings.csv --output data/processed/drop-2.csv
docker compose run --rm features --input data/processed/drop-2.csv --output data/features/drop-2.csv
docker compose run --rm split --old data/features/drop-1.csv --new data/features/drop-2.csv --train-out data/features/drop-2-train.csv --holdout-out data/features/drop-2-holdout.csv
docker compose run --rm train --data data/features/drop-1.csv --model ridge
docker compose run --rm train --data data/features/drop-1.csv --model hgb --alias champion
docker compose run --rm train --data data/features/drop-2-train.csv --model hgb --alias challenger
docker compose run --rm promote --holdout data/features/drop-2-holdout.csv
```

Batch scoring (default model is `models:/rental-pricing@champion`):

```powershell
docker compose run --rm batch --input data/<file>.csv --output data/predictions/<file>.csv
docker compose run --rm batch --input data/<file>.csv --output data/predictions/<file>.csv --model-uri release/model
```

The service starts with the stack. If the champion changed, restart it with `docker compose restart api`. Test it:

```powershell
curl.exe -X POST http://localhost:8000/predict `
  -H "Content-Type: application/json" `
  -d '@listing.json'
```

## Running with uv (without Docker for the jobs)

The stack must still be running for MLflow and the log database.

```powershell
uv sync
$env:MLFLOW_TRACKING_URI = "http://localhost:5001"
uv run python scripts/preprocess.py --input data/drop-1/listings.csv --output data/processed/drop-1.csv
uv run python scripts/features.py --input data/processed/drop-1.csv --output data/features/drop-1.csv
uv run python scripts/split.py --old data/features/drop-1.csv --new data/features/drop-2.csv --train-out data/features/drop-2-train.csv --holdout-out data/features/drop-2-holdout.csv
uv run python scripts/train.py --data data/features/drop-1.csv --model hgb --alias champion
uv run python scripts/promote.py --holdout data/features/drop-2-holdout.csv
uv run python scripts/batch_score.py --input data/<file>.csv --output data/predictions/<file>.csv
uv run python scripts/serve.py
```

Drop 2 goes through `preprocess.py` and `features.py` the same way as drop 1.

## Prediction logging

Batch scoring and the service add one row per prediction to the `predictions` table of the `monitoring` database, with `logged_at`, `inputs` (JSON), `prediction`, `model_name`, `model_version`, `model_alias`, `latency_ms`. For batch scoring, latency is the job time divided by the number of rows. With a local model folder, version and alias are NULL.

## Releasing the model

```powershell
Remove-Item release -Recurse -Force -ErrorAction SilentlyContinue
$env:MLFLOW_TRACKING_URI = "http://localhost:5001"
uv run mlflow artifacts download --artifact-uri "models:/rental-pricing@champion" --dst-path release/model
Compress-Archive release/model release/model.zip
```

Then publish a GitHub release tagged `model-v<champion version>` with `release/model.zip` attached.

## Git workflow

Branches are named `<type>/<description>`, every change goes through a pull request, and merged branches are kept. The default branch is `main` (same role as `master` in the brief).