# Architecture

Companion to `README.md`. This document describes component responsibilities, data contracts,
and the deploy/rollback control loop. All performance numbers referenced are TARGETS defined in
`evaluation-plan.md`.

## Components

### 1. Ingest (`src/creditrisk/ingest.py`)
- Loads raw CSVs from `data/raw/` (Lending Club, Give Me Some Credit, Home Credit, German Credit).
- Applies the label function (`loan_status -> default`), the post-outcome column denylist
  (leakage guard), and the chronological train/valid/test split.
- Output contract: `DataFrame` with stable column order + a `SplitBounds` (date
  bounds per split). Everything downstream depends on this contract being deterministic.

### 2. Data versioning (`src/creditrisk/versioning.py`)
- DVC tracks `data/raw` and `data/processed`. A dataset state = (git commit, dvc lock).
- Remote: S3 bucket (within the 5 GB S3 standard free-tier ceiling; sub-1 GB once restricted to
  needed columns). Local path remote (`.dvc/data_store`) is the $0 fallback for offline work.
- Every MLflow run records the DVC `rev` as a param, so run -> exact bytes is a one-hop query.

### 3. Feature store (`src/creditrisk/feature_store.py`)
- Self-hosted Postgres in Docker (container `feature-db`), schema `credit_features`.
- Tables: `applications` (point-in-time applicant snapshot), `features_v1` (model-ready wide
  table), `labels` (matured outcomes, appended when loans reach terminal status).
- Point-in-time correctness: features are joined with `as_of <= application_date`; the test suite
  pins this behavior so a refactor cannot silently leak future aggregates.

### 4. Training (`src/creditrisk/train.py`)
- Three trainers behind one interface: `logistic_regression` (sklearn, WoE baseline),
  `lightgbm`, `mlp` (PyTorch, CPU). Each logs params, metrics, and the model artifact to MLflow.
- The MLflow run must carry: dvc_rev, feature_list_hash, label_definition_version, all gate
  metrics (AUC, PR-AUC, ECE, PSI-max, parity ratio). A run missing gate metrics cannot be
  registered (enforced in `registry.py`, not by convention).

### 5. Registry and gates (`src/creditrisk/registry.py`)
- MLflow Model Registry with stages: `None -> Staging -> Canary -> Production`.
- Transition guard rejects any edge whose gate metrics fail thresholds or are absent, and
  refuses `Canary -> Production` unless a canary window was actually observed (`canary.py`
  writes the observation record).

### 6. Serving and canary routing (`serve.py`, `canary.py`, nginx)
- `serve.py`: FastAPI. `POST /predict` (Pydantic-validated features -> score + decision at
  configured cutoff), `GET /health`, `GET /metrics` (drift gauges). Each response carries
  `model_alias` and `model_version` for audit.
- nginx weights file `deploy/nginx/weights.json` is the single source of truth for traffic split.
  `canary.py` owns ramp transitions (5 -> 25 -> 100 percent) and validates weight invariants
  (sum to 100, non-negative, never > cap before first gate pass).

### 7. Drift monitoring (`src/creditrisk/drift.py`)
- Reference distribution frozen at training time (quantile sketches per feature, stored as an
  MLflow artifact). Nightly/replay job computes per-feature PSI, score PSI, ECE on matured
  labels, and approval-rate parity slices.
- Alert levels: PSI in [0.10, 0.25) -> warn (investigate); PSI >= 0.25 -> critical (arms rollback
  trigger). Emits JSONL to `logs/alerts.jsonl` and updates Prometheus-style gauges at `/metrics`.

### 8. Rollback (`src/creditrisk/rollback.py`)
- State file `deploy/state.json`: current production version, previous production version,
  stage history with timestamps.
- `make rollback`: (a) rewrite nginx weights to 100/0 atomically and reload, (b) revert registry
  stage of the failed version to `Retired`, (c) realias previous version to Production,
  (d) append an audit record. Target end-to-end < 60 s (TARGET).
- Design rule: rollback never depends on the unhealthy canary being reachable.

## Control loop

```
train -> gate -> Staging -> canary(5%) -> observe -> canary(25%) -> observe -> Production(100%)
                                     |                                  |
                                 alert/fail ------------------------> rollback(previous)
```

## Local vs AWS

| Concern | Local (default) | AWS (Free Tier) | Upgrade path |
|---|---|---|---|
| Feature store | Postgres in Docker | none | RDS db.t3.micro (750 h/mo) |
| Tracking/registry | MLflow in Docker | none | ECS task or managed MLflow |
| Artifacts, DVC remote | MinIO optional | S3 (5 GB, 20k GET / 2k PUT) | keep S3 |
| Serving + nginx | Docker Compose | EC2 t3.micro demo windows only (750 h/mo; stop when done) | ECS Fargate + ALB |
| Images | local build | ECR (0.5 GB storage + 0.5 GB/mo transfer) | keep ECR |
| CI/CD | n/a | GitHub Actions free Linux minutes | self-hosted runner if needed |

Nothing AWS-side runs always-on. The compose stack is the system of record; AWS is the demo
surface plus durable artifact storage.

Free-tier ceilings above are the legacy per-service allowances for accounts created before
2025-07-15. Newer accounts receive the credit-based Free Plan ($100 sign-up credits, up to $100
more earned, 6-month window). Total projected usage here (a few GB-months of S3, a handful of
t3.micro hours per week) fits comfortably under either model; the Makefile includes
`aws-stop-demo` so nothing idles.
