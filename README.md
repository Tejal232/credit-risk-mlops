# Credit Risk MLOps

End-to-end default-scoring pipeline with DVC-versioned data, MLflow experiment tracking and model registry, CI/CD, nginx-weighted canary deployment, PSI drift monitoring, and a demonstrated one-command rollback.

## Problem statement, target user, business impact

Small lenders and credit unions operate scoring models that were trained once and quietly rot: application distributions shift, the model degrades, and nobody notices until loss rates spike. When a bad model ships, there is usually no disciplined way to undo it. This project builds the system that prevents both failure modes: every dataset state is versioned, every model is tracked and gated through a registry, production runs as a canary rollout with live drift and calibration monitoring, and rollback to the last known-good model is one command with an audited trail.

Target user: an ML platform engineer or risk analytics team at a non-bank lender (10-200 applications/day) that cannot afford managed MLOps platforms. Business impact: bounded blast radius for bad deploys (canary traffic caps exposure), earlier detection of population drift (PSI alerts before loss rates move), and fast, auditable recovery (rollback + registry history satisfy model-risk-management expectations similar to SR 11-7 documentation).

## Why this is L4-level

Senior work is not training a better model; it is owning the system boundary. This project demonstrates: (1) production release engineering — registry gates, canary routing, automated rollback with state persistence, not just a `/predict` endpoint; (2) risk-domain judgment — calibration and PSI and approval-rate parity as first-class gates because AUC alone is unsafe for credit decisions; (3) honest cost constraints — everything runs on Free Tier or local Docker with an explicit upgrade path; (4) measurable operational proof — the headline deliverable is a recorded drift simulation and rollback drill with artifacts (logs, registry history, alert timeline), which is verifiable by anyone reading the repo.

## Datasets

| Dataset | Source | Role |
|---|---|---|
| Lending Club loan data (2007-2020 accepted/rejected) | https://www.kaggle.com/datasets/wordsforthewise/lending-club (original lendingclub.com bulk downloads were discontinued in late 2020) | Primary training set: 2.9M+ rows, 140+ columns, rich vintage structure for drift by origination quarter |
| Home Credit Default Risk | https://www.kaggle.com/c/home-credit-default-risk | Relational tables (bureau, previous applications, POS) for feature-store aggregation practice |
| Statlog German Credit | https://archive.ics.uci.edu/ml/datasets/Statlog+(German+Credit+Data) (mirror: https://www.kaggle.com/datasets/uciml/german-credit) | Small, clean eval set; fairness/parity checks (750 rows, 20 attributes, 30% target rate) |
| Give Me Some Credit | https://www.kaggle.com/c/GiveMeSomeCredit | 10 features, 150k rows; fast CI smoke dataset |
| Fannie Mae Single-Family Loan Performance | https://capitalmarkets.fanniemae.com/credit-risk-transfer/fannie-mae-single-family-loan-performance-data | Optional (stretch): longitudinal monthly performance for vintage-level drift ground truth |

Training on Lending Club vintages 2012-2017, evaluating on 2018-2020 (chronological split). Home Credit/Give Me Some Credit used for CI fixtures and quick experiments; German Credit for fairness analysis. Kaggle downloads require a free account and CLI; all raw data lives under `data/raw/`, tracked by DVC, never committed to git.

## Labeling plan

- Lending Club: `default = 1` if `loan_status in {Charged Off, Default, Late (31-120 days)}` at observation cutoff; `0` if `Fully Paid`. Exclude `Current` loans (no terminal outcome) — this is the classic survival trap; document exclusion counts. Rejects have no outcome label (label leakage/selection bias), so the model scores funded loans only; approval-rate parity is computed on the scoring population, not labeled outcomes.
- Home Credit: `TARGET` column (default within 90 days in first year) is provided.
- German Credit: `good/bad` credit risk labels, provided.
- Drift labels: none needed — drift is on inputs (PSI), so the simulation injects shifted scoring windows rather than relabeling.
- All label logic lives in `src/creditrisk/ingest.py` with unit tests; labels are versioned with the dataset snapshots in DVC so any experiment is reproducible to the exact label definition.

## System architecture

```mermaid
flowchart LR
  subgraph Local["Local Docker (docker-compose)"]
    PG[(Postgres<br/>feature store)]
    ML[(MLflow server<br/>tracking + registry)]
    NGINX[nginx<br/>weighted router]
    A[API v-prod<br/>FastAPI]
    B[API v-canary<br/>FastAPI]
    DASH[drift monitor job<br/>PSI + ECE + parity]
  end
  RAW[data/raw csv] --> INGEST[ingest + label]
  INGEST --> DVC[(DVC remote<br/>S3 <= 5GB free)]
  DVC --> FS[feature_store]
  FS --> PG
  PG --> TRAIN[train: LR baseline,<br/>LightGBM, PyTorch MLP]
  TRAIN -->|log params/metrics/artifacts| ML
  ML -->|gate: AUC, PR-AUC, ECE,<br/>PSI vs reference| REG[registry stage<br/>None-gt Staging-gt Canary-gt Production]
  REG --> NGINX
  NGINX --> A
  NGINX --> B
  SCORING[scored requests] --> DASH
  DASH -->|PSI > 0.25 alert| RB[rollback.py<br/>state machine]
  RB -->|revert weights + stage| ML
  CI[GitHub Actions] -->|lint, test, build| NGINX
```

Data flows left to right; the rollback edge (right to left) is the point of the project.

## Tech stack

Python 3.11, pandas, numpy, scikit-learn (LR baseline), LightGBM + PyTorch (models), MLflow 2.x (tracking + registry), DVC (data versioning), FastAPI + Pydantic (serving), nginx (weighted canary routing), Postgres (feature store, self-hosted in Docker), Docker Compose (whole local stack), GitHub Actions (CI/CD), pytest + ruff + mypy.

AWS, named with ceilings (verified 2026-12; note AWS restructured the Free Tier on 2025-07-15: accounts created after that date get a credit-based 6-month Free Plan - $100 sign-up credits plus up to $100 more earned, per https://aws.amazon.com/about-aws/whats-new/2025/07/aws-free-tier-credits-month-free-plan/ - while older accounts keep the per-service ceilings below; the usage here fits either model): **S3** 5 GB standard storage + 20k GET/2k PUT requests/month (legacy ceiling) as the DVC and MLflow artifact remote (sub-1 GB when restricted to scored features and compressed snapshots, well inside $100 of credits otherwise); **EC2** 750 h/month `t3.micro` used only during demo windows (stopped otherwise; the compose stack runs locally); **Lambda** 1M requests + 400k GB-s/month, reserved for an optional scheduled drift-check function. Exceeds free tier locally by design: **MLflow server** and **Postgres** are Docker containers, not managed services (upgrade path: ECS Fargate + RDS db.t3.micro 750 h, or SageMaker MLflow alternatives when concurrency demands it). Nothing always-on accrues cost.

## Models, baselines, and rationale for each

1. **Logistic regression baseline (required)**: WoE-coded numerics + one-hot categoricals, L2-regularized, sklearn. It is the industry-standard interpretable reference; any complex model must beat it on PR-AUC *and* calibration or it does not ship. Also produces coefficient-level direction checks that catch sign flips — a cheap production sanity signal.
2. **LightGBM**: gradient boosting is the empirical winner on tabular credit data at this scale; handles missingness natively (Home Credit is sparse); fast enough for CPU-only Free Tier.
3. **PyTorch MLP (2-3 hidden layers, BCE)**: demonstrates deep-tabular capability and doubles as the deployment artifact for a torch-serving demo on CPU. Expected roughly on par with LightGBM on this data; the rationale is stack coverage and an embedding-based path for high-cardinality features, not a claim of superiority.
4. **Majority-class / random rate** reported as floor metrics for context.

**Why AUC alone is insufficient for credit**: default rates are 3-11%, so a model can have fine ROC-AUC while ranking poorly at the operating point that matters (PR-AUC at the approval cutoff). More critically, downstream consumers use the *probability* — pricing, provisioning (expected loss), and capital rules need calibrated scores; a well-ranked but miscalibrated model misprices loans systematically. Finally, AUC is blind to which demographic slices get approved: two models with identical AUC can approve very different populations. Hence ECE/Brier, PSI, and approval-rate parity are gates, not afterthoughts.

## Evaluation metrics, error analysis, success targets

All numbers below are TARGETS, not results. Discrimination: ROC-AUC target >= 0.78 on held-out 2018-2020 Lending Club (baseline LR expected ~0.70-0.74 range historically; lift target +0.03), PR-AUC >= 0.45, KS >= 0.42, Gini reported. Calibration: ECE (15 bins) target <= 0.05, Brier <= 0.08 on the default-rate scale, calibration curve logged to MLflow; gates fail on ECE regression > 0.02 vs production. Population stability: PSI per feature, alert target at 0.25, investigate at 0.1 (standard heuristics). Fairness: approval-rate parity ratio (min/max slice rate) target >= 0.80 referencing the four-fifths heuristic, sliced by gender and age band on German Credit; error analysis via confusion-matrix slicing by vintage quarter, loan grade, and term, plus score-distribution histograms before/after cutoff. Error analysis deliverable: one notebook showing where LightGBM beats LR and where it is miscalibrated in the top decile.

## Deployment design

Serving: FastAPI behind nginx with two upstream pools (`prod`, `canary`); weights are set in a JSON file that `rollback.py` rewrites atomically. Canary ramp: 5% for the first window, gate on error rate and score-distribution PSI, then 25%, then 100% via `make promote`. Latency target p95 < 150 ms (LightGBM predict is sub-ms; budget is Pydantic validation + feature fetch). Scaling: single process is fine at portfolio scale; upgrade path is uvicorn workers, then ECS service with ALB. Cost: local Docker free; AWS demo on t3.micro within 750 h. Monitoring: `drift.py` job computes PSI vs training reference, ECE on matured labels, and parity slice rates; writes alerts to `logs/alerts.jsonl` and flips a metric endpoint that `serve.py` exposes at `/metrics`. Rollback: `make rollback` restores the previous production model from the MLflow registry, rewrites nginx weights to 100/0, and appends an audited state-transition record; drill target end-to-end < 60 s.

## Risks, failure modes, mitigations

- Selection bias: funded loans only; label excludes `Current`; document that the model scores applicants conditional on prior approval rules. Mitigation: report limitations, never claim reject inference.
- Leakage: Lending Club fields like `recoveries`, `collection_recovery_fee`, `last_pymnt_d` postdate default — hard denylist in `ingest.py` with tests.
- Free Tier overrun: everything long-running is local Docker; AWS touched only for S3 artifacts and demo-window EC2; stop-instances note in Makefile.
- Kaggle ToS / redistribution: raw data never committed; DVC stores hashes, users fetch with their own credentials.
- Canary masks slow drift: monitoring window extends past ramp completion (a rollback trigger stays armed for 7 days).
- MLflow registry races on single-node: stage transitions guarded in `registry.py` (validated transitions, file-locked state).

## Week-by-week plan

**Week 1 - Data foundation.** Download Lending Club subset + Give Me Some Credit; implement `ingest.py` (labeling, denylist, chronological split); DVC init + remote; feature-store tables in Postgres container; EDA notebook; LR baseline tracked in MLflow. Exit: two DVC-versioned dataset states, baseline run in tracking UI.
**Week 2 - Models + evaluation.** LightGBM + PyTorch MLP; tuning (targeted, capped compute); full eval suite (`evaluation-plan.md`): calibration, PSI, parity; error-analysis notebook. Exit: model comparison table with all gates as checks, not decoration.
**Week 3 - Registry, serving, CI/CD.** Registry gates (`registry.py`), stage promotion tests; FastAPI serving contract; nginx canary routing; GitHub Actions lint+test+image-build. Exit: compose stack serving traffic split 100/0 locally.
**Week 4 - Drift + the two proofs.** Drift monitor job; simulate drift by replaying a shifted scoring window (e.g., 2020 Q1 distribution) against the reference; trigger alert; run rollback drill; record terminal capture + artifacts. Exit: `docs/` contains the drift/rollback writeups with real logs.
**Week 5 - AWS window + polish.** Push artifacts to S3; deploy compose to t3.micro for one demo session (stopped after); README screenshots; blog-style case study; stretch items only if all proofs land. Exit: repo reads as a system, not a model.

## Repository layout

```
credit-risk-mlops/
  README.md
  docs/               architecture.md, evaluation-plan.md
  data/               raw/ processed/ (git+DVC ignored)
  src/creditrisk/     ingest.py feature_store.py versioning.py train.py
                      registry.py serve.py canary.py drift.py rollback.py
  tests/              behavior-named pytest files
  notebooks/          eda.ipynb error-analysis.ipynb
  .github/workflows/  ci.yml
  Dockerfile docker-compose.yml Makefile pyproject.toml requirements.txt
```

## Resume bullets

- Designed a credit-default MLOps pipeline (DVC + MLflow registry + GitHub Actions + Docker) with gated canary deployment and one-command rollback; built drift monitoring on PSI, calibration error, and approval-rate parity with rollback trigger target < 60 s.
- Tracked 3 model families (logistic-regression baseline, LightGBM, PyTorch MLP) against TARGETS of AUC >= 0.78, ECE <= 0.05, PR-AUC >= 0.45 on a chronological 2012-2020 Lending Club split of 2.9M+ originated loans.

## Stretch goals

- Fannie Mae vintage ground-truth backtest of the drift detector (does detected PSI predict realized default-rate shift).
- Shadow scoring: canary logs predictions without serving decisions; compare score distributions pre-ramp.
- Optimal threshold selection maximizing expected profit given LGD assumptions, exposed as a config artifact in the registry.
- OpenML/Colab mirror so recruiters can run the notebook path without local Docker.
