"""Credit-risk MLOps pipeline package.

Module map (each file states its implementation contract):
- ingest: schema contracts, labeling, leakage denylist, chronological split.
- feature_store: Postgres-backed point-in-time feature tables.
- versioning: DVC wrappers and artifact checksums.
- train: three trainers (LR baseline, LightGBM, PyTorch MLP) logging to MLflow.
- registry: MLflow Model Registry stage transitions with metric gates.
- serve: FastAPI scoring API with a deterministic fallback scorer.
- canary: nginx weighted prod/canary routing control.
- drift: PSI/ECE/parity monitoring, alert emission, drift simulation.
- rollback: state-machine driven one-command revert.
"""

__all__ = [
    "ingest",
    "feature_store",
    "versioning",
    "train",
    "registry",
    "serve",
    "canary",
    "drift",
    "rollback",
]
__version__ = "0.1.0"
