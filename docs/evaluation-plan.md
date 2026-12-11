# Evaluation Plan

Every threshold in this document is a **TARGET** or a **gate**, never an achieved result.
Gates are enforced in code (`src/creditrisk/registry.py`) at Staging->Canary and
Canary->Production transitions; a metric that exists only in a notebook is not a gate.

## 1. Protocol

- Split: chronological. Train = originations 2012-2017, Valid = 2016-2017 (early-stopping /
  threshold tuning only), Test = 2018-2020 Q3. No random splits: time-based evaluation is the
  only honest proxy for deploy-on-future-data.
- Population: funded loans with terminal status (`Fully Paid`, `Charged Off`, `Default`,
  `Late (31-120 days)`). `Current`/`In Grace Period` excluded (outcome unknown). Record
  exclusion counts per vintage as a data-quality metric.
- Seed control: fixed seeds for LightGBM and PyTorch; report single-run numbers, not best-of-N,
  for gate metrics (best-of-N is a selection bias).

## 2. Metrics and gates

| Metric | Definition | Gate target (TARGET) | Why it gates credit |
|---|---|---|---|
| ROC-AUC | ranking over all thresholds | >= 0.78 test; must beat LR baseline by >= 0.01 | coarse discrimination |
| PR-AUC (average precision) | precision-recall area | >= 0.45 | class imbalance: the operating point lives in the low-recall/high-precision region |
| KS statistic | max(TPR - FPR) | >= 0.42 | standard risk-team separation summary |
| ECE | expected calibration error, 15 equal-width bins | <= 0.05; regression > 0.02 vs current Production blocks promotion | pricing and expected-loss use the probability, not the rank |
| Brier score | MSE on probabilities | <= 0.08 | calibration + sharpness combined |
| PSI (per feature, score) | population stability index vs frozen reference | warn >= 0.10, critical >= 0.25 | drift detection; feeds rollback trigger |
| Approval-rate parity | rate(max slice)/rate(min slice) across gender and age bands on German Credit | ratio >= 0.80 (four-fifths heuristic reference) | identical AUC can hide discriminatory approval; parity is a ship gate, not a report |
| p95 latency | `/predict` under locust replay | <= 150 ms local, <= 300 ms t3.micro | underwriting UX budget |
| Error rate delta canary | 5xx + validation rejects, canary vs prod | canary <= prod + 0.5 pp | canary gate before ramp |
| Score PSI canary | score distribution, canary vs its own training reference | < 0.25 during window | the model that drifted away from its training population should not capture 100% of traffic |

## 3. Baselines

Reported for every experiment: random classifier (PR-AUC = base rate), majority-class,
WoE logistic regression. A candidate model must clear the LR baseline on PR-AUC *and* not
regress ECE to be registrable. Rationale in README: AUC alone is insufficient for credit
because (a) it ignores the operating point, (b) it is invariant to calibration while pricing is
not, (c) it says nothing about which slices are approved.

## 4. Error analysis checklist

- Confusion matrix at the chosen cutoff, sliced by vintage quarter, loan grade, term,
  and purpose; look for grades where the model flips against LR.
- Calibration curve by decile; top-decile and bottom-decile deviation called out explicitly
  (overconfidence near the cutoff is the expensive failure).
- Score histograms: train vs valid vs test vs canary window (the figure that makes the drift
  simulation legible).
- Feature importance (LightGBM gain) vs WoE sign check: a feature whose direction disagrees with
  domain expectations is investigated before promotion.
- Worst-fold review: 2020 loans (pandemic-adjacent economics) evaluated separately; report
  separately from the pooled test metric, do not silently average them away.

## 5. Drift simulation design (headline proof)

1. Freeze reference = training score distribution + per-feature quantiles (artifact in MLflow).
2. Replay scoring window drawn from 2020 Q1 originations (distributionally shifted: unemployment
   spike, changed mix) against the Production model using
   `drift.py::simulate_drift_event` (CLI entry `python -m creditrisk.drift --replay 2020Q1`).
3. Expected outcome (TARGET): at least one critical PSI >= 0.25 within the first batch,
   alert written to `logs/alerts.jsonl`, rollback trigger armed.
4. Control condition: replay 2018 Q1 (in-distribution) and confirm no false critical alert;
   PSI stays below the warn band for most features. Both runs archived in `docs/` with logs.

## 6. Rollback drill design (headline proof)

- Preconditions: Production = version A, Canary = version B at 25%.
- Action: `make rollback` (simulated-B-bad from the drift event).
- Verified postconditions (tests assert each): nginx weights 100/0 within 5 s; registry stage of
  B = `Retired`, A still `Production`; `deploy/state.json` contains an appended audit record with
  timestamp, actor, from/to stages; canary endpoint no longer receives router traffic.
- Timing: trigger-to-full-revert measured, TARGET < 60 s; the measurement method (state-file
  timestamps) is committed, the number is a target until the drill is recorded in week 4.

## 7. Statistical caveats

- Confidence intervals: Wilson intervals on slice approval rates (German Credit slices are ~50
  rows; a parity ratio on two noisy slices is directional, not decisive - stated in README).
- PSI thresholds 0.1/0.25 are community rules of thumb, encoded as configurable constants, not
  universal laws.
