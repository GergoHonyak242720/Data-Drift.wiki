# Evaluation Report: Monitoring and Retraining Strategy

**Project:** Credit Card Fraud Detection, Data Drift Analysis
**Students:** Levente Staub (243756), Gergő Honyák (242720), Máté Kovásznai (241960)

---

## 1. Problem Context

A fraud detection model trained on historical data will degrade over time as real-world transaction patterns change. This degradation can take several forms:

- **Covariate drift**: the input feature distributions shift (for example, a new payment processor changes how V1 is encoded).
- **Label drift**: the proportion of fraud changes (for example, a fraud wave increases the fraud rate from 0.17% to 2%).
- **Concept drift**: the relationship between features and fraud changes (for example, fraudsters adopt new techniques that look different in feature space).

A monitoring strategy must detect all three types and recommend the appropriate response, which ranges from "do nothing" to "retrain immediately."

---

## 2. Monitoring Architecture

Our monitoring system has two layers that run independently.

### Layer 1: Distribution Monitoring (no labels required)

This layer compares the feature distributions of incoming production data against the training reference. It can run in real time as new batches arrive, without waiting for fraud labels.

**Implementation:** `src/drift_monitor.py`

For each of the 29 monitored features (V1 to V28 plus Amount), the monitor computes:

- **KS Test** (Kolmogorov-Smirnov): measures the maximum pointwise distance between the reference and production CDFs. A p-value below 0.05 flags the feature as statistically drifted.
- **PSI** (Population Stability Index): bins the reference distribution and measures how production proportions have shifted across those bins. PSI is the industry-standard metric in banking and financial services.

Time is excluded from monitoring because it represents data collection order within the original 48-hour window and has no stable meaning across deployment windows.

### Layer 2: Performance Monitoring (requires labels)

This layer evaluates the frozen model on labeled production data. In practice, fraud labels arrive with a delay (days to weeks after a transaction), so this layer runs retrospectively.

**Implementation:** `src/retrain_trigger.py` (consumes `production_results.json`)

Metrics tracked:

- **AUC-ROC**: primary decision metric; measures the model's ability to rank fraud above legitimate transactions across all thresholds.
- **PR-AUC**: precision-recall area under curve; more sensitive than AUC-ROC under extreme class imbalance.
- **Precision**: of flagged transactions, what fraction are real fraud.
- **Recall**: of real fraud, what fraction did we catch.
- **F1**: shown for reference only; not used in decision logic because it conflates model quality with threshold calibration under changing fraud rates.

---

## 3. Thresholds

### Distribution Thresholds (Layer 1)

| Metric | Threshold | Interpretation |
|--------|-----------|----------------|
| PSI < 0.10 | Stable | No action required |
| PSI 0.10 to 0.20 | Warning | Investigate; feature may be drifting |
| PSI >= 0.20 | Critical | Feature distribution has shifted significantly |
| KS p-value < 0.05 | Flagged | Statistically significant distributional difference |

A feature is considered **actionable** only when it fails both tests: KS flagged (p < 0.05) AND PSI critical (>= 0.20). This two-key requirement reduces false alarms from either test alone.

### Performance Thresholds (Layer 2)

| Metric | Threshold | Interpretation |
|--------|-----------|----------------|
| AUC-ROC < 0.50 | Critical | Model has lost discriminative ability |
| AUC-ROC drop > 0.10 | Warning | Model ranking ability is degrading |
| PR-AUC drop > 0.20 | Warning | Precision-recall trade-off has worsened significantly |

### Why These Thresholds

- **PSI 0.10 / 0.20**: these are the standard thresholds used in banking model risk management and credit scoring practice (Siddiqi, 2006). They are well-established in the industry.
- **AUC-ROC 0.50**: a model below 0.50 has lost its ability to rank fraud above legitimate transactions. Its predictions provide no lift over random and should not be relied upon for downstream decisions.
- **Two-key requirement**: the KS test is sensitive to sample size and can flag features as "drifted" even when the shift is negligibly small. Requiring PSI confirmation ensures we only act on shifts large enough to matter.

---

## 4. Decision Logic: Retraining Triggers

The retraining decision follows a tiered escalation system. The tiers are evaluated in order; the first match determines the verdict.

### Tier 1, Critical: Loss of Discriminative Ability

**Condition:** AUC-ROC < 0.50
**Verdict:** Retrain immediately
**Action:** Full retrain on fresh labeled data. Investigate which features caused the collapse before retraining, as the root cause may be a data pipeline issue rather than a genuine distribution shift.
**Rationale:** A model with AUC below 0.5 has lost its ranking ability; its scores no longer separate fraud from legitimate transactions. Continuing to use such a model provides no value over random guessing and creates risk of silent misclassification.

### Tier 2, Critical: Distribution Collapse

**Condition:** At least one feature fails both KS (p < 0.05) and PSI (>= 0.20)
**Verdict:** Retrain required
**Action:** Full retrain. Investigate the root cause of the feature shift: is it a data pipeline change, a schema migration, or a genuine change in transaction patterns?
**Rationale:** A feature passing both thresholds means its distribution has shifted beyond the bounds the model was trained on. The model's learned decision boundaries for that feature are no longer valid.

### Tier 3, Warning: Performance Degradation

**Condition:** AUC-ROC drop > 0.10 (but AUC-ROC still >= 0.50), no features fail two-key test
**Verdict:** Monitor closely
**Action:** Investigate feature distributions. If the fraud rate has changed, recalibrate the classification threshold before considering a full retrain. This tier often indicates silent distributed drift: many features shifting a little rather than one shifting a lot.
**Rationale:** The model is degrading but not yet broken. A threshold recalibration may recover performance without retraining.

### Tier 4, Warning: Moderate Distribution Signals

**Condition:** At least 3 features at PSI warning level (0.10 to 0.20) OR more than 20 features KS-flagged
**Verdict:** Monitor closely
**Action:** Schedule a drift review. Monitor AUC trend over the next batches. No immediate action required.
**Rationale:** Multiple features showing moderate shifts may be early signs of a larger drift event. Monitoring the trend prevents surprise failures.

### Tier 5, Stable

**Condition:** None of the above triggered
**Verdict:** Model healthy
**Action:** Continue scheduled monitoring.

### Decision Flow Diagram

```mermaid
flowchart TD
    A[New production batch arrives] --> B[Layer 1: Run KS + PSI on all 29 features]
    B --> C{Any feature fails both KS + PSI?}
    C -- Yes --> D[TIER 2: CRITICAL - Retrain required]
    C -- No --> E[Layer 2: Evaluate AUC-ROC on batch]
    E --> F{AUC-ROC < 0.50?}
    F -- Yes --> G[TIER 1: CRITICAL - Retrain immediately]
    F -- No --> H{AUC drop > 0.10?}
    H -- Yes --> I[TIER 3: WARNING - Monitor closely]
    H -- No --> J{3+ PSI warnings or 20+ KS flags?}
    J -- Yes --> K[TIER 4: WARNING - Schedule review]
    J -- No --> L[TIER 5: STABLE - No action]
```

---

## 5. Automated Checks, Implementation

### `src/drift_monitor.py`

This module implements Layer 1. It can be run as a standalone CLI tool or imported into any Python application.

**CLI usage:**
```bash
python src/drift_monitor.py --batch data/drift_1.csv --artifacts notebooks/
```

**Programmatic usage:**
```python
from src.drift_monitor import run_drift_monitor

report = run_drift_monitor(
    batch_path="data/drift_1.csv",
    artifact_dir="notebooks/"
)

print(report["summary"]["n_actionable"])  # features failing two-key test
print(report["summary"]["actionable_features"])  # which features
```

**Output structure:**
```json
{
  "batch_path": "data/drift_1.csv",
  "n_features": 29,
  "fraud_rate": 0.193,
  "features": {
    "V1": {"psi": 2.0474, "psi_level": "critical", "ks_stat": 0.8123, "ks_pval": 0.0, "ks_drifted": true},
    "V2": {"psi": 0.0312, "psi_level": "stable", "ks_stat": 0.0245, "ks_pval": 0.312, "ks_drifted": false}
  },
  "summary": {
    "n_stable": 25,
    "n_warning": 2,
    "n_critical": 2,
    "n_ks_flagged": 8,
    "n_actionable": 1,
    "actionable_features": ["V1"]
  }
}
```

### `src/retrain_trigger.py`

This module implements the tiered decision logic. It consumes the output of `drift_monitor.py` and returns a structured verdict.

**CLI usage:**
```bash
python src/retrain_trigger.py --batch data/drift_1.csv --key drift_1 --artifacts notebooks/
```

**Programmatic usage:**
```python
from src.drift_monitor import run_drift_monitor
from src.retrain_trigger import evaluate_trigger

monitor_report = run_drift_monitor(batch_path, artifact_dir)
verdict = evaluate_trigger(monitor_report, batch_key="drift_1", artifact_dir="notebooks/")

print(verdict["status"])   # "critical" | "warning" | "stable"
print(verdict["title"])    # "RETRAIN REQUIRED"
print(verdict["action"])   # recommended next step
print(verdict["features"]) # actionable features
```

### Dashboard Integration

Both modules are integrated into the Streamlit dashboard (`dashboard/app.py`), which provides a visual interface for monitoring. The dashboard runs both modules on each batch selection and displays the verdict as a colour-coded card with actionable recommendations.

---

## 6. Validation Against Drift Batches

We validated the monitoring strategy against five production batches with known drift profiles:

| Batch | Drift Type | PSI Signal | AUC-ROC | Tier Triggered | Correct? |
|-------|-----------|------------|---------|----------------|----------|
| drift_1 | Localised covariate (V1 spike) | V1 PSI=2.05 | ~0.51 | Tier 1 + Tier 2 | Yes, both layers caught it |
| drift_2 | Feature shift (Amount collapse) | Amount PSI=2.73 | ~0.48 | Tier 1 + Tier 2 | Yes, both layers caught it |
| drift_3 | Label drift (3x fraud rate) | Low PSI | ~0.92 | Tier 4 or Stable | Yes, correctly did not trigger retrain |
| drift_4 | Silent distributed drift | No PSI critical, no actionable features | 0.4480 | Tier 1 (AUC < 0.50) | Layer 1 missed it; Layer 2 caught it |
| drift_5 | Label drift only (11.5x fraud) | Low PSI, 28 KS-flagged | ~0.91 | Tier 4 (Warning) | See note below |

### Key Lesson: drift_4

drift_4 is the most important validation case. No single feature exceeded the PSI critical threshold, and no features passed the two-key test, so Layer 1 produced zero actionable features. Yet the model's AUC-ROC dropped to 0.4480 (below 0.50), and Recall, Precision, and F1 all hit 0.0000. The model failed to flag any of the roughly 25 fraud cases in the batch.

It is worth noting that with a fraud rate of just 0.167%, the absolute number of missed frauds is small. The model still correctly processes the 99.83% of legitimate transactions. However, the AUC-ROC below 0.50 means the model's fraud ranking has broken down; its scores no longer meaningfully distinguish fraud from legitimate transactions. In a production system this would mean that threshold tuning or manual review prioritisation based on model scores would provide no lift over random selection.

This makes drift_4 the most instructive batch: the distribution monitoring dashboard shows no red flags, but the model's ranking ability has collapsed. It demonstrates that small coordinated shifts across many features can undermine the model without triggering any individual feature alarm, and that distribution monitoring alone is insufficient. Performance monitoring with labeled data is essential as a safety net.

### Note on drift_5

drift_5 triggers a Tier 4 warning because 28 out of 29 features are KS-flagged (exceeding the 20 threshold). This is a known limitation of the KS test: when the fraud rate changes dramatically (11.5x baseline), the overall feature distributions shift slightly even though the underlying fraud and legitimate patterns are individually stable. The KS test detects these small shifts as statistically significant due to the large sample size.

With AUC-ROC at 0.91, the model's ranking ability is intact. The correct response here is threshold recalibration, not retraining. The model knows which transactions are suspicious, but its default 0.5 threshold is miscalibrated for a 2% fraud rate. The PR-AUC drop (from ~0.87 to ~0.46) and recall drop (from ~0.85 to ~0.53) confirm this: the model is under-flagging fraud because the threshold was optimised for a 0.17% fraud environment.

This is arguably a false alarm from the monitoring system. A potential improvement would be to add a condition to Tier 4 that suppresses the warning when AUC-ROC remains above 0.85, since high AUC indicates the model itself is healthy and only the threshold needs adjustment.

In a production deployment where labels are delayed, drift_4-type failures represent a blind spot. Possible mitigations include:

- Monitoring the total count of KS-flagged features (drift_4 flags all 29) as an aggregate signal.
- Using prediction confidence distributions as a proxy for model health (if the model's output probabilities cluster differently than during training, something has changed).
- Reducing the label delay through expedited fraud review processes.

---

## 7. Retraining Strategy

When a retrain is triggered, the following process should be followed.

### When to Retrain

- **Tier 1 or Tier 2 verdict**: retrain is required.
- **Tier 3 verdict persists for 3 or more consecutive batches**: escalate to retrain.
- **Tier 3 with label drift only**: recalibrate the classification threshold first. If AUC-ROC remains stable after recalibration, no retrain is needed.

### How to Retrain

1. **Diagnose root cause**: before retraining, investigate whether the drift is caused by a data pipeline issue (for example, schema change or encoding error) or a genuine shift in transaction patterns. A pipeline fix may resolve the drift without retraining.
2. **Assemble training data**: combine the original training data with recent labeled production data. The exact mix depends on whether the drift is sudden (weight recent data heavily) or gradual (use a larger historical window).
3. **Retrain the full pipeline**: use the same architecture (XGBoost with SMOTE) with the same hyperparameters as the baseline. This ensures any performance change is attributable to the data, not the model configuration.
4. **Validate before deployment**: evaluate the retrained model on a held-out recent batch. Compare AUC-ROC, PR-AUC, and F1 against both the original baseline and the degraded model. The retrained model must exceed the degraded model on all metrics and be within 5% of the original baseline.
5. **Update reference distributions**: after deploying the retrained model, update the reference data (`X_train.npy`, `training_artifacts.json`) so that drift monitoring uses the new training distribution as the baseline.

### What Not to Do

- Do not retrain on label drift alone (drift_3, drift_5) if the model's ranking ability (AUC-ROC) is intact. Recalibrate the threshold instead.
- Do not retrain without investigating the root cause. Retraining on corrupted data (for example, a pipeline bug) will bake the corruption into the new model.
- Do not change the model architecture during a drift-triggered retrain. Architecture changes should be evaluated separately in an offline experiment.

---

## 8. Summary

The monitoring strategy combines two independent layers:

1. **Distribution monitoring** (real-time, no labels needed): catches localised and feature-level drift via PSI and KS two-key testing.
2. **Performance monitoring** (retrospective, labels required): catches silent distributed drift and loss of discriminative ability via AUC-ROC tracking.

Neither layer alone is sufficient. Distribution monitoring misses drift_4-type silent failures. Performance monitoring requires labels that arrive with delay. Together, they provide comprehensive coverage with clearly defined thresholds, automated checks, and actionable retraining triggers.