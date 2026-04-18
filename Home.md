<html>
<body>
<!--StartFragment--><html><head></head><body><h1>Evaluation Report — Monitoring &amp; Retraining Strategy</h1>
<p><strong>Project:</strong> Credit Card Fraud Detection — Data Drift Analysis<br>
<strong>Students:</strong> Levente Staub (243756) · Gergő Honyák (242720) · Máté Kovásznai (241960)</p>
<hr>
<h2>1. Problem Context</h2>
<p>A fraud detection model trained on historical data will degrade over time as real-world transaction patterns change. This degradation can take several forms:</p>
<ul>
<li><strong>Covariate drift</strong> — the input feature distributions shift (e.g., a new payment processor changes how V1 is encoded).</li>
<li><strong>Label drift</strong> — the proportion of fraud changes (e.g., a fraud wave increases the fraud rate from 0.17% to 2%).</li>
<li><strong>Concept drift</strong> — the relationship between features and fraud changes (e.g., fraudsters adopt new techniques that look different in feature space).</li>
</ul>
<p>A monitoring strategy must detect all three types and recommend the appropriate response — which ranges from "do nothing" to "retrain immediately."</p>
<hr>
<h2>2. Monitoring Architecture</h2>
<p>Our monitoring system has two layers that run independently:</p>
<h3>Layer 1: Distribution Monitoring (no labels required)</h3>
<p>This layer compares the feature distributions of incoming production data against the training reference. It can run in real time as new batches arrive, without waiting for fraud labels.</p>
<p><strong>Implementation:</strong> <code>src/drift_monitor.py</code></p>
<p>For each of the 29 monitored features (V1–V28 + Amount), the monitor computes:</p>
<ul>
<li><strong>KS Test</strong> (Kolmogorov-Smirnov) — measures the maximum pointwise distance between the reference and production CDFs. A p-value below 0.05 flags the feature as statistically drifted.</li>
<li><strong>PSI</strong> (Population Stability Index) — bins the reference distribution and measures how production proportions have shifted across those bins. PSI is the industry-standard metric in banking and financial services.</li>
</ul>
<p>Time is excluded from monitoring because it represents data collection order within the original 48-hour window and has no stable meaning across deployment windows.</p>
<h3>Layer 2: Performance Monitoring (requires labels)</h3>
<p>This layer evaluates the frozen model on labeled production data. In practice, fraud labels arrive with a delay (days to weeks after a transaction), so this layer runs retrospectively.</p>
<p><strong>Implementation:</strong> <code>src/retrain_trigger.py</code> (consumes <code>production_results.json</code>)</p>
<p>Metrics tracked:</p>
<ul>
<li><strong>AUC-ROC</strong> — primary decision metric; measures the model's ability to rank fraud above legitimate transactions across all thresholds.</li>
<li><strong>PR-AUC</strong> — precision-recall area under curve; more sensitive than AUC-ROC under extreme class imbalance.</li>
<li><strong>Precision</strong> — of flagged transactions, what fraction are real fraud.</li>
<li><strong>Recall</strong> — of real fraud, what fraction did we catch.</li>
<li><strong>F1</strong> — shown for reference only; not used in decision logic because it conflates model quality with threshold calibration under changing fraud rates.</li>
</ul>
<hr>
<h2>3. Thresholds</h2>
<h3>Distribution Thresholds (Layer 1)</h3>

Metric | Threshold | Interpretation
-- | -- | --
PSI < 0.10 | Stable | No action required
PSI 0.10–0.20 | Warning | Investigate; feature may be drifting
PSI ≥ 0.20 | Critical | Feature distribution has shifted significantly
KS p-value < 0.05 | Flagged | Statistically significant distributional difference


<h3>Key Lesson: drift_4</h3>
<p>drift_4 is the most important validation case. No single feature exceeded the PSI critical threshold, and no features passed the two-key test — <strong>Layer 1 produced zero actionable features</strong>. Yet the model's AUC-ROC dropped to 0.4480 (below random), and Recall, Precision, and F1 all hit 0.0000 — the model failed to flag any of the ~25 fraud cases in the batch.</p>
<p>It is worth noting that with a fraud rate of just 0.167%, the absolute number of missed frauds is small. The model still correctly processes the 99.83% of legitimate transactions. However, the AUC-ROC below 0.50 means the model's fraud ranking is inverted — it systematically assigns higher suspicion scores to legitimate transactions than to fraudulent ones. In a production system this would mean that any threshold tuning or manual review prioritisation based on model scores would be actively counterproductive.</p>
<p>This makes drift_4 the most instructive batch: <strong>the distribution monitoring dashboard shows no red flags, but the model's ranking ability is broken</strong>. It demonstrates that small coordinated shifts across many features can undermine the model without triggering any individual feature alarm, and that distribution monitoring alone is insufficient. Performance monitoring with labeled data is essential as a safety net.</p>
<h3>Note on drift_5</h3>
<p>drift_5 triggers a Tier 4 warning because 28 out of 29 features are KS-flagged (exceeding the &gt;20 threshold). This is a known limitation of the KS test: when the fraud rate changes dramatically (11.5× baseline), the overall feature distributions shift slightly even though the underlying fraud and legitimate patterns are individually stable. The KS test detects these small shifts as statistically significant due to the large sample size.</p>
<p>With AUC-ROC at 0.91, the model's ranking ability is intact. The correct response here is <strong>threshold recalibration</strong>, not retraining — the model knows which transactions are suspicious, but its default 0.5 threshold is miscalibrated for a 2% fraud rate. The PR-AUC drop (from ~0.87 to ~0.46) and recall drop (from ~0.85 to ~0.53) confirm this: the model is under-flagging fraud because the threshold was optimised for a 0.17% fraud environment.</p>
<p>This is arguably a false alarm from the monitoring system. A potential improvement would be to add a condition to Tier 4 that suppresses the warning when AUC-ROC remains above 0.85, since high AUC indicates the model itself is healthy and only the threshold needs adjustment.</p>
<p>In a production deployment where labels are delayed, drift_4-type failures represent a blind spot. Possible mitigations include:</p>
<ul>
<li>Monitoring the total count of KS-flagged features (drift_4 flags all 29) as an aggregate signal.</li>
<li>Using prediction confidence distributions as a proxy for model health (if the model's output probabilities cluster differently than during training, something has changed).</li>
<li>Reducing the label delay through expedited fraud review processes.</li>
</ul>
<hr>
<h2>7. Retraining Strategy</h2>
<p>When a retrain is triggered, the following process should be followed:</p>
<h3>When to Retrain</h3>
<ul>
<li><strong>Tier 1 or Tier 2 verdict</strong> — retrain is required.</li>
<li><strong>Tier 3 verdict persists for 3+ consecutive batches</strong> — escalate to retrain.</li>
<li><strong>Tier 3 with label drift only</strong> — recalibrate the classification threshold first. If AUC-ROC remains stable after recalibration, no retrain is needed.</li>
</ul>
<h3>How to Retrain</h3>
<ol>
<li><strong>Diagnose root cause</strong> — before retraining, investigate whether the drift is caused by a data pipeline issue (e.g., schema change, encoding error) or a genuine shift in transaction patterns. A pipeline fix may resolve the drift without retraining.</li>
<li><strong>Assemble training data</strong> — combine the original training data with recent labeled production data. The exact mix depends on whether the drift is sudden (weight recent data heavily) or gradual (use a larger historical window).</li>
<li><strong>Retrain the full pipeline</strong> — use the same architecture (XGBoost + SMOTE) with the same hyperparameters as the baseline. This ensures any performance change is attributable to the data, not the model configuration.</li>
<li><strong>Validate before deployment</strong> — evaluate the retrained model on a held-out recent batch. Compare AUC-ROC, PR-AUC, and F1 against both the original baseline and the degraded model. The retrained model must exceed the degraded model on all metrics and be within 5% of the original baseline.</li>
<li><strong>Update reference distributions</strong> — after deploying the retrained model, update the reference data (<code>X_train.npy</code>, <code>training_artifacts.json</code>) so that drift monitoring uses the new training distribution as the baseline.</li>
</ol>
<h3>What Not to Do</h3>
<ul>
<li>Do not retrain on label drift alone (drift_3, drift_5) if the model's ranking ability (AUC-ROC) is intact. Recalibrate the threshold instead.</li>
<li>Do not retrain without investigating the root cause — retraining on corrupted data (e.g., a pipeline bug) will bake the corruption into the new model.</li>
<li>Do not change the model architecture during a drift-triggered retrain. Architecture changes should be evaluated separately in an offline experiment.</li>
</ul>
<hr>
<h2>8. Summary</h2>
<p>The monitoring strategy combines two independent layers:</p>
<ol>
<li><strong>Distribution monitoring</strong> (real-time, no labels needed) — catches localised and feature-level drift via PSI + KS two-key testing.</li>
<li><strong>Performance monitoring</strong> (retrospective, labels required) — catches silent distributed drift and model inversion via AUC-ROC tracking.</li>
</ol>
<p>Neither layer alone is sufficient. Distribution monitoring misses drift_4-type silent failures. Performance monitoring requires labels that arrive with delay. Together, they provide comprehensive coverage with clearly defined thresholds, automated checks, and actionable retraining triggers.</p></body></html><!--EndFragment-->
</body>
</html>