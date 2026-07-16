# Research Framework (draft for the report)

Maps our already-implemented experiments onto the DSP501 required structure
(Research Problem → Objectives → RQs → Hypotheses). English, ready to adapt into the
IEEE-format report.

## Research Problem

Bearing failures are a leading cause of unplanned downtime in rotating machinery.
In practice, a monitoring system must recognize not just *failed* bearings but the
preceding *degrading* stage — and it must do so for late-life conditions it has never
observed during training, because run-to-failure data for the *specific machine being
monitored* does not exist until that machine actually fails. Most published models are
evaluated with random window-level splits that leak near-identical windows between train
and test, inflating reported accuracy relative to deployment reality.

**Problem statement:** *Robust three-stage bearing health classification (Healthy /
Degrading / Fault) under a leakage-aware, run-to-failure evaluation setting, using
vibration and temperature signals.*

## Research Objectives

- **O1.** Develop a compute-efficient multi-modal DSP+AI pipeline that fuses FIR-filtered
  vibration STFT spectrograms with compact temperature trend descriptors for three-stage
  bearing health classification.
- **O2.** Quantify, through controlled baseline comparisons and ablations under a
  leakage-aware temporal protocol, the contribution of each pipeline component
  (FIR pre-filtering, temperature branch, deep feature learning).

## Research Questions

- **RQ1.** Does window-based FIR high-pass pre-filtering of the vibration signal improve
  downstream classification performance compared to computing STFT spectrograms from the
  raw signal? *(answered by: proposed_multimodal vs ablation_no_fir)*
- **RQ2.** Does fusing compact temperature trend descriptors with vibration spectrogram
  features improve stage classification — particularly for late-life (Fault) recognition —
  over a vibration-only model? *(answered by: proposed_multimodal vs baseline_vib_only)*
- **RQ3.** Does the proposed deep multi-modal model outperform a classical approach using
  handcrafted vibration features (RMS, kurtosis, skewness, crest factor) with an SVM?
  *(answered by: proposed_multimodal vs baseline_svm)*
- **RQ4.** Can a model trained only on earlier-life data (≤60% of normalized lifetime)
  generalize to unseen later-life conditions (70–100% TTF) under a chronology-respecting
  temporal split? *(answered by: the two-phase stratified→temporal protocol itself)*

## Hypotheses

- **H1.** FIR high-pass filtering (50 Hz cutoff) improves classification metrics by
  suppressing shaft-frequency noise that is uninformative for degradation staging.
- **H2.** The multi-modal model achieves higher Fault-class F1 than the vibration-only
  model on late-life slices, because bearing temperature trends become increasingly
  discriminative as friction rises near end-of-life.
- **H3.** The deep multi-modal model outperforms the handcrafted-feature SVM on Macro-F1
  under both stratified and temporal protocols, with the larger margin under the
  (harder, deployment-realistic) temporal protocol.

## Experimental design mapping (for Section 9 of the report)

| Element | Value |
|---|---|
| Independent variables | modality (multi-modal vs vib-only vs handcrafted-SVM), FIR filtering (on/off), split protocol (stratified vs temporal) |
| Dependent variables | Accuracy, per-class Precision/Recall/F1, Macro-F1 (present-class), at window level and file level |
| Protocol | file-wise stratified 60/20/20 (dev) + temporal TTF split train[0,60)/val[60,70)/test[70,100]% (deployment); seed 42; single GPU (RTX 3050 Ti 4GB); hyperparameters in configs/*.yaml |
| Controls | identical architecture/training schedule across deep variants; only the component under test differs |
| Ablations | no-FIR (RQ1), no-temperature (RQ2) |

## Notes for Discussion / Threats to Validity sections (write from our actual findings)

- **Aggregation ceiling (internal validity threat we found & mitigated):** file-wise
  mean-logit aggregation over ~155 overlapped windows/file saturates file-level accuracy
  to ~100% for all deep variants, masking real differences; we therefore report
  window-level metrics alongside file-level ones. This is an honest, non-obvious
  methodological finding — present it as such in Discussion; it strengthens the report.
- **Single-run dataset (external validity):** one bearing, one run-to-failure trajectory;
  TTF-threshold stage labels are proxy labels, not physically inspected ground truth
  (construct validity). Same limitation as the reference paper — cite its future-work
  section.
- **Class imbalance:** Fault has only 13/129 files; present-class Macro-F1 handles absent
  classes in temporal slices.
