# Results Summary

Comparison across the SVM baseline, vibration-only CNN baseline, the proposed
multi-modal model, and the no-FIR ablation.

**Two levels of metrics are reported.** *Window* = raw per-window predictions,
no aggregation. *File* = file-wise aggregation (mean-logit, capped at 50
windows/file matching the reference paper) then argmax per file. On this dataset,
window-level accuracy for the deep models is already ~97-99%, so file-level
accuracy saturates to ~100% for all three deep variants regardless of modality or
FIR filtering (verified: even a 50-window cap does not break this) - the File
columns are kept for methodological completeness (matching the paper's reporting),
but **Window columns are the metric that actually differentiates the models here.**
Macro-F1 is computed only over classes present in the evaluated slice.

## Stratified split (development, 60/20/20 file-wise)

| Method | Window Acc | Window Macro-F1 | File Acc | File Macro-F1 |
|---|---|---|---|---|
| baseline_svm | 0.8598 | 0.7952 | 0.8846 | 0.8140 |
| baseline_vib_only | 0.9757 | 0.9522 | 1.0000 | 1.0000 |
| proposed_multimodal | 0.9794 | 0.9577 | 1.0000 | 1.0000 |
| ablation_no_fir | 0.9841 | 0.9660 | 1.0000 | 1.0000 |

## Temporal split [70,100]% TTF (deployment-oriented, present-class metrics)

| Method | Window Acc | Window Macro-F1 | Window Degrading F1 | Window Fault F1 | File Acc | File Macro-F1 |
|---|---|---|---|---|---|---|
| baseline_svm | 0.8002 | 0.7793 | 0.8691 | 0.6895 | 0.8462 | 0.7983 |
| baseline_vib_only | 0.9715 | 0.9692 | 0.9783 | 0.9601 | 1.0000 | 1.0000 |
| proposed_multimodal | 0.9825 | 0.9809 | 0.9868 | 0.9751 | 1.0000 | 1.0000 |
| ablation_no_fir | 0.9833 | 0.9821 | 0.9874 | 0.9768 | 1.0000 | 1.0000 |

## Temporal sub-slices (window-level present-class metrics)

| Method | Slice | Window Acc | Window Macro-F1 | Window Degrading F1 | Window Fault F1 |
|---|---|---|---|---|---|
| baseline_vib_only | 70-90% | 0.9618 | 0.9805 | 0.9805 | N/A |
| baseline_vib_only | 85-100% | 0.9703 | 0.9670 | 0.9565 | 0.9775 |
| baseline_vib_only | 90-100% | 0.9911 | 0.9955 | N/A | 0.9955 |
| proposed_multimodal | 70-90% | 0.9836 | 0.9917 | 0.9917 | N/A |
| proposed_multimodal | 85-100% | 0.9781 | 0.9760 | 0.9688 | 0.9831 |
| proposed_multimodal | 90-100% | 0.9801 | 0.9900 | N/A | 0.9900 |
| ablation_no_fir | 70-90% | 0.9792 | 0.9895 | 0.9895 | N/A |
| ablation_no_fir | 85-100% | 0.9806 | 0.9786 | 0.9720 | 0.9852 |
| ablation_no_fir | 90-100% | 0.9916 | 0.9958 | N/A | 0.9958 |

## Full-range [0,100]% TTF (file-wise majority vote)

| Method | Window Acc | Window Macro-F1 | File Acc | File Macro-F1 |
|---|---|---|---|---|
| baseline_vib_only | 0.9861 | 0.9769 | 1.0000 | 1.0000 |
| proposed_multimodal | 0.9900 | 0.9847 | 1.0000 | 1.0000 |
| ablation_no_fir | 0.9903 | 0.9854 | 1.0000 | 1.0000 |

