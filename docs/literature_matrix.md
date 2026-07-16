# Literature Matrix (draft)

Requirement (DSP501): 8–15 papers published 2021–2026, including **≥3 journal papers**,
**≥3 conference papers**, and ideally **≥2 survey/review papers**. Compare methods across
papers rather than listing summaries, then state the research gap.

Status legend: ✅ = verified (cited in the reference paper in this repo, full citation known) ·
🔍 = found via web search, real URL, **needs you to open/skim & verify details before citing**.

| # | Paper | Type | DSP Technique | AI Model | Dataset | Key Findings / Limitations | Status |
|---|---|---|---|---|---|---|---|
| 1 | Jung, Yun & Park (2024), "Vibration, and temperature run-to-failure dataset of ball bearing for prognostics", *Data in Brief* 54, 110403 | Journal (data paper) | Raw multi-sensor acquisition (25.6 kHz vib ×2, temp ×2) | — | **This project's dataset** | Provides the run-to-failure data; single run only — limits multi-run validation | ✅ |
| 2 | Huo, Martinez-Garcia, Zhang & Shu (2022), "A multisensor information fusion method for high-reliability fault diagnosis of rotating machinery", *IEEE Trans. Instrumentation & Measurement* 71 | Journal | Multi-sensor signal fusion | Fusion network | Rotating machinery | Multi-sensor fusion improves reliability vs single sensor; complexity overhead | ✅ |
| 3 | Gao, Yang & Tang (2024), "A multi-source domain information fusion network for rotating machinery fault diagnosis under variable operating conditions", *Information Fusion* 106, 102278 | Journal | Multi-source signals | Domain-fusion network | Rotating machinery, variable conditions | Fusion helps generalization across operating conditions | ✅ |
| 4 | Xiao, Li, He, Huang & Yu (2025), "Rotating machinery fault diagnosis method based on multi-level fusion framework of multi-sensor information", *Information Fusion* 113, 102621 | Journal | Multi-sensor, multi-level | Multi-level fusion framework | Rotating machinery | Fusion at multiple levels (data/feature/decision) outperforms single-level | ✅ |
| 5 | Li, Ying, Zhan, Zhuo, Li & Bai (2025), "Research on adaptive identification technology for rolling bearing performance degradation based on vibration–temperature fusion", *Sensors* 25(15), 4707 | Journal | Vibration + temperature fusion | Adaptive identification | Rolling bearing degradation | Closest to our topic: vib+temp fusion for degradation staging | ✅ |
| 6 | "A comprehensive review of deep learning-based fault diagnosis approaches for rolling bearings: Advancements and challenges", *AIP Advances* 15, 020702 (2025) | **Survey** | (reviews filtering, TF-analysis, spectrograms) | (reviews CNN/RNN/Transformer/GAN) | Multiple public sets | Read-first orientation survey; identifies open challenges incl. class imbalance, cross-domain | 🔍 [link](https://pubs.aip.org/aip/adv/article/15/2/020702/3336294/) |
| 7 | "A review of the application of deep learning in intelligent fault diagnosis of rotating machinery", *Measurement* (2023) | **Survey** | (reviews vibration preprocessing) | (reviews DL families) | Multiple | Widely-cited DL-for-fault-diagnosis review | 🔍 [link](https://www.sciencedirect.com/science/article/abs/pii/S0263224122015421) |
| 8 | "Review on deep learning classifiers for faults diagnosis of rotating industrial machinery", *Service Oriented Computing and Applications* (2024) | **Survey** | — | (reviews classifiers) | Multiple | Alternative/backup survey if #6 or #7 is paywalled | 🔍 [link](https://link.springer.com/article/10.1007/s11761-024-00418-7) |
| 9 | "Multimodal Bearing Fault Classification Under Variable Conditions: A 1D CNN with Transfer Learning" (2025), arXiv:2502.17524 | Preprint/possible conf. | 1D signal processing | 1D CNN + transfer learning | Bearing, variable conditions | Multimodal + transfer learning angle; verify venue before citing | 🔍 [link](https://arxiv.org/pdf/2502.17524) |

## ✅ Update 2026-07-16: requirements met (verified programmatically via Crossref/Semantic Scholar/ADS)

The following were verified and added to `report/final/refs.bib` + the report's Table I:

- **Survey #6 verified**: Zhao, Wang, Huang & Ma (2025), AIP Advances 15(2):020702. ✅
- **Survey #7 verified**: Zhu, Lei, Qi, Chai, Mazur, An & Huang (2023), *Measurement*
  206:112346, doi:10.1016/j.measurement.2022.112346. ✅
- **3 conference papers added** (all IEEE, 2021–2026, verified via Crossref):
  1. Yan, Xing & Xie (2023), "Research on Bearing Fault Diagnosis Based on SPWVD and
     Grid Optimization CNN", *IEEE ICPECA 2023*, doi:10.1109/ICPECA56706.2023.10076015.
  2. Zhou, Chen, Zhang, Chen, Hu & Zhang (2025), "Rolling bearing fault diagnosis based
     on EMD-CNN-Transformer", *IEEE YAC 2025*, doi:10.1109/YAC66630.2025.11150136.
  3. Gao, Wei, Chen, Ying & Gao (2022), "Bearing Fault Diagnosis Using One-Dimensional
     Convolutional Neural Network", *ICCAS 2022*, doi:10.23919/ICCAS55662.2022.10003748.

**Tally: 12 references** — 7 journal (5 topic + 2 survey) + 4 conference (3 new + Kaufman
KDD'12 methodology) + 1 dataset/reference-paper. Meets ≥3 journal, ≥3 conference
(2021–2026 window: yes for all new additions), ≥2 surveys. Row #9 (arXiv preprint) was
dropped rather than verified — not needed for the count.
