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

## ⚠️ Gaps you still need to fill (matrix currently insufficient)

1. **Conference papers: 0/3.** Everything above is journal/survey/preprint. Search IEEE
   Xplore / sciencedirect for 2021–2026 **conference** papers (e.g. IEEE PHM Conference,
   ICPHM, IEEE SDPC, IECON) on bearing fault diagnosis with STFT/spectrogram + CNN.
   Suggested queries: "STFT spectrogram CNN bearing fault diagnosis conference 2023",
   "PHM conference bearing degradation stage classification".
2. **Verify all 🔍 rows** — open each link, confirm year/venue/authors, fill in the real
   author names and detailed findings columns.
3. Aim for 10–12 total so losing 1–2 unverifiable ones still keeps you ≥8.
4. Every row's "Key Findings / Limitations" should feed the **Research Gap** paragraph:
   the recurring pattern to highlight is (a) most works use vibration only, (b) fusion
   works rarely address *leakage-aware temporal evaluation* in run-to-failure settings,
   (c) few report present-class metrics on late-life slices. Our project addresses
   exactly that combination (+ the FIR pre-filtering ablation).
