# Implementation Plan - Three-Stage Bearing Health Classification

This document outlines the complete implementation plan for the digital signal processing and machine learning pipeline. It builds on the reference paper's methodology while satisfying FPT University's DSP501 course requirements.

---

## 1. Project Specifications Mapping

### A. Course Assignment Requirements (DSP501)
* **At least 3 DSP Techniques**:
  1. **Window-based FIR High-pass Filter**: Designed using SciPy with a Hamming window to filter out low-frequency noise (e.g. shaft frequency).
  2. **Short-Time Fourier Transform (STFT)**: Generates 2D time-frequency log-spectrogram representations from the filtered vibration signals.
  3. **Statistical Feature Extraction**: Extracts a compact 6-D statistical descriptor (mean, std, slope) from the 2-channel temperature data.
* **AI/ML Model**:
  - A PyTorch Late-fusion model combining a 2D CNN encoder (for vibration spectrograms) and a linear projection layer (for temperature features) followed by a classifier head.
* **Baseline Comparisons**:
  - **Baseline 1**: Classical SVM trained on 8-D handcrafted vibration features (e.g. RMS, peak-to-peak, kurtosis, skewness, crest factor, etc.).
  - **Baseline 2**: Vibration-only 2D CNN (no temperature data).
* **Ablation Studies**:
  - **Proposed vs. No FIR Filter**: Training the proposed multi-modal model on raw vibration STFT vs. filtered vibration STFT.
  - **Proposed vs. Vibration-only**: Training with and without the temperature branch to prove thermal trend contribution.
* **Evaluation Metrics**:
  - Accuracy, Precision, Recall, F1-score, Macro-F1, and Confusion Matrices.
* **Reproducibility Package**:
  - Complete package with `run.py`, `requirements.txt`, `README.md`, config YAMLs, saved model checkpoints, and logged metrics.

### B. Inputs and Outputs
* **Inputs**:
  - 129 CSV files from the run-to-failure bearing test.
  - Each file contains 4 columns:
    1. `vibration (x-axis)`
    2. `vibration (y-axis)`
    3. `temperature (bearing)`
    4. `temperature (atmospheric)`
  - Sampling Rate: **25.6 kHz**
  - Length per file: **78.125 seconds** (~2,000,000 samples per file)
* **Outputs**:
  - Multi-class classification target (3 classes):
    - `0` (Healthy): Normalized Time-to-Failure (TTF) range $[0, 0.60)$
    - `1` (Degrading): TTF range $[0.60, 0.90)$
    - `2` (Fault): TTF range $[0.90, 1.00]$

---

## 2. Reference Paper Methodology vs. Proposed Project

| Feature | Reference Paper | Proposed Project (Our Work) |
|---|---|---|
| **Input Signals** | Vibration (2 axes), Temperature (2 channels) | Vibration (2 axes), Temperature (2 channels) |
| **Vibration DSP** | Log-STFT ($n\_fft=2048, hop\_length=512$, Hann window) | **Window-based FIR High-pass Filtering (50 Hz Cutoff)** + Log-STFT |
| **Why Filter?** | N/A | Filters out motor/shaft rotation hum (~29.5 Hz) and environmental noise to prevent boundary misclassifications. |
| **Temperature DSP** | 6-D descriptor (mean, std, slope per channel) | 6-D descriptor (mean, std, slope per channel) |
| **AI/ML Model** | Late-fusion ResNet-style 2D CNN + Linear Layer | Late-fusion ResNet-style 2D CNN + Linear Layer |
| **Data Split** | TTF temporal split: Train [0-60]%, Val [60-70]%, Test [70-100]% | TTF temporal split: Train [0-60]%, Val [60-70]%, Test [70-100]% |
| **Evaluation Mode** | File-wise mean-logit & majority-vote aggregation | File-wise mean-logit & majority-vote aggregation |

---

## 3. Environment & Dependency Setup

We will configure a local Python virtual environment (`env/`) in the WSL workspace to keep dependencies isolated:
1. Initialize virtual environment: `python3 -m venv env`
2. Install GPU-enabled PyTorch (CUDA 12.8 compatible) and scientific stack.
3. Packages needed:
   - `torch`, `torchvision` (Deep learning)
   - `numpy`, `scipy` (FIR filtering, STFT, and statistics)
   - `scikit-learn` (SVM baseline, metrics)
   - `matplotlib`, `pandas` (Visualization, CSV handling)
   - `pyyaml` (Config management)

---

## 4. Proposed Source Code Architecture

```
/home/cuongtt/finalproject/
├── env/                         # Python virtual environment (ignored in git)
├── data/                        # Extracted CSV dataset (ignored in git)
├── reports/                     # Output metrics, confusion matrices, and training curves
├── configs/                     # Configuration YAML files (hyperparameters, splits)
│   ├── baseline_svm.yaml
│   ├── baseline_vib_only.yaml
│   └── proposed_multimodal.yaml
├── src/                         # Core Python package modules
│   ├── __init__.py
│   ├── preprocessing.py         # FIR filtering, STFT, and temperature statistics
│   ├── dataset.py               # Dataset class, sliding windows, train/val/test splits
│   ├── models.py                # ResNet CNN, MLP branches, Late Fusion head, SVM baseline
│   ├── train.py                 # Training loops, validation, logging, and aggregation
│   └── utils.py                 # Helper functions (plotting, file loading, YAML parsing)
├── run.py                       # Root entry point orchestrating data extraction and pipeline
├── README.md                    # Project documentation & execution guide
└── requirements.txt             # Pip dependency specification
```

### Module Specifications

#### preprocessing.py
* **FIR Filtering**:
  ```python
  from scipy.signal import firwin, lfilter
  # Hamming window FIR High-pass filter design
  nyquist = fs / 2
  cutoff = 50.0 # Hz
  numtaps = 101 # Filter length
  taps = firwin(numtaps, cutoff / nyquist, pass_zero='highpass', window='hamming')
  filtered_signal = lfilter(taps, 1.0, raw_signal)
  ```
* **STFT**: Compute STFT magnitude using `scipy.signal.stft`, scale to log-magnitude, resize to $160 \times 160$, and apply per-frequency normalization.
* **Temperature Statistics**: Calculate mean, standard deviation, and linear regression slope for bearing and atmospheric channels per 1.0-s window.

#### dataset.py
* Slice raw 78.125-s file signals into 1.0-s windows with 50% overlap.
* Map files to their normalized Time-to-Failure (TTF) percentage: $TTF\% = \text{file\_index} / 128$.
* Partition datasets into:
  - **Stratified Split**: 60% Train, 20% Val, 20% Test (randomly split file-wise).
  - **Temporal Split**: Train $[0, 60)\%$, Val $[60, 70)\%$, Test $[70, 100]\%$.

#### models.py
* **Vibration Branch**: A 2D CNN encoder consisting of 3 Residual Blocks reducing the $(2 \times 160 \times 160)$ spectrogram input to a 256-D embedding.
* **Temperature Branch**: A linear layer projecting the 6-D descriptor to a 32-D embedding.
* **Fusion Head**: Concatenates embeddings (288-D) and passes through a Linear Classifier to output logits for 3 classes.

#### train.py
* Train and validate models using the CUDA device (`cuda:0` / RTX 3050 Laptop GPU).
* Average predictions across windows of the same CSV file using mean-logits and majority vote to classify the entire file.

---

## 5. Verification & Execution Plan

### Step-by-Step Execution Workflow (via `run.py`)
1. **Extraction**: Unzip `Vibration_Bearing_RuntoFailure.zip` into `data/` folder.
2. **Environment**: Verify PyTorch CUDA accessibility.
3. **Training Baselines**:
   - Run SVM baseline.
   - Run Vibration-only CNN.
4. **Training Proposed Model**:
   - Train Late Fusion CNN with FIR filter.
   - Train Late Fusion CNN *without* FIR filter (for ablation).
5. **Report Generation**: Output accuracy logs and confusion matrix plots to `reports/`.

### Automated Dry Run Verification
* Run a complete execution on a minimal subset of data (e.g., 2 files per stage) to verify code compilation and GPU training compatibility:
  ```bash
  python3 run.py --dry-run
  ```
