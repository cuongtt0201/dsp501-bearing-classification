# Shared Agent Status — Bearing Health Classification Project

This file is a shared handoff point between multiple coding agents working on this
repo (Claude Code and an Antigravity/Gemini agent, both running on this same WSL2
machine). If one agent runs out of quota or a session ends, the next agent (same or
different) should be able to read this file + `git log` and continue without re-deriving
context from scratch.

## Protocol
- Before starting work: read this file, then `git log --oneline -20`, then
  `implementation_plan.md`.
- After any meaningful milestone (a module implemented, a training run finished, a
  design decision made): update the **Current State** section below, prepend a dated
  entry to **Log** (newest entry on top, never delete old entries), then
  `git add -A && git commit`.
- `git log` + this file together are the source of truth for "what's been done."
  Code comments and `implementation_plan.md` describe *what the system is*; this file
  describes *where we are in building it*.
- Sign your log entries with agent name + model, e.g. `Claude Code (Fable 5)` or
  `Antigravity (Gemini 3.5 Flash)`.

## Current State
- **Phase**: Full pipeline implemented AND dry-run-verified end to end (`run.py
  run-all --dry-run` completes cleanly: cache build, SVM baseline, all 3 deep configs
  through both training phases, `reports_dryrun/RESULTS.md` generated). About to build
  the full 129-file cache and launch real training.
- **Environment**: venv at `env/` with PyTorch 2.13+cu126 installed and verified
  working on the RTX 3050 Ti (4GB VRAM, CUDA 12.8 driver).
- **Data**: `Vibration_Bearing_RuntoFailure.zip` extracted to `data/raw/` (129 CSVs,
  18GB). Full cache (`data/cache/`) **not yet built** — only the 6-file dry-run cache
  (`data/cache_dryrun/`, gitignored) exists so far. Dry-run cache-build timing: ~9.6s
  for 6 files with 4 workers → full 129-file build estimated **~2-3 minutes** (much
  faster than the original 10-20 min estimate; this machine's disk/CPU are fast).
- **Code**: all `src/*.py` modules implemented and dry-run-verified (not just
  smoke-tested in isolation anymore — the actual CLI commands run clean).
  `configs/*.yaml` (4 files). `run.py` subcommands `extract`, `build-cache`, `train`,
  `evaluate`, `run-all` (all with `--dry-run`) all individually exercised and working.
- **Next immediate step**: `python run.py build-cache --workers 8` (or similar) for the
  full 129-file cache, then `python run.py run-all` (or per-config `train`) for real
  training.

## Implementation notes future sessions should know
- **SVM baseline is trained ONCE, on the stratified train split only**, then evaluated
  on both the stratified test set and the temporal [70,100]% test set
  (`train.py:train_svm_baseline`). Do NOT try to fit an SVM directly on the temporal
  train split [0,60)% TTF — it is 100% Healthy-labeled files, so `SVC.fit` raises
  `ValueError: The number of classes has to be greater than one`. This was caught by
  the dry-run (crashed on first attempt) and is a real constraint on the full dataset
  too, not just a tiny-sample artifact — it mirrors why the deep model needs two-phase
  training (Phase B temporal fine-tune, never Phase-B-from-scratch) instead of one.
- `src/cache.py` computes windows in **two passes**: a fast row-count pass (`wc`-style
  line counting, no float parsing) to size the memmap arrays exactly, then a full
  parse+STFT pass that writes directly into the preallocated `.npy` memmaps at each
  file's offset. Supports `n_workers>1` (`ProcessPoolExecutor`) — each worker computes
  one file's arrays and returns them to the main process, which does all memmap writes
  single-threaded (safe, avoids concurrent-write bugs).
- SVM 8-D features are computed from the **raw (sanitized but NOT z-scored)** vibration
  window — z-scoring would flatten RMS to ~1 and destroy the amplitude information the
  classical features depend on. CNN branch input IS z-scored (matches paper). Both are
  cached (`svm.npy` vs `vib_fir.npy`/`vib_raw.npy`) from the same window in one pass.
- Both `vib_fir.npy` (FIR-filtered) and `vib_raw.npy` (unfiltered) spectrograms are
  cached for every window, so the FIR ablation (`ablation_no_fir.yaml`) doesn't need a
  separate cache-build pass — `dataset.py`'s `use_fir` flag just picks which array.
- `assign_stratified_split` in `cache.py` falls back to a non-stratified split on
  `ValueError` (too few members in a class) — needed for the dry-run cache (only a
  handful of files) to not crash; the real 129-file run always has enough per class.
- Two-phase training lives in `train.py:train_two_phase` — Phase A (stratified) always
  trains from a fresh random init; Phase B (temporal) always initializes from Phase A's
  saved best checkpoint (`torch.load` into the same model object) before fine-tuning.
  This is intentional per the paper — do not train Phase B from scratch, since the
  temporal-split train set [0,60)% TTF is 100% Healthy-labeled files (see [[finalproject-overview]]-linked plan for why).

## Design decisions already locked in (see `implementation_plan.md` + full plan below)
- Read the reference paper PDF in full — it specifies **two-phase training**
  (stratified pretrain 60/20/20 file-wise → temporal fine-tune on TTF split
  [0,60)/[60,70)/[70,100]%, initialized from the stratified checkpoint), file-wise
  mean-logit/majority-vote evaluation, and present-class-only Macro-F1. This is not
  fully spelled out in `implementation_plan.md`, so treat the paper as authoritative
  over the doc where they conflict.
- CSV structure confirmed by direct inspection: no header, 4 cols
  (vib_x, vib_y, temp_bearing, temp_atmospheric), 2,000,001 rows/file, fs=25.6kHz.
- Full architecture/spec (cache format, model dims, hyperparameters, run matrix,
  file layout additions) is written out in the approved plan file at
  `/home/cuongtt/.claude/plans/merry-nibbling-cherny.md` on this machine (Claude Code
  plan-mode artifact — copy its contents here if another agent/machine can't read that
  path). Condensed version:
  - Cache: `data/cache/{index.parquet, vib_fir.npy, vib_raw.npy, temp.npy, labels.npy}`,
    ~20k windows (1.0s, 50% overlap) total.
  - `VibrationEncoder` (compact ResNet, 3 residual blocks → 256-D) +
    `TemperatureProjector` (Linear 6→32) → `LateFusionClassifier` (concat 288-D →
    Linear(num_classes)), also supports vibration-only mode.
  - 4 run configs: `baseline_svm`, `baseline_vib_only`, `proposed_multimodal`
    (with FIR), `ablation_no_fir`.
  - Training: Phase A (stratified, AdamW lr=2e-4, wd=1e-3, 80 epochs) → Phase B
    (temporal fine-tune from Phase A ckpt, AdamW lr=3e-5, wd=1e-2, 60 epochs, cosine).
  - `run.py` subcommands: `extract`, `build-cache [--dry-run]`,
    `train --config <yaml> [--dry-run]`, `evaluate --config <yaml>`, `run-all`.

## Log (newest first)

### 2026-07-16 — Claude Code (Sonnet 5), continued
- User granted full permission to run anything on this WSL2 machine and asked for this
  status file + regular commits specifically so the Antigravity agent can take over if
  this session runs out of quota (and vice versa) — that request is what created this
  file's Protocol section.
- Extracted the dataset (`run.py extract`, 129 CSVs, 18GB, ran in background).
- Dry-ran the ENTIRE pipeline end-to-end: `build-cache --dry-run` (6 files, verified
  index/shapes/no-NaNs/label-balance by hand), `train --dry-run` for all 4 configs
  individually, `evaluate --dry-run`, and `run-all --dry-run` (full orchestration +
  `reports_dryrun/RESULTS.md` generation). All clean — no crashes.
- Found and fixed a real bug during the dry-run: SVM baseline crashed because it tried
  to fit on the temporal-train split (single-class). Fixed by training the SVM once on
  stratified-train and evaluating on both test sets — see Implementation notes above.
- Fixed a `torch.cuda.amp.GradScaler` deprecation warning (now `torch.amp.GradScaler`).
- Added `data/cache_dryrun/` and `reports_dryrun/` to `.gitignore`.
- **Next**: build the full cache (129 files, estimated ~2-3 min based on dry-run
  timing), then run real training for all 4 configs and generate the final
  `reports/RESULTS.md`.

### 2026-07-16 — Claude Code (Sonnet 5)
- Set up `env/` venv, installed `requirements.txt` (PyTorch 2.13+cu126 + deps),
  verified CUDA works on the RTX 3050 Ti.
- Implemented all `src/` modules end to end: `preprocessing.py` (FIR filter, STFT
  spectrogram + per-frequency norm, temp 6-D stats, SVM 8-D features), `cache.py`
  (two-pass on-disk cache builder with optional multiprocessing), `dataset.py`
  (`BearingDataset` + stratified/temporal/full-range/TTF-slice split helpers),
  `models.py` (compact ResNet-style `VibrationEncoder` + `TemperatureProjector` +
  `LateFusionClassifier`), `train.py` (two-phase training loop, file-wise
  mean-logit/majority-vote evaluation with present-class Macro-F1, SVM baseline),
  `utils.py` (metrics/plotting/seeding), `report.py` (Markdown results table).
- Wrote all 4 `configs/*.yaml` and the `run.py` CLI (`extract`, `build-cache`,
  `train`, `evaluate`, `run-all`, all with `--dry-run`).
- Smoke-tested `preprocessing.py` functions and the model forward pass on GPU with
  synthetic data — all shapes/values look correct (see notes above).
- All modules import cleanly (`python -c "import src.*"` + `py_compile run.py`
  both pass).
- **Next**: extract the dataset zip, dry-run the full pipeline on a small file
  subset, then build the full cache and run real training for all 4 configs.

### 2026-07-16 — Claude Code (Fable 5)
- Explored the skeleton repo, read `implementation_plan.md`/`README.md`, extracted
  and read the full reference paper PDF (pypdf), verified raw CSV structure and
  machine specs (RTX 3050 4GB, CUDA 12.8, Python 3.10.12, 900GB free disk).
- Wrote a detailed build plan and got user approval.
- Initialized git repo (`master` branch), added `.gitignore`
  (excludes `env/`, `data/raw|cache/`, `*.zip`, checkpoints).
- Wrote `requirements.txt`.
- Created this shared status file per user request, so the Antigravity agent can pick
  up work if this session runs out of quota (and vice versa).
- **Next**: create venv, install deps, implement `src/preprocessing.py`.
