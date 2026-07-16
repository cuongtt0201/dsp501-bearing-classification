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
- **Phase**: Implementation — writing `src/` modules per the approved build plan.
- **Environment**: `requirements.txt` written; venv not yet created; PyTorch/deps not
  yet installed. GPU = RTX 3050 Laptop, 4GB VRAM, CUDA 12.8 driver.
- **Data**: `Vibration_Bearing_RuntoFailure.zip` (4.1GB, 129 CSV files, ~18.5GB
  unzipped) not yet extracted. `data/`, `configs/`, `reports/` are empty.
- **Code**: all `src/*.py` are still stubs (from the original skeleton). Nothing
  implemented yet.
- **Next immediate step**: create venv, install `requirements.txt`, then implement
  `src/preprocessing.py`.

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
