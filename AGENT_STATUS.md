# Shared Agent Status — Bearing Health Classification Project

This file is a shared handoff point between multiple coding agents working on this
repo (Claude Code and an Antigravity/Gemini agent, both running on this same WSL2
machine). If one agent runs out of quota or a session ends, the next agent (same or
different) should be able to read this file + `git log` and continue without re-deriving
context from scratch.

## Protocol
- Before starting work: read this file, then `git log --oneline -20`, then
  `implementation_plan.md`.
- **Remote**: `origin = git@github.com:cuongtt0201/dsp501-bearing-classification.git`
  (private repo, branch `main`, SSH auth via `~/.ssh/id_rsa` "antigravity-local" key,
  registered to the user's personal GitHub account cuongtt0201 on 2026-07-17).
  **Push after committing** so teammates can see progress.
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
- **Phase**: ✅ **EXPERIMENTS COMPLETE.** Retrain (with corrected window-level
  checkpoint selection) finished cleanly; final results in `reports/RESULTS.md` +
  `reports/*/metrics.json`. Report drafted and compiled to 6-page PDF at
  `report/final/FinalProjectReport.pdf` (build with `./report/build.sh`, tectonic at
  `~/.local/bin/tectonic`). Demo (`demo.py`) verified with final checkpoints: 3/3
  stages predicted correctly.
- **Final headline results (window-level, temporal test [70,100]% TTF)**:
  proposed_multimodal Acc 0.9825 / Macro-F1 0.9809 · baseline_vib_only 0.9715/0.9692 ·
  ablation_no_fir 0.9833/0.9821 · baseline_svm 0.8002/0.7793. Findings: RQ2 temperature
  fusion helps (+Fault F1 0.9601→0.9751), RQ3 deep >> SVM, RQ4 temporal generalization
  works, **RQ1 FIR filtering does NOT help** (honest negative ablation — per-frequency
  spectrogram normalization already subsumes it; written up in the report Discussion).
  Error analysis: 199/19995 windows wrong, 65% of error mass within ±5% TTF of the two
  stage boundaries (~8x concentration).
- **Remaining work (user-side, not code)**: verify 2 TODO-VERIFY refs in
  `report/final/refs.bib`, add ≥3 conference papers to the literature matrix + bib,
  fix placeholder student emails in the author block, then one-time manual upload of
  `report/final/` to Overleaf. Slides (10-12 min) not started.
- **IMPORTANT — read before trusting any `reports/` numbers you find**: the first
  training run produced literal 1.0000 accuracy/Macro-F1 for ALL 3 deep configs on
  EVERY split, with zero differentiation between vibration-only/multi-modal/no-FIR —
  a red flag for a 3-way ablation comparison. Diagnosed cause: file-wise mean-logit
  aggregation over ~155 highly-correlated windows/file (1.0s window, 50% overlap)
  saturates file-level accuracy to a ceiling that erases real (and genuinely
  differentiating) per-window model differences of only ~97-99% window accuracy.
  Confirmed by measuring window-level (unaggregated) accuracy directly: ~97-98%,
  clearly differentiated between models (proposed_multimodal > baseline_vib_only >
  ablation_no_fir, consistently, matching the expected narrative). Capping
  aggregation at 50 windows/file (the paper's own cap) was NOT enough to break the
  ceiling on this dataset — window-level accuracy is just genuinely high enough that
  even 50 correlated samples reliably vote correctly. Fix: `evaluate_model` now
  returns BOTH file-level (kept for methodological completeness/paper-style
  reporting) AND window-level metrics (`metrics['window']`, the informative,
  non-saturated one) — see `src/report.py` for how both are surfaced in
  `RESULTS.md`. Also fixed `train_model`'s per-epoch checkpoint-selection to use
  window-level Macro-F1 instead of file-level (which was saturating almost
  immediately during training too, making "best epoch" selection nearly arbitrary
  among heavily-overfit late epochs) — **this is the actual reason for the retrain**,
  since the first run's checkpoints were picked under the old, less-meaningful
  criterion. If you see a `reports/RESULTS.md` with literal 1.0000 everywhere and
  no differentiation between the 3 deep configs, that's the STALE pre-fix version —
  don't trust it, wait for/regenerate the retrain's results instead.
- **Environment**: venv at `env/` with PyTorch 2.13+cu126, verified on RTX 3050 Ti
  (4GB VRAM). Measured 1 real epoch (stratified train, 11935 windows, batch=32):
  **8.8s/epoch, only 138MB peak GPU memory** — tons of headroom, no OOM risk.
- **Data**: `data/raw/` has all 129 CSVs (18GB). `data/cache/` (the real, non-dry-run
  cache) is built and verified: 19,995 windows total, label distribution Healthy=11935
  (77 files) / Degrading=6045 (39 files) / Fault=2015 (13 files), no NaNs. Split
  sanity-checked: stratified train/val/test = 77/26/26 files with all 3 classes in
  each; temporal train=77 files (100% Healthy, as expected), val=13 files (100%
  Degrading), test=39 files (Degrading+Fault) — confirms the "temporal train is
  single-class, Phase B must init from Phase A" reasoning below is correct for the
  real data, not just a dry-run quirk. Cache is 7.7GB, built in 95s with 10 workers.
- **Code**: all `src/*.py` modules implemented and dry-run-verified.
- **Estimated training time**: ~9s/epoch on Phase A's train set → Phase A (80 epochs)
  ≈20min, Phase B (60 epochs, smaller val) ≈12min, plus final evals ≈2min → **~34min
  per deep config × 3 configs ≈ 1.5-2 hours total** (SVM baseline is seconds).
- **Next immediate step**: wait for the background training to finish, then check
  `reports/RESULTS.md` and `reports/*/metrics.json` for sanity (multi-modal should beat
  vibration-only should beat SVM, especially on the temporal/late-life slices per the
  paper's pattern), then update this file with final results.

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

### 2026-07-16 — Claude Code (Fable 5), experiments complete + report filled
- Retrain finished cleanly (all 3 deep configs, corrected checkpoint selection).
  Results now properly differentiated between models — see Current State for numbers.
- Notable: with corrected checkpoint selection, ablation_no_fir slightly EDGES OUT
  proposed_multimodal (≤0.01 Macro-F1, within single-seed noise) — i.e. H1/RQ1 is a
  negative result. Do not "fix" this; it's real and the report explains why
  (per-frequency normalization subsumes the FIR filter's job).
- Ran error analysis (script inline, figure at
  `reports/proposed_multimodal/error_analysis.png`): errors concentrate ~8x at stage
  boundaries; worst file = first Degrading file at 60.2% TTF.
- Re-ran `demo.py` with final checkpoints: Healthy/Degrading/Fault demo files all
  correct, 100% window agreement each; figures in `reports/demo/`.
- Filled all %TODO-RESULTS report sections (Results tables II/III + confusion matrix +
  RQ answers, Error Analysis + figure, Discussion physics/DSP interpretation,
  Conclusion, Abstract numbers). Rebuilt PDF: 6 pages, visually verified.
- Earlier this session: template zip received from user via scp, merged into
  `report/final/` with template preamble; replaced template's placeholder IoT diagram
  with a generated pipeline block diagram; installed tectonic for local builds;
  Group 4 names/IDs filled in author block.

### 2026-07-16 — Claude Code (Fable 5), deliverable prep while retrain runs
- Read the DSP501 assignment requirements PDF in full (now possible — pypdf installed
  in the venv). Key deliverables beyond code: 8-10 page IEEE-format report (15 required
  sections), Literature Matrix (8-15 papers 2021-2026, ≥3 journal + ≥3 conference +
  ~2 surveys), slides (10-12 min), reproducible package (mostly done). Rubric weights:
  lit review 15%, DSP 20%, AI 20%, experimental design 20%, discussion 10%, report 10%,
  innovation 5%. User confirmed topic registration is already done.
- Created `docs/literature_matrix.md` — 5 verified refs (from the reference paper's own
  bibliography, 2021-2026 window) + 4 web-found survey/preprint candidates with real
  URLs marked "needs verification". **Flagged gap: 0/3 conference papers so far** —
  user must find ~3 conference papers (suggested venues/queries in the doc).
- Created `docs/research_framework.md` — draft Research Problem / Objectives / RQ1-4 /
  H1-3 mapped exactly onto our 4-config experiment matrix, plus experimental-design
  table and Threats-to-Validity notes (including the aggregation-ceiling finding as an
  honest internal-validity threat we found and mitigated — good Discussion material).
- Created `demo.py` — loads a trained checkpoint, runs one raw CSV end-to-end
  (FIR→STFT→temp features→model), prints per-window votes + file-level prediction,
  saves a 4-panel figure (raw signal, model-input spectrogram, temperature channels,
  per-window class probabilities) to `reports/demo/`. Smoke-tested on a 98.4%-TTF file
  with the (old) proposed_multimodal checkpoint: predicted Fault, 155/155 windows
  agreed, figure looks presentation-ready. Bearing temp ~100°C vs ~42°C when healthy —
  a great visual argument for the temperature branch.
- Retrain progress at last check: config 1/3 (baseline_vib_only) in Phase B epoch ~27/60;
  window-level val macro-F1 hovering 0.72-0.75 (sensitive, non-saturated — the fix works).

### 2026-07-16 — Claude Code (Sonnet 5), training launched
- Built the full 129-file cache (`data/cache/`, 19,995 windows, 7.7GB, 95s with 10
  parallel workers) and hand-verified it (label/split distributions match the
  theoretical file-count math exactly, no NaNs — see Current State above).
- Timed one real training epoch on the actual stratified train set: 8.8s/epoch, 138MB
  peak GPU memory. Extrapolated total training time to ~1.5-2 hours for all 3 deep
  configs + SVM.
- Launched `python run.py run-all` (real training, no `--dry-run`) in the background.
  This runs: SVM baseline, then `baseline_vib_only` → `proposed_multimodal` →
  `ablation_no_fir`, each through Phase A (stratified, 80 epochs) + Phase B (temporal
  fine-tune, 60 epochs) + full evaluation suite, finishing with
  `reports/RESULTS.md`.
- **If you're picking this up because the previous session ran out of quota**: check
  whether the background process is still running (`ps aux | grep run.py`) or has
  finished (`ls reports/` — `RESULTS.md` present = done). If it died partway, individual
  configs can be resumed/retried standalone via `python run.py train --config
  configs/<name>.yaml` (SVM) since each config's `train_two_phase` is independent and
  idempotent (overwrites its own `reports/<run_name>/`).
- **Next**: once training completes, sanity-check `reports/RESULTS.md`, commit
  `reports/` (small — json + png only, checkpoints are gitignored), and consider the
  DSP501 deliverable essentially done pending final write-up.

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
