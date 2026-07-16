#!/usr/bin/env python3
"""
Demo: feed one raw CSV from the run-to-failure dataset to the trained model and
visualize what the pipeline sees and predicts.

Usage:
  python demo.py                          # picks one file per stage from data/raw/
  python demo.py --file <path.csv>        # run a specific file
  python demo.py --config configs/proposed_multimodal.yaml

Outputs (per demo file): a summary printed to stdout and a figure saved to
reports/demo/<filename>.png showing the raw signal, the model-input spectrogram,
the temperature channels, and the per-window prediction timeline.
"""

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.cache import (CLASS_NAMES, FS, discover_files, design_fir_filter,
                        FIR_CUTOFF, FIR_NUMTAPS, process_file)
from src.models import LateFusionClassifier
from src.utils import load_config

ROOT = os.path.dirname(os.path.abspath(__file__))


def pick_demo_files(raw_dir):
    """One file per stage: early Healthy, mid Degrading, late Fault."""
    files = discover_files(raw_dir)
    picks = {}
    for f in files:
        picks.setdefault(f['label'], []).append(f)
    return [flist[len(flist) // 2] for _, flist in sorted(picks.items())]


def find_file_meta(raw_dir, path):
    files = discover_files(raw_dir)
    base = os.path.basename(path)
    for f in files:
        if f['filename'] == base:
            return f
    raise SystemExit(f'{base} not found among LogFile_*.csv in {raw_dir}')


def run_demo(f, model, config, device, out_dir):
    print(f"\n=== {f['filename']} (TTF {f['ttf_pct']*100:.1f}%, true stage: {CLASS_NAMES[f['label']]}) ===")
    fir_taps = design_fir_filter(FS, cutoff=FIR_CUTOFF, numtaps=FIR_NUMTAPS)
    feats = process_file(f, fir_taps)

    vib_key = 'vib_fir' if config.get('use_fir', True) else 'vib_raw'
    vib = torch.from_numpy(feats[vib_key]).to(device)
    temp = torch.from_numpy(feats['temp']).to(device)

    model.eval()
    logits_all = []
    with torch.no_grad():
        for i in range(0, len(vib), 64):
            temp_arg = temp[i:i + 64] if config['modality'] == 'multimodal' else None
            logits_all.append(model(vib[i:i + 64], temp_arg).float().cpu())
    logits = torch.cat(logits_all).numpy()
    window_preds = logits.argmax(axis=1)
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()

    file_pred = int(logits.mean(axis=0).argmax())
    vote_share = (window_preds == file_pred).mean()
    print(f'Per-window votes: ' + ', '.join(
        f'{CLASS_NAMES[c]}={int((window_preds == c).sum())}' for c in range(3)))
    print(f'FILE PREDICTION (mean-logit): {CLASS_NAMES[file_pred]} '
          f'({vote_share:.0%} of windows agree) — '
          f'{"CORRECT" if file_pred == f["label"] else "WRONG, expected " + CLASS_NAMES[f["label"]]}')

    # ---- figure: what the pipeline sees ----
    import pandas as pd
    df = pd.read_csv(f['path'], header=None,
                      names=['vib_x', 'vib_y', 'temp_bearing', 'temp_atm'], dtype=np.float32)
    t = np.arange(len(df)) / FS

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(f"{f['filename']} — true: {CLASS_NAMES[f['label']]}, "
                  f"predicted: {CLASS_NAMES[file_pred]}", fontsize=13)

    step = 256  # downsample for plotting speed
    axes[0, 0].plot(t[::step], df['vib_x'][::step], lw=0.3)
    axes[0, 0].set_title('Raw vibration (X axis)')
    axes[0, 0].set_xlabel('time (s)')
    axes[0, 0].set_ylabel('amplitude (g)')

    mid = len(feats[vib_key]) // 2
    im = axes[0, 1].imshow(feats[vib_key][mid, 0], aspect='auto', origin='lower', cmap='magma')
    axes[0, 1].set_title(f'Model input: {"FIR+" if config.get("use_fir", True) else ""}STFT '
                          f'spectrogram (window {mid}, X axis)')
    axes[0, 1].set_xlabel('time bins')
    axes[0, 1].set_ylabel('frequency bins')
    fig.colorbar(im, ax=axes[0, 1], fraction=0.046)

    axes[1, 0].plot(t[::step], df['temp_bearing'][::step], label='bearing')
    axes[1, 0].plot(t[::step], df['temp_atm'][::step], label='atmospheric')
    axes[1, 0].set_title('Temperature channels')
    axes[1, 0].set_xlabel('time (s)')
    axes[1, 0].set_ylabel('°C')
    axes[1, 0].legend()

    win_t = np.arange(len(window_preds)) * 0.5  # 50% overlap of 1.0s windows
    for c, color in zip(range(3), ['tab:green', 'tab:orange', 'tab:red']):
        axes[1, 1].fill_between(win_t, 0, probs[:, c], alpha=0.5, label=CLASS_NAMES[c], color=color)
    axes[1, 1].axhline(0.5, color='k', lw=0.5, ls='--')
    axes[1, 1].set_title('Per-window class probabilities over the file')
    axes[1, 1].set_xlabel('window start time (s)')
    axes[1, 1].set_ylabel('probability')
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].legend(loc='center right')

    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f['filename'].replace('.csv', '.png'))
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f'Figure saved: {out_path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/proposed_multimodal.yaml')
    parser.add_argument('--file', default=None, help='Specific CSV to demo (default: one per stage)')
    parser.add_argument('--raw-dir', default=os.path.join(ROOT, 'data', 'raw'))
    args = parser.parse_args()

    config = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt = os.path.join(ROOT, 'reports', config['run_name'], 'phase_b_best.pt')
    if not os.path.exists(ckpt):
        raise SystemExit(f'Checkpoint not found: {ckpt} — train first (run.py train/run-all).')
    model = LateFusionClassifier(num_classes=3, modality=config['modality']).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    print(f"Loaded {config['run_name']} checkpoint on {device}.")

    out_dir = os.path.join(ROOT, 'reports', 'demo')
    if args.file:
        run_demo(find_file_meta(args.raw_dir, args.file), model, config, device, out_dir)
    else:
        for f in pick_demo_files(args.raw_dir):
            run_demo(f, model, config, device, out_dir)


if __name__ == '__main__':
    main()
