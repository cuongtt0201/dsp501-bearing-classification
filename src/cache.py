# Builds the on-disk preprocessing cache from raw CSV files:
# index.parquet + vib_fir.npy + vib_raw.npy + temp.npy + svm.npy + labels.npy

import glob
import os
import re
import datetime as dt
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from .preprocessing import (
    design_fir_filter, apply_fir_filter, sanitize_and_zscore,
    compute_window_starts, generate_stft_spectrogram,
    extract_temperature_features, extract_svm_features,
)

FS = 25600
WINDOW_SAMPLES = int(FS * 1.0)          # 25600
HOP_SAMPLES = int(WINDOW_SAMPLES * 0.5)  # 12800
SPEC_SIZE = 160
FIR_CUTOFF = 50.0
FIR_NUMTAPS = 101

COLUMNS = ['vib_x', 'vib_y', 'temp_bearing', 'temp_atm']
FILENAME_RE = re.compile(r'LogFile_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})\.csv')

CLASS_NAMES = ['Healthy', 'Degrading', 'Fault']


def label_from_ttf(ttf_pct):
    if ttf_pct < 0.60:
        return 0  # Healthy
    elif ttf_pct < 0.90:
        return 1  # Degrading
    else:
        return 2  # Fault


def discover_files(raw_dir):
    """Return metadata for all bearing CSV files, sorted chronologically (= degradation order)."""
    paths = sorted(glob.glob(os.path.join(raw_dir, 'LogFile_*.csv')))
    parsed = []
    for p in paths:
        m = FILENAME_RE.search(os.path.basename(p))
        if not m:
            continue
        timestamp = dt.datetime.strptime(m.group(1), '%Y-%m-%d-%H-%M-%S')
        parsed.append((timestamp, p))
    parsed.sort(key=lambda x: x[0])

    n = len(parsed)
    files = []
    for idx, (_, path) in enumerate(parsed):
        ttf_pct = idx / (n - 1) if n > 1 else 0.0
        files.append({
            'file_id': idx,
            'filename': os.path.basename(path),
            'path': path,
            'ttf_pct': ttf_pct,
            'label': label_from_ttf(ttf_pct),
        })
    return files


def assign_stratified_split(files, seed=42):
    """File-wise stratified random 60/20/20 split, seed-fixed."""
    file_ids = [f['file_id'] for f in files]
    labels = [f['label'] for f in files]
    try:
        train_ids, temp_ids, _, temp_labels = train_test_split(
            file_ids, labels, test_size=0.4, random_state=seed, stratify=labels)
        val_ids, test_ids = train_test_split(
            temp_ids, test_size=0.5, random_state=seed, stratify=temp_labels)
    except ValueError:
        # Too few members in some class to stratify (e.g. a tiny dry-run subset) -
        # fall back to a plain random split so the pipeline still runs end-to-end.
        train_ids, temp_ids = train_test_split(file_ids, test_size=0.4, random_state=seed)
        val_ids, test_ids = train_test_split(temp_ids, test_size=0.5, random_state=seed)
    split = {}
    for fid in train_ids:
        split[fid] = 'train'
    for fid in val_ids:
        split[fid] = 'val'
    for fid in test_ids:
        split[fid] = 'test'
    return split


def assign_temporal_split(files):
    """Leakage-aware TTF-aligned split: train [0,60)%, val [60,70)%, test [70,100]%."""
    split = {}
    for f in files:
        if f['ttf_pct'] < 0.60:
            split[f['file_id']] = 'train'
        elif f['ttf_pct'] < 0.70:
            split[f['file_id']] = 'val'
        else:
            split[f['file_id']] = 'test'
    return split


def count_rows(path):
    with open(path, 'rb') as fh:
        return sum(1 for _ in fh)


def select_dry_run_files(files, n_per_class=3):
    """Pick a handful of files per class, spread across each class's TTF% range,
    so a dry-run cache always has all 3 classes and enough files to split."""
    by_class = {0: [], 1: [], 2: []}
    for f in files:
        by_class[f['label']].append(f)
    selected = []
    for flist in by_class.values():
        if not flist:
            continue
        k = min(n_per_class, len(flist))
        idxs = sorted(set(np.linspace(0, len(flist) - 1, k).astype(int).tolist()))
        selected.extend(flist[i] for i in idxs)
    selected.sort(key=lambda f: f['file_id'])
    return selected


def process_file(f, fir_taps):
    """Read one CSV, slice into windows, compute FIR/raw spectrograms, temp and SVM features."""
    df = pd.read_csv(f['path'], header=None, names=COLUMNS, dtype=np.float32, engine='c')
    vib_x = df['vib_x'].to_numpy()
    vib_y = df['vib_y'].to_numpy()
    temp_b = df['temp_bearing'].to_numpy()
    temp_a = df['temp_atm'].to_numpy()

    starts = compute_window_starts(len(df), WINDOW_SAMPLES, HOP_SAMPLES)
    n_windows = len(starts)

    vib_fir = np.zeros((n_windows, 2, SPEC_SIZE, SPEC_SIZE), dtype=np.float32)
    vib_raw = np.zeros((n_windows, 2, SPEC_SIZE, SPEC_SIZE), dtype=np.float32)
    temp_feat = np.zeros((n_windows, 6), dtype=np.float32)
    svm_feat = np.zeros((n_windows, 8), dtype=np.float32)

    for i, s in enumerate(starts):
        e = s + WINDOW_SAMPLES
        x_slice = vib_x[s:e]
        y_slice = vib_y[s:e]

        # Handcrafted SVM features need raw amplitude (RMS grows with degradation),
        # so they're computed BEFORE z-scoring, unlike the CNN branch.
        svm_feat[i] = extract_svm_features(x_slice, y_slice)

        x_win = sanitize_and_zscore(x_slice)
        y_win = sanitize_and_zscore(y_slice)

        x_fir = apply_fir_filter(x_win, fir_taps)
        y_fir = apply_fir_filter(y_win, fir_taps)
        vib_fir[i, 0] = generate_stft_spectrogram(x_fir, FS)
        vib_fir[i, 1] = generate_stft_spectrogram(y_fir, FS)

        vib_raw[i, 0] = generate_stft_spectrogram(x_win, FS)
        vib_raw[i, 1] = generate_stft_spectrogram(y_win, FS)

        temp_feat[i] = extract_temperature_features(temp_b[s:e], temp_a[s:e])

    return {
        'vib_fir': vib_fir, 'vib_raw': vib_raw,
        'temp': temp_feat, 'svm': svm_feat,
        'n_windows': n_windows,
    }


def _process_file_worker(f, fir_taps):
    return f['file_id'], process_file(f, fir_taps)


def build_cache(raw_dir, cache_dir, dry_run=False, dry_run_n_files=6, n_workers=1):
    os.makedirs(cache_dir, exist_ok=True)
    files = discover_files(raw_dir)
    if len(files) == 0:
        raise RuntimeError(f'No CSV files found in {raw_dir}. Run `run.py extract` first.')

    if dry_run:
        files = select_dry_run_files(files, n_per_class=max(dry_run_n_files // 3, 2))

    stratified_split = assign_stratified_split(files)
    temporal_split = assign_temporal_split(files)

    print(f'Pass 1/2: counting rows for {len(files)} files...')
    counts = []
    for f in tqdm(files, desc='counting rows'):
        n_rows = count_rows(f['path'])
        counts.append(len(compute_window_starts(n_rows, WINDOW_SAMPLES, HOP_SAMPLES)))
    total_windows = sum(counts)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    print(f'Total windows: {total_windows}')

    vib_fir_mm = np.lib.format.open_memmap(
        os.path.join(cache_dir, 'vib_fir.npy'), mode='w+', dtype=np.float32,
        shape=(total_windows, 2, SPEC_SIZE, SPEC_SIZE))
    vib_raw_mm = np.lib.format.open_memmap(
        os.path.join(cache_dir, 'vib_raw.npy'), mode='w+', dtype=np.float32,
        shape=(total_windows, 2, SPEC_SIZE, SPEC_SIZE))
    temp_mm = np.lib.format.open_memmap(
        os.path.join(cache_dir, 'temp.npy'), mode='w+', dtype=np.float32,
        shape=(total_windows, 6))
    svm_mm = np.lib.format.open_memmap(
        os.path.join(cache_dir, 'svm.npy'), mode='w+', dtype=np.float32,
        shape=(total_windows, 8))
    labels_mm = np.lib.format.open_memmap(
        os.path.join(cache_dir, 'labels.npy'), mode='w+', dtype=np.int64,
        shape=(total_windows,))

    fir_taps = design_fir_filter(FS, cutoff=FIR_CUTOFF, numtaps=FIR_NUMTAPS)

    print(f'Pass 2/2: processing {len(files)} files with {n_workers} worker(s)...')
    index_rows = []

    def write_result(fi, f, result):
        n = result['n_windows']
        start = offsets[fi]
        end = start + n
        vib_fir_mm[start:end] = result['vib_fir']
        vib_raw_mm[start:end] = result['vib_raw']
        temp_mm[start:end] = result['temp']
        svm_mm[start:end] = result['svm']
        labels_mm[start:end] = f['label']
        for w in range(n):
            index_rows.append({
                'window_id': start + w,
                'file_id': f['file_id'],
                'filename': f['filename'],
                'window_idx': w,
                'ttf_pct': f['ttf_pct'],
                'label': f['label'],
                'stratified_split': stratified_split[f['file_id']],
                'temporal_split': temporal_split[f['file_id']],
            })

    if n_workers <= 1:
        for fi, f in enumerate(tqdm(files, desc='building cache')):
            result = process_file(f, fir_taps)
            write_result(fi, f, result)
    else:
        file_by_id = {f['file_id']: (fi, f) for fi, f in enumerate(files)}
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = [executor.submit(_process_file_worker, f, fir_taps) for f in files]
            for fut in tqdm(as_completed(futures), total=len(futures), desc='building cache'):
                file_id, result = fut.result()
                fi, f = file_by_id[file_id]
                write_result(fi, f, result)

    vib_fir_mm.flush()
    vib_raw_mm.flush()
    temp_mm.flush()
    svm_mm.flush()
    labels_mm.flush()

    index_df = pd.DataFrame(index_rows).sort_values('window_id').reset_index(drop=True)
    index_df.to_parquet(os.path.join(cache_dir, 'index.parquet'), index=False)
    print(f'Cache written to {cache_dir}: {total_windows} windows, {len(files)} files.')
    return index_df
