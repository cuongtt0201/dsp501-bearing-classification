# Dataset module: loads the on-disk cache built by src/cache.py and exposes
# train/val/test splits (stratified or temporal) as PyTorch Datasets.

import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class BearingDataset(Dataset):
    """
    Wraps memmapped cache arrays (vib_fir.npy / vib_raw.npy, temp.npy, labels.npy)
    for a fixed list of window_ids. Returns (vibration_spectrogram, temp_features,
    label, file_id) per item; the temp branch is simply ignored by vibration-only
    models.
    """

    def __init__(self, cache_dir, window_ids, file_ids, use_fir=True):
        super().__init__()
        self.cache_dir = cache_dir
        self.window_ids = np.asarray(window_ids)
        self.file_ids = np.asarray(file_ids)
        self.use_fir = use_fir
        self._vib = None
        self._temp = None
        self._labels = None

    def _lazy_load(self):
        # Reopen memmaps per worker process to avoid pickling issues with DataLoader workers.
        if self._vib is None:
            vib_name = 'vib_fir.npy' if self.use_fir else 'vib_raw.npy'
            self._vib = np.load(os.path.join(self.cache_dir, vib_name), mmap_mode='r')
            self._temp = np.load(os.path.join(self.cache_dir, 'temp.npy'), mmap_mode='r')
            self._labels = np.load(os.path.join(self.cache_dir, 'labels.npy'), mmap_mode='r')

    def __len__(self):
        return len(self.window_ids)

    def __getitem__(self, idx):
        self._lazy_load()
        wid = int(self.window_ids[idx])
        vib = torch.from_numpy(np.array(self._vib[wid], dtype=np.float32))
        temp = torch.from_numpy(np.array(self._temp[wid], dtype=np.float32))
        label = int(self._labels[wid])
        file_id = int(self.file_ids[idx])
        return vib, temp, label, file_id


def _load_index(cache_dir):
    return pd.read_parquet(os.path.join(cache_dir, 'index.parquet'))


def get_dataset_splits(cache_dir, split_type='temporal', use_fir=True):
    """
    Returns (train, val, test) BearingDatasets based on the split type
    ('stratified' or 'temporal').
    """
    index = _load_index(cache_dir)
    split_col = 'stratified_split' if split_type == 'stratified' else 'temporal_split'
    datasets = []
    for subset in ('train', 'val', 'test'):
        sub = index[index[split_col] == subset]
        datasets.append(BearingDataset(
            cache_dir, sub['window_id'].to_numpy(), sub['file_id'].to_numpy(), use_fir=use_fir))
    return tuple(datasets)


def get_full_dataset(cache_dir, use_fir=True):
    """All windows across all 129 files, for full-lifecycle [0,100]% evaluation."""
    index = _load_index(cache_dir)
    return BearingDataset(
        cache_dir, index['window_id'].to_numpy(), index['file_id'].to_numpy(), use_fir=use_fir)


def get_ttf_slice_dataset(cache_dir, ttf_min, ttf_max, use_fir=True):
    """All windows whose file TTF% falls in [ttf_min, ttf_max], for sub-slice evaluation."""
    index = _load_index(cache_dir)
    sub = index[(index['ttf_pct'] >= ttf_min) & (index['ttf_pct'] <= ttf_max)]
    return BearingDataset(
        cache_dir, sub['window_id'].to_numpy(), sub['file_id'].to_numpy(), use_fir=use_fir)


def load_svm_arrays(cache_dir, split_type='stratified'):
    """
    Loads handcrafted 8-D SVM features + labels + file_ids for each split,
    as plain numpy arrays (no torch), for use with scikit-learn.
    Returns dict: {'train': (X, y, file_ids), 'val': (...), 'test': (...)}
    """
    index = _load_index(cache_dir)
    svm = np.load(os.path.join(cache_dir, 'svm.npy'), mmap_mode='r')
    labels = np.load(os.path.join(cache_dir, 'labels.npy'), mmap_mode='r')
    split_col = 'stratified_split' if split_type == 'stratified' else 'temporal_split'

    out = {}
    for subset in ('train', 'val', 'test'):
        sub = index[index[split_col] == subset]
        wids = sub['window_id'].to_numpy()
        X = np.array(svm[wids])
        y = np.array(labels[wids])
        file_ids = sub['file_id'].to_numpy()
        out[subset] = (X, y, file_ids)
    return out
