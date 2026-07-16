# Training, validation, and evaluation loops.

import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader

from .dataset import get_dataset_splits, get_full_dataset, get_ttf_slice_dataset, load_svm_arrays
from .models import LateFusionClassifier
from .utils import compute_metrics, plot_confusion_matrix, plot_training_curves, seed_everything

CLASS_NAMES = ['Healthy', 'Degrading', 'Fault']
TEMPORAL_SUB_SLICES = {'70_90': (0.70, 0.90), '85_100': (0.85, 1.00), '90_100': (0.90, 1.00)}


def build_model(config):
    return LateFusionClassifier(num_classes=3, modality=config['modality'])


def make_loader(dataset, batch_size, shuffle, num_workers=4):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                       num_workers=num_workers, pin_memory=True, drop_last=False)


def run_epoch(model, loader, device, optimizer=None, scaler=None, modality='multimodal'):
    is_train = optimizer is not None
    model.train(is_train)
    use_amp = (device.type == 'cuda')
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    n = 0
    with torch.set_grad_enabled(is_train):
        for vib, temp, label, _file_id in loader:
            vib = vib.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            temp_arg = temp.to(device, non_blocking=True) if modality == 'multimodal' else None

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(vib, temp_arg)
                loss = criterion(logits, label)

            if is_train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            bs = label.size(0)
            total_loss += loss.item() * bs
            n += bs
    return total_loss / max(n, 1)


@torch.no_grad()
def collect_predictions(model, loader, device, modality='multimodal'):
    model.eval()
    all_logits, all_labels, all_file_ids = [], [], []
    for vib, temp, label, file_id in loader:
        vib = vib.to(device, non_blocking=True)
        temp_arg = temp.to(device, non_blocking=True) if modality == 'multimodal' else None
        logits = model(vib, temp_arg)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(label.numpy())
        all_file_ids.append(file_id.numpy())
    if not all_logits:
        return np.empty((0, 3)), np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int64)
    return (np.concatenate(all_logits), np.concatenate(all_labels), np.concatenate(all_file_ids))


def aggregate_file_wise(logits, labels, file_ids, aggregation='mean_logits', max_windows_per_file=None):
    """
    Aggregate window-level logits/labels to one prediction per source file.
    A 1.0s/50%-overlap window scheme yields ~150 highly-correlated windows per
    file; averaging over all of them saturates file-level accuracy to a
    ceiling that erases genuine model differences (verified empirically: ~98%
    window-level accuracy still aggregates to 100% file accuracy over 150
    windows). Following the reference paper ("temporal validation uses at
    most 50 windows per file"), max_windows_per_file deterministically
    subsamples each file down to that many windows before aggregating, so
    file-level metrics stay informative.
    """
    unique_files = np.unique(file_ids)
    y_true, y_pred = [], []
    for fid in unique_files:
        idxs = np.flatnonzero(file_ids == fid)
        if max_windows_per_file is not None and len(idxs) > max_windows_per_file:
            rng = np.random.RandomState(int(fid))  # deterministic per file, reproducible
            idxs = rng.choice(idxs, size=max_windows_per_file, replace=False)
        file_logits = logits[idxs]
        file_label = labels[idxs][0]  # constant within a file
        if aggregation == 'mean_logits':
            pred = int(np.argmax(file_logits.mean(axis=0)))
        elif aggregation == 'majority_vote':
            window_preds = file_logits.argmax(axis=1)
            counts = np.bincount(window_preds, minlength=file_logits.shape[1])
            pred = int(np.argmax(counts))
        else:
            raise ValueError(f'Unknown aggregation: {aggregation}')
        y_true.append(int(file_label))
        y_pred.append(pred)
    return y_true, y_pred


def evaluate_model(model, loader, device, modality='multimodal', aggregation='mean_logits',
                    class_names=CLASS_NAMES, max_windows_per_file=50):
    """
    Evaluate the model using file-wise aggregation ('mean_logits' or
    'majority_vote'), capped at `max_windows_per_file` windows per file (see
    aggregate_file_wise). Also reports raw window-level metrics (no
    aggregation at all) under 'window' - on this dataset even a 50-window cap
    still saturates file-level accuracy to ~100% for all deep-model variants
    (verified empirically), so window-level Macro-F1/per-class F1 is the
    signal that actually differentiates baseline/proposed/ablation models.
    """
    empty = {'accuracy': None, 'macro_f1_present': None, 'present_classes': [],
              'per_class': {}, 'confusion_matrix': [[0] * len(class_names)] * len(class_names)}
    logits, labels, file_ids = collect_predictions(model, loader, device, modality)
    if len(labels) == 0:
        return {**empty, 'window_accuracy': None, 'window': empty}

    window_preds = logits.argmax(axis=1)
    window_metrics = compute_metrics(labels, window_preds, class_names)

    y_true, y_pred = aggregate_file_wise(logits, labels, file_ids, aggregation, max_windows_per_file)
    metrics = compute_metrics(y_true, y_pred, class_names)
    metrics['window_accuracy'] = window_metrics['accuracy']
    metrics['window'] = window_metrics
    return metrics


def train_model(model, train_loader, val_loader, config, device, checkpoint_path, phase_name=''):
    """
    Train model using the specified config parameters (AdamW, optional cosine
    schedule, mixed precision). Saves the best-val-Macro-F1 checkpoint to
    checkpoint_path. Returns (train_losses, val_losses, best_val_macro_f1).
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    epochs = config['epochs']
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
                 if config.get('schedule') == 'cosine' else None)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == 'cuda'))
    modality = config['modality']

    train_losses, val_losses = [], []
    best_macro_f1 = -1.0
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    for epoch in range(epochs):
        t0 = time.time()
        train_loss = run_epoch(model, train_loader, device, optimizer, scaler, modality)
        val_loss = run_epoch(model, val_loader, device, None, None, modality)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        val_metrics = evaluate_model(model, val_loader, device, modality, aggregation='mean_logits')
        # File-level macro-F1 saturates to ~1.0 almost immediately on this dataset (many
        # correlated windows/file), which makes it useless for picking the best epoch -
        # window-level macro-F1 is the more sensitive signal against overfitting.
        val_macro_f1 = val_metrics['window']['macro_f1_present'] or 0.0

        if scheduler is not None:
            scheduler.step()

        improved = val_macro_f1 >= best_macro_f1
        if improved:
            best_macro_f1 = val_macro_f1
            torch.save(model.state_dict(), checkpoint_path)

        print(f'[{phase_name}] epoch {epoch + 1}/{epochs} '
              f'train_loss={train_loss:.4f} val_loss={val_loss:.4f} '
              f'val_macro_f1={val_macro_f1:.4f}{" *" if improved else ""} '
              f'({time.time() - t0:.1f}s)')

    if best_macro_f1 < 0:
        torch.save(model.state_dict(), checkpoint_path)
    return train_losses, val_losses, best_macro_f1


def train_two_phase(config, cache_dir, output_dir, device=None):
    """
    Runs the full two-phase protocol for one deep-model config: Phase A
    (file-wise stratified pretrain) then Phase B (temporal fine-tune,
    initialized from Phase A's best checkpoint). Evaluates on stratified
    test, temporal test + sub-slices, and full-range [0,100]%. Writes
    metrics.json, confusion matrices, and training curves to
    <output_dir>/<run_name>/.
    """
    seed_everything(42)
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_fir = config.get('use_fir', True)
    modality = config['modality']
    batch_size = config.get('batch_size', 32)
    num_workers = config.get('num_workers', 4)

    run_dir = os.path.join(output_dir, config['run_name'])
    os.makedirs(run_dir, exist_ok=True)
    results = {}

    # ---- Phase A: file-wise stratified pretrain ----
    train_ds, val_ds, test_ds = get_dataset_splits(cache_dir, split_type='stratified', use_fir=use_fir)
    train_loader = make_loader(train_ds, batch_size, True, num_workers)
    val_loader = make_loader(val_ds, batch_size, False, num_workers)
    test_loader = make_loader(test_ds, batch_size, False, num_workers)

    model = build_model(config).to(device)
    ckpt_a = os.path.join(run_dir, 'phase_a_best.pt')
    phase_a_cfg = dict(config['stratified'], modality=modality)
    tl_a, vl_a, best_f1_a = train_model(
        model, train_loader, val_loader, phase_a_cfg, device, ckpt_a, phase_name='phase_A_stratified')
    plot_training_curves(tl_a, vl_a, os.path.join(run_dir, 'phase_a_curves.png'))
    results['phase_a_best_val_macro_f1'] = best_f1_a

    model.load_state_dict(torch.load(ckpt_a, map_location=device))
    stratified_test_metrics = evaluate_model(model, test_loader, device, modality, 'mean_logits')
    results['stratified_test'] = stratified_test_metrics
    plot_confusion_matrix(stratified_test_metrics['confusion_matrix'], CLASS_NAMES,
                           os.path.join(run_dir, 'stratified_test_cm.png'))

    # ---- Phase B: temporal fine-tune, initialized from Phase A ----
    train_ds_t, val_ds_t, test_ds_t = get_dataset_splits(cache_dir, split_type='temporal', use_fir=use_fir)
    train_loader_t = make_loader(train_ds_t, batch_size, True, num_workers)
    val_loader_t = make_loader(val_ds_t, batch_size, False, num_workers)
    test_loader_t = make_loader(test_ds_t, batch_size, False, num_workers)

    ckpt_b = os.path.join(run_dir, 'phase_b_best.pt')
    phase_b_cfg = dict(config['temporal'], modality=modality)
    tl_b, vl_b, best_f1_b = train_model(
        model, train_loader_t, val_loader_t, phase_b_cfg, device, ckpt_b, phase_name='phase_B_temporal')
    plot_training_curves(tl_b, vl_b, os.path.join(run_dir, 'phase_b_curves.png'))
    results['phase_b_best_val_macro_f1'] = best_f1_b

    model.load_state_dict(torch.load(ckpt_b, map_location=device))

    temporal_test_metrics = evaluate_model(model, test_loader_t, device, modality, 'mean_logits')
    results['temporal_test_70_100'] = temporal_test_metrics
    plot_confusion_matrix(temporal_test_metrics['confusion_matrix'], CLASS_NAMES,
                           os.path.join(run_dir, 'temporal_test_cm.png'))

    for name, (lo, hi) in TEMPORAL_SUB_SLICES.items():
        slice_ds = get_ttf_slice_dataset(cache_dir, lo, hi, use_fir=use_fir)
        if len(slice_ds) == 0:
            continue
        slice_loader = make_loader(slice_ds, batch_size, False, num_workers)
        results[f'temporal_slice_{name}'] = evaluate_model(model, slice_loader, device, modality, 'mean_logits')

    full_ds = get_full_dataset(cache_dir, use_fir=use_fir)
    full_loader = make_loader(full_ds, batch_size, False, num_workers)
    full_range_majority = evaluate_model(model, full_loader, device, modality, 'majority_vote')
    full_range_meanlogit = evaluate_model(model, full_loader, device, modality, 'mean_logits')
    results['full_range_majority_vote'] = full_range_majority
    results['full_range_mean_logits'] = full_range_meanlogit
    plot_confusion_matrix(full_range_majority['confusion_matrix'], CLASS_NAMES,
                           os.path.join(run_dir, 'full_range_majority_cm.png'))

    with open(os.path.join(run_dir, 'metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)

    return results


def evaluate_trained_model(config, cache_dir, output_dir, device=None):
    """
    Re-runs the full evaluation suite (stratified test, temporal test +
    sub-slices, full-range) for a deep-model config whose Phase B checkpoint
    already exists, without retraining. Overwrites metrics.json/plots.
    """
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_fir = config.get('use_fir', True)
    modality = config['modality']
    batch_size = config.get('batch_size', 32)
    num_workers = config.get('num_workers', 4)

    run_dir = os.path.join(output_dir, config['run_name'])
    ckpt_b = os.path.join(run_dir, 'phase_b_best.pt')
    if not os.path.exists(ckpt_b):
        raise FileNotFoundError(f'No checkpoint found at {ckpt_b}; run training first.')

    model = build_model(config).to(device)
    model.load_state_dict(torch.load(ckpt_b, map_location=device))
    results = {}

    _, _, test_ds = get_dataset_splits(cache_dir, split_type='stratified', use_fir=use_fir)
    test_loader = make_loader(test_ds, batch_size, False, num_workers)
    results['stratified_test'] = evaluate_model(model, test_loader, device, modality, 'mean_logits')

    _, _, test_ds_t = get_dataset_splits(cache_dir, split_type='temporal', use_fir=use_fir)
    test_loader_t = make_loader(test_ds_t, batch_size, False, num_workers)
    temporal_test_metrics = evaluate_model(model, test_loader_t, device, modality, 'mean_logits')
    results['temporal_test_70_100'] = temporal_test_metrics
    plot_confusion_matrix(temporal_test_metrics['confusion_matrix'], CLASS_NAMES,
                           os.path.join(run_dir, 'temporal_test_cm.png'))

    for name, (lo, hi) in TEMPORAL_SUB_SLICES.items():
        slice_ds = get_ttf_slice_dataset(cache_dir, lo, hi, use_fir=use_fir)
        if len(slice_ds) == 0:
            continue
        slice_loader = make_loader(slice_ds, batch_size, False, num_workers)
        results[f'temporal_slice_{name}'] = evaluate_model(model, slice_loader, device, modality, 'mean_logits')

    full_ds = get_full_dataset(cache_dir, use_fir=use_fir)
    full_loader = make_loader(full_ds, batch_size, False, num_workers)
    results['full_range_majority_vote'] = evaluate_model(model, full_loader, device, modality, 'majority_vote')
    results['full_range_mean_logits'] = evaluate_model(model, full_loader, device, modality, 'mean_logits')
    plot_confusion_matrix(results['full_range_majority_vote']['confusion_matrix'], CLASS_NAMES,
                           os.path.join(run_dir, 'full_range_majority_cm.png'))

    with open(os.path.join(run_dir, 'metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)
    return results


def _svm_eval(clf, scaler, X, y, file_ids, run_dir, plot_name, max_windows_per_file=50):
    X_s = scaler.transform(X)
    window_preds = clf.predict(X_s)
    window_metrics = compute_metrics(y, window_preds, CLASS_NAMES)

    y_true, y_pred = [], []
    for fid in np.unique(file_ids):
        idxs = np.flatnonzero(file_ids == fid)
        if max_windows_per_file is not None and len(idxs) > max_windows_per_file:
            rng = np.random.RandomState(int(fid))
            idxs = rng.choice(idxs, size=max_windows_per_file, replace=False)
        counts = np.bincount(window_preds[idxs], minlength=len(CLASS_NAMES))
        y_pred.append(int(np.argmax(counts)))
        y_true.append(int(y[idxs][0]))
    metrics = compute_metrics(y_true, y_pred, CLASS_NAMES)
    metrics['window_accuracy'] = window_metrics['accuracy']
    metrics['window'] = window_metrics
    plot_confusion_matrix(metrics['confusion_matrix'], CLASS_NAMES, os.path.join(run_dir, plot_name))
    return metrics


def train_svm_baseline(cache_dir, output_dir, kernel='rbf', C=1.0, gamma='scale'):
    """
    Trains a single SVM on 8-D handcrafted vibration features from the
    file-wise STRATIFIED train split (the only split with balanced class
    representation - the temporal train slice [0,60)% TTF is 100% Healthy,
    so an SVM fit there would only ever see one class). Evaluates with
    file-wise majority-vote aggregation on both the stratified test set and
    the temporal [70,100]% test set, mirroring the deep model's protocol
    where Phase A (stratified) is the sole source of balanced supervision.
    """
    strat_data = load_svm_arrays(cache_dir, split_type='stratified')
    X_train, y_train, _ = strat_data['train']

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    clf = SVC(kernel=kernel, C=C, gamma=gamma, random_state=42)
    clf.fit(X_train_s, y_train)

    run_dir = os.path.join(output_dir, 'baseline_svm')
    os.makedirs(run_dir, exist_ok=True)

    results = {}
    X_test, y_test, fid_test = strat_data['test']
    results['stratified_test'] = _svm_eval(clf, scaler, X_test, y_test, fid_test, run_dir, 'stratified_test_cm.png')

    temp_data = load_svm_arrays(cache_dir, split_type='temporal')
    X_test_t, y_test_t, fid_test_t = temp_data['test']
    results['temporal_test_70_100'] = _svm_eval(
        clf, scaler, X_test_t, y_test_t, fid_test_t, run_dir, 'temporal_test_cm.png')

    with open(os.path.join(run_dir, 'metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)

    return results
