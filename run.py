#!/usr/bin/env python3
# Main entry point for unzipping dataset, running preprocessing, training and evaluating.

import argparse
import glob
import json
import os
import zipfile

import torch

from src.cache import build_cache
from src.report import generate_results_report
from src.train import evaluate_trained_model, train_svm_baseline, train_two_phase
from src.utils import load_config

ROOT = os.path.dirname(os.path.abspath(__file__))
ZIP_PATH = os.path.join(ROOT, 'Vibration_Bearing_RuntoFailure.zip')
RAW_DIR = os.path.join(ROOT, 'data', 'raw')
CACHE_DIR = os.path.join(ROOT, 'data', 'cache')
CACHE_DIR_DRYRUN = os.path.join(ROOT, 'data', 'cache_dryrun')
REPORTS_DIR = os.path.join(ROOT, 'reports')
REPORTS_DIR_DRYRUN = os.path.join(ROOT, 'reports_dryrun')
CONFIGS_DIR = os.path.join(ROOT, 'configs')

DEEP_CONFIGS = ['baseline_vib_only.yaml', 'proposed_multimodal.yaml', 'ablation_no_fir.yaml']


def cmd_extract(args):
    os.makedirs(RAW_DIR, exist_ok=True)
    print(f'Extracting {ZIP_PATH} -> {RAW_DIR} ...')
    with zipfile.ZipFile(ZIP_PATH) as zf:
        members = zf.namelist()
        for i, m in enumerate(members):
            zf.extract(m, RAW_DIR)
            if (i + 1) % 20 == 0 or i == len(members) - 1:
                print(f'  extracted {i + 1}/{len(members)}')
    print('Extraction complete.')


def cmd_build_cache(args):
    cache_dir = CACHE_DIR_DRYRUN if args.dry_run else CACHE_DIR
    build_cache(RAW_DIR, cache_dir, dry_run=args.dry_run, n_workers=args.workers)


def _apply_dry_run_overrides(config):
    for phase in ('stratified', 'temporal'):
        if phase in config:
            config[phase]['epochs'] = min(config[phase]['epochs'], 2)
    config['batch_size'] = min(config.get('batch_size', 32), 4)
    config['num_workers'] = 0
    return config


def cmd_train(args):
    config = load_config(args.config)
    cache_dir = CACHE_DIR_DRYRUN if args.dry_run else CACHE_DIR
    output_dir = REPORTS_DIR_DRYRUN if args.dry_run else REPORTS_DIR
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if 'kernel' in config:  # SVM baseline config
        for split_type in ('stratified', 'temporal'):
            metrics = train_svm_baseline(cache_dir, output_dir, split_type=split_type,
                                          kernel=config['kernel'], C=config['C'], gamma=config['gamma'])
            print(f'SVM [{split_type}] test metrics:', json.dumps(metrics, indent=2))
    else:
        if args.dry_run:
            config = _apply_dry_run_overrides(config)
        results = train_two_phase(config, cache_dir, output_dir, device=device)
        print(json.dumps(results, indent=2, default=str))


def cmd_evaluate(args):
    config = load_config(args.config)
    cache_dir = CACHE_DIR_DRYRUN if args.dry_run else CACHE_DIR
    output_dir = REPORTS_DIR_DRYRUN if args.dry_run else REPORTS_DIR
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    results = evaluate_trained_model(config, cache_dir, output_dir, device=device)
    print(json.dumps(results, indent=2, default=str))


def cmd_run_all(args):
    if not os.path.isdir(RAW_DIR) or not glob.glob(os.path.join(RAW_DIR, 'LogFile_*.csv')):
        cmd_extract(args)

    cache_dir = CACHE_DIR_DRYRUN if args.dry_run else CACHE_DIR
    if not os.path.exists(os.path.join(cache_dir, 'index.parquet')):
        build_cache(RAW_DIR, cache_dir, dry_run=args.dry_run, n_workers=args.workers)

    output_dir = REPORTS_DIR_DRYRUN if args.dry_run else REPORTS_DIR
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    all_results = {}

    svm_stratified = train_svm_baseline(cache_dir, output_dir, split_type='stratified')
    svm_temporal = train_svm_baseline(cache_dir, output_dir, split_type='temporal')
    all_results['baseline_svm'] = {
        'stratified_test': svm_stratified,
        'temporal_test_70_100': svm_temporal,
    }

    for cfg_name in DEEP_CONFIGS:
        config = load_config(os.path.join(CONFIGS_DIR, cfg_name))
        if args.dry_run:
            config = _apply_dry_run_overrides(config)
        all_results[config['run_name']] = train_two_phase(config, cache_dir, output_dir, device=device)

    with open(os.path.join(output_dir, 'all_results.json'), 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

    generate_results_report(output_dir, all_results)


def build_parser():
    parser = argparse.ArgumentParser(description="Three-Stage Bearing Health Classification Pipeline")
    sub = parser.add_subparsers(dest='command', required=True)

    p_extract = sub.add_parser('extract', help='Unzip the raw dataset into data/raw/')
    p_extract.set_defaults(func=cmd_extract)

    p_cache = sub.add_parser('build-cache', help='Preprocess raw CSVs into the on-disk cache')
    p_cache.add_argument('--dry-run', action='store_true', help='Process only a handful of files')
    p_cache.add_argument('--workers', type=int, default=1, help='Parallel worker processes')
    p_cache.set_defaults(func=cmd_build_cache)

    p_train = sub.add_parser('train', help='Train one config (deep model or SVM baseline)')
    p_train.add_argument('--config', required=True, help='Path to a config YAML')
    p_train.add_argument('--dry-run', action='store_true', help='Use the dry-run cache, 2 epochs/phase')
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser('evaluate', help='Re-evaluate an already-trained deep model config')
    p_eval.add_argument('--config', required=True, help='Path to a config YAML')
    p_eval.add_argument('--dry-run', action='store_true')
    p_eval.set_defaults(func=cmd_evaluate)

    p_all = sub.add_parser('run-all', help='Full pipeline: extract, cache, train all configs, report')
    p_all.add_argument('--dry-run', action='store_true', help='Run on a minimal data subset')
    p_all.add_argument('--workers', type=int, default=1, help='Parallel worker processes for build-cache')
    p_all.set_defaults(func=cmd_run_all)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
