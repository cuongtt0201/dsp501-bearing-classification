# Generates a paper-style Markdown comparison report from collected run results.

import os


def _fmt(x):
    return f'{x:.4f}' if isinstance(x, (int, float)) else 'N/A'


def generate_results_report(output_dir, all_results):
    lines = ['# Results Summary', '']
    lines.append('Comparison across the SVM baseline, vibration-only CNN baseline, the proposed')
    lines.append('multi-modal model, and the no-FIR ablation. Macro-F1 is computed only over classes')
    lines.append('present in the evaluated slice (see `src/utils.py:compute_metrics`).')
    lines.append('')

    lines.append('## Stratified split (development, 60/20/20 file-wise)')
    lines.append('')
    lines.append('| Method | Accuracy | Macro-F1 |')
    lines.append('|---|---|---|')
    for name, res in all_results.items():
        m = res.get('stratified_test') if res else None
        if not m or m.get('accuracy') is None:
            continue
        lines.append(f"| {name} | {_fmt(m['accuracy'])} | {_fmt(m['macro_f1_present'])} |")
    lines.append('')

    lines.append('## Temporal split [70,100]% TTF (deployment-oriented, present-class metrics)')
    lines.append('')
    lines.append('| Method | Accuracy | Macro-F1 (present) | Degrading F1 | Fault F1 |')
    lines.append('|---|---|---|---|---|')
    for name, res in all_results.items():
        m = res.get('temporal_test_70_100') if res else None
        if not m or m.get('accuracy') is None:
            continue
        deg_f1 = m['per_class'].get('Degrading', {}).get('f1')
        fault_f1 = m['per_class'].get('Fault', {}).get('f1')
        lines.append(f"| {name} | {_fmt(m['accuracy'])} | {_fmt(m['macro_f1_present'])} "
                      f"| {_fmt(deg_f1)} | {_fmt(fault_f1)} |")
    lines.append('')

    lines.append('## Temporal sub-slices (present-class metrics)')
    lines.append('')
    lines.append('| Method | Slice | Accuracy | Macro-F1 (present) | Degrading F1 | Fault F1 |')
    lines.append('|---|---|---|---|---|---|')
    for name, res in all_results.items():
        if not res:
            continue
        for slice_name in ('temporal_slice_70_90', 'temporal_slice_85_100', 'temporal_slice_90_100'):
            m = res.get(slice_name)
            if not m or m.get('accuracy') is None:
                continue
            deg_f1 = m['per_class'].get('Degrading', {}).get('f1')
            fault_f1 = m['per_class'].get('Fault', {}).get('f1')
            label = slice_name.replace('temporal_slice_', '').replace('_', '-') + '%'
            lines.append(f"| {name} | {label} | {_fmt(m['accuracy'])} | {_fmt(m['macro_f1_present'])} "
                          f"| {_fmt(deg_f1)} | {_fmt(fault_f1)} |")
    lines.append('')

    lines.append('## Full-range [0,100]% TTF (file-wise majority vote)')
    lines.append('')
    lines.append('| Method | Accuracy | Macro-F1 |')
    lines.append('|---|---|---|')
    for name, res in all_results.items():
        m = res.get('full_range_majority_vote') if res else None
        if not m or m.get('accuracy') is None:
            continue
        lines.append(f"| {name} | {_fmt(m['accuracy'])} | {_fmt(m['macro_f1_present'])} |")
    lines.append('')

    out_path = os.path.join(output_dir, 'RESULTS.md')
    os.makedirs(output_dir, exist_ok=True)
    with open(out_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'Wrote {out_path}')
    return out_path
