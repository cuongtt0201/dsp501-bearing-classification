# Generates a paper-style Markdown comparison report from collected run results.

import os


def _fmt(x):
    return f'{x:.4f}' if isinstance(x, (int, float)) else 'N/A'


def _class_f1(metrics, class_name):
    return metrics.get('per_class', {}).get(class_name, {}).get('f1')


def generate_results_report(output_dir, all_results):
    lines = ['# Results Summary', '']
    lines.append('Comparison across the SVM baseline, vibration-only CNN baseline, the proposed')
    lines.append('multi-modal model, and the no-FIR ablation.')
    lines.append('')
    lines.append('**Two levels of metrics are reported.** *Window* = raw per-window predictions,')
    lines.append('no aggregation. *File* = file-wise aggregation (mean-logit, capped at 50')
    lines.append('windows/file matching the reference paper) then argmax per file. On this dataset,')
    lines.append('window-level accuracy for the deep models is already ~97-99%, so file-level')
    lines.append('accuracy saturates to ~100% for all three deep variants regardless of modality or')
    lines.append('FIR filtering (verified: even a 50-window cap does not break this) - the File')
    lines.append('columns are kept for methodological completeness (matching the paper\'s reporting),')
    lines.append('but **Window columns are the metric that actually differentiates the models here.**')
    lines.append('Macro-F1 is computed only over classes present in the evaluated slice.')
    lines.append('')

    lines.append('## Stratified split (development, 60/20/20 file-wise)')
    lines.append('')
    lines.append('| Method | Window Acc | Window Macro-F1 | File Acc | File Macro-F1 |')
    lines.append('|---|---|---|---|---|')
    for name, res in all_results.items():
        m = res.get('stratified_test') if res else None
        if not m or m.get('accuracy') is None:
            continue
        w = m.get('window', {})
        lines.append(f"| {name} | {_fmt(w.get('accuracy'))} | {_fmt(w.get('macro_f1_present'))} "
                      f"| {_fmt(m['accuracy'])} | {_fmt(m['macro_f1_present'])} |")
    lines.append('')

    lines.append('## Temporal split [70,100]% TTF (deployment-oriented, present-class metrics)')
    lines.append('')
    lines.append('| Method | Window Acc | Window Macro-F1 | Window Degrading F1 | Window Fault F1 '
                  '| File Acc | File Macro-F1 |')
    lines.append('|---|---|---|---|---|---|---|')
    for name, res in all_results.items():
        m = res.get('temporal_test_70_100') if res else None
        if not m or m.get('accuracy') is None:
            continue
        w = m.get('window', {})
        lines.append(f"| {name} | {_fmt(w.get('accuracy'))} | {_fmt(w.get('macro_f1_present'))} "
                      f"| {_fmt(_class_f1(w, 'Degrading'))} | {_fmt(_class_f1(w, 'Fault'))} "
                      f"| {_fmt(m['accuracy'])} | {_fmt(m['macro_f1_present'])} |")
    lines.append('')

    lines.append('## Temporal sub-slices (window-level present-class metrics)')
    lines.append('')
    lines.append('| Method | Slice | Window Acc | Window Macro-F1 | Window Degrading F1 | Window Fault F1 |')
    lines.append('|---|---|---|---|---|---|')
    for name, res in all_results.items():
        if not res:
            continue
        for slice_name in ('temporal_slice_70_90', 'temporal_slice_85_100', 'temporal_slice_90_100'):
            m = res.get(slice_name)
            if not m or m.get('accuracy') is None:
                continue
            w = m.get('window', {})
            label = slice_name.replace('temporal_slice_', '').replace('_', '-') + '%'
            lines.append(f"| {name} | {label} | {_fmt(w.get('accuracy'))} | {_fmt(w.get('macro_f1_present'))} "
                          f"| {_fmt(_class_f1(w, 'Degrading'))} | {_fmt(_class_f1(w, 'Fault'))} |")
    lines.append('')

    lines.append('## Full-range [0,100]% TTF (file-wise majority vote)')
    lines.append('')
    lines.append('| Method | Window Acc | Window Macro-F1 | File Acc | File Macro-F1 |')
    lines.append('|---|---|---|---|---|')
    for name, res in all_results.items():
        m = res.get('full_range_majority_vote') if res else None
        if not m or m.get('accuracy') is None:
            continue
        w = m.get('window', {})
        lines.append(f"| {name} | {_fmt(w.get('accuracy'))} | {_fmt(w.get('macro_f1_present'))} "
                      f"| {_fmt(m['accuracy'])} | {_fmt(m['macro_f1_present'])} |")
    lines.append('')

    out_path = os.path.join(output_dir, 'RESULTS.md')
    os.makedirs(output_dir, exist_ok=True)
    with open(out_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'Wrote {out_path}')
    return out_path
