#!/usr/bin/env python3
"""
Builds the HTML slide deck (report/slides_html/slides.html) with data-driven SVG
charts generated from the real cache/results, then it can be printed to PDF with
headless Chrome (see build.sh in this directory).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'report', 'slides_html', 'slides.html')
sys.path.insert(0, ROOT)

# ---------- palette (validated: green/yellow/red pass CVD checks; yellow carries
# a contrast WARN so stage marks always ship with visible direct labels) ----------
INK, INK2, MUTED = '#0b0b0b', '#52514e', '#898781'
GRID, BASE = '#e1e0d9', '#c3c2b7'
SURFACE, PAGE = '#fcfcfb', '#f9f9f7'
BLUE, BLUE_D = '#2a78d6', '#184f95'
C_H, C_D, C_F = '#008300', '#eda100', '#e34948'   # Healthy / Degrading / Fault
C_H_EDGE, C_D_EDGE, C_F_EDGE = '#005a00', '#a86f00', '#a32724'

STAGE = {0: (C_H, C_H_EDGE, 'Healthy'), 1: (C_D, C_D_EDGE, 'Degrading'), 2: (C_F, C_F_EDGE, 'Fault')}


def load_data():
    idx = pd.read_parquet(os.path.join(ROOT, 'data/cache/index.parquet'))
    temp = np.load(os.path.join(ROOT, 'data/cache/temp.npy'), mmap_mode='r')
    rows = []
    for fid, sub in idx.groupby('file_id'):
        wids = sub['window_id'].to_numpy()
        rows.append((fid, sub['ttf_pct'].iloc[0], float(np.mean(temp[wids, 0])),
                      float(np.mean(temp[wids, 3])), int(sub['label'].iloc[0])))
    files = pd.DataFrame(rows, columns=['fid', 'ttf', 't_bearing', 't_atm', 'label'])

    err_csv = os.path.join(ROOT, 'reports/proposed_multimodal/per_file_errors.csv')
    if os.path.exists(err_csv):
        errs = pd.read_csv(err_csv)
    else:
        import torch
        from src.dataset import get_full_dataset
        from src.models import LateFusionClassifier
        from src.train import make_loader, collect_predictions
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = LateFusionClassifier(num_classes=3, modality='multimodal').to(device)
        model.load_state_dict(torch.load(
            os.path.join(ROOT, 'reports/proposed_multimodal/phase_b_best.pt'), map_location=device))
        loader = make_loader(get_full_dataset(os.path.join(ROOT, 'data/cache'), use_fir=True), 64, False, 4)
        logits, labels, file_ids = collect_predictions(model, loader, device, 'multimodal')
        preds = logits.argmax(axis=1)
        e = [(fid, (preds[file_ids == fid] != labels[file_ids == fid]).mean()) for fid in np.unique(file_ids)]
        errs = pd.DataFrame(e, columns=['fid', 'err'])
        errs.to_csv(err_csv, index=False)
    files = files.merge(errs, on='fid')

    metrics = json.load(open(os.path.join(ROOT, 'reports/all_results.json')))
    return files, metrics


# ---------------- SVG helpers ----------------
def svg_temp_chart(files, w=1010, h=330):
    ml, mr, mt, mb = 52, 14, 14, 40
    pw, ph = w - ml - mr, h - mt - mb
    x = lambda ttf: ml + ttf * pw
    ymin, ymax = 20, 112
    y = lambda t: mt + (1 - (t - ymin) / (ymax - ymin)) * ph
    parts = [f'<svg viewBox="0 0 {w} {h}" font-family="system-ui,Segoe UI,sans-serif">']
    for gv in (40, 60, 80, 100):
        parts.append(f'<line x1="{ml}" y1="{y(gv):.1f}" x2="{w-mr}" y2="{y(gv):.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ml-8}" y="{y(gv)+4:.1f}" text-anchor="end" font-size="13" fill="{MUTED}">{gv}°C</text>')
    for bx, lbl in ((0.60, '60% · H/D'), (0.90, '90% · D/F')):
        parts.append(f'<line x1="{x(bx):.1f}" y1="{mt}" x2="{x(bx):.1f}" y2="{h-mb}" stroke="{INK2}" stroke-width="1.4" stroke-dasharray="5 4"/>')
        parts.append(f'<text x="{x(bx)+6:.1f}" y="{mt+14}" font-size="12.5" fill="{INK2}">{lbl}</text>')
    ap = ' '.join(f'{x(r.ttf):.1f},{y(r.t_atm):.1f}' for r in files.itertuples())
    parts.append(f'<polyline points="{ap}" fill="none" stroke="{MUTED}" stroke-width="2"/>')
    for r in files.itertuples():
        c, edge, _ = STAGE[r.label]
        parts.append(f'<circle cx="{x(r.ttf):.1f}" cy="{y(r.t_bearing):.1f}" r="4.5" fill="{c}" stroke="{edge}" stroke-width="1.2"/>')
    parts.append(f'<line x1="{ml}" y1="{h-mb}" x2="{w-mr}" y2="{h-mb}" stroke="{BASE}" stroke-width="1.4"/>')
    for tv in (0, 20, 40, 60, 80, 100):
        parts.append(f'<text x="{x(tv/100):.1f}" y="{h-mb+20}" text-anchor="middle" font-size="13" fill="{MUTED}">{tv}%</text>')
    parts.append(f'<text x="{ml+pw/2}" y="{h-4}" text-anchor="middle" font-size="13.5" fill="{INK2}">Normalized time-to-failure (TTF %)</text>')
    parts.append(f'<text x="{x(0.02)}" y="{y(30)}" font-size="13" fill="{MUTED}">Atmospheric (flat ≈25°C)</text>')
    parts.append('</svg>')
    return ''.join(parts)


def svg_error_chart(files, w=1010, h=300):
    ml, mr, mt, mb = 52, 14, 16, 40
    pw, ph = w - ml - mr, h - mt - mb
    x = lambda ttf: ml + ttf * pw
    emax = 42
    y = lambda e: mt + (1 - min(e, emax) / emax) * ph
    parts = [f'<svg viewBox="0 0 {w} {h}" font-family="system-ui,Segoe UI,sans-serif">']
    for gv in (10, 20, 30, 40):
        parts.append(f'<line x1="{ml}" y1="{y(gv):.1f}" x2="{w-mr}" y2="{y(gv):.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ml-8}" y="{y(gv)+4:.1f}" text-anchor="end" font-size="13" fill="{MUTED}">{gv}%</text>')
    for bx in (0.60, 0.90):
        parts.append(f'<line x1="{x(bx):.1f}" y1="{mt}" x2="{x(bx):.1f}" y2="{h-mb}" stroke="{INK2}" stroke-width="1.4" stroke-dasharray="5 4"/>')
    parts.append(f'<text x="{x(0.60)+5:.1f}" y="{mt+13}" font-size="12.5" fill="{INK2}">H/D boundary</text>')
    parts.append(f'<text x="{x(0.90)+5:.1f}" y="{mt+13}" font-size="12.5" fill="{INK2}">D/F boundary</text>')
    for r in files.itertuples():
        c, edge, _ = STAGE[r.label]
        e = r.err * 100
        if e <= 0:
            continue
        parts.append(f'<rect x="{x(r.ttf)-2.6:.1f}" y="{y(e):.1f}" width="5.2" height="{(h-mb)-y(e):.1f}" rx="2" fill="{c}" stroke="{edge}" stroke-width="0.8"/>')
    parts.append(f'<line x1="{ml}" y1="{h-mb}" x2="{w-mr}" y2="{h-mb}" stroke="{BASE}" stroke-width="1.4"/>')
    for tv in (0, 20, 40, 60, 80, 100):
        parts.append(f'<text x="{x(tv/100):.1f}" y="{h-mb+20}" text-anchor="middle" font-size="13" fill="{MUTED}">{tv}%</text>')
    parts.append(f'<text x="{ml+pw/2}" y="{h-4}" text-anchor="middle" font-size="13.5" fill="{INK2}">Normalized time-to-failure (TTF %) — bar height = misclassified windows in that file</text>')
    parts.append('</svg>')
    return ''.join(parts)


def svg_results_dotplot(metrics, w=1010, h=280):
    rows = [
        ('SVM (8-D handcrafted)', metrics['baseline_svm']['temporal_test_70_100']['window']['macro_f1_present'], MUTED, False),
        ('Vibration-only CNN', metrics['baseline_vib_only']['temporal_test_70_100']['window']['macro_f1_present'], BLUE, False),
        ('Proposed multi-modal', metrics['proposed_multimodal']['temporal_test_70_100']['window']['macro_f1_present'], BLUE_D, True),
        ('Multi-modal, no FIR', metrics['ablation_no_fir']['temporal_test_70_100']['window']['macro_f1_present'], BLUE, False),
    ]
    ml, mr, mt, mb = 250, 90, 18, 38
    pw = w - ml - mr
    vmin, vmax = 0.70, 1.00
    x = lambda v: ml + (v - vmin) / (vmax - vmin) * pw
    rh = (h - mt - mb) / len(rows)
    parts = [f'<svg viewBox="0 0 {w} {h}" font-family="system-ui,Segoe UI,sans-serif">']
    for gv in (0.70, 0.80, 0.90, 1.00):
        parts.append(f'<line x1="{x(gv):.1f}" y1="{mt}" x2="{x(gv):.1f}" y2="{h-mb}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{x(gv):.1f}" y="{h-mb+20}" text-anchor="middle" font-size="13" fill="{MUTED}">{gv:.2f}</text>')
    for i, (name, v, color, hero) in enumerate(rows):
        cy = mt + rh * (i + 0.5)
        weight = '700' if hero else '400'
        parts.append(f'<text x="{ml-12}" y="{cy+5:.1f}" text-anchor="end" font-size="15.5" font-weight="{weight}" fill="{INK}">{name}</text>')
        parts.append(f'<line x1="{x(vmin)}" y1="{cy:.1f}" x2="{x(v):.1f}" y2="{cy:.1f}" stroke="{color}" stroke-width="3" stroke-linecap="round" opacity="0.55"/>')
        r = 9 if hero else 7.5
        parts.append(f'<circle cx="{x(v):.1f}" cy="{cy:.1f}" r="{r}" fill="{color}" stroke="{SURFACE}" stroke-width="2"/>')
        parts.append(f'<text x="{x(v)+16:.1f}" y="{cy+5.5:.1f}" font-size="15.5" font-weight="{weight}" fill="{INK}">{v:.4f}</text>')
    parts.append(f'<text x="{ml+pw/2}" y="{h-2}" text-anchor="middle" font-size="13.5" fill="{INK2}">Window-level Macro-F1 (present classes) — axis starts at 0.70</text>')
    parts.append('</svg>')
    return ''.join(parts)


def html_confusion(metrics):
    cm = metrics['proposed_multimodal']['temporal_test_70_100']['confusion_matrix']
    classes = ['Healthy', 'Degrading', 'Fault']
    mx = max(max(r) for r in cm) or 1
    ramp = ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95']
    cells = ''
    for i in range(3):
        cells += f'<tr><th>{classes[i]}</th>'
        for j in range(3):
            v = cm[i][j]
            color = ramp[min(int(v / mx * (len(ramp) - 1) + 0.999), len(ramp) - 1)] if v else '#f0efec'
            ink = '#ffffff' if v / mx > 0.45 else INK
            cells += f'<td style="background:{color};color:{ink}">{v}</td>'
        cells += '</tr>'
    return f'''<table class="cm"><thead><tr><th></th><th>Healthy</th><th>Degrading</th><th>Fault</th></tr></thead>
<tbody>{cells}</tbody></table>
<div class="cm-note">True ↓ / Predicted → · file-wise, temporal test [70,100]% TTF</div>'''


def svg_composition(w=1010, h=104):
    total = 129
    segs = [(77, C_H, C_H_EDGE, 'Healthy · 77 files'), (39, C_D, C_D_EDGE, 'Degrading · 39'), (13, C_F, C_F_EDGE, 'Fault · 13')]
    parts = [f'<svg viewBox="0 0 {w} {h}" font-family="system-ui,Segoe UI,sans-serif">']
    xcur = 0.0
    for n, c, edge, lbl in segs:
        seg_w = (n / total) * (w - 4) - 2
        parts.append(f'<rect x="{xcur+1:.1f}" y="26" width="{seg_w:.1f}" height="46" rx="6" fill="{c}" stroke="{edge}" stroke-width="1"/>')
        tx = xcur + 1 + seg_w / 2
        anchor, tcol = 'middle', '#ffffff'
        if n < 20:
            parts.append(f'<text x="{tx:.1f}" y="18" text-anchor="middle" font-size="14.5" font-weight="600" fill="{INK}">{lbl}</text>')
        else:
            parts.append(f'<text x="{tx:.1f}" y="55" text-anchor="{anchor}" font-size="15.5" font-weight="600" fill="{tcol}">{lbl}</text>')
        xcur += seg_w + 4
    parts.append(f'<text x="0" y="96" font-size="13.5" fill="{INK2}">Stage labels by normalized lifetime: [0,60)% · [60,90)% · [90,100]% — realistic class imbalance</text>')
    parts.append('</svg>')
    return ''.join(parts)


def build(files, metrics):
    m = metrics
    t = m['proposed_multimodal']['temporal_test_70_100']['window']
    tv = m['baseline_vib_only']['temporal_test_70_100']['window']
    ts = m['baseline_svm']['temporal_test_70_100']['window']
    fault_f1 = t['per_class']['Fault']['f1']
    fault_f1_v = tv['per_class']['Fault']['f1']

    github = 'github.com/cuongtt0201/dsp501-bearing-classification'

    def slide(body, cls=''):
        return f'<section class="slide {cls}">{body}</section>'

    def header(kicker, title):
        return f'<div class="head"><div class="kicker">{kicker}</div><h2>{title}</h2></div>'

    slides = []

    # 1 — title
    slides.append(slide(f'''
<div class="title-wrap">
  <div class="kicker" style="font-size:19px">DSP501 · Digital Signal &amp; Image Processing · Final Assignment</div>
  <h1>Three-Stage Bearing Health Classification<br>in a Run-to-Failure Setting</h1>
  <p class="subtitle">Window-Based FIR Filters · STFT Spectrograms · Temperature Trends · Late-Fusion CNN</p>
  <div class="stage-chips">
    <span class="chip" style="--c:{C_H}">● Healthy</span>
    <span class="chip" style="--c:{C_D}">● Degrading</span>
    <span class="chip" style="--c:{C_F}">● Fault</span>
  </div>
  <div class="authors">Group 4 — Huynh Ke Tu · Truong Long · Nguyen Tran Quoc Tinh · Tran Tien Cuong<br>
  <span style="color:{INK2}">FPT School of Business and Technology (FSB), Ho Chi Minh City</span></div>
  <div class="gh">⌂ {github}</div>
</div>''', 'center'))

    # 2 — problem
    slides.append(slide(header('01 · Motivation', 'Why bearings, and what is broken in current practice') + f'''
<div class="cols">
  <div class="col">
    <div class="card">
      <h3>The stakes</h3>
      <p>Bearings are the most failure-prone component of rotating machinery. The valuable
      call is not "it broke" — it is catching the <b style="color:{C_D_EDGE}">Degrading</b> stage
      early enough to schedule maintenance.</p>
    </div>
    <div class="card alert">
      <h3>Gap 1 — evaluation leakage</h3>
      <p>Random window-level splits put near-identical neighboring windows in train <i>and</i> test
      → inflated accuracy that never survives deployment.</p>
    </div>
    <div class="card alert">
      <h3>Gap 2 — vibration-only</h3>
      <p>Most published models ignore temperature, a cheap and complementary degradation signal.</p>
    </div>
  </div>
  <div class="col">
    <div class="card hero-card">
      <h3>Problem statement</h3>
      <p style="font-size:21px;line-height:1.5">Robust <b>3-stage bearing health classification</b>
      (Healthy / Degrading / Fault) under a <b>leakage-aware, run-to-failure</b> evaluation,
      using vibration <b>+</b> temperature jointly.</p>
    </div>
  </div>
</div>'''))

    # 3 — RQs
    slides.append(slide(header('02 · Research design', 'Four measurable questions, answered by controlled comparisons') + f'''
<div class="rq-grid">
  <div class="card rq"><div class="rq-tag">RQ1</div><p>Does <b>FIR high-pass pre-filtering</b> improve classification?</p><div class="rq-how">proposed vs. no-FIR ablation</div></div>
  <div class="card rq"><div class="rq-tag">RQ2</div><p>Does <b>fusing temperature</b> improve late-life recognition?</p><div class="rq-how">multi-modal vs. vibration-only</div></div>
  <div class="card rq"><div class="rq-tag">RQ3</div><p>Does the <b>deep model</b> beat handcrafted features + SVM?</p><div class="rq-how">CNN vs. classical baseline</div></div>
  <div class="card rq"><div class="rq-tag">RQ4</div><p>Does training on <b>early life only</b> generalize to unseen late life?</p><div class="rq-how">temporal split protocol</div></div>
</div>
<div class="banner">Design principle: four models that differ in <b>exactly one component</b>, two evaluation protocols.</div>'''))

    # 4 — dataset
    slides.append(slide(header('03 · Data', 'One complete run-to-failure lifetime (Jung et al., 2024)') + f'''
<div class="tiles">
  <div class="tile"><div class="v">129</div><div class="l">CSV files, chronological</div></div>
  <div class="tile"><div class="v">25.6<span class="u">kHz</span></div><div class="l">sampling, 4 sync channels</div></div>
  <div class="tile"><div class="v">78.1<span class="u">s</span></div><div class="l">per file (~2M samples)</div></div>
  <div class="tile"><div class="v">19,995</div><div class="l">1.0s windows, 50% overlap</div></div>
</div>
{svg_composition()}'''))

    # 5 — pipeline
    slides.append(slide(header('04 · Method', 'Late-fusion pipeline — 1.2M parameters, trains on a 4GB laptop GPU') + f'''
<div class="pipe">
  <div class="lane">
    <div class="pbox src">Vibration<br><span>x, y axes · 25.6 kHz</span></div><div class="arr">→</div>
    <div class="pbox">1.0s windows<br><span>50% overlap + z-score</span></div><div class="arr">→</div>
    <div class="pbox">FIR high-pass<br><span>Hamming 101 taps · 50 Hz</span></div><div class="arr">→</div>
    <div class="pbox">Log-STFT<br><span>2048/512 → 160×160</span></div><div class="arr">→</div>
    <div class="pbox">ResNet-2D CNN<br><span>3 blocks → 256-D</span></div>
  </div>
  <div class="lane">
    <div class="pbox src">Temperature<br><span>bearing + ambient</span></div><div class="arr">→</div>
    <div class="pbox">1.0s windows<br><span>synchronized</span></div><div class="arr">→</div>
    <div class="pbox">6-D descriptor<br><span>mean · std · slope ×2</span></div><div class="arr">→</div>
    <div class="pbox">Linear + ReLU<br><span>→ 32-D</span></div>
  </div>
  <div class="lane fuse-lane">
    <div class="pbox fuse">Late fusion<br><span>concat 288-D</span></div><div class="arr">→</div>
    <div class="pbox fuse">Classifier<br><span>3 stages + file-wise vote</span></div><div class="arr">→</div>
    <div class="pbox out">Healthy · Degrading · Fault</div>
  </div>
</div>
<div class="banner">Same code path with the temperature branch disabled = vibration-only baseline → fair ablation.</div>'''))

    # 6 — FIR
    slides.append(slide(header('05 · DSP 1/3', 'Window-based FIR high-pass filter (Hamming, 101 taps, 50 Hz)') + f'''
<img class="figure" src="fir_response.png" alt="FIR response">
<div class="cols" style="margin-top:10px">
  <div class="banner" style="flex:1">Linear phase · ≈47 dB stop-band · targets the ≈29.5 Hz shaft line, keeps kHz defect bands</div>
  <div class="banner subtle" style="flex:1">Spoiler: the ablation will show something surprising about this filter →</div>
</div>'''))

    # 7 — STFT
    slides.append(slide(header('06 · DSP 2/3', 'STFT log-spectrograms — what the CNN actually sees') + f'''
<img class="figure" src="spectrogram_stages.png" alt="Spectrograms per stage">
<div class="banner">The three stages look <b>nearly identical to the human eye</b> — differences are subtle texture
patterns. That is exactly why we use a CNN… and why temperature (next slide) earns its place.</div>'''))

    # 8 — temperature
    slides.append(slide(header('07 · DSP 3/3', 'Temperature trends — the cheapest degradation signal in the dataset') + f'''
{svg_temp_chart(files)}
<div class="tiles small">
  <div class="tile"><div class="v" style="color:{C_H_EDGE}">≈42°C</div><div class="l">flat through healthy life</div></div>
  <div class="tile"><div class="v" style="color:{C_F_EDGE}">&gt;100°C</div><div class="l">at failure — monotone rise</div></div>
  <div class="tile"><div class="v">6 numbers</div><div class="l">mean/std/slope ×2ch per window</div></div>
</div>'''))

    # 9 — protocol
    slides.append(slide(header('08 · Evaluation', 'Leakage-aware protocol + a methodological finding') + f'''
<div class="cols">
  <div class="col">
    <div class="card"><h3>Phase A — stratified (development)</h3>
    <p>File-wise 60/20/20 split · balanced supervision over all 3 classes · AdamW, 80 epochs</p></div>
    <div class="card"><h3>Phase B — temporal (deployment)</h3>
    <p>Train [0,60)% · Val [60,70)% · Test <b>[70,100]%</b> TTF — fine-tuned from Phase A.
    (From scratch is impossible: the temporal train slice is 100% Healthy.)</p></div>
  </div>
  <div class="col">
    <div class="card alert"><h3>⚠ The aggregation ceiling</h3>
    <p>Averaging ≈155 correlated windows/file saturates <b>file-level accuracy to 100% for every
    deep model</b> — erasing real differences. Even the reference paper's 50-window cap doesn't break it.</p>
    <p><b>Fix:</b> report <b>window-level</b> metrics as the primary signal; select checkpoints
    by window-level Macro-F1.</p></div>
  </div>
</div>'''))

    # 10 — results
    slides.append(slide(header('09 · Results', 'Temporal test [70,100]% TTF — late life the model never saw in training') + f'''
{svg_results_dotplot(m)}
<div class="verdicts">
  <div class="verdict"><span class="ok">✓ RQ3</span> deep ≫ classical: +0.20 Macro-F1 over SVM</div>
  <div class="verdict"><span class="ok">✓ RQ2</span> temperature: Fault F1 {fault_f1_v:.4f} → <b>{fault_f1:.4f}</b></div>
  <div class="verdict"><span class="ok">✓ RQ4</span> early-life training → {t['accuracy']*100:.1f}% window accuracy on unseen late life</div>
</div>'''))

    # 11 — ablation
    slides.append(slide(header('10 · Ablation', 'RQ1: FIR filtering — an honest negative result') + f'''
<div class="cols">
  <div class="col">
    <table class="mini">
      <thead><tr><th></th><th>with FIR</th><th>no FIR</th></tr></thead>
      <tbody>
        <tr><td>Stratified Macro-F1</td><td>0.9577</td><td><b>0.9660</b></td></tr>
        <tr><td>Temporal Macro-F1</td><td>0.9809</td><td><b>0.9821</b></td></tr>
      </tbody>
    </table>
    <div class="banner subtle">Differences ≤ 0.01 — within single-seed noise. <b>H1 rejected.</b></div>
  </div>
  <div class="col">
    <div class="card"><h3>Why? A DSP explanation</h3>
    <p>Per-frequency normalization z-scores <b>every frequency row</b> of the spectrogram.
    A quasi-stationary shaft line → a near-constant row → <b>already flattened</b>.
    The explicit high-pass stage is redundant.</p></div>
    <div class="card hero-card"><h3>Lesson</h3>
    <p>Normalization inside the feature pipeline can subsume classical pre-filtering —
    <b>only an ablation reveals it.</b></p></div>
  </div>
</div>'''))

    # 12 — errors
    slides.append(slide(header('11 · Error analysis', 'The 1% that goes wrong lives at the stage boundaries') + f'''
{svg_error_chart(files)}
<div class="tiles small">
  <div class="tile"><div class="v">199<span class="u">/19,995</span></div><div class="l">windows misclassified (1.0%)</div></div>
  <div class="tile"><div class="v">65%</div><div class="l">of error mass within ±5% TTF of a boundary</div></div>
  <div class="tile"><div class="v">≈8×</div><div class="l">error concentration at boundaries vs. elsewhere</div></div>
</div>'''))

    # 13 — confusion + conclusion numbers
    slides.append(slide(header('12 · Deployment view', 'File-level decisions are clean where it matters') + f'''
<div class="cols">
  <div class="col" style="flex:0 0 430px">{html_confusion(m)}</div>
  <div class="col">
    <div class="card"><h3>Takeaways</h3>
    <p>① Multi-modal fusion + leakage-aware evaluation → <b>{t['accuracy']*100:.1f}% / {t['macro_f1_present']:.4f}</b>
    (window Acc / Macro-F1) on unseen late life.</p>
    <p>② Temperature earns its place exactly where physics predicts — late-life Fault recognition.</p>
    <p>③ FIR pre-filtering is subsumed by normalization (negative ablation).</p>
    <p>④ How you evaluate matters as much as what you build.</p></div>
    <div class="banner">Reproducible in one command: <code>python run.py run-all</code> · seed 42 · &lt;2h on a 4GB GPU</div>
  </div>
</div>'''))

    # 14 — thanks
    slides.append(slide(f'''
<div class="title-wrap">
  <h1 style="font-size:64px">Thank you!</h1>
  <p class="subtitle" style="font-size:30px">Questions?</p>
  <div class="gh" style="margin-top:34px">⌂ {github}</div>
  <div class="authors" style="margin-top:18px">Group 4 — Huynh Ke Tu · Truong Long · Nguyen Tran Quoc Tinh · Tran Tien Cuong · FSB</div>
</div>''', 'center'))

    total = len(slides)
    numbered = []
    for i, s in enumerate(slides):
        foot = ('' if i == 0 else
                f'<div class="foot"><span>Bearing Health Classification · Group 4 (FSB)</span><span>{github}</span><span>{i+1} / {total}</span></div>')
        numbered.append(s.replace('</section>', foot + '</section>'))

    css = f'''
* {{ margin:0; padding:0; box-sizing:border-box; }}
@page {{ size: 1280px 720px; margin: 0; }}
html, body {{ background:{PAGE}; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; color:{INK}; }}
.slide {{ width:1280px; height:720px; page-break-after:always; overflow:hidden; position:relative;
  background:{SURFACE}; padding:44px 56px 54px; display:flex; flex-direction:column; gap:16px;
  border-top:6px solid {BLUE}; }}
.slide.center {{ justify-content:center; align-items:center; text-align:center; border-top-color:{BLUE_D}; }}
.head .kicker {{ font-size:15px; font-weight:700; letter-spacing:0.14em; text-transform:uppercase; color:{BLUE}; }}
.kicker {{ font-size:15px; font-weight:700; letter-spacing:0.14em; text-transform:uppercase; color:{BLUE}; }}
h1 {{ font-size:52px; line-height:1.12; margin:18px 0 0; }}
h2 {{ font-size:33px; margin-top:6px; }}
h3 {{ font-size:19px; margin-bottom:8px; }}
p {{ font-size:17.5px; line-height:1.5; color:{INK}; }}
p + p {{ margin-top:8px; }}
.subtitle {{ font-size:22px; color:{INK2}; margin-top:14px; }}
.authors {{ margin-top:30px; font-size:18px; line-height:1.5; }}
.gh {{ display:inline-block; margin-top:22px; font-size:18px; font-weight:600; color:{BLUE_D};
  border:1.5px solid {BLUE}; border-radius:999px; padding:9px 22px; background:#eef4fc; }}
.stage-chips {{ margin-top:26px; display:flex; gap:14px; justify-content:center; }}
.chip {{ font-size:17px; font-weight:600; color:var(--c); background:{PAGE};
  border:1px solid {GRID}; border-radius:999px; padding:7px 18px; }}
.cols {{ display:flex; gap:18px; flex:1; min-height:0; }}
.col {{ flex:1; display:flex; flex-direction:column; gap:14px; }}
.card {{ background:{PAGE}; border:1px solid rgba(11,11,11,0.10); border-radius:12px; padding:18px 20px; }}
.card.alert {{ border-left:5px solid {C_F}; }}
.card.hero-card {{ border-left:5px solid {BLUE}; flex:1; display:flex; flex-direction:column; justify-content:center; }}
.banner {{ background:#eef4fc; border:1px solid {BLUE}; border-radius:10px; padding:13px 18px;
  font-size:17.5px; color:{INK}; }}
.banner.subtle {{ background:{PAGE}; border-color:{GRID}; color:{INK2}; }}
.rq-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; flex:1; }}
.card.rq {{ display:flex; flex-direction:column; gap:8px; justify-content:center; }}
.rq-tag {{ font-size:15px; font-weight:800; color:{BLUE_D}; letter-spacing:0.08em; }}
.rq p {{ font-size:19.5px; }}
.rq-how {{ font-size:14.5px; color:{MUTED}; }}
.tiles {{ display:flex; gap:16px; }}
.tiles.small .tile .v {{ font-size:34px; }}
.tile {{ flex:1; background:{PAGE}; border:1px solid rgba(11,11,11,0.10); border-radius:12px;
  padding:16px 18px; }}
.tile .v {{ font-size:42px; font-weight:750; color:{BLUE_D}; }}
.tile .v .u {{ font-size:22px; font-weight:600; color:{INK2}; margin-left:3px; }}
.tile .l {{ font-size:15px; color:{INK2}; margin-top:4px; }}
.figure {{ width:100%; max-height:430px; object-fit:contain; background:white;
  border:1px solid rgba(11,11,11,0.10); border-radius:12px; padding:10px; }}
.pipe {{ display:flex; flex-direction:column; gap:12px; flex:1; justify-content:center; }}
.lane {{ display:flex; align-items:center; gap:8px; }}
.fuse-lane {{ margin-left:340px; }}
.pbox {{ background:{PAGE}; border:1.5px solid {BLUE}; border-radius:10px; padding:10px 14px;
  font-size:16px; font-weight:650; text-align:center; line-height:1.3; }}
.pbox span {{ display:block; font-size:12.5px; font-weight:450; color:{INK2}; margin-top:2px; }}
.pbox.src {{ border-color:{C_D_EDGE}; background:#fdf6e7; }}
.pbox.fuse {{ border-color:{C_H_EDGE}; background:#eef7ee; }}
.pbox.out {{ border-color:{C_F_EDGE}; background:#fdeeee; font-size:17px; }}
.arr {{ color:{MUTED}; font-size:20px; }}
.verdicts {{ display:flex; flex-direction:column; gap:10px; }}
.verdict {{ background:{PAGE}; border:1px solid rgba(11,11,11,0.10); border-radius:10px;
  padding:11px 18px; font-size:18.5px; }}
.verdict .ok {{ color:{C_H_EDGE}; font-weight:800; margin-right:10px; }}
table.mini {{ width:100%; border-collapse:collapse; font-size:18px; }}
table.mini th, table.mini td {{ padding:12px 14px; text-align:center; border-bottom:1px solid {GRID}; }}
table.mini td:first-child {{ text-align:left; color:{INK2}; }}
table.mini thead th {{ font-size:15px; color:{MUTED}; text-transform:uppercase; letter-spacing:0.06em; }}
table.cm {{ border-collapse:separate; border-spacing:4px; width:100%; font-size:19px; }}
table.cm th {{ font-size:14.5px; color:{INK2}; font-weight:600; padding:6px; }}
table.cm tbody th {{ text-align:right; padding-right:10px; }}
table.cm td {{ width:110px; height:86px; text-align:center; vertical-align:middle;
  border-radius:10px; font-weight:750; font-size:24px; font-variant-numeric:tabular-nums; }}
.cm-note {{ font-size:13.5px; color:{MUTED}; margin-top:8px; text-align:center; }}
code {{ background:{PAGE}; border:1px solid {GRID}; border-radius:6px; padding:2px 8px;
  font-size:15.5px; }}
.foot {{ position:absolute; left:56px; right:56px; bottom:16px; display:flex;
  justify-content:space-between; font-size:12.5px; color:{MUTED}; }}
svg {{ width:100%; height:auto; }}
'''
    html = ('<!DOCTYPE html><html><head><meta charset="utf-8"><title>DSP501 Slides</title>'
            f'<style>{css}</style></head><body>' + ''.join(numbered) + '</body></html>')
    with open(OUT, 'w') as f:
        f.write(html)
    print(f'Wrote {OUT} ({len(numbered)} slides)')


if __name__ == '__main__':
    files, metrics = load_data()
    build(files, metrics)
