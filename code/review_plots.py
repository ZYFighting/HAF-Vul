# -*- coding: utf-8 -*-
"""审稿补充图：四数据集 PR 曲线（fig_pr.pdf）与模态组合 ΔAP 热力图（fig_heatmap.pdf）。

输出 experiments/figs/。
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

BASE = Path('/root/autodl-tmp/HAF-Vul')
OUT = BASE / 'experiments' / 'figs'
OUT.mkdir(exist_ok=True)
plt.rcParams['font.family'] = 'Times New Roman'

DS_NAMES = {'devign': 'Devign', 'libav': 'Libav', 'chrome': 'Chrome',
            'github': 'GitHub'}


def load_preds(ds, phase, cfg, seed=42):
    p = np.load(BASE / 'experiments' / phase / ds / f'{cfg}_seed{seed}'
                / 'test_preds.npz')
    return p['probs'], p['labels']


def fig_pr():
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.4))
    curves = [('full', 'multimodal', 'HAF-Vul'),
              ('text', 'unimodal', 'Text'),
              ('tg_ssca', 'bimodal', 'Text+Graph'),
              ('text_image', 'bimodal', 'Text+Image'),
              ('vulberta', 'seqbaselines', 'VulBERTa')]
    for ax, ds in zip(axes.ravel(), ('devign', 'libav', 'chrome', 'github')):
        for cfg, phase, label in curves:
            probs, labels = load_preds(ds, phase, cfg)
            pr, rc, _ = precision_recall_curve(labels, probs)
            ax.plot(rc, pr, label=label, lw=1.2)
        # 正类比例参考线
        pos_rate = labels.mean()
        ax.axhline(pos_rate, color='gray', ls='--', lw=0.8, alpha=0.7)
        ax.set_title(DS_NAMES[ds], fontsize=10)
        ax.set_xlabel('Recall', fontsize=8)
        ax.set_ylabel('Precision', fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0, 0].legend(fontsize=7, loc='lower left')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_pr.pdf', bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print('fig_pr.pdf done')


def fig_heatmap():
    # ΔAP = AP_m − AP_Text（均值，四舍五入 4 位）
    d = {
        'Graph':            [-0.0769, -0.1171, -0.0080, -0.0732],
        'Image':            [-0.1524, -0.1985, -0.1204, -0.0308],
        'Text+Graph（Pool-CAT）': [0.0108, -0.0084, 0.0007, -0.0003],
        'Text+Graph（SSCA）': [0.0040, -0.0082, 0.0027, 0.0007],
        'Text+Image':       [-0.0079, 0.0162, 0.0035, 0.0086],
        'Graph+Image':      [-0.0711, -0.1676, -0.0061, -0.0590],
        'HAF-Vul':          [0.0077, 0.0234, 0.0047, -0.0007],
    }
    rows = list(d.keys())
    mat = np.array([d[r] for r in rows])
    vmax = max(abs(mat.min()), abs(mat.max()))
    fig, ax = plt.subplots(figsize=(5.4, 2.6))
    im = ax.imshow(mat, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
    ax.set_xticks(range(4))
    ax.set_xticklabels(['Devign', 'Libav', 'Chrome', 'GitHub'], fontsize=9)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f'{mat[i, j]:+.4f}', ha='center', va='center',
                    fontsize=7.5)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    ax.set_xlabel('Dataset', fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_heatmap.pdf', bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print('fig_heatmap.pdf done')


if __name__ == '__main__':
    fig_pr()
    fig_heatmap()
    print('ALL REVIEW PLOTS DONE')
