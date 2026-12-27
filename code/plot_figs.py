# -*- coding: utf-8 -*-
"""论文插图生成：训练曲线 / 混淆矩阵热力图 / 三通道图像示例 / T-SNE 二维图。"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path('/root/autodl-tmp/HAF-Vul')
OUT = BASE / 'experiments' / 'figs'
OUT.mkdir(exist_ok=True)
plt.rcParams['font.family'] = 'Times New Roman'


def fig_curves():
    """Full-V1 Devign 三种子：train_loss 与 val_ap 曲线。"""
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8))
    for s in (42, 43, 44):
        f = BASE / 'experiments' / 'multimodal' / 'devign' / f'full_seed{s}' / 'history.csv'
        lines = f.read_text().splitlines()
        header = lines[0].split(',')
        rows = [l.split(',') for l in lines[1:] if l.strip()]
        ci = {h: i for i, h in enumerate(header)}
        eps = [float(r[ci['epoch']]) for r in rows]
        loss = [float(r[ci['train_loss']]) for r in rows]
        ap = [float(r[ci['ap']]) for r in rows]
        axes[0].plot(eps, loss, label=f'seed {s}')
        axes[1].plot(eps, ap, label=f'seed {s}')
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Train loss')
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Val AP')
    axes[0].legend(fontsize=7); axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_curves.pdf')
    plt.close(fig)
    print('fig_curves.pdf done')


def fig_cm():
    """HAF-Vul Devign s42 测试集混淆矩阵热力图。"""
    d = json.load(open(BASE / 'experiments' / 'multimodal' / 'devign' / 'full_seed42' / 'test_metrics.json'))
    thr = d['test']['metrics'].get('thr', 0.5)
    p = np.load(BASE / 'experiments' / 'multimodal' / 'devign' / 'full_seed42' / 'test_preds.npz')
    probs, labels = p['probs'], p['labels']
    pred = (probs >= thr).astype(int)
    cm = np.zeros((2, 2), dtype=int)
    for y, yp in zip(labels, pred):
        cm[int(y)][int(yp)] += 1  # 行=真实, 列=预测
    fig, ax = plt.subplots(figsize=(2.6, 2.4))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(['Benign', 'Vuln']); ax.set_yticklabels(['Benign', 'Vuln'])
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i][j]), ha='center', va='center',
                    color='white' if cm[i][j] > cm.max() / 2 else 'black', fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_cm.pdf')
    plt.close(fig)
    print('fig_cm.pdf done')


def fig_img_sample():
    """一个漏洞样本的三通道结构诱导图像热力图。"""
    rows = [json.loads(l) for l in (BASE / 'manifests' / 'cleaned' / 'devign.jsonl')
            .read_text(encoding='utf8').splitlines() if l.strip() and json.loads(l)['split'] == 'test']
    r = next(x for x in rows if int(x['label']) == 1)
    sid = r['sample_id']
    idx = {json.loads(l)['sample_id']: int(json.loads(l).get('kept_rows', 0))
           for l in (BASE / 'features' / 'image' / 'devign' / 'test' / 'index.jsonl').read_text().splitlines()}
    img = np.load(BASE / 'features' / 'image' / 'devign' / 'test' / f'{sid}.npy').astype(np.float32)
    k = min(idx.get(sid, 0), 150)
    names = ['Degree', 'Closeness', 'Second-order']
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.2))
    for c in range(3):
        im = axes[c].imshow(img[c, :k, :], aspect='auto', cmap='viridis')
        axes[c].set_title(names[c], fontsize=9)
        axes[c].set_xlabel('Embedding dim', fontsize=7)
        axes[c].set_ylabel('Row', fontsize=7)
        fig.colorbar(im, ax=axes[c], fraction=0.046)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_img_sample.pdf')
    plt.close(fig)
    print('fig_img_sample.pdf done, sample', sid)


def fig_tsne():
    """T-SNE：测试集样本的融合向量 v_f 二维分布。"""
    import torch
    import sys
    sys.path.insert(0, str(BASE / 'preprocessing' / 'source'))
    from data_hafvul import HAFDataset, collate
    from hafvul_model import HAFVul
    from torch.utils.data import DataLoader
    from sklearn.manifold import TSNE
    ds = 'devign'
    import torch.nn as nn
    class SAGF_old(nn.Module):
        """v1 检查点的旧版 SAGF（gate 结构）。"""
        def __init__(self, d=256, hidden=128, dropout=0.2):
            super().__init__()
            self.ln1 = nn.LayerNorm(d)
            self.ln2 = nn.LayerNorm(d)
            self.gate = nn.Sequential(nn.Linear(2 * d, hidden), nn.GELU(),
                                      nn.Dropout(dropout), nn.Linear(hidden, 2))
        def forward(self, v_con, v_i):
            z1 = self.ln1(v_con)
            z2 = self.ln2(v_i)
            w = torch.softmax(self.gate(torch.cat([z1, z2], dim=-1)), dim=-1)
            return z1, z2, w
    cfg = dict(d=128, heads=4, ggnn_steps=4, n_edge=14, dropout=0.2)
    ck = torch.load(BASE / 'experiments' / 'multimodal' / ds / 'full_seed42' / 'best.pt',
                    map_location='cpu')
    model = HAFVul(cfg).cuda()
    model.sagf = SAGF_old().cuda()
    sd = {}
    for k, v in ck['model'].items():
        if k.startswith('ln1') or k.startswith('ln2') or k.startswith('gate'):
            sd['sagf.' + k] = v
        else:
            sd[k] = v
    model.load_state_dict(sd)
    model.eval()
    cap = {}
    def hook(m, inp, out):
        cap['vf'] = inp[0].detach().cpu().numpy()
    model.cls.register_forward_hook(hook)
    te = HAFDataset(str(BASE), ds, 'test', use_image=True, use_graph=True)
    dl = DataLoader(te, batch_size=32, collate_fn=collate, shuffle=False, num_workers=0)
    vfs, ys = [], []
    with torch.no_grad():
        for batch in dl:
            b = {k: (v.cuda() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            model(b)  # fp32 前向（避免图分支 index_add_ 的 bf16/fp32 类型冲突）
            vfs.append(cap['vf'])
            ys.append(batch['y'].numpy())
            if sum(len(v) for v in vfs) >= 800:
                break
    X = np.concatenate(vfs)
    Y = np.concatenate(ys)
    emb = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(X)
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    for lab, name, color in ((0, 'Benign', '#2c7fb8'), (1, 'Vulnerable', '#d95f0e')):
        m = Y == lab
        ax.scatter(emb[m, 0], emb[m, 1], s=8, c=color, label=name, alpha=0.7)
    ax.legend(fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / 'fig_tsne.pdf')
    plt.close(fig)
    print('fig_tsne.pdf done')




if __name__ == '__main__':
    fig_curves()
    fig_cm()
    fig_img_sample()
    fig_tsne()
    print('ALL FIGURES DONE')
