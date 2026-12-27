# -*- coding: utf-8 -*-
"""RQ3 补充分析（协议 protocol_step27 附录）。

图—图像特征冗余（逐维 Pearson/Spearman/互信息）与
"图形 vs 图形+图像"混淆矩阵对比。结果写入 experiments/rq3_analysis.json。
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

BASE = Path('/root/autodl-tmp/HAF-Vul')
sys.path.insert(0, str(BASE / 'preprocessing' / 'source'))
from data_hafvul import HAFDataset, collate
from hafvul_model import HAFVul
from torch.utils.data import DataLoader


class SAGF_old(nn.Module):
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


def load_full(ds):
    cfg = dict(d=128, heads=4, ggnn_steps=4, n_edge=14, dropout=0.2)
    ck = torch.load(BASE / 'experiments' / 'multimodal' / ds / 'full_seed42'
                    / 'best.pt', map_location='cpu')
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
    return model


def collect_vs(model, ds):
    te = HAFDataset(str(BASE), ds, 'test', use_image=True, use_graph=True)
    dl = DataLoader(te, batch_size=32, collate_fn=collate, shuffle=False,
                    num_workers=0)
    vgs, vis = [], []
    with torch.no_grad():
        for batch in dl:
            for k in batch:
                if isinstance(batch[k], torch.Tensor):
                    batch[k] = batch[k].to('cuda')
            out = model(batch)
            vgs.append(out['vg'].cpu().numpy())
            vis.append(out['v_i'].cpu().numpy())
    return np.concatenate(vgs), np.concatenate(vis)


def mi_hist(x, y, bins=16):
    h, _, _ = np.histogram2d(x, y, bins=bins)
    p = h / h.sum()
    px = p.sum(axis=1, keepdims=True)
    py = p.sum(axis=0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log(p[nz] / (px * py)[nz])).sum())


def redundancy(vc, vi):
    """逐维（同维配对）平均 |Pearson|、|Spearman|、MI。"""
    from scipy.stats import spearmanr
    ps, ss, ms = [], [], []
    for d in range(vc.shape[1]):
        ps.append(abs(float(np.corrcoef(vc[:, d], vi[:, d])[0, 1])))
        ss.append(abs(float(spearmanr(vc[:, d], vi[:, d]).correlation)))
        ms.append(mi_hist(vc[:, d], vi[:, d]))
    return dict(pearson=float(np.mean(ps)), spearman=float(np.mean(ss)),
                mi=float(np.mean(ms)), n=int(vc.shape[0]))


def confusion_from_preds(path, thr):
    p = np.load(path)
    probs, labels = p['probs'], p['labels']
    pred = (probs >= thr).astype(int)
    tn = int(((pred == 0) & (labels == 0)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    tp = int(((pred == 1) & (labels == 1)).sum())
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, thr=float(thr))


def main():
    report = {}
    for ds in ('devign', 'libav', 'chrome', 'github'):
        print(f'[{ds}] loading full model...', flush=True)
        model = load_full(ds)
        vg, vi = collect_vs(model, ds)
        del model
        torch.cuda.empty_cache()
        red = redundancy(vg, vi)
        gm = json.load(open(BASE / 'experiments' / 'unimodal' / ds
                            / 'graph_seed42' / 'test_metrics.json'))
        gim = json.load(open(BASE / 'experiments' / 'bimodal' / ds
                             / 'graph_image_seed42' / 'test_metrics.json'))
        cg = confusion_from_preds(BASE / 'experiments' / 'unimodal' / ds
                                  / 'graph_seed42' / 'test_preds.npz',
                                  gm['test']['metrics']['thr'])
        cgi = confusion_from_preds(BASE / 'experiments' / 'bimodal' / ds
                                   / 'graph_image_seed42' / 'test_preds.npz',
                                   gim['test']['metrics']['thr'])
        report[ds] = dict(redundancy=red, graph=cg, graph_image=cgi,
                          fp_delta=cgi['fp'] - cg['fp'],
                          fn_delta=cgi['fn'] - cg['fn'])
        print(f'[{ds}] pearson={red["pearson"]:.3f} spearman={red["spearman"]:.3f} '
              f'mi={red["mi"]:.3f} | graph fp={cg["fp"]} fn={cg["fn"]} '
              f'-> graph_image fp={cgi["fp"]} fn={cgi["fn"]}', flush=True)
    json.dump(report, open(BASE / 'experiments' / 'rq3_analysis.json', 'w'),
              indent=1)
    print('rq3_analysis.json written')


if __name__ == '__main__':
    main()
