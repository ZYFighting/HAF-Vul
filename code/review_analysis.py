# -*- coding: utf-8 -*-
"""审稿补充分析（协议 protocol_step28 附录）。

数据重复审计、配对 Bootstrap 置信区间、门控权重分布与干预实验、
错误重叠统计、输入截断比例、模型效率与 CKA 冗余分析。
结果写入 experiments/review_analysis.json。
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

BASE = Path('/root/autodl-tmp/HAF-Vul')
sys.path.insert(0, str(BASE / 'preprocessing' / 'source'))
from data_hafvul import HAFDataset, collate
from hafvul_model import HAFVul
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score, f1_score

OUT = {}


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


def load_full(ds, seed=42):
    cfg = dict(d=128, heads=4, ggnn_steps=4, n_edge=14, dropout=0.2)
    ck = torch.load(BASE / 'experiments' / 'multimodal' / ds
                    / f'full_seed{seed}' / 'best.pt', map_location='cpu')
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


def run_full(model, ds, mode='orig', mean_w=None):
    """mode: orig/mean/uniform/shuffled；返回 (probs, labels, alphas, betas, vgs, vis)"""
    te = HAFDataset(str(BASE), ds, 'test', use_image=True, use_graph=True)
    dl = DataLoader(te, batch_size=32, collate_fn=collate, shuffle=False,
                    num_workers=0)
    probs, labels, al, be, vgs, vis = [], [], [], [], [], []
    with torch.no_grad():
        for batch in dl:
            for k in batch:
                if isinstance(batch[k], torch.Tensor):
                    batch[k] = batch[k].to('cuda')
            out = model(batch)
            a, b = out['alpha'], out['beta']
            if mode == 'mean' and mean_w is not None:
                a = torch.full_like(a, float(mean_w[0]))
                b = torch.full_like(b, float(mean_w[1]))
            elif mode == 'uniform':
                a = torch.full_like(a, 0.5)
                b = torch.full_like(b, 0.5)
            elif mode == 'shuffled':
                idx = torch.randperm(len(a))
                a = a[idx]
                b = b[idx]
            vf = a.unsqueeze(1) * model.sagf.ln1(out['v_con']) \
                + b.unsqueeze(1) * model.sagf.ln2(out['v_i'])
            logit = model.cls(vf)
            probs.append(torch.sigmoid(logit).squeeze(-1).cpu().numpy())
            labels.append(batch['y'].cpu().numpy())
            al.append(a.cpu().numpy())
            be.append(b.cpu().numpy())
            vgs.append(out['vg'].cpu().numpy())
            vis.append(out['v_i'].cpu().numpy())
    return (np.concatenate(probs), np.concatenate(labels), np.concatenate(al),
            np.concatenate(be), np.concatenate(vgs), np.concatenate(vis))


def cka(X, Y):
    X = X - X.mean(0, keepdims=True)
    Y = Y - Y.mean(0, keepdims=True)
    hsic = float((X @ X.T * (Y @ Y.T)).sum())
    hx = float((X @ X.T * (X @ X.T)).sum()) ** 0.5
    hy = float((Y @ Y.T * (Y @ Y.T)).sum()) ** 0.5
    return hsic / (hx * hy + 1e-12)


def audit():
    """E8：跨划分重复审计（源码精确/SCN规范化后/跨数据集）。"""
    import hashlib
    res = {}
    all_hashes = {}
    for ds in ('devign', 'libav', 'chrome', 'github'):
        rows = [json.loads(l) for l in (BASE / 'manifests' / 'cleaned'
                / f'{ds}.jsonl').read_text(encoding='utf8').splitlines()
                if l.strip()]
        splits = {}
        norm_hashes = {}
        n_scn_miss = 0
        for r in rows:
            src = r['source_code']
            key = src.strip()
            scn_file = BASE / 'features' / 'scn' / ds / r['split'] \
                / f"{r['sample_id']}.c"
            if scn_file.exists():
                nk = scn_file.read_text(encoding='utf8', errors='ignore').strip()
            else:
                nk = key
                n_scn_miss += 1
            splits.setdefault(r['split'], {}).setdefault(key, []).append(r['sample_id'])
            norm_hashes.setdefault(nk, []).append((r['split'], r['sample_id']))
        dup_exact = {}
        for sp, mp in splits.items():
            dup_exact[sp] = sum(1 for ids in mp.values() if len(ids) > 1)
        dup_norm = {}
        for h, lst in norm_hashes.items():
            sps = set(s for s, _ in lst)
            if len(sps) > 1:
                for sp in sps:
                    dup_norm[sp] = dup_norm.get(sp, 0) + 1
        for h, lst in norm_hashes.items():
            all_hashes.setdefault(h, []).append(ds)
        res[ds] = dict(n=len(rows), dup_exact=dup_exact, dup_norm_crosssplit=dup_norm,
                       n_scn_miss=n_scn_miss)
        print(ds, res[ds], flush=True)
    cross = {h: sorted(set(ds)) for h, ds in all_hashes.items() if len(set(ds)) > 1}
    res['cross_dataset_norm_dup'] = len(cross)
    OUT['audit'] = res
    print('[audit] done, cross-dataset norm dup:', len(cross), flush=True)


def bootstrap_paired():
    """E9：HAF-Vul vs VulBERTa，5 种子配对，指标差均值与 95%CI。"""
    METRICS = ['ap', 'prec', 'f1', 'mcc']
    rng = np.random.default_rng(42)
    res = {}
    for ds in ('devign', 'libav', 'chrome', 'github'):
        haf, vul = [], []
        for s in (42, 43, 44, 45, 46):
            haf.append(json.load(open(BASE / 'experiments' / 'multimodal' / ds
                                      / f'full_seed{s}' / 'test_metrics.json'))
                      ['test']['metrics'])
            vul.append(json.load(open(BASE / 'experiments' / 'seqbaselines' / ds
                                      / f'vulberta_seed{s}' / 'test_metrics.json'))
                      ['test']['metrics'])
        row = {}
        for k in METRICS:
            d = np.array([haf[i][k] - vul[i][k] for i in range(5)])
            boots = []
            for _ in range(10000):
                idx = rng.integers(0, 5, 5)
                boots.append(d[idx].mean())
            boots = np.sort(boots)
            row[k] = dict(mean=float(d.mean()), lo=float(boots[250]),
                          hi=float(boots[9749]))
        res[ds] = row
        print(ds, {k: f"{v['mean']:+.4f}[{v['lo']:+.4f},{v['hi']:+.4f}]"
                   for k, v in row.items()}, flush=True)
    OUT['bootstrap'] = res


def gate_and_intervention():
    """3/4/8：门控权重分布、干预、CKA。"""
    res = {}
    for ds in ('devign', 'libav', 'chrome', 'github'):
        model = load_full(ds)
        p_orig, y, al, be, vg, vi = run_full(model, ds, 'orig')
        # 训练集均值权重（用验证集近似：测试集不可用）
        va = HAFDataset(str(BASE), ds, 'valid', use_image=True, use_graph=True)
        dl = DataLoader(va, batch_size=32, collate_fn=collate, shuffle=False,
                        num_workers=0)
        avs, bvs = [], []
        with torch.no_grad():
            for batch in dl:
                for k in batch:
                    if isinstance(batch[k], torch.Tensor):
                        batch[k] = batch[k].to('cuda')
                out = model(batch)
                avs.append(out['alpha'].cpu().numpy())
                bvs.append(out['beta'].cpu().numpy())
        av = np.concatenate(avs)
        bv = np.concatenate(bvs)
        mean_w = (float(av.mean()), float(bv.mean()))
        rng = np.random.default_rng(42)
        res_ds = {}
        # 分布
        for name, w in (('alpha', al), ('beta', be)):
            res_ds[name] = dict(mean=float(w.mean()), sd=float(w.std()),
                                p10=float(np.percentile(w, 10)),
                                p90=float(np.percentile(w, 90)),
                                pos_mean=float(w[y == 1].mean()),
                                neg_mean=float(w[y == 0].mean()))
        # 干预
        for mode in ('mean', 'uniform', 'shuffled'):
            pm, _, _, _, _, _ = run_full(model, ds, mode, mean_w=mean_w)
            res_ds[mode] = dict(ap=float(average_precision_score(y, pm)),
                                f1=float(f1_score(y, pm >= 0.5)))
        res_ds['orig'] = dict(ap=float(average_precision_score(y, p_orig)),
                              f1=float(f1_score(y, p_orig >= 0.5)))
        # CKA vg vs vi
        res_ds['cka'] = float(cka(vg.astype(np.float64), vi.astype(np.float64)))
        res[ds] = res_ds
        del model
        torch.cuda.empty_cache()
        print(ds, 'gate beta mean', round(res_ds['beta']['mean'], 3),
              'orig_ap', round(res_ds['orig']['ap'], 4),
              'cka', round(res_ds['cka'], 3), flush=True)
    OUT['gate'] = res


def error_overlap():
    """5：graph vs image seed42 错误重叠。"""
    res = {}
    for ds in ('devign', 'libav', 'chrome', 'github'):
        gm = json.load(open(BASE / 'experiments' / 'unimodal' / ds
                            / 'graph_seed42' / 'test_metrics.json'))
        im = json.load(open(BASE / 'experiments' / 'unimodal' / ds
                            / 'image_seed42' / 'test_metrics.json'))
        pg = np.load(BASE / 'experiments' / 'unimodal' / ds
                     / 'graph_seed42' / 'test_preds.npz')
        pi = np.load(BASE / 'experiments' / 'unimodal' / ds
                     / 'image_seed42' / 'test_preds.npz')
        y = pg['labels']
        cg = (pg['probs'] >= gm['test']['metrics']['thr']).astype(int) == y
        ci = (pi['probs'] >= im['test']['metrics']['thr']).astype(int) == y
        res[ds] = dict(both=int((cg & ci).sum()), graph_only=int((cg & ~ci).sum()),
                       image_only=int((ci & ~cg).sum()), neither=int((~cg & ~ci).sum()))
        print(ds, res[ds], flush=True)
    OUT['error_overlap'] = res


def truncation_stats():
    """6：三支路截断比例。"""
    res = {}
    for ds in ('devign', 'libav', 'chrome', 'github'):
        rows = [json.loads(l) for l in (BASE / 'manifests' / 'cleaned'
                / f'{ds}.jsonl').read_text(encoding='utf8').splitlines()
                if l.strip()]
        seq_tr, node_tr, row_tr, any_tr = 0, 0, 0, 0
        for r in rows:
            sid, sp = r['sample_id'], r['split']
            # 序列：features/sequence 特征存在即可取 tok 数（以 e_c 长度为准不可行；
            # 用源码行 token 数近似不可取——改为读取特征文件中的截断标志）
            # 简化：图节点数从 graph .pt 读取；图像行数从 image .npy 读取
            g = torch.load(BASE / 'features' / 'graph' / ds / sp / f'{sid}.pt',
                           map_location='cpu')
            n_nodes = int(g['x_code'].shape[0])
            img = np.load(BASE / 'features' / 'image' / ds / sp / f'{sid}.npy')
            n_rows = img.shape[1]
            flags = []
            if n_nodes > 500:
                node_tr += 1
                flags.append('node')
            if n_rows > 150:
                row_tr += 1
                flags.append('row')
            if flags:
                any_tr += 1
        res[ds] = dict(node_trunc=node_tr, row_trunc=row_tr, any_trunc=any_tr,
                       n=len(rows))
        print(ds, res[ds], flush=True)
    OUT['truncation'] = res


def efficiency():
    """7：参数量与单批推理时间。"""
    from train_unimodal import Unimodal
    from train_bimodal import Bimodal
    from train_multimodal import Multimodal
    cfg = dict(d=128, heads=4, ggnn_steps=4, n_edge=14, dropout=0.2)
    models = dict(
        text=Unimodal('text', cfg).cuda(),
        tg=Bimodal('tg_ssca', cfg).cuda(),
        text_image=Bimodal('text_image', cfg).cuda(),
        full=Multimodal('full', cfg).cuda())
    te = HAFDataset(str(BASE), 'devign', 'test', use_image=True, use_graph=True)
    dl = DataLoader(te, batch_size=32, collate_fn=collate, shuffle=False,
                    num_workers=0)
    batch = next(iter(dl))
    for k in batch:
        if isinstance(batch[k], torch.Tensor):
            batch[k] = batch[k].to('cuda')
    res = {}
    for name, m in models.items():
        tot = sum(p.numel() for p in m.parameters())
        tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
        m.eval()
        with torch.no_grad():
            for _ in range(3):
                m(batch)
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(10):
                m(batch)
            torch.cuda.synchronize()
            dt = (time.time() - t0) / 10
        res[name] = dict(params=int(tot), trainable=int(tr),
                         ms_per_batch32=round(dt * 1000, 1),
                         ms_per_fn=round(dt / 32 * 1000, 3))
        print(name, res[name], flush=True)
    OUT['efficiency'] = res


if __name__ == '__main__':
    audit()
    bootstrap_paired()
    truncation_stats()
    error_overlap()
    gate_and_intervention()
    efficiency()
    json.dump(OUT, open(BASE / 'experiments' / 'review_analysis.json', 'w'),
              indent=1)
    print('review_analysis.json written', flush=True)
