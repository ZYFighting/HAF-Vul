# -*- coding: utf-8 -*-
"""HAF-Vul 第四阶段：完整模型与消融正式训练。
配置（protocol_step9_multimodal.json，2026-12-20 冻结）：
- a3 三模态直接拼接：v_c‖v_g‖v_i (768) → FC256 → 分类（无 SSCA 无门控）
- a4 分层拼接：SSCA→v_con ‖ v_i (512) → FC256 → 分类（无门控）
- a5 分层固定等权：v_f = 0.5·LN(v_con) + 0.5·LN(v_i) → 分类
- a6 全局可学习权重：v_f = α·z_con + β·z_i，[α,β]=softmax(全局可学习参数) → 分类
- a7 序列—图拼接后与图像样本门控：v_c‖v_g→FC256→v_tg；v_tg 与 v_i 过 SAGF 式样本门控 → 分类
- full：SSCA + SAGF + 分类（HAFVul 原模型）
训练/选点/阈值协议与前三阶段一致；3 种子。
"""
import argparse
import math, csv, json, time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data_hafvul import HAFDataset, collate
from hafvul_model import SeqEncoder, GraphEncoder, SSCA, CNNImage, Classifier, masked_pool
from train_unimodal import compute_metrics, pick_threshold, run_eval

EPOCHS = 100
PATIENCE = 20


class Multimodal(nn.Module):
    def __init__(self, config, cfg):
        super().__init__()
        self.config = config
        self.has_ssca = config in ('a4', 'a5', 'a6', 'noimg', 'nocent', 'full')
        self.has_gate = config in ('a7', 'nocent', 'full')
        self.seq = SeqEncoder(768, cfg['d'])
        self.graph = GraphEncoder(787, cfg['d'], cfg['n_edge'], cfg['ggnn_steps'])
        self.cnn = CNNImage(256)
        if self.has_ssca:
            self.ssca = SSCA(cfg['d'], cfg['heads'], cfg['dropout'])
            self.fuse = nn.Linear(512, 256)
        if config == 'a3':
            self.fuse = nn.Linear(768, 256)
        if config in ('a4',):
            self.fuse = nn.Linear(512, 256)
        if config == 'a7':
            self.fuse_tg = nn.Linear(512, 256)
        if self.has_gate or config in ('a5', 'a6'):
            self.ln1 = nn.LayerNorm(256)
            self.ln2 = nn.LayerNorm(256)
        if self.has_gate:
            self.gate = nn.Sequential(nn.Linear(512, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 2))
        if config == 'a6':
            self.global_w = nn.Parameter(torch.zeros(2))  # softmax 全局权重
        self.cls = Classifier(256, 128)

    def graph_readout(self, batch):
        h = self.graph(batch['x'].float(), batch['edge_index'], batch['edge_type'].long())
        B = batch['e_c'].shape[0]
        hpad = torch.zeros(B, batch['n_max'], h.shape[-1], device=h.device)
        nmask = torch.zeros(B, batch['n_max'], dtype=torch.bool, device=h.device)
        for b in range(B):
            m = batch['batch_idx'] == b
            n = int(m.sum())
            hpad[b, :n] = h[m]
            nmask[b, :n] = True
        return hpad, nmask

    def forward(self, batch):
        hc = self.seq(batch['e_c'].float())
        hg, nmask = self.graph_readout(batch)
        v_i = self.cnn(batch['image'], batch['row_mask'])
        if self.config == 'a3':
            vc = masked_pool(hc, batch['tok_mask'], dim=1)
            vg = masked_pool(hg, nmask, dim=1)
            v = F.gelu(self.fuse(torch.cat([vc, vg, v_i], dim=-1)))
            return self.cls(v)
        if self.has_ssca:
            hc2 = self.ssca(hc, hg, nmask)
            vc = masked_pool(hc2, batch['tok_mask'], dim=1)
            vg = masked_pool(hg, nmask, dim=1)
            v_con = F.gelu(self.fuse(torch.cat([vc, vg], dim=-1)))
        else:  # a7
            vc = masked_pool(hc, batch['tok_mask'], dim=1)
            vg = masked_pool(hg, nmask, dim=1)
            v_con = F.gelu(self.fuse_tg(torch.cat([vc, vg], dim=-1)))
        if self.config == 'noimg':
            return self.cls(v_con)
        if self.config == 'a4':
            v = F.gelu(self.fuse(torch.cat([v_con, v_i], dim=-1)))
            return self.cls(v)
        z1 = self.ln1(v_con)
        z2 = self.ln2(v_i)
        if self.config == 'a5':
            vf = 0.5 * z1 + 0.5 * z2
        elif self.config == 'a6':
            w = torch.softmax(self.global_w, dim=0)
            vf = w[0] * z1 + w[1] * z2
        else:  # a7 / full：样本门控
            w = torch.softmax(self.gate(torch.cat([z1, z2], dim=-1)), dim=-1)
            vf = w[:, 0:1] * z1 + w[:, 1:2] * z2
        return self.cls(vf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True, choices=['a3', 'a4', 'a5', 'a6', 'a7', 'noimg', 'full', 'nocent'])
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    ap.add_argument('--token_version', default='gcb', choices=['gcb', 'gcb_scn'],
                    help='P2 用 gcb_scn（规范化源码 GCB 特征）')
    a = ap.parse_args()
    cfg = dict(d=128, heads=4, ggnn_steps=4, n_edge=14, dropout=0.2)
    BASE = Path('/root/autodl-tmp/HAF-Vul')
    stage_dir = 'multimodal_scn' if a.token_version == 'gcb_scn' else 'multimodal'
    outdir = BASE / 'experiments' / stage_dir / a.dataset / f'{a.config}_seed{a.seed}'
    outdir.mkdir(parents=True, exist_ok=True)
    if (outdir / 'test_metrics.json').exists():
        print(f'{a.dataset} {a.config} seed{a.seed} done, skip')
        return
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    gen = torch.Generator()
    gen.manual_seed(a.seed)
    kw = dict(use_graph=True, use_image=True, token_version=a.token_version)
    if a.config == 'nocent':
        kw['image_version'] = 'nocent'
    tr = HAFDataset(str(BASE), a.dataset, 'train', limit=a.limit, **kw)
    va = HAFDataset(str(BASE), a.dataset, 'valid', limit=a.limit, **kw)
    te = HAFDataset(str(BASE), a.dataset, 'test', limit=a.limit, **kw)
    trl = DataLoader(tr, batch_size=16, collate_fn=collate, shuffle=True,
                     generator=gen, num_workers=4, persistent_workers=True)
    val = DataLoader(va, batch_size=64, collate_fn=collate, shuffle=False, num_workers=4)
    tel = DataLoader(te, batch_size=64, collate_fn=collate, shuffle=False, num_workers=4)
    n_pos = sum(tr.labels)
    w_p = (len(tr.labels) - n_pos) / max(n_pos, 1)
    model = Multimodal(a.config, cfg).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    best_ap, best_epoch, bad = -1.0, -1, 0
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        tot = 0.0
        for batch in trl:
            for k in batch:
                if isinstance(batch[k], torch.Tensor):
                    batch[k] = batch[k].to(0)
            logit = model(batch)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logit, batch['y'], pos_weight=torch.tensor(w_p, device=0))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(batch['y'])
        yv, pv = run_eval(model, val, 0)
        mv = compute_metrics(yv, pv)
        mv['epoch'] = ep
        mv['train_loss'] = tot / len(tr.labels)
        with (outdir / 'history.csv').open('a', newline='') as f:
            wcsv = csv.writer(f)
            if ep == 1:
                wcsv.writerow(list(mv.keys()))
            wcsv.writerow(list(mv.values()))
        if mv['ap'] > best_ap:
            best_ap, best_epoch, bad = mv['ap'], ep, 0
            torch.save({'epoch': ep, 'ap': best_ap,
                        'model': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        'config': a.config, 'cfg': cfg, 'seed': a.seed, 'w_p': w_p},
                       outdir / 'best.pt')
        else:
            bad += 1
        print(f'{a.dataset} {a.config} s{a.seed} ep{ep} loss={mv["train_loss"]:.4f} '
              f'val_ap={mv["ap"]:.4f} best={best_ap:.4f}@{best_epoch} bad={bad} '
              f'elapsed={time.time()-t0:.0f}s', flush=True)
        if bad >= PATIENCE:
            break
    ck = torch.load(outdir / 'best.pt', map_location='cpu')
    model.load_state_dict(ck['model'])
    model.cuda()
    yv, pv = run_eval(model, val, 0)
    thr = pick_threshold(yv, pv)
    yt, pt = run_eval(model, tel, 0)
    mt = compute_metrics(yt, pt, thr)
    mv_final = compute_metrics(yv, pv, thr)
    json.dump(dict(best_epoch=ck['epoch'], best_val_ap=best_ap, w_p=w_p, seed=a.seed,
                   config=a.config, val=dict(metrics=mv_final, n=len(yv)),
                   test=dict(metrics=mt, n=len(yt))),
              (outdir / 'test_metrics.json').open('w'), indent=1, ensure_ascii=False)
    np.savez(outdir / 'test_preds.npz', probs=pt, labels=yt)
    print(f'DONE {a.dataset} {a.config} s{a.seed} best_ep={best_epoch} '
          f'val_ap={best_ap:.4f} test_ap={mt["ap"]:.4f} test_f1={mt["f1"]:.4f} '
          f'thr={thr:.3f}', flush=True)


if __name__ == '__main__':
    main()
