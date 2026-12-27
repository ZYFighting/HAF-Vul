# -*- coding: utf-8 -*-
"""HAF-Vul 第三阶段：双模态验证正式训练。
配置（protocol_step9_bimodal.json，2026-12-20 冻结）：
- tg_concat（A1）：序列掩码池化 v_c + 图读出 v_g → 拼接512 → FC256+GELU → 分类
- tg_ssca（A2）：SSCA 交互后 v_c' + v_g → 同上（不含图像）
- text_image（B5）：v_c + v_i → 拼接512 → FC256 → 分类
- graph_image（B6）：v_g + v_i → 同上
训练协议与单模态一致：AdamW 5e-4/wd 0.01/batch 16/dropout 0.2/100 epochs/
patience 20（验证AP）/grad clip 1.0/加权BCE；AP选点（>才更新）、阈值 F1→Acc→高；
3 种子 42/43/44。
产出 experiments/bimodal/<ds>/<config>_seed<seed>/ 同单模态布局。
"""
import argparse, csv, json, time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import (average_precision_score, f1_score, accuracy_score,
                             precision_score, recall_score, matthews_corrcoef,
                             confusion_matrix)

from data_hafvul import HAFDataset, collate
from hafvul_model import SeqEncoder, GraphEncoder, SSCA, CNNImage, Classifier, masked_pool
from train_unimodal import compute_metrics, pick_threshold, run_eval

EPOCHS = 100
PATIENCE = 20


class Bimodal(nn.Module):
    def __init__(self, config, cfg):
        super().__init__()
        self.config = config
        self.has_ssca = (config == 'tg_ssca')
        if config in ('tg_concat', 'tg_ssca', 'text_image'):
            self.seq = SeqEncoder(768, cfg['d'])
        if config in ('tg_concat', 'tg_ssca', 'graph_image'):
            self.graph = GraphEncoder(787, cfg['d'], cfg['n_edge'], cfg['ggnn_steps'])
        if config in ('text_image', 'graph_image'):
            self.cnn = CNNImage(256)
        if self.has_ssca:
            self.ssca = SSCA(cfg['d'], cfg['heads'], cfg['dropout'])
        self.fuse = nn.Linear(512, 256)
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
        if self.config == 'tg_concat':
            hc = self.seq(batch['e_c'].float())
            vc = masked_pool(hc, batch['tok_mask'], dim=1)
            hg, nmask = self.graph_readout(batch)
            vg = masked_pool(hg, nmask, dim=1)
        elif self.config == 'tg_ssca':
            hc = self.seq(batch['e_c'].float())
            hg, nmask = self.graph_readout(batch)
            hc2 = self.ssca(hc, hg, nmask)
            vc = masked_pool(hc2, batch['tok_mask'], dim=1)
            vg = masked_pool(hg, nmask, dim=1)
        elif self.config == 'text_image':
            hc = self.seq(batch['e_c'].float())
            vc = masked_pool(hc, batch['tok_mask'], dim=1)
            vg = self.cnn(batch['image'], batch['row_mask'])
        elif self.config == 'graph_image':
            hg, nmask = self.graph_readout(batch)
            vc = masked_pool(hg, nmask, dim=1)
            vg = self.cnn(batch['image'], batch['row_mask'])
        v = F.gelu(self.fuse(torch.cat([vc, vg], dim=-1)))
        return self.cls(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True,
                    choices=['tg_concat', 'tg_ssca', 'text_image', 'graph_image'])
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    a = ap.parse_args()
    cfg = dict(d=128, heads=4, ggnn_steps=4, n_edge=14, dropout=0.2)
    BASE = Path('/root/autodl-tmp/HAF-Vul')
    outdir = BASE / 'experiments' / 'bimodal' / a.dataset / f'{a.config}_seed{a.seed}'
    outdir.mkdir(parents=True, exist_ok=True)
    if (outdir / 'test_metrics.json').exists():
        print(f'{a.dataset} {a.config} seed{a.seed} done, skip')
        return
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    gen = torch.Generator()
    gen.manual_seed(a.seed)
    use_g = a.config in ('tg_concat', 'tg_ssca', 'graph_image')
    use_i = a.config in ('text_image', 'graph_image')
    tr = HAFDataset(str(BASE), a.dataset, 'train', use_graph=use_g, use_image=use_i, limit=a.limit)
    va = HAFDataset(str(BASE), a.dataset, 'valid', use_graph=use_g, use_image=use_i, limit=a.limit)
    te = HAFDataset(str(BASE), a.dataset, 'test', use_graph=use_g, use_image=use_i, limit=a.limit)
    trl = DataLoader(tr, batch_size=16, collate_fn=collate, shuffle=True,
                     generator=gen, num_workers=4, persistent_workers=True)
    val = DataLoader(va, batch_size=64, collate_fn=collate, shuffle=False, num_workers=4)
    tel = DataLoader(te, batch_size=64, collate_fn=collate, shuffle=False, num_workers=4)
    n_pos = sum(tr.labels)
    w_p = (len(tr.labels) - n_pos) / max(n_pos, 1)
    model = Bimodal(a.config, cfg).cuda()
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
