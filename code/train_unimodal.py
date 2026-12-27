# -*- coding: utf-8 -*-
"""HAF-Vul 第二阶段：单模态基线正式训练（B1 Text / B2 Graph / B3 Image）。
冻结协议（protocol_step579.json + 计划 13.4/十六，2026-12-20）：
- AdamW 5e-4 wd 0.01；batch 16；dropout 0.2；100 epochs；patience 20（验证 AP）；
  梯度裁剪 1.0；加权 BCE，w_p=训练集 N_neg/N_pos；3 种子 42/43/44；
- 选点：验证 AP 最高（> 才更新，并列保留较早轮）；阈值：所选检查点验证分数上
  F1 最高→Acc 高→阈值高；测试在冻结检查点+阈值上评测；
- 产出 experiments/unimodal/<ds>/<modality>_seed<seed>/：
  history.csv、best.pt、val_metrics.json、test_metrics.json、test_preds.npz。
"""
import argparse, csv, json, time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import (average_precision_score, f1_score, accuracy_score,
                             precision_score, recall_score, matthews_corrcoef,
                             confusion_matrix)

from data_hafvul import HAFDataset, collate
from hafvul_model import SeqEncoder, GraphEncoder, CNNImage, Classifier, masked_pool

EPOCHS = 100
PATIENCE = 20


def compute_metrics(y, p, thr=0.5):
    y = np.asarray(y)
    p = np.asarray(p)
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(ap=float(average_precision_score(y, p)),
                f1=float(f1_score(y, pred)), acc=float(accuracy_score(y, pred)),
                prec=float(precision_score(y, pred, zero_division=0)),
                rec=float(recall_score(y, pred, zero_division=0)),
                mcc=float(matthews_corrcoef(y, pred)),
                fpr=float(fp / (fp + tn)) if (fp + tn) else 0.0,
                fp=int(fp), fn=int(fn), thr=float(thr))


def pick_threshold(y, p):
    """验证 F1 最高→Acc 高→阈值高。"""
    best = None
    for thr in np.linspace(0.0, 1.0, 1001):
        m = compute_metrics(y, p, thr)
        if best is None or (m['f1'], m['acc'], m['thr']) > (best['f1'], best['acc'], best['thr']):
            best = m
    return best['thr']


class Unimodal(nn.Module):
    def __init__(self, modality, cfg):
        super().__init__()
        self.modality = modality
        if modality == 'text':
            self.enc = SeqEncoder(768, cfg['d'])
        elif modality == 'graph':
            self.enc = GraphEncoder(787, cfg['d'], cfg['n_edge'], cfg['ggnn_steps'])
        elif modality == 'image':
            self.enc = CNNImage(256)
        self.cls = Classifier(256, 128)

    def forward(self, batch):
        if self.modality == 'text':
            h = self.enc(batch['e_c'].float())
            v = masked_pool(h, batch['tok_mask'], dim=1)
        elif self.modality == 'graph':
            h = self.enc(batch['x'].float(), batch['edge_index'], batch['edge_type'].long())
            B = batch['e_c'].shape[0]
            hpad = torch.zeros(B, batch['n_max'], h.shape[-1], device=h.device)
            nmask = torch.zeros(B, batch['n_max'], dtype=torch.bool, device=h.device)
            for b in range(B):
                m = batch['batch_idx'] == b
                n = int(m.sum())
                hpad[b, :n] = h[m]
                nmask[b, :n] = True
            v = masked_pool(hpad, nmask, dim=1)
        else:
            v = self.enc(batch['image'], batch['row_mask'])
        return self.cls(v)


def run_eval(model, dl, device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for batch in dl:
            for k in batch:
                if isinstance(batch[k], torch.Tensor):
                    batch[k] = batch[k].to(device)
            ys.append(batch['y'].cpu().numpy())
            ps.append(torch.sigmoid(model(batch)).cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--modality', required=True, choices=['text', 'graph', 'image'])
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--limit', type=int, default=0, help='冒烟用：每划分仅取前 N 样本')
    ap.add_argument('--epochs', type=int, default=EPOCHS, help='冒烟用：轮数上限')
    a = ap.parse_args()
    cfg = dict(d=128, heads=4, ggnn_steps=4, n_edge=14, dropout=0.2)
    BASE = Path('/root/autodl-tmp/HAF-Vul')
    outdir = BASE / 'experiments' / 'unimodal' / a.dataset / f'{a.modality}_seed{a.seed}'
    outdir.mkdir(parents=True, exist_ok=True)
    if (outdir / 'test_metrics.json').exists():
        print(f'{a.dataset} {a.modality} seed{a.seed} done, skip')
        return
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    gen = torch.Generator()
    gen.manual_seed(a.seed)
    use_g = a.modality == 'graph'
    use_i = a.modality == 'image'
    tr = HAFDataset(str(BASE), a.dataset, 'train', use_graph=use_g, use_image=use_i, limit=a.limit)
    va = HAFDataset(str(BASE), a.dataset, 'valid', use_graph=use_g, use_image=use_i, limit=a.limit)
    te = HAFDataset(str(BASE), a.dataset, 'test', use_graph=use_g, use_image=use_i, limit=a.limit)
    trl = DataLoader(tr, batch_size=16, collate_fn=collate, shuffle=True,
                     generator=gen, num_workers=4, persistent_workers=True)
    val = DataLoader(va, batch_size=64, collate_fn=collate, shuffle=False, num_workers=4)
    tel = DataLoader(te, batch_size=64, collate_fn=collate, shuffle=False, num_workers=4)
    n_pos = sum(tr.labels)
    w_p = (len(tr.labels) - n_pos) / max(n_pos, 1)
    model = Unimodal(a.modality, cfg).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    hist = []
    best_ap, best_epoch, best_state, bad = -1.0, -1, None, 0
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
        hist.append(mv)
        with (outdir / 'history.csv').open('a', newline='') as f:
            wcsv = csv.writer(f)
            if ep == 1:
                wcsv.writerow(list(mv.keys()))
            wcsv.writerow(list(mv.values()))
        if mv['ap'] > best_ap:
            best_ap, best_epoch, bad = mv['ap'], ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({'epoch': ep, 'ap': best_ap, 'model': best_state,
                        'config': cfg, 'seed': a.seed, 'w_p': w_p},
                       outdir / 'best.pt')
        else:
            bad += 1
        print(f'{a.dataset} {a.modality} s{a.seed} ep{ep} loss={mv["train_loss"]:.4f} '
              f'val_ap={mv["ap"]:.4f} best={best_ap:.4f}@{best_epoch} bad={bad} '
              f'elapsed={time.time()-t0:.0f}s', flush=True)
        if bad >= PATIENCE:
            break
    # 冻结检查点 + 阈值 → 测试
    ck = torch.load(outdir / 'best.pt', map_location='cpu')
    model.load_state_dict(ck['model'])
    model.cuda()
    yv, pv = run_eval(model, val, 0)
    thr = pick_threshold(yv, pv)
    yt, pt = run_eval(model, tel, 0)
    mt = compute_metrics(yt, pt, thr)
    mv_final = compute_metrics(yv, pv, thr)
    json.dump(dict(best_epoch=ck['epoch'], best_val_ap=best_ap, w_p=w_p, seed=a.seed,
                   val=dict(metrics=mv_final, n=len(yv)),
                   test=dict(metrics=mt, n=len(yt))),
              (outdir / 'test_metrics.json').open('w'), indent=1, ensure_ascii=False)
    np.savez(outdir / 'test_preds.npz', probs=pt, labels=yt)
    json.dump(dict(modality=a.modality, dataset=a.dataset, seed=a.seed,
                   best_epoch=best_epoch, val_ap=best_ap, test=mt),
              (outdir / 'val_metrics.json').open('w'), indent=1, ensure_ascii=False)
    print(f'DONE {a.dataset} {a.modality} s{a.seed} best_ep={best_epoch} '
          f'val_ap={best_ap:.4f} test_ap={mt["ap"]:.4f} test_f1={mt["f1"]:.4f} '
          f'thr={thr:.3f}', flush=True)


if __name__ == '__main__':
    main()
