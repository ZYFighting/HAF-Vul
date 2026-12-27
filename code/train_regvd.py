# -*- coding: utf-8 -*-
"""ReGVD 同环境复现（protocol_step25_regvd.json，2026-12-25 冻结）：
- 架构按 ReGVD 论文（ICSE 2022）：源码词元序列构成路径图（相邻词元连边），
  GraphCodeBERT 编码词元节点特征，GCN 层+残差连接，sum 与 max 双路图级池化；
- 训练协议与序列基线一致（lr 2e-5 全量微调 / wd 0.01 / batch 16 / 加权BCE /
  验证AP选点 / patience 20 / grad clip 1.0 / 种子 42,43,44）；
- 分类头偏置初始化 log(n_pos/n_neg)（避免加权BCE鞍点，同 seq_finetune 修复）。
"""
import argparse, csv, json, math, time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from seq_finetune import SrcDS, collate
from train_unimodal import compute_metrics, pick_threshold

EPOCHS = 100
PATIENCE = 20
MAX_LEN = 512


def run_eval_regvd(model, dl, device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for batch in dl:
            logit = model(batch['input_ids'].to(device), batch['mask'].to(device))
            ys.append(batch['y'].numpy())
            ps.append(torch.sigmoid(logit).float().cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


class GCNLayer(nn.Module):
    """路径图 GCN：h_i' = ReLU(h_i W_self + (h_{i-1}+h_{i+1}) W_neigh + b)，带残差。"""

    def __init__(self, d):
        super().__init__()
        self.w_self = nn.Linear(d, d, bias=False)
        self.w_neigh = nn.Linear(d, d, bias=False)
        self.bias = nn.Parameter(torch.zeros(d))

    def forward(self, h, mask):
        # h [B,L,d]；邻居和 = 左移+右移（掩码外为0）
        h_l = torch.zeros_like(h)
        h_r = torch.zeros_like(h)
        h_l[:, 1:, :] = h[:, :-1, :]
        h_r[:, :-1, :] = h[:, 1:, :]
        neigh = h_l + h_r
        out = self.w_self(h) + self.w_neigh(neigh) + self.bias
        out = out * mask.unsqueeze(-1).float()
        return F.relu(out)


class ReGVD(nn.Module):
    def __init__(self, name='microsoft/graphcodebert-base', layers=2, dropout=0.2):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name, trust_remote_code=True)
        d = self.enc.config.hidden_size
        self.gcns = nn.ModuleList([GCNLayer(d) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(2 * d, 128), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(128, 1))

    def set_prior_bias(self, n_pos, n_neg):
        b = float(np.log((n_pos + 1e-6) / (n_neg + 1e-6)))
        nn.init.constant_(self.head[-1].bias, b)

    def forward(self, input_ids, mask):
        h = self.enc(input_ids, attention_mask=mask).last_hidden_state  # [B,L,768]
        m = mask.unsqueeze(-1).float()
        for g in self.gcns:
            h = self.drop(g(h, mask)) + h * m  # 残差
        v_sum = (h * m).sum(1)
        v_max = (h * m).amax(1)
        v = torch.cat([v_sum, v_max], dim=-1)
        return self.head(v).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    ap.add_argument('--lr', type=float, default=2e-5)
    a = ap.parse_args()
    BASE = Path('/root/autodl-tmp/HAF-Vul')
    outdir = BASE / 'experiments' / 'seqbaselines' / a.dataset / f'regvd_seed{a.seed}'
    outdir.mkdir(parents=True, exist_ok=True)
    if (outdir / 'test_metrics.json').exists():
        print(f'{a.dataset} regvd seed{a.seed} done, skip')
        return
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    gen = torch.Generator()
    gen.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained('microsoft/graphcodebert-base')
    tr = SrcDS(str(BASE), a.dataset, 'train', tok, a.limit)
    va = SrcDS(str(BASE), a.dataset, 'valid', tok, a.limit)
    te = SrcDS(str(BASE), a.dataset, 'test', tok, a.limit)
    trl = torch.utils.data.DataLoader(tr, batch_size=16, collate_fn=collate, shuffle=True,
                                      generator=gen, num_workers=4, persistent_workers=True)
    val = torch.utils.data.DataLoader(va, batch_size=32, collate_fn=collate, shuffle=False, num_workers=4)
    tel = torch.utils.data.DataLoader(te, batch_size=32, collate_fn=collate, shuffle=False, num_workers=4)
    n_pos = sum(tr.labels)
    w_p = (len(tr.labels) - n_pos) / max(n_pos, 1)
    model = ReGVD().cuda()
    model.set_prior_bias(n_pos, len(tr.labels) - n_pos)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    best_ap, best_epoch, bad = -1.0, -1, 0
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        tot = 0.0
        for batch in trl:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logit = model(batch['input_ids'].to(0), batch['mask'].to(0))
                loss = F.binary_cross_entropy_with_logits(
                    logit, batch['y'].to(0), pos_weight=torch.tensor(w_p, device=0))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(batch['y'])
        yv, pv = run_eval_regvd(model, val, 0)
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
            torch.save({'epoch': ep, 'ap': best_ap, 'seed': a.seed, 'w_p': w_p,
                        'model': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}},
                       outdir / 'best.pt')
        else:
            bad += 1
        print(f'{a.dataset} regvd s{a.seed} ep{ep} loss={mv["train_loss"]:.4f} '
              f'val_ap={mv["ap"]:.4f} best={best_ap:.4f}@{best_epoch} bad={bad} '
              f'elapsed={time.time()-t0:.0f}s', flush=True)
        if bad >= PATIENCE:
            break
    ck = torch.load(outdir / 'best.pt', map_location='cpu')
    model.load_state_dict(ck['model'])
    model.cuda()
    yv, pv = run_eval_regvd(model, val, 0)
    thr = pick_threshold(yv, pv)
    yt, pt = run_eval_regvd(model, tel, 0)
    mt = compute_metrics(yt, pt, thr)
    mv_final = compute_metrics(yv, pv, thr)
    json.dump(dict(best_epoch=ck['epoch'], best_val_ap=best_ap, w_p=w_p, seed=a.seed,
                   val=dict(metrics=mv_final, n=len(yv)),
                   test=dict(metrics=mt, n=len(yt))),
              (outdir / 'test_metrics.json').open('w'), indent=1, ensure_ascii=False)
    np.savez(outdir / 'test_preds.npz', probs=pt, labels=yt)
    print(f'DONE {a.dataset} regvd s{a.seed} best_ep={best_epoch} '
          f'val_ap={best_ap:.4f} test_ap={mt["ap"]:.4f} test_f1={mt["f1"]:.4f} '
          f'thr={thr:.3f}', flush=True)


if __name__ == '__main__':
    main()
