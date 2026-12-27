# -*- coding: utf-8 -*-
"""VulGAI 同环境复现（protocol_step26_vulgai.json，2026-12-25 冻结）：
- 论文（Zhang & Xin, C&S 2023）：Joern PDG → Sent2Vec 节点嵌入 → 中心性图像
  （度 + 接近 + 二阶中心性，即用二阶替换 VulCNN 的 Katz）→ jump 结构 2D 卷积
  + 1D 卷积 + 全连接分类。无官方代码（VulSCC 注明自行重实现），本实现按论文描述；
- 图像复用 features/image 三通道（D/C/S 与论文中心性集合一致，[3,150,128]）；
- 统一训练协议（AdamW 5e-4/wd 0.01/batch 16/100 epochs/patience 20 验证AP/
  grad clip/加权BCE；AP选点、阈值 F1→Acc→高；3 种子），与 VulCNN 同族。
"""
import argparse, csv, json, time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from train_unimodal import compute_metrics, pick_threshold

EPOCHS = 100
PATIENCE = 20
ROWS = 150


def run_eval_vulgai(model, dl, device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for batch in dl:
            logit = model(batch['image'].to(device), batch['row_mask'].to(device))
            ys.append(batch['y'].numpy())
            ps.append(torch.sigmoid(logit).float().cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


class ImgDS(Dataset):
    """读 features/image（度/接近/二阶三通道图像）+ 有效行掩码。"""

    def __init__(self, base, dataset, split, limit=0):
        self.base = Path(base)
        self.dir = self.base / 'features' / 'image' / dataset / split
        self.index = {json.loads(l)['sample_id']: int(json.loads(l).get('kept_rows', 0))
                      for l in (self.dir / 'index.jsonl').read_text(encoding='utf8').splitlines()}
        rows = [json.loads(l) for l in (self.base / 'manifests' / 'cleaned' / f'{dataset}.jsonl')
                .read_text(encoding='utf8').splitlines() if l.strip() and
                json.loads(l)['split'] == split]
        if limit:
            rows = rows[:limit]
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        sid = self.rows[i]['sample_id']
        img = torch.from_numpy(np.load(self.dir / f'{sid}.npy').astype(np.float32))  # [3,150,128]
        rm = torch.arange(ROWS) < self.index.get(sid, 0)
        return img, rm, torch.tensor(float(self.rows[i]['label']))


def collate(items):
    return dict(image=torch.stack([it[0] for it in items]),
                row_mask=torch.stack([it[1] for it in items]),
                y=torch.stack([it[2] for it in items]))


class VulGAICNN(nn.Module):
    """jump 结构：2D 卷积块带跳跃连接 + 1D 卷积块带跳跃连接 + 掩码均值池化 + FC。"""

    def __init__(self, dropout=0.1):
        super().__init__()
        self.c1 = nn.Conv2d(3, 64, (3, 128))          # [B,64,148,1]
        self.c2 = nn.Conv2d(64, 64, (3, 1))           # [B,64,146,1] + jump(c1裁剪)
        self.proj = nn.Conv2d(64, 128, (1, 1))        # 通道对齐投影
        self.c3 = nn.Conv2d(64, 128, (3, 1))          # [B,128,144,1] + jump(proj)
        self.d1 = nn.Conv1d(128, 256, 3)              # [B,256,142]
        self.d2 = nn.Conv1d(256, 256, 3)              # [B,256,140] + jump(d1裁剪)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 1))

    def forward(self, x, row_mask):
        x = x.float()
        h1 = F.relu(self.c1(x))
        h2 = F.relu(self.c2(h1))
        h2 = h2 + h1[:, :, :h2.size(2), :]            # jump
        h3 = F.relu(self.c3(h2))
        h3 = h3 + self.proj(h2)[:, :, :h3.size(2), :]  # jump（通道对齐+高度裁剪）
        s = h3.squeeze(3)                             # [B,128,144]
        g1 = F.relu(self.d1(s))                       # [B,256,142]
        g2 = F.relu(self.d2(g1))                      # [B,256,140]
        g2 = g2 + g1[:, :, :g2.size(2)]               # jump
        # 有效行掩码均值池化（掩码随卷积长度同步收缩）
        L = g2.size(2)
        m = row_mask[:, :L].unsqueeze(1).float()      # [B,1,L]
        v = (g2 * m).sum(2) / m.sum(2).clamp(min=1)
        v = self.drop(v)
        return self.fc(v).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    a = ap.parse_args()
    BASE = Path('/root/autodl-tmp/HAF-Vul')
    outdir = BASE / 'experiments' / 'vulgai' / a.dataset / f'seed{a.seed}'
    outdir.mkdir(parents=True, exist_ok=True)
    if (outdir / 'test_metrics.json').exists():
        print(f'{a.dataset} vulgai seed{a.seed} done, skip')
        return
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    gen = torch.Generator()
    gen.manual_seed(a.seed)
    tr = ImgDS(str(BASE), a.dataset, 'train', a.limit)
    va = ImgDS(str(BASE), a.dataset, 'valid', a.limit)
    te = ImgDS(str(BASE), a.dataset, 'test', a.limit)
    trl = DataLoader(tr, batch_size=16, collate_fn=collate, shuffle=True,
                     generator=gen, num_workers=4, persistent_workers=True)
    val = DataLoader(va, batch_size=64, collate_fn=collate, shuffle=False, num_workers=4)
    tel = DataLoader(te, batch_size=64, collate_fn=collate, shuffle=False, num_workers=4)
    n_pos = sum(int(r['label']) for r in tr.rows)
    w_p = (len(tr.rows) - n_pos) / max(n_pos, 1)
    model = VulGAICNN().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    best_ap, best_epoch, bad = -1.0, -1, 0
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        tot = 0.0
        for batch in trl:
            logit = model(batch['image'].to(0), batch['row_mask'].to(0))
            loss = F.binary_cross_entropy_with_logits(
                logit, batch['y'].to(0), pos_weight=torch.tensor(w_p, device=0))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(batch['y'])
        yv, pv = run_eval_vulgai(model, val, 0)
        mv = compute_metrics(yv, pv)
        mv['epoch'] = ep
        mv['train_loss'] = tot / len(tr.rows)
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
        print(f'{a.dataset} vulgai s{a.seed} ep{ep} loss={mv["train_loss"]:.4f} '
              f'val_ap={mv["ap"]:.4f} best={best_ap:.4f}@{best_epoch} bad={bad} '
              f'elapsed={time.time()-t0:.0f}s', flush=True)
        if bad >= PATIENCE:
            break
    ck = torch.load(outdir / 'best.pt', map_location='cpu')
    model.load_state_dict(ck['model'])
    model.cuda()
    yv, pv = run_eval_vulgai(model, val, 0)
    thr = pick_threshold(yv, pv)
    yt, pt = run_eval_vulgai(model, tel, 0)
    mt = compute_metrics(yt, pt, thr)
    mv_final = compute_metrics(yv, pv, thr)
    json.dump(dict(best_epoch=ck['epoch'], best_val_ap=best_ap, w_p=w_p, seed=a.seed,
                   val=dict(metrics=mv_final, n=len(yv)),
                   test=dict(metrics=mt, n=len(yt))),
              (outdir / 'test_metrics.json').open('w'), indent=1, ensure_ascii=False)
    np.savez(outdir / 'test_preds.npz', probs=pt, labels=yt)
    print(f'DONE {a.dataset} vulgai s{a.seed} best_ep={best_epoch} '
          f'val_ap={best_ap:.4f} test_ap={mt["ap"]:.4f} test_f1={mt["f1"]:.4f} '
          f'thr={thr:.3f}', flush=True)


if __name__ == '__main__':
    main()
