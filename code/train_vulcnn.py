# -*- coding: utf-8 -*-
"""VulCNN 同环境复现（protocol_step21_more_baselines.json，2026-12-24 冻结）：
- TextCNN 官方结构逐字（Conv2d(3,32,(k,128)) k=1..10 → max-pool → concat320 → FC2，dropout 0.1）；
- 图像 [3,100,128]（中心性×语句嵌入，官方 sent2vec 同源）；有效行掩码（rows 字段）；
- 统一训练协议（AdamW 5e-4/wd 0.01/batch 16/100 epochs/patience 20 验证AP/grad clip/加权BCE；
  AP选点、阈值 F1→Acc→高；3 种子）。原论文多类型分类——统一环境按二分类（偏差记录）。
"""
import argparse, csv, json, time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from train_unimodal import compute_metrics, pick_threshold


def run_eval_vulcnn(model, dl, device):
    """train_vulcnn 专用评估：批量是 dict，取 batch['image'] 输入模型。"""
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for batch in dl:
            logit = model(batch['image'].to(device))
            ys.append(batch['y'].numpy())
            ps.append(torch.sigmoid(logit).float().cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)

EPOCHS = 100
PATIENCE = 20


class ImgDS(Dataset):
    def __init__(self, base, dataset, split, limit=0):
        self.base = Path(base)
        self.dir = self.base / 'features' / 'image_vulcnn' / dataset / split
        self.index = {json.loads(l)['sample_id']: json.loads(l)['rows']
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
        img = torch.from_numpy(np.load(self.dir / f'{sid}.npy'))          # [3,100,128]
        rm = torch.arange(100) < self.index.get(sid, 0)
        return img, rm, torch.tensor(float(self.rows[i]['label']))


def collate(items):
    return dict(image=torch.stack([it[0] for it in items]),
                row_mask=torch.stack([it[1] for it in items]),
                y=torch.stack([it[2] for it in items]))


class TextCNN(nn.Module):
    def __init__(self, hidden_size=128):
        super().__init__()
        self.filter_sizes = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
        self.num_filters = 32
        self.convs = nn.ModuleList(
            [nn.Conv2d(3, self.num_filters, (k, hidden_size)) for k in self.filter_sizes])
        self.dropout = nn.Dropout(0.1)
        self.fc = nn.Linear(self.num_filters * len(self.filter_sizes), 1)

    def forward(self, x):
        out = x.float()
        h = torch.cat([self.conv_and_pool(out, conv) for conv in self.convs], 1)
        out = self.dropout(h)
        return self.fc(out).squeeze(-1)

    def conv_and_pool(self, x, conv):
        x = F.relu(conv(x)).squeeze(3)
        x = F.max_pool1d(x, x.size(2)).squeeze(2)
        return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    a = ap.parse_args()
    BASE = Path('/root/autodl-tmp/HAF-Vul')
    outdir = BASE / 'experiments' / 'vulcnn' / a.dataset / f'seed{a.seed}'
    outdir.mkdir(parents=True, exist_ok=True)
    if (outdir / 'test_metrics.json').exists():
        print(f'{a.dataset} seed{a.seed} done, skip')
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
    n_pos = sum(r['label'] for r in tr.rows)
    w_p = (len(tr.rows) - n_pos) / max(n_pos, 1)
    model = TextCNN().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    best_ap, best_epoch, bad = -1.0, -1, 0
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        tot = 0.0
        for batch in trl:
            logit = model(batch['image'].to(0))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logit, batch['y'].to(0), pos_weight=torch.tensor(w_p, device=0))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(batch['y'])
        yv, pv = run_eval_vulcnn(model, val, 0)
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
            torch.save({'epoch': ep, 'ap': best_ap,
                        'model': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        'seed': a.seed, 'w_p': w_p},
                       outdir / 'best.pt')
        else:
            bad += 1
        print(f'{a.dataset} vulcnn s{a.seed} ep{ep} loss={mv["train_loss"]:.4f} '
              f'val_ap={mv["ap"]:.4f} best={best_ap:.4f}@{best_epoch} bad={bad} '
              f'elapsed={time.time()-t0:.0f}s', flush=True)
        if bad >= PATIENCE:
            break
    ck = torch.load(outdir / 'best.pt', map_location='cpu')
    model.load_state_dict(ck['model'])
    model.cuda()
    yv, pv = run_eval_vulcnn(model, val, 0)
    thr = pick_threshold(yv, pv)
    yt, pt = run_eval_vulcnn(model, tel, 0)
    mt = compute_metrics(yt, pt, thr)
    mv_final = compute_metrics(yv, pv, thr)
    json.dump(dict(best_epoch=ck['epoch'], best_val_ap=best_ap, w_p=w_p, seed=a.seed,
                   val=dict(metrics=mv_final, n=len(yv)),
                   test=dict(metrics=mt, n=len(yt))),
              (outdir / 'test_metrics.json').open('w'), indent=1, ensure_ascii=False)
    np.savez(outdir / 'test_preds.npz', probs=pt, labels=yt)
    print(f'DONE {a.dataset} vulcnn s{a.seed} best_ep={best_epoch} '
          f'val_ap={best_ap:.4f} test_ap={mt["ap"]:.4f} test_f1={mt["f1"]:.4f} '
          f'thr={thr:.3f}', flush=True)


if __name__ == '__main__':
    main()
