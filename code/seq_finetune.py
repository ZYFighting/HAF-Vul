# -*- coding: utf-8 -*-
"""第一梯队序列基线同环境复现（protocol_step16_seqbaselines.json，2026-12-23 冻结）：
- linevul：microsoft/codebert-base 全量微调，[CLS] 池化（LineVul 原实现口径）；
- unixcoder：microsoft/unixcoder-base 全量微调，[CLS] 池化；
- codet5p：Salesforce/codet5p-220m 全量微调，编码器输出 mean 池化；
- 输入：冻结清单原始源码（各自 tokenizer，max 512，截断+填充）；
- 分类头统一：Linear(768,128) GELU Dropout → Linear(128,1)；
- 训练协议与全项目一致（AdamW 5e-4/wd 0.01/batch 16/100 epochs/patience 20 验证AP/
  grad clip 1.0/加权BCE；AP选点、阈值 F1→Acc→高；3 种子）；
- 效率口径：bf16 autocast（全量微调可行性），选点协议不变。
"""
import argparse, csv, json, time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer

from train_unimodal import compute_metrics, pick_threshold, run_eval

EPOCHS = 100
PATIENCE = 20
MAX_LEN = 512

MODELS = {
    'vulberta': 'claudios/VulBERTa-mlm',
    'linevul': 'microsoft/codebert-base',
    'codebert': 'microsoft/codebert-base',
    'unixcoder': 'microsoft/unixcoder-base',
    'codet5p': 'Salesforce/codet5p-220m',
}


class SrcDS(Dataset):
    def __init__(self, base, dataset, split, tok, limit=0):
        self.base = Path(base)
        rows = [json.loads(l) for l in (self.base / 'manifests' / 'cleaned' / f'{dataset}.jsonl')
                .read_text(encoding='utf8').splitlines() if l.strip() and
                json.loads(l)['split'] == split]
        if limit:
            rows = rows[:limit]
        self.labels = [int(r['label']) for r in rows]
        # 一次性预分词（vulberta 的 Clang 分词器 ~7.5ms/样本，按轮重复代价高）
        encs = [tok(r['source_code'], max_length=MAX_LEN, truncation=True,
                    padding='max_length', return_tensors='pt') for r in rows]
        self.input_ids = torch.stack([e['input_ids'][0] for e in encs])
        self.mask = torch.stack([e['attention_mask'][0] for e in encs])
        self.rows = len(rows)

    def __len__(self):
        return self.rows

    def __getitem__(self, i):
        return dict(input_ids=self.input_ids[i], mask=self.mask[i],
                    y=torch.tensor(float(self.labels[i])))


def collate(items):
    return dict(input_ids=torch.stack([it['input_ids'] for it in items]),
                mask=torch.stack([it['mask'] for it in items]),
                y=torch.stack([it['y'] for it in items]))


class SeqModel(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.enc = AutoModel.from_pretrained(MODELS[name], trust_remote_code=True)
        d = self.enc.config.hidden_size
        self.head = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1))

    def set_prior_bias(self, n_pos, n_neg):
        """打破加权BCE鞍点：将分类头偏置初始化为训练集正类先验对应的 logit
        （Focal Loss 同款初始化）。w_p=n_neg/n_pos 时 p=0.5 处梯度期望恰为零，
        预训练编码器+随机小头的初始 logit 恰落在鞍点，训练完全停滞。"""
        b = float(np.log((n_pos + 1e-6) / (n_neg + 1e-6)))
        nn.init.constant_(self.head[-1].bias, b)

    def forward(self, input_ids, mask):
        if self.name == 'codet5p':
            out = self.enc.encoder(input_ids, attention_mask=mask).last_hidden_state
            pooled = (out * mask.unsqueeze(-1).float()).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        else:
            out = self.enc(input_ids, attention_mask=mask).last_hidden_state
            pooled = out[:, 0, :]  # [CLS]
        return self.head(pooled).squeeze(-1)


def run_eval_seq(model, dl, device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for batch in dl:
            logit = model(batch['input_ids'].to(device), batch['mask'].to(device))
            ys.append(batch['y'].numpy())
            ps.append(torch.sigmoid(logit).float().cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(MODELS))
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    ap.add_argument('--lr', type=float, default=2e-5,
                    help='预训练编码器全量微调用 2e-5（LineVul 口径）；5e-4 会打散预训练特征')
    a = ap.parse_args()
    BASE = Path('/root/autodl-tmp/HAF-Vul')
    outdir = BASE / 'experiments' / 'seqbaselines' / a.dataset / f'{a.model}_seed{a.seed}'
    outdir.mkdir(parents=True, exist_ok=True)
    if (outdir / 'test_metrics.json').exists():
        print(f'{a.dataset} {a.model} seed{a.seed} done, skip')
        return
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    gen = torch.Generator()
    gen.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(MODELS[a.model], trust_remote_code=True)
    tr = SrcDS(str(BASE), a.dataset, 'train', tok, a.limit)
    va = SrcDS(str(BASE), a.dataset, 'valid', tok, a.limit)
    te = SrcDS(str(BASE), a.dataset, 'test', tok, a.limit)
    trl = DataLoader(tr, batch_size=16, collate_fn=collate, shuffle=True,
                     generator=gen, num_workers=4, persistent_workers=True)
    val = DataLoader(va, batch_size=32, collate_fn=collate, shuffle=False, num_workers=4)
    tel = DataLoader(te, batch_size=32, collate_fn=collate, shuffle=False, num_workers=4)
    n_pos = sum(tr.labels)
    w_p = (len(tr.labels) - n_pos) / max(n_pos, 1)
    model = SeqModel(a.model).cuda()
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
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    logit, batch['y'].to(0), pos_weight=torch.tensor(w_p, device=0))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(batch['y'])
        yv, pv = run_eval_seq(model, val, 0)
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
                        'name': a.model, 'seed': a.seed, 'w_p': w_p},
                       outdir / 'best.pt')
        else:
            bad += 1
        print(f'{a.dataset} {a.model} s{a.seed} ep{ep} loss={mv["train_loss"]:.4f} '
              f'val_ap={mv["ap"]:.4f} best={best_ap:.4f}@{best_epoch} bad={bad} '
              f'elapsed={time.time()-t0:.0f}s', flush=True)
        if bad >= PATIENCE:
            break
    ck = torch.load(outdir / 'best.pt', map_location='cpu')
    model.load_state_dict(ck['model'])
    model.cuda()
    yv, pv = run_eval_seq(model, val, 0)
    thr = pick_threshold(yv, pv)
    yt, pt = run_eval_seq(model, tel, 0)
    mt = compute_metrics(yt, pt, thr)
    mv_final = compute_metrics(yv, pv, thr)
    json.dump(dict(best_epoch=ck['epoch'], best_val_ap=best_ap, w_p=w_p, seed=a.seed,
                   model=a.model, val=dict(metrics=mv_final, n=len(yv)),
                   test=dict(metrics=mt, n=len(yt))),
              (outdir / 'test_metrics.json').open('w'), indent=1, ensure_ascii=False)
    np.savez(outdir / 'test_preds.npz', probs=pt, labels=yt)
    print(f'DONE {a.dataset} {a.model} s{a.seed} best_ep={best_epoch} '
          f'val_ap={best_ap:.4f} test_ap={mt["ap"]:.4f} test_f1={mt["f1"]:.4f} '
          f'thr={thr:.3f}', flush=True)


if __name__ == '__main__':
    main()
