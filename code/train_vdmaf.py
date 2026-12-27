# -*- coding: utf-8 -*-
"""VDMAF 复现（协议 protocol_step29_vdmaf.json）。

模型对应 yangli12138/VDMAF（IST 2025）的 Devign 实现：getTokens 词元化、
代码/节点双 Word2Vec（300 维）、随机初始化的 10 头注意力融合特征、
BiLSTM(100)+3×LSTM(100)+sigmoid 分类器、BCE 损失、Adam、batch 1024、maxlen 200。
与原文的差异见协议文件（节点词元取自 Joern4 CPG、Word2Vec 仅训练集等）。
"""
import argparse
import gzip
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from gensim.models import Word2Vec
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_score)

BASE = Path('/root/autodl-tmp/HAF-Vul')
OUT = BASE / 'experiments' / 'vdmaf'


def getTokens(change):
    tokens = []
    change = change.replace(" .", ".")
    change = change.replace(" ,", ",")
    change = change.replace(" )", ")")
    change = change.replace(" (", "(")
    change = change.replace(" ]", "]")
    change = change.replace(" [", "[")
    change = change.replace(" {", "{")
    change = change.replace(" }", "}")
    change = change.replace(" :", ":")
    change = change.replace("- ", "-")
    change = change.replace("+ ", "+")
    change = change.replace(" =", "=")
    change = change.replace("= ", "=")
    splitchars = [" ", "\t", "\n", ".", ":", "(", ")", "[", "]", "<", ">",
                  "+", "-", "=", "\"", "\'", "*", "/", "\\", "~", "{", "}",
                  "!", "?", "*", ";", ",", "%", "&"]
    start = 0
    end = 0
    for i in range(0, len(change)):
        if change[i] in splitchars:
            if i > start:
                start = start + 1
                end = i
                if start == 1:
                    token = change[:end]
                else:
                    token = change[start:end]
                if len(token) > 0:
                    tokens.append(token)
                tokens.append(change[i])
                start = i
    return tokens


def compute_metrics(y, p, thr=0.5):
    y = np.asarray(y)
    p = np.asarray(p)
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(ap=float(average_precision_score(y, p)),
                f1=float(f1_score(y, pred)),
                prec=float(precision_score(y, pred, zero_division=0)),
                mcc=float(matthews_corrcoef(y, pred)), thr=float(thr))


def pick_threshold(y, p):
    best = None
    for thr in np.linspace(0.0, 1.0, 1001):
        m = compute_metrics(y, p, thr)
        if best is None or (m['f1'], m['ap'], m['thr']) > (best['f1'], best['ap'], best['thr']):
            best = m
    return best['thr']


class BiLSTMClf(nn.Module):
    """BiLSTM(100,seq)->Dropout(0.4)->LSTM(100)x3->Dropout(0.4)->Dense(1,sigmoid)"""

    def __init__(self, d=300, neurons=100, dropout=0.4):
        super().__init__()
        self.bi = nn.LSTM(d, neurons, batch_first=True, bidirectional=True)
        self.l1 = nn.LSTM(2 * neurons, neurons, batch_first=True)
        self.l2 = nn.LSTM(neurons, neurons, batch_first=True)
        self.l3 = nn.LSTM(neurons, neurons, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(neurons, 1)

    def forward(self, x):
        out, _ = self.bi(x)
        out = self.drop(out)
        out, _ = self.l1(out)
        out = self.drop(out)
        out, _ = self.l2(out)
        out = self.drop(out)
        out, _ = self.l3(out)
        out = self.drop(out[:, -1])
        return torch.sigmoid(self.fc(out))


def load_rows(ds, limit):
    rows = [json.loads(l) for l in (BASE / 'manifests' / 'cleaned' / f'{ds}.jsonl')
            .read_text(encoding='utf8').splitlines() if l.strip()]
    if limit:
        rows = rows[:limit]
    return rows


def node_tokens(ds, rows):
    cache = {}
    for r in rows:
        f = BASE / 'preprocessing' / 'cpg' / ds / f"{r['sample_id']}.cpg.json.gz"
        if not f.exists():
            cache[r['sample_id']] = []
            continue
        with gzip.open(f, 'rt', encoding='utf-8') as fp:
            d = json.load(fp)
        toks = []
        for v in d.get('vertices', []):
            code = (v.get('properties') or {}).get('CODE')
            if code:
                c = code[0] if isinstance(code, list) else code
                toks.extend(getTokens(c))
        cache[r['sample_id']] = toks
    return cache


def train_w2v(sentences, seed):
    return Word2Vec(sentences=sentences, vector_size=300, min_count=5, window=5,
                    epochs=100, workers=8, seed=seed, negative=5, sg=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    ds = a.dataset
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    t0 = time.time()

    rows = load_rows(ds, a.limit)
    by_split = {'train': [], 'valid': [], 'test': []}
    for r in rows:
        by_split[r['split']].append(r)
    print(f'[{ds}] n={len(rows)} splits='
          f'{[len(by_split[k]) for k in by_split]}', flush=True)

    # 词元流
    code_toks = {r['sample_id']: getTokens(r['source_code']) for r in rows}
    node_toks = node_tokens(ds, rows)

    # Word2Vec（仅训练集，每数据集一次并缓存）
    tr_ids = [r['sample_id'] for r in by_split['train']]
    if not tr_ids:
        tr_ids = [r['sample_id'] for r in rows]
    w2v_dir = OUT / ds / 'w2v'
    w2v_dir.mkdir(parents=True, exist_ok=True)
    c_path, n_path = w2v_dir / 'code.model', w2v_dir / 'node.model'
    if c_path.exists() and n_path.exists():
        t1 = time.time()
        wv_code = Word2Vec.load(str(c_path))
        wv_node = Word2Vec.load(str(n_path))
        print(f'[{ds}] w2v loaded {time.time()-t1:.0f}s', flush=True)
    else:
        t1 = time.time()
        wv_code = train_w2v([code_toks[s] for s in tr_ids], 42)
        wv_node = train_w2v([node_toks[s] for s in tr_ids], 42)
        wv_code.save(str(c_path))
        wv_node.save(str(n_path))
        print(f'[{ds}] w2v trained {time.time()-t1:.0f}s '
              f'(vocab {len(wv_code.wv)} / {len(wv_node.wv)})', flush=True)

    common = set(wv_code.wv.key_to_index) & set(wv_node.wv.key_to_index)

    # 融合：随机初始化的 Linear(300,300)（原文退化的 MHA），逐公共词元作用于节点向量
    torch.manual_seed(a.seed)
    fuse = nn.Linear(300, 300)
    nn.init.xavier_uniform_(fuse.weight)
    nn.init.zeros_(fuse.bias)
    fuse = fuse.to(device)
    node_vec_cache = {}

    def node_vec(tok):
        v = node_vec_cache.get(tok)
        if v is None:
            v = torch.tensor(wv_node.wv[tok], dtype=torch.float32, device=device)
            node_vec_cache[tok] = v
        return v

    def build_seq(sid):
        seq = []
        for t in code_toks[sid]:
            if t in common and t != ' ':
                seq.append(fuse(node_vec(t)).detach())
        return seq

    def make_X(items):
        X = []
        for r in items:
            seq = build_seq(r['sample_id'])
            if len(seq) > 200:
                seq = seq[:200]  # 前截断（同 Keras pad_sequences）
            X.append(seq)
        # 左侧 padding 到 200
        Xp = torch.zeros(len(X), 200, 300, device=device)
        for i, s in enumerate(X):
            n = len(s)
            if n:
                Xp[i, 200 - n:] = torch.stack(s)
        return Xp

    tr_items = by_split['train']
    va_items = by_split['valid']
    te_items = by_split['test']
    Xtr = make_X(tr_items)
    ytr = torch.tensor([r['label'] for r in tr_items], dtype=torch.float32, device=device)
    Xva = make_X(va_items)
    yva = torch.tensor([r['label'] for r in va_items], dtype=torch.float32, device=device)
    Xte = make_X(te_items)
    yte = torch.tensor([r['label'] for r in te_items], dtype=torch.float32, device=device)
    print(f'[{ds}] features ready {time.time()-t0:.0f}s', flush=True)

    torch.manual_seed(a.seed)
    model = BiLSTMClf().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.BCELoss()
    best_ap, best_epoch, bad = -1.0, -1, 0
    best_state = None
    best_va_probs = None
    bs = 1024
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr), device=device)
        tot, nb = 0.0, 0
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            p = model(Xtr[idx]).squeeze(-1)
            loss = lossf(p, ytr[idx])
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
            nb += len(idx)
        model.eval()
        with torch.no_grad():
            pv = model(Xva).squeeze(-1).cpu().numpy()
        vap = float(average_precision_score(yva.cpu().numpy(), pv))
        if vap > best_ap:
            best_ap, best_epoch, bad = vap, ep, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            best_va_probs = pv
        else:
            bad += 1
        print(f'{ds} vdmaf s{a.seed} ep{ep} loss={tot/max(nb,1):.4f} '
              f'val_ap={vap:.4f} best={best_ap:.4f}@{best_epoch} bad={bad} '
              f'elapsed={time.time()-t0:.0f}s', flush=True)
        if bad >= 10:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pt = model(Xte).squeeze(-1).cpu().numpy()
    thr = pick_threshold(yva.cpu().numpy(), best_va_probs)
    mt = compute_metrics(yte.cpu().numpy(), pt, thr)
    out_dir = OUT / ds / f'seed{a.seed}'
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(dict(best_epoch=best_epoch, best_val_ap=best_ap, seed=a.seed,
                   test={'metrics': mt}), open(out_dir / 'test_metrics.json', 'w'),
              indent=1)
    print(f'DONE {ds} vdmaf s{a.seed} best_ep={best_epoch} '
          f'val_ap={best_ap:.4f} test_ap={mt["ap"]:.4f} test_f1={mt["f1"]:.4f} '
          f'thr={thr:.3f}', flush=True)


if __name__ == '__main__':
    main()
