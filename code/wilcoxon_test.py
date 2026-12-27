# -*- coding: utf-8 -*-
"""双侧 Wilcoxon 符号秩检验（协议 protocol_step27_wilcoxon.json）。

HAF-Vul vs VulBERTa，逐数据集 × 逐指标，五次独立运行（种子 42-46）成对观测，
枚举法计算精确双侧 p 值（n=5 时最小 p=0.0625），输出写入 wilcoxon_report.json。
"""
import json
import glob
from pathlib import Path
from itertools import combinations

BASE = Path('/root/autodl-tmp/HAF-Vul')
METRICS = ['ap', 'prec', 'f1', 'mcc']


def load_seed_metrics(ds, model):
    """返回 {seed: {metric: value}}；model 为 'full' 或 'vulberta'。"""
    out = {}
    if model == 'full':
        files = glob.glob(f'{BASE}/experiments/multimodal/{ds}/full_seed*/test_metrics.json')
    else:
        files = glob.glob(f'{BASE}/experiments/seqbaselines/{ds}/vulberta_seed*/test_metrics.json')
    for f in files:
        d = json.load(open(f))
        seed = d.get('seed')
        if seed is None:
            continue
        m = d['test']['metrics']
        out[seed] = {k: m[k] for k in METRICS}
    return out


def wilcoxon_signed_rank(diffs):
    """双侧精确 Wilcoxon 符号秩检验（n=5 用枚举法求精确 p）。"""
    diffs = [d for d in diffs if abs(d) > 1e-12]
    n = len(diffs)
    if n == 0:
        return None, None, 1.0
    ranks = sorted(range(n), key=lambda i: abs(diffs[i]))
    signed = [0] * n
    W_obs = 0
    for r, i in enumerate(ranks, 1):
        s = (r if diffs[i] > 0 else -r)
        signed[i] = s
        if s > 0:
            W_obs += s
    # 枚举 2^n 符号组合求精确双侧 p
    total = 0
    extreme = 0
    maxW = n * (n + 1) // 2
    for mask in range(1 << n):
        W = sum(abs(signed[i]) for i in range(n) if (mask >> i) & 1)
        total += 1
        if abs(W - maxW / 2) >= abs(W_obs - maxW / 2):
            extreme += 1
    return W_obs, maxW, extreme / total


def main():
    ds_list = ['devign', 'libav', 'chrome', 'github']
    report = {}
    for ds in ds_list:
        haf = load_seed_metrics(ds, 'full')
        vul = load_seed_metrics(ds, 'vulberta')
        seeds = sorted(set(haf) & set(vul))
        if len(seeds) < 5:
            print(f'{ds}: only {len(seeds)} paired seeds, skip')
            report[ds] = {'n': len(seeds), 'note': 'insufficient seeds'}
            continue
        row = {'n': len(seeds)}
        for k in METRICS:
            diffs = [haf[s][k] - vul[s][k] for s in seeds]
            W, maxW, p = wilcoxon_signed_rank(diffs)
            row[k] = {'W': W, 'maxW': maxW, 'p': round(p, 4),
                      'diffs': [round(d, 4) for d in diffs]}
        report[ds] = row
        print(ds, {k: (v.get('p') if isinstance(v, dict) else v) for k, v in row.items()})
    json.dump(report, open(f'{BASE}/experiments/wilcoxon_report.json', 'w'),
              indent=1, ensure_ascii=False)
    print('wilcoxon report written')


if __name__ == '__main__':
    main()
