# -*- coding: utf-8 -*-
"""VulCNN 图像构建（protocol_step21_more_baselines.json，2026-12-24 冻结）：
- 行级 PDG 无向图 → 度中心性/接近中心性/Katz 中心性（官方 ImageGeneration.py 同口径）；
- 行向量 = Step 6 语句嵌入（自训 Sent2Vec 128，官方用 sent2vec 同源）；
- 三通道 = 中心性 × 行向量；尺寸 [3,100,128]（官方 max_len=100/hidden=128）；
- Katz 收敛失败 → 该通道置零并计数；输出 features/image_vulcnn/<ds>/<split>/<sid>.npy。
"""
import argparse, json, time
from pathlib import Path

import networkx as nx
import numpy as np

ROWS = 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--splits', nargs='+', default=['train', 'valid', 'test'])
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    BASE = Path('/root/autodl-tmp/HAF-Vul')
    for split in a.splits:
        outdir = BASE / 'features' / 'image_vulcnn' / a.dataset / split
        outdir.mkdir(parents=True, exist_ok=True)
        rows = [json.loads(l) for l in (BASE / 'manifests' / 'cleaned' / f'{a.dataset}.jsonl')
                .read_text(encoding='utf8').splitlines() if l.strip() and
                json.loads(l)['split'] == split]
        if a.limit:
            rows = rows[:a.limit]
        todo = [r for r in rows if not (outdir / f"{r['sample_id']}.npy").exists()]
        t0 = time.time()
        katz_fail = 0
        for i, r in enumerate(todo):
            sid = r['sample_id']
            pdgf = BASE / 'preprocessing' / 'cpg' / a.dataset / f'{sid}.pdg.json'
            embf = BASE / 'features' / 'image' / a.dataset / split / f'{sid}.emb.npy'
            pdg = json.loads(pdgf.read_text())
            nodes = pdg['pdg_nodes'][:ROWS]
            n = len(nodes)
            G = nx.Graph()
            G.add_nodes_from(nodes)
            G.add_edges_from([(u, v) for u, v, _ in pdg['pdg_edges'] if u != v])
            deg = nx.degree_centrality(G)
            clo = nx.closeness_centrality(G)
            try:
                katz = nx.katz_centrality(G, alpha=0.1, max_iter=1000)
            except nx.PowerIterationFailedConvergence:
                katz = {v: 0.0 for v in G.nodes()}
                katz_fail += 1
            img = np.zeros((3, ROWS, 128), dtype=np.float32)
            if n > 0 and embf.exists():
                emb = np.load(embf).astype(np.float32)[:n]          # [n,128]
                for ch, cdict in enumerate([deg, clo, katz]):
                    cen = np.array([cdict.get(v, 0.0) for v in nodes])[:, None]
                    img[ch, :n] = cen * emb
            np.save(outdir / f'{sid}.npy', img)
            if (i + 1) % 2000 == 0:
                print(f'{split} {i+1}/{len(todo)} elapsed={time.time()-t0:.0f}s', flush=True)
        (outdir / 'index.jsonl').write_text(
            '\n'.join(json.dumps({'sample_id': r['sample_id'],
                                  'rows': min(len(json.loads((BASE / 'preprocessing' / 'cpg' /
                                   a.dataset / f"{r['sample_id']}.pdg.json").read_text())['pdg_nodes']), ROWS)})
                      for r in rows) + '\n')
        print(f'{split} DONE n={len(todo)} katz_fail={katz_fail} '
              f'elapsed={time.time()-t0:.0f}s', flush=True)
    print(f'{a.dataset} ALL DONE', flush=True)


if __name__ == '__main__':
    main()
