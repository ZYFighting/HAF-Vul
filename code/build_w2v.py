# -*- coding: utf-8 -*-
"""Full-W2V 前置：每数据集独立 Word2Vec 训练 + 词元嵌入缓存（protocol_step18_w2v.json）。
冻结（2026-12-23，用户配置）：Skip-gram、vector_size=200、window=5、min_count=1、
negative=5、epochs=10、workers=1、seed=42、训练后冻结；
- 语料：仅该数据集 TRAIN 划分的源码行（VDMFF 行分词器，沿用 Step 6 口径）；
- 缓存：每样本按源码顺序展平行内词元，截断 510，嵌入（OOV→零向量）存 fp16
  features/w2v/<ds>/<split>.npz（emb [N,510,200]、mask [N,510]）；
- 验证/测试仅查询词向量，不参与训练。
"""
import argparse, json, time
from pathlib import Path

import numpy as np
from gensim.models import Word2Vec

from step6_corpus import tokenize_code_line

MAXLEN = 510
DIM = 200


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--splits', nargs='+', default=['train', 'valid', 'test'])
    ap.add_argument('--scn', action='store_true', help='规范化源码（features/scn/<ds>/<split>/<sid>.c）')
    a = ap.parse_args()
    BASE = Path('/root/autodl-tmp/HAF-Vul')
    out = BASE / 'features' / ('w2v_scn' if a.scn else 'w2v') / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in (BASE / 'manifests' / 'cleaned' / f'{a.dataset}.jsonl')
            .read_text(encoding='utf8').splitlines() if l.strip()]

    def src_of(r):
        if a.scn:
            f = BASE / 'features' / 'scn' / a.dataset / r['split'] / f"{r['sample_id']}.c"
            return f.read_text(encoding='utf8') if f.exists() else r['source_code']
        return r['source_code']

    # 训练语料：仅 train
    corpus = []
    for r in rows:
        if r['split'] != 'train':
            continue
        for line in src_of(r).splitlines():
            toks = tokenize_code_line(line)
            if toks:
                corpus.append(toks)
    print(f'{a.dataset} corpus: {len(corpus)} lines', flush=True)
    t0 = time.time()
    model = Word2Vec(sentences=corpus, vector_size=DIM, window=5, min_count=1,
                     sg=1, negative=5, epochs=10, workers=1, seed=42)
    model.save(str(out / 'w2v.model'))
    print(f'{a.dataset} w2v trained vocab={len(model.wv)} elapsed={time.time()-t0:.0f}s',
          flush=True)
    # 嵌入缓存（各划分，仅查询）
    for split in a.splits:
        rs = [r for r in rows if r['split'] == split]
        emb = np.zeros((len(rs), MAXLEN, DIM), dtype=np.float16)
        mask = np.zeros((len(rs), MAXLEN), dtype=np.uint8)
        sample_ids = [r['sample_id'] for r in rs]
        for i, r in enumerate(rs):
            toks = []
            for line in src_of(r).splitlines():
                toks += tokenize_code_line(line)
            toks = toks[:MAXLEN]
            for j, tk in enumerate(toks):
                try:
                    emb[i, j] = model.wv[tk]
                    mask[i, j] = 1
                except KeyError:
                    pass  # OOV → 零向量
        np.savez(out / f'{split}.npz', sample_ids=np.array(sample_ids), emb=emb, mask=mask)
        print(f'{split} cached n={len(rs)}', flush=True)
    print(f'{a.dataset} ALL DONE', flush=True)


if __name__ == '__main__':
    main()
