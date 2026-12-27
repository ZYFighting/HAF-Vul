# -*- coding: utf-8 -*-
"""NO-CENT 图像构建（RQ2 消融变体 HAF-Vul（NO-CENT））：
排除中心性计算——三通道均使用原始 Sent2Vec 行向量（权重恒为1），
其余口径与 features/image 一致（150 行、行号升序、有效行掩码）。
输出：features/image_nocent/<ds>/<split>/<sid>.npy + index.jsonl（kept_rows 口径）。
"""
import argparse, json
from pathlib import Path

import numpy as np

ROWS = 150


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--splits', nargs='+', default=['train', 'valid', 'test'])
    a = ap.parse_args()
    BASE = Path('/root/autodl-tmp/HAF-Vul')
    src = BASE / 'features' / 'image' / a.dataset
    out = BASE / 'features' / 'image_nocent' / a.dataset
    for split in a.splits:
        sdir = src / split
        odir = out / split
        odir.mkdir(parents=True, exist_ok=True)
        index = {json.loads(l)['sample_id']: int(json.loads(l).get('kept_rows', 0))
                 for l in (sdir / 'index.jsonl').read_text(encoding='utf8').splitlines()}
        n = 0
        for embf in sorted(sdir.glob('*.emb.npy')):
            sid = embf.stem.replace('.emb', '')
            emb = np.load(embf).astype(np.float32)  # [150,128]
            k = min(emb.shape[0], ROWS)
            img = np.zeros((3, ROWS, emb.shape[1]), dtype=np.float32)
            img[0, :k] = emb[:k]
            img[1, :k] = emb[:k]
            img[2, :k] = emb[:k]
            np.save(odir / f'{sid}.npy', img.astype(np.float16))
            n += 1
        rows = [{'sample_id': sid, 'kept_rows': index.get(sid, 0)}
                for sid in sorted(index)]
        (odir / 'index.jsonl').write_text(
            '\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n')
        print(f'{a.dataset} {split}: {n} images', flush=True)
    print(f'{a.dataset} NO-CENT ALL DONE', flush=True)


if __name__ == '__main__':
    main()
