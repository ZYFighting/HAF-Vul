# -*- coding: utf-8 -*-
"""HAF-Vul 缓存特征数据集：序列 split 级 npz + 图样本级 .pt + 图像样本级 .npy。
口径：按 cleaned manifest 顺序；图像有效行掩码=kept_rows（index.jsonl 质量字段）。
"""
import json

import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset

L = 510
IMG_ROWS = 150
IMG_DIM = 128


class HAFDataset(Dataset):
    def __init__(self, base, dataset, split, limit=0, use_image=True, use_graph=True,
                 image_version='v1', token_version='gcb'):
        self.base = Path(base)
        self.dataset = dataset
        self.split = split
        self.image_version = image_version
        self.token_version = token_version
        if token_version in ('w2v', 'w2v_scn'):
            seq = np.load(self.base / 'features' / ('w2v_scn' if token_version == 'w2v_scn' else 'w2v') / dataset / f'{split}.npz')
            self.hidden = seq['emb']          # [N,510,200] fp16
            self.tok_mask = seq['mask']       # [N,510] uint8
        elif token_version == 'gcb_scn':
            seq = np.load(self.base / 'features' / 'sequence_scn' / dataset / f'{split}.npz')
            self.hidden = seq['hidden']       # [N,510,768] fp16
            self.tok_mask = seq['attention_mask']
        else:
            seq = np.load(self.base / 'features' / 'sequence' / dataset / f'{split}.npz')
            self.hidden = seq['hidden']       # [N,510,768] fp16
            self.tok_mask = seq['attention_mask']  # [N,510] uint8
        self.sample_ids = [str(s) for s in seq['sample_ids']]
        gdir = self.base / 'features' / 'graph' / dataset / split
        idir = self.base / 'features' / ('image' if image_version == 'v1' else ('image_nocent' if image_version == 'nocent' else 'image_v2')) / dataset / split
        self.img_index = {}
        if use_image:
            if (idir / 'index.jsonl').exists():
                for line in (idir / 'index.jsonl').read_text(encoding='utf8').splitlines():
                    r = json.loads(line)
                    if image_version == 'v1':
                        self.img_index[r['sample_id']] = int(r.get('kept_rows', 0))
                    else:
                        self.img_index[r['sample_id']] = int(r.get('rows', 0))
        self.rows = []
        for i, sid in enumerate(self.sample_ids):
            if (not use_graph) or (gdir / f'{sid}.pt').exists():
                self.rows.append(i)
        if limit:
            self.rows = self.rows[:limit]
        # 标签直接取自 cleaned manifest（不依赖图缓存）
        man = self.base / 'manifests' / 'cleaned' / f'{dataset}.jsonl'
        lbl = {}
        for line in man.read_text(encoding='utf8').splitlines():
            r = json.loads(line)
            if r['split'] == split:
                lbl[r['sample_id']] = int(r['label'])
        self.labels = [lbl.get(sid, 0) for sid in self.sample_ids]
        self.gdir = gdir
        self.idir = idir
        self.use_image = use_image
        self.use_graph = use_graph
        self.meta = json.loads((self.base / 'features' / 'graph' / 'meta.json').read_text())

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        i = self.rows[k]
        sid = self.sample_ids[i]
        e_c = torch.from_numpy(self.hidden[i].astype(np.float32))     # [510,768]
        mask = torch.from_numpy(self.tok_mask[i].astype(bool))        # [510]
        y = torch.tensor(float(self.labels[i]), dtype=torch.float32)
        if self.use_graph:
            g = torch.load(self.gdir / f'{sid}.pt', map_location='cpu')
            x, x_type = g['x_code'].half().float(), g['x_type'].float()
            ei, et = g['edge_index'].long(), g['edge_type'].long()
            status = g.get('status', 'ok')
        else:
            x = torch.zeros(0, 768)
            x_type = torch.zeros(0, 19)
            ei = torch.zeros(2, 0, dtype=torch.long)
            et = torch.zeros(0, dtype=torch.long)
            status = 'n/a'
        if self.use_image and sid in self.img_index:
            img = np.load(self.idir / f'{sid}.npy').astype(np.float32)
            if self.image_version == 'v2':
                img = img / 255.0                     # [3,50,50]
            img = torch.from_numpy(img)
            kept = self.img_index[sid]
            row_mask = torch.arange(img.shape[1]) < kept
        else:
            rows = IMG_ROWS if self.image_version == 'v1' else 50
            img = torch.zeros(3, rows, (IMG_DIM if self.image_version == 'v1' else 50))
            row_mask = torch.zeros(rows, dtype=torch.bool)
        return dict(sample_id=sid,
                    e_c=e_c, tok_mask=mask,
                    x=x, x_type=x_type,
                    edge_index=ei, edge_type=et,
                    y=y,
                    image=img, row_mask=row_mask, status=status)


def collate(items):
    B = len(items)
    e_c = torch.stack([it['e_c'] for it in items])                 # [B,510,768]
    tok_mask = torch.stack([it['tok_mask'] for it in items])
    x = torch.cat([torch.cat([it['x'], it['x_type']], dim=-1) for it in items], dim=0)
    n_per = [it['x'].shape[0] for it in items]
    batch_idx = torch.cat([torch.full((n,), b, dtype=torch.long)
                           for b, n in enumerate(n_per)], dim=0)
    offset = 0
    ei_list, et_list = [], []
    for b, it in enumerate(items):
        ei_list.append(it['edge_index'] + offset)
        et_list.append(it['edge_type'])
        offset += n_per[b]
    image = torch.stack([it['image'] for it in items])
    row_mask = torch.stack([it['row_mask'] for it in items])
    y = torch.stack([it['y'] for it in items])
    return dict(e_c=e_c, tok_mask=tok_mask, x=x,
                edge_index=torch.cat(ei_list, dim=1) if ei_list else torch.zeros(2, 0, dtype=torch.long),
                edge_type=torch.cat(et_list, dim=0) if et_list else torch.zeros(0, dtype=torch.long),
                batch_idx=batch_idx, n_max=max(n_per) if n_per else 0,
                image=image, row_mask=row_mask, y=y,
                sample_ids=[it['sample_id'] for it in items],
                status=[it['status'] for it in items])
