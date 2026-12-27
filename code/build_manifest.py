# -*- coding: utf-8 -*-
"""HAF-Vul Step 1：四数据集统一清单 + 数据质量审计。
统一字段：dataset,split,sample_id,source_code,label,project,commit_id,cwe,source_sha256,
cpg_status,pdg_status,image_status。
审计：划分内/跨划分（sha256 与空白归一化）重复、冲突标签；跨数据集重复也统计。
"""
import csv, hashlib, json, re
from pathlib import Path

import pandas as pd

BASE = Path('/root/autodl-tmp/HAF-Vul')
OUT = BASE / 'manifests'
OUT.mkdir(exist_ok=True)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def norm(b):
    return re.sub(rb'\s+', b'', b)


def read_parquet_split(path):
    return pd.read_parquet(path).to_dict('records')


rows = []  # unified records
# Devign
for split, name in [('train', 'train'), ('valid', 'validation'), ('test', 'test')]:
    for i, r in enumerate(read_parquet_split(BASE / f'data/devign_hf/data/{name}-00000-of-00001.parquet')):
        rows.append(dict(dataset='devign', split=split, sample_id=f'devign_{split}_{i:07d}',
                         source_code=str(r['func']), label=int(r['target']),
                         project=str(r.get('project') or ''), commit_id=str(r.get('commit_id') or ''),
                         cwe='', source_sha256=sha(str(r['func']).encode('utf-8')),
                         cpg_status='pending', pdg_status='pending', image_status='pending'))
# ReVeal
for split, name in [('train', 'train'), ('valid', 'validation'), ('test', 'test')]:
    for i, r in enumerate(read_parquet_split(BASE / f'data/reveal_hf/data/{name}-00000-of-00001.parquet')):
        rows.append(dict(dataset='reveal', split=split, sample_id=f'reveal_{split}_{i:07d}',
                         source_code=str(r['functionSource']), label=int(r['label']),
                         project=str(r.get('project') or ''), commit_id=str(r.get('hash') or ''),
                         cwe='', source_sha256=sha(str(r['functionSource']).encode('utf-8')),
                         cpg_status='pending', pdg_status='pending', image_status='pending'))
# SVulD（code 字段，detect 集不计入标准划分）
for split in ['train', 'valid', 'test']:
    i = 0
    with (BASE / f'data/svuld_repo/Database/SVulD/{split}.jsonl').open() as f:
        for line in f:
            r = json.loads(line)
            rows.append(dict(dataset='svuld', split=split, sample_id=f'svuld_{split}_{i:07d}',
                             source_code=str(r['code']), label=int(r['label']),
                             project='', commit_id='', cwe='',
                             source_sha256=sha(str(r['code']).encode('utf-8')),
                             cpg_status='pending', pdg_status='pending', image_status='pending'))
            i += 1
# DiverseVul
for split, files in [('train', ['train-00000-of-00002-06b0cca04c9bb0f2.parquet',
                                'train-00001-of-00002-0fb7d9c1c879fb27.parquet']),
                     ('valid', ['validation-00000-of-00001-4e4cf40ca95c048a.parquet']),
                     ('test', ['test-00000-of-00001-467ddf31930d18ee.parquet'])]:
    i = 0
    for fn in files:
        for r in read_parquet_split(BASE / f'data/diversevul_hf/data/{fn}'):
            rows.append(dict(dataset='diversevul', split=split, sample_id=f'diversevul_{split}_{i:07d}',
                             source_code=str(r['func']), label=int(r['target']),
                             project=str(r.get('project') or ''), commit_id=str(r.get('commit_id') or ''),
                             cwe=(';'.join(map(str, r['cwe'].tolist())) if hasattr(r.get('cwe'), 'tolist') else str(r.get('cwe') or '')), source_sha256=sha(str(r['func']).encode('utf-8')),
                             cpg_status='pending', pdg_status='pending', image_status='pending'))
            i += 1

# Libav（VDMFF 官方发布数据 tools/VDMFF_ref/data_ref/libav/libav1/{id}_{label}.c；
# 官方划分 80/20 无验证集；本协议冻结：分层 80/10/10，numpy RandomState(42)）
import numpy as np
_libav = sorted((BASE / 'tools/VDMFF_ref/data_ref/libav/libav1').glob('*.c'))
_rng = np.random.RandomState(42)
for _lbl in [0, 1]:
    _sel = [f for f in _libav if f.stem.endswith(f'_{_lbl}')]
    for _rank, _idx in enumerate(_rng.permutation(len(_sel))):
        _f = _sel[int(_idx)]
        if _rank < int(len(_sel) * 0.8):
            _sp = 'train'
        elif _rank < int(len(_sel) * 0.9):
            _sp = 'valid'
        else:
            _sp = 'test'
        rows.append(dict(dataset='libav', split=_sp, sample_id=f'libav_{_f.stem}',
                         source_code=_f.read_text(encoding='utf8', errors='replace'),
                         label=_lbl, project='libav', commit_id='', cwe='',
                         source_sha256=sha(_f.read_bytes()),
                         cpg_status='pending', pdg_status='pending', image_status='pending'))

# Chrome（VDMFF 官方发布 data_ref/chrome/chrome_5000/{id}_{label}.c；分层 80/10/10 seed 42）
_chrome = sorted((BASE / 'tools/VDMFF_ref/data_ref/chrome/chrome_5000').glob('*.c'))
_rng2 = np.random.RandomState(42)
for _lbl in [0, 1]:
    _sel = [f for f in _chrome if f.stem.endswith(f'_{_lbl}')]
    for _rank, _idx in enumerate(_rng2.permutation(len(_sel))):
        _f = _sel[int(_idx)]
        if _rank < int(len(_sel) * 0.8):
            _sp = 'train'
        elif _rank < int(len(_sel) * 0.9):
            _sp = 'valid'
        else:
            _sp = 'test'
        rows.append(dict(dataset='chrome', split=_sp, sample_id=f'chrome_{_f.stem}',
                         source_code=_f.read_text(encoding='utf8', errors='replace'),
                         label=_lbl, project='chrome', commit_id='', cwe='',
                         source_sha256=sha(_f.read_bytes()),
                         cpg_status='pending', pdg_status='pending', image_status='pending'))

# GitHub（VDMFF 官方发布 data_ref/github/github1/{id}_{label}.c；分层 80/10/10 seed 42）
_gh = sorted((BASE / 'tools/VDMFF_ref/data_ref/github/github1').glob('*.c'))
_rng4 = np.random.RandomState(42)
for _lbl in [0, 1]:
    _sel = [f for f in _gh if f.stem.endswith(f'_{_lbl}')]
    for _rank, _idx in enumerate(_rng4.permutation(len(_sel))):
        _f = _sel[int(_idx)]
        if _rank < int(len(_sel) * 0.8):
            _sp = 'train'
        elif _rank < int(len(_sel) * 0.9):
            _sp = 'valid'
        else:
            _sp = 'test'
        rows.append(dict(dataset='github', split=_sp, sample_id=f'github_{_f.stem}',
                         source_code=_f.read_text(encoding='utf8', errors='replace'),
                         label=_lbl, project='github', commit_id='', cwe='',
                         source_sha256=sha(_f.read_bytes()),
                         cpg_status='pending', pdg_status='pending', image_status='pending'))

# VulCNN-SARD（VulCNN 官方仓库 dataset/Dataset-sard/{No-Vul,Vul}/raw_*.c；分层 80/10/10 seed 42）
_sard = (sorted((BASE / 'tools/vulcnn_ref/dataset/sard/Dataset-sard/No-Vul').glob('*.c'), ) +
         sorted((BASE / 'tools/vulcnn_ref/dataset/sard/Dataset-sard/Vul').glob('*.c')))
_rng3 = np.random.RandomState(42)
for _lbl, _sub in [(0, 'No-Vul'), (1, 'Vul')]:
    _sel = sorted((BASE / 'tools/vulcnn_ref/dataset/sard/Dataset-sard' / _sub).glob('*.c'))
    for _rank, _idx in enumerate(_rng3.permutation(len(_sel))):
        _f = _sel[int(_idx)]
        if _rank < int(len(_sel) * 0.8):
            _sp = 'train'
        elif _rank < int(len(_sel) * 0.9):
            _sp = 'valid'
        else:
            _sp = 'test'
        rows.append(dict(dataset='vulcnn_sard', split=_sp, sample_id=f'vulcnnsard_{_f.stem}',
                         source_code=_f.read_text(encoding='utf8', errors='replace'),
                         label=_lbl, project='sard', commit_id='', cwe='',
                         source_sha256=sha(_f.read_bytes()),
                         cpg_status='pending', pdg_status='pending', image_status='pending'))

# 逐数据集写出统一清单
by_ds = {}
for r in rows:
    by_ds.setdefault(r['dataset'], []).append(r)
audit = {}
for ds, rs in by_ds.items():
    out = OUT / f'{ds}.jsonl'
    with out.open('w', encoding='utf-8') as f:
        for r in rs:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    # 审计
    exact, normd = {}, {}
    for r in rs:
        exact.setdefault(r['source_sha256'], []).append(r)
        normd.setdefault(sha(norm(r['source_code'].encode('utf-8'))), []).append(r)
    cross_exact = cross_norm = conflict_exact = conflict_norm = 0
    empty = sum(1 for r in rs if not r['source_code'].strip())
    for k, lst in exact.items():
        if len({r['split'] for r in lst}) > 1:
            cross_exact += 1
            if len({r['label'] for r in lst}) > 1:
                conflict_exact += 1
    for k, lst in normd.items():
        if len({r['split'] for r in lst}) > 1:
            cross_norm += 1
            if len({r['label'] for r in lst}) > 1:
                conflict_norm += 1
    audit[ds] = dict(n=len(rs), splits={s: sum(1 for r in rs if r['split'] == s) for s in ['train', 'valid', 'test']},
                     empty_source=empty, cross_split_exact_groups=cross_exact, cross_split_norm_groups=cross_norm,
                     label_conflict_exact=conflict_exact, label_conflict_norm=conflict_norm)
# 跨数据集重复
all_exact = {}
for r in rows:
    all_exact.setdefault(r['source_sha256'], []).append(r)
cross_ds = sum(1 for k, lst in all_exact.items() if len({r['dataset'] for r in lst}) > 1)
audit['cross_dataset_exact_groups'] = cross_ds
(OUT / 'audit.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False))
print(json.dumps(audit, indent=2, ensure_ascii=False))
