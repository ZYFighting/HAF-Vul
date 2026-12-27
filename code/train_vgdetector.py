# -*- coding: utf-8 -*-
"""VGDetector 复现（协议 protocol_step28_vgdetector.json）。

模型与超参数对应 tdsc2022-artifact/artifact 的 models/vgdetector：
GCNConv(128)->ReLU->TopKPooling(0.8)->[gmp;gap] 读出 3 层残差累加，
Linear 256->128->64->2 + log_softmax，nll_loss，Adam lr=0.002，LambdaLR 0.95^epoch，
节点特征为 Doc2Vec DBOW（128 维）。CFG 由 Joern4 CPG 的 CFG 边重建行级 ICFG
并做基本块合并（dfs_merge_cfg）。与原文的差异见协议文件（Doc2Vec 仅训练集、
workers=1 等）。
"""
import argparse
import gzip
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gensim.models.doc2vec import Doc2Vec, TaggedDocument
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score)
from torch_geometric.data import Data, DataLoader
from torch_geometric.nn import GCNConv, TopKPooling
from torch_geometric.nn import global_mean_pool as gap
from torch_geometric.nn import global_max_pool as gmp

BASE = Path('/root/autodl-tmp/HAF-Vul')
OUT = BASE / 'experiments' / 'vgdetector'

# clean_gadget（未加载 sensiAPI）
KEYWORDS = frozenset({
    '__asm', '__builtin', '__cdecl', '__declspec', '__except', '__export',
    '__far16', '__far32', '__fastcall', '__finally', '__import', '__inline',
    '__int16', '__int32', '__int64', '__int8', '__leave', '__optlink',
    '__packed', '__pascal', '__stdcall', '__system', '__thread', '__try',
    '__unaligned', '_asm', '_Builtin', '_Cdecl', '_declspec', '_except',
    '_Export', '_Far16', '_Far32', '_Fastcall', '_finally', '_Import',
    '_inline', '_int16', '_int32', '_int64', '_int8', '_leave', '_Optlink',
    '_Packed', '_Pascal', '_stdcall', '_System', '_try', 'alignas', 'alignof',
    'and', 'and_eq', 'asm', 'auto', 'bitand', 'bitor', 'bool', 'break', 'case',
    'catch', 'char', 'char16_t', 'char32_t', 'class', 'compl', 'const',
    'const_cast', 'constexpr', 'continue', 'decltype', 'default', 'delete',
    'do', 'double', 'dynamic_cast', 'else', 'enum', 'explicit', 'export',
    'extern', 'false', 'final', 'float', 'for', 'friend', 'goto', 'if',
    'inline', 'int', 'long', 'mutable', 'namespace', 'new', 'noexcept', 'not',
    'not_eq', 'nullptr', 'operator', 'or', 'or_eq', 'override', 'private',
    'protected', 'public', 'register', 'reinterpret_cast', 'return', 'short',
    'signed', 'sizeof', 'static', 'static_assert', 'static_cast', 'struct',
    'switch', 'template', 'this', 'thread_local', 'throw', 'true', 'try',
    'typedef', 'typeid', 'typename', 'union', 'unsigned', 'using', 'virtual',
    'void', 'volatile', 'wchar_t', 'while', 'xor', 'xor_eq', 'NULL'})
MAIN_SET = frozenset({'main'})
MAIN_ARGS = frozenset({'argc', 'argv'})

RX_COMMENT = re.compile(r'\*/\s*$')
RX_FUN = re.compile(r'\b([_A-Za-z]\w*)\b(?=\s*\()')
RX_VAR = re.compile(r'\b([_A-Za-z]\w*)\b(?:(?=\s*\w+\()|(?!\s*\w+))(?!\s*\()')


def clean_gadget(gadget):
    fun_symbols, var_symbols = {}, {}
    fun_count = var_count = 1
    cleaned_gadget = []
    for line in gadget:
        if RX_COMMENT.search(line) is None:
            nostrlit_line = re.sub(r'".*?"', '""', line)
            nocharlit_line = re.sub(r"'.*?'", "''", nostrlit_line)
            ascii_line = re.sub(r'[^\x00-\x7f]', r'', nocharlit_line)
            user_fun = RX_FUN.findall(ascii_line)
            user_var = RX_VAR.findall(ascii_line)
            for fun_name in user_fun:
                if (len({fun_name}.difference(MAIN_SET)) != 0
                        and len({fun_name}.difference(KEYWORDS)) != 0):
                    if fun_name not in fun_symbols.keys():
                        fun_symbols[fun_name] = 'FUN' + str(fun_count)
                        fun_count += 1
                    ascii_line = re.sub(r'\b(' + fun_name + r')\b(?=\s*\()',
                                        fun_symbols[fun_name], ascii_line)
            for var_name in user_var:
                if (len({var_name}.difference(KEYWORDS)) != 0
                        and len({var_name}.difference(MAIN_ARGS)) != 0):
                    if var_name not in var_symbols.keys():
                        var_symbols[var_name] = 'VAR' + str(var_count)
                        var_count += 1
                    ascii_line = re.sub(
                        r'\b(' + var_name + r')\b(?:(?=\s*\w+\()|(?!\s*\w+))(?!\s*\()',
                        var_symbols[var_name], ascii_line)
            cleaned_gadget.append(ascii_line)
    return cleaned_gadget


# tokenize
OPERATORS3 = {'<<=', '>>='}
OPERATORS2 = {
    '->', '++', '--', '!~', '<<', '>>', '<=', '>=', '==', '!=', '&&', '||',
    '+=', '-=', '*=', '/=', '%=', '&=', '^=', '|='
}
OPERATORS1 = {
    '(', ')', '[', ']', '.', '+', '-', '*', '&', '/', '%', '<', '>', '^', '|',
    '=', ',', '?', ':', ';', '{', '}'
}


def tokenize(line):
    tmp, w = [], []
    i = 0
    while i < len(line):
        if line[i] == ' ':
            tmp.append(''.join(w))
            tmp.append(line[i])
            w = []
            i += 1
        elif line[i:i + 3] in OPERATORS3:
            tmp.append(''.join(w))
            tmp.append(line[i:i + 3])
            w = []
            i += 3
        elif line[i:i + 2] in OPERATORS2:
            tmp.append(''.join(w))
            tmp.append(line[i:i + 2])
            w = []
            i += 2
        elif line[i] in OPERATORS1:
            tmp.append(''.join(w))
            tmp.append(line[i])
            w = []
            i += 1
        else:
            w.append(line[i])
            i += 1
    if len(w) != 0:
        tmp.append(''.join(w))
        w = []
    res = list(filter(lambda c: c != '', tmp))
    return list(filter(lambda c: c != ' ', res))


# CFG 构建：Joern4 CPG -> 行级 ICFG -> 基本块合并
class BB:
    def __init__(self):
        self.pred = set()
        self.succ = set()
        self.lines = set()


def dfs_merge_cfg(cur_ln, succ, pred, cur_bb, visited, bb_list):
    for succ_ln in succ.get(cur_ln, set()):
        if succ_ln not in visited:
            if len(succ.get(cur_ln, set())) > 1 or len(pred.get(succ_ln, set())) > 1:
                n_bb = BB()
                bb_list.append(n_bb)
                visited[succ_ln] = n_bb
                n_bb.lines.add(succ_ln)
                cur_bb.succ.add(n_bb)
                n_bb.pred.add(cur_bb)
                dfs_merge_cfg(succ_ln, succ, pred, n_bb, visited, bb_list)
            else:
                visited[succ_ln] = cur_bb
                cur_bb.lines.add(succ_ln)
                dfs_merge_cfg(succ_ln, succ, pred, cur_bb, visited, bb_list)
        else:
            cur_bb.succ.add(visited[succ_ln])
            visited[succ_ln].pred.add(cur_bb)


def build_cfg(cpg_file):
    """返回 dict(nodes=[[行号...]], edges=[[u,v]...])；无可用 CFG 时返回 None。"""
    with gzip.open(cpg_file, 'rt', encoding='utf-8') as f:
        d = json.load(f)
    vmap = {}
    method_line = None
    for v in d.get('vertices', []):
        p = v.get('properties') or {}
        code = p.get('CODE')
        ln = p.get('LINE_NUMBER')
        if not code or not ln:
            continue
        try:
            ln = int(ln[0] if isinstance(ln, list) else ln)
            code = code[0] if isinstance(code, list) else code
        except (ValueError, TypeError):
            continue
        if ln < 1 or not code:
            continue
        vmap[v['id']] = ln
        if v.get('label') == 'METHOD':
            if method_line is None or ln < method_line:
                method_line = ln
    succ, pred = defaultdict(set), defaultdict(set)
    for e in d.get('edges', []):
        if e.get('label') != 'CFG':
            continue
        a, b = vmap.get(e.get('outV')), vmap.get(e.get('inV'))
        if a is None or b is None or a == b:
            continue
        succ[a].add(b)
        pred[b].add(a)
    if not succ and not pred:
        return None
    if method_line is None:
        method_line = min(vmap.values())
    entry_ln = method_line
    max_ln = max(list(succ.keys()) + list(pred.keys()))
    while entry_ln not in succ and entry_ln not in pred:
        if entry_ln > max_ln:
            return None
        entry_ln += 1
    bb_list = []
    entry_bb = BB()
    bb_list.append(entry_bb)
    entry_bb.lines.add(entry_ln)
    visited = {entry_ln: entry_bb}
    dfs_merge_cfg(entry_ln, succ, pred, entry_bb, visited, bb_list)
    bb_to_idx = {}
    cfg = {'nodes': [], 'edges': []}
    bb_list_cp = bb_list.copy()
    for bb in bb_list_cp:
        if len(bb.lines) == 0:
            bb_list.remove(bb)
    for pos, bb in enumerate(bb_list):
        bb_to_idx[bb] = pos
        cfg['nodes'].append(list(bb.lines))
    for pos, bb in enumerate(bb_list):
        for succ_bb in bb.succ:
            if succ_bb in bb_to_idx:
                cfg['edges'].append([pos, bb_to_idx[succ_bb]])
    return cfg


# 指标协议（与其余基线一致）
def compute_metrics(y, p, thr=0.5):
    y = np.asarray(y)
    p = np.asarray(p)
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(ap=float(average_precision_score(y, p)),
                f1=float(f1_score(y, pred)),
                prec=float(precision_score(y, pred, zero_division=0)),
                mcc=float(matthews_corrcoef(y, pred)),
                thr=float(thr))


def pick_threshold(y, p):
    best = None
    for thr in np.linspace(0.0, 1.0, 1001):
        m = compute_metrics(y, p, thr)
        if best is None or (m['f1'], m['ap'], m['thr']) > (best['f1'], best['ap'], best['thr']):
            best = m
    return best['thr']


# 模型（对应 GCNPoolBlockLayer + VGD_GNN）
class GCNPoolBlockLayer(nn.Module):
    def __init__(self, input_size=128, hidden_size=128, layer_num=3, pooling_ratio=0.8):
        super().__init__()
        self.layer_num = layer_num
        self.input_GCL = GCNConv(input_size, hidden_size)
        self.input_GPL = TopKPooling(hidden_size, ratio=pooling_ratio)
        for i in range(layer_num - 1):
            setattr(self, f'hidden_GCL{i}', GCNConv(hidden_size, hidden_size))
            setattr(self, f'hidden_GPL{i}', TopKPooling(hidden_size, ratio=pooling_ratio))

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = F.relu(self.input_GCL(x, edge_index))
        x, edge_index, _, batch, _, _ = self.input_GPL(x, edge_index, None, batch)
        out = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)
        for i in range(self.layer_num - 1):
            x = F.relu(getattr(self, f'hidden_GCL{i}')(x, edge_index))
            x, edge_index, _, batch, _, _ = getattr(self, f'hidden_GPL{i}')(x, edge_index, None, batch)
            out += torch.cat([gmp(x, batch), gap(x, batch)], dim=1)
        return out


class VGD_GNN(nn.Module):
    def __init__(self, hidden_size=128, drop_out=0.5, layer_num=3, pooling_ratio=0.8,
                 input_size=128):
        super().__init__()
        self.gnn_layer = GCNPoolBlockLayer(input_size, hidden_size, layer_num, pooling_ratio)
        self.lin1 = nn.Linear(hidden_size * 2, hidden_size)
        self.dropout1 = nn.Dropout(drop_out)
        self.lin2 = nn.Linear(hidden_size, hidden_size // 2)
        self.dropout2 = nn.Dropout(drop_out)
        self.lin3 = nn.Linear(hidden_size // 2, 2)

    def forward(self, batch):
        x = self.gnn_layer(batch)
        x = self.dropout1(F.relu(self.lin1(x)))
        x = self.dropout2(F.relu(self.lin2(x)))
        return F.log_softmax(self.lin3(x), dim=-1)


# 主流程
def build_cache(ds, limit):
    """从 manifest + CPG 构建函数级 CFG 缓存（只建一次，多种子复用）。"""
    cache_dir = OUT / ds / 'cfgs'
    cache_dir.mkdir(parents=True, exist_ok=True)
    done_flag = cache_dir / 'DONE'
    if done_flag.exists() and not limit:
        return
    rows = [json.loads(l) for l in (BASE / 'manifests' / 'cleaned' / f'{ds}.jsonl')
            .read_text(encoding='utf8').splitlines() if l.strip()]
    if limit:
        rows = rows[:limit]
    by_split = defaultdict(list)
    skipped = defaultdict(int)
    t0 = time.time()
    for idx, r in enumerate(rows):
        sid = r['sample_id']
        split = r['split']
        cpg_file = BASE / 'preprocessing' / 'cpg' / ds / f'{sid}.cpg.json.gz'
        if not cpg_file.exists():
            skipped[split] += 1
            continue
        cfg = build_cfg(cpg_file)
        if cfg is None or not cfg['nodes']:
            skipped[split] += 1
            continue
        lines = r['source_code'].split('\n')
        cleaned = clean_gadget(lines)
        old2new = {}
        new_nodes = []
        for old_idx, bb_lines in enumerate(cfg['nodes']):
            toks = []
            for ln in sorted(bb_lines):
                if 1 <= ln <= len(cleaned):
                    toks.extend(tokenize(cleaned[ln - 1]))
            if toks:
                old2new[old_idx] = len(new_nodes)
                new_nodes.append(toks)
        if not new_nodes:
            skipped[split] += 1
            continue
        edges = []
        for (u, v) in cfg['edges']:
            if u in old2new and v in old2new:
                edges.append([old2new[u], old2new[v]])
        by_split[split].append({'id': sid, 'target': int(r['label']),
                                'nodes': new_nodes, 'edges': edges})
        if idx and idx % 2000 == 0:
            print(f'  [{ds}] cache {idx}/{len(rows)} elapsed {time.time()-t0:.0f}s', flush=True)
    for split, items in by_split.items():
        (cache_dir / f'{split}.json').write_text(
            json.dumps(items), encoding='utf8')
    if not limit:
        done_flag.write_text(json.dumps({k: len(v) for k, v in by_split.items()})
                             + ' skipped ' + json.dumps(dict(skipped)))
    print(f'[{ds}] cache built: { {k: len(v) for k, v in by_split.items()} } '
          f'skipped={dict(skipped)} elapsed={time.time()-t0:.0f}s', flush=True)


def vectorize_split(fn_nodes_train, fn_nodes_test, vec_len, seed):
    """Doc2Vec 训练（train+val 节点，逐节点一个文档）与 test 节点推断。
    返回每函数节点向量列表（与原文一致：按 cfg_idx_node_idx 组织）。"""
    t0 = time.time()
    docs, fn_tags = [], []
    for i, nodes in enumerate(fn_nodes_train):
        tags = []
        for j, node in enumerate(nodes):
            tag = f'tr_{i}_{j}'
            docs.append(TaggedDocument(node, [tag]))
            tags.append(tag)
        fn_tags.append(tags)
    model = Doc2Vec(docs, vector_size=vec_len, min_count=5, workers=1,
                    window=8, dm=0, alpha=0.025, epochs=50, seed=seed)
    train_vecs = [[model.docvecs[t] for t in tags] for tags in fn_tags]
    test_vecs = [[model.infer_vector(node) for node in nodes]
                 for nodes in fn_nodes_test]
    print(f'  doc2vec: {len(docs)} train docs, {len(fn_nodes_test)} test fns, '
          f'{time.time()-t0:.0f}s', flush=True)
    return train_vecs, test_vecs


def to_data_list(items, vecs):
    data_list = []
    for item, x_v in zip(items, vecs):
        x = torch.tensor(x_v, dtype=torch.float)
        y = torch.tensor([item['target']], dtype=torch.long)
        if item['edges']:
            ei = torch.tensor(item['edges'], dtype=torch.long).t().contiguous()
        else:
            ei = torch.tensor([], dtype=torch.long).reshape(2, 0)
        data_list.append(Data(x=x, edge_index=ei, y=y))
    return data_list


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--patience', type=int, default=10)
    ap.add_argument('--limit', type=int, default=0, help='manifest 截断（冒烟）')
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'VGDetector {a.dataset} seed{a.seed} device={device}')

    build_cache(a.dataset, a.limit)

    cache_dir = OUT / a.dataset / 'cfgs'
    splits = {}
    for split in ('train', 'valid', 'test'):
        f = cache_dir / f'{split}.json'
        splits[split] = json.loads(f.read_text(encoding='utf8')) if f.exists() else []
    if a.limit:
        for k in splits:
            splits[k] = splits[k][:a.limit]

    # Doc2Vec：train+val 节点训练，test 节点推断
    tr_items = splits['train'] + splits['valid']
    te_items = splits['test']
    tr_vecs, te_vecs = vectorize_split([it['nodes'] for it in tr_items],
                                       [it['nodes'] for it in te_items],
                                       128, a.seed)

    tr_data = to_data_list(tr_items, tr_vecs)
    te_data = to_data_list(te_items, te_vecs)

    # 训练/验证划分：train 训练，valid 选阈值与早停观察
    va_data = tr_data[len(splits['train']):]
    tr_data = tr_data[:len(splits['train'])]

    train_dl = DataLoader(tr_data, batch_size=64, shuffle=True)
    val_dl = DataLoader(va_data, batch_size=64, shuffle=False)
    test_dl = DataLoader(te_data, batch_size=64, shuffle=False)

    model = VGD_GNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.002, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda ep: 0.95 ** ep)

    best_ap, best_epoch, bad = -1.0, -1, 0
    best_state = None
    best_val_probs, best_val_labels = None, None
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        tot_loss, nb = 0.0, 0
        for batch in train_dl:
            batch = batch.to(device)
            opt.zero_grad()
            loss = F.nll_loss(model(batch), batch.y)
            loss.backward()
            opt.step()
            tot_loss += float(loss.detach()) * len(batch.y)
            nb += len(batch.y)
        sched.step()
        model.eval()
        vprobs, vlabels, vloss, vnb = [], [], 0.0, 0
        with torch.no_grad():
            for batch in val_dl:
                batch = batch.to(device)
                logits = model(batch)
                vloss += float(F.nll_loss(logits, batch.y)) * len(batch.y)
                vnb += len(batch.y)
                vprobs.append(torch.softmax(logits, -1)[:, 1].cpu().numpy())
                vlabels.append(batch.y.cpu().numpy())
        vprobs = np.concatenate(vprobs)
        vlabels = np.concatenate(vlabels)
        vap = float(average_precision_score(vlabels, vprobs))
        vloss = vloss / max(vnb, 1)
        if vap > best_ap:
            best_ap, best_epoch, bad = vap, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_probs, best_val_labels = vprobs, vlabels
        else:
            bad += 1
        print(f'{a.dataset} vgd s{a.seed} ep{ep} loss={tot_loss/max(nb,1):.4f} '
              f'val_ap={vap:.4f} best={best_ap:.4f}@{best_epoch} bad={bad} '
              f'elapsed={time.time()-t0:.0f}s', flush=True)
        if bad >= a.patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    tprobs, tlabels = [], []
    with torch.no_grad():
        for batch in test_dl:
            batch = batch.to(device)
            tprobs.append(torch.softmax(model(batch), -1)[:, 1].cpu().numpy())
            tlabels.append(batch.y.cpu().numpy())
    tprobs = np.concatenate(tprobs)
    tlabels = np.concatenate(tlabels)
    thr = pick_threshold(best_val_labels, best_val_probs)
    mt = compute_metrics(tlabels, tprobs, thr)
    out_dir = OUT / a.dataset / f'seed{a.seed}'
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(dict(best_epoch=best_epoch, best_val_ap=best_ap, seed=a.seed,
                   test={'metrics': mt}),
              open(out_dir / 'test_metrics.json', 'w'), indent=1)
    print(f'DONE {a.dataset} vgdetector s{a.seed} best_ep={best_epoch} '
          f'val_ap={best_ap:.4f} test_ap={mt["ap"]:.4f} test_f1={mt["f1"]:.4f} '
          f'thr={thr:.3f}', flush=True)


if __name__ == '__main__':
    main()
