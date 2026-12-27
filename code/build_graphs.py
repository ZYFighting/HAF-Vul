# -*- coding: utf-8 -*-
"""HAF-Vul Step 2：Joern 构图驱动（CPG 原始导出 + PDG 语句级投影 + 质量报告）。
口径（预登记 2026-12-19）：
- Joern 4.0.399，joern-export --repr cpg --format graphson（4.x 默认 Cpg14 repr 不被
  graphson 支持，须显式 cpg）；导出布局为 {source}.c/<graph>.json/export.json，样本按
  源文件目录归组取并集。graphson 为原始完整图（gzip 保存），构图阶段不做节点裁剪；
  500 节点/500 行预算在特征阶段应用，避免旧缓存丢失 PDG 信息。
- PDG = CDG（控制依赖）+ REACHING_DEF（数据依赖）边；语句级投影按源码行聚合（v2 规则：
  缺失行不猜、同行边计数后排除、METHOD_RETURN 目标边排除、实际 RETURN 保留），输出
  nodes（行级）与 edges（有向、带类型）。
- 失败样本记录原因，不静默跳过；断点续跑（跳过已完成）；COMPLETE 仅全部完成后写入。
"""
import argparse, gzip, hashlib, json, re, shutil, subprocess, sys, time
from pathlib import Path
from collections import Counter, defaultdict

JOERN = Path('/root/autodl-tmp/HAF-Vul/tools/joern4399/joern-cli')


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def unwrap(x):
    if isinstance(x, list):
        return [unwrap(v) for v in x]
    if isinstance(x, dict):
        if '@value' in x:
            v = x['@value']
            if x.get('@type') == 'g:Map':
                return {str(unwrap(v[i])): unwrap(v[i + 1]) for i in range(0, len(v), 2)}
            return unwrap(v)
        return {k: unwrap(v) for k, v in x.items()}
    return x


def scalar(x):
    while isinstance(x, (list, dict)):
        if isinstance(x, list):
            if len(x) != 1:
                return None
            x = x[0]
        elif 'value' in x:
            x = x['value']
        else:
            return None
    return x


def load_graphson(p):
    raw = Path(p).read_bytes()
    if raw[:2] == b'\x1f\x8b':
        raw = gzip.decompress(raw)
    d = unwrap(json.loads(raw.decode('utf-8')))
    if isinstance(d, dict) and 'graph' in d:
        d = d['graph']
    if not isinstance(d, dict) or 'vertices' not in d or 'edges' not in d:
        raise ValueError('unsupported graphson schema')
    return d['vertices'], d['edges']


def pdg_projection(code, vertices, edges):
    """语句级 PDG：行聚合 + v2 过滤规则。返回 (nodes, edges, audit)。"""
    lines = code.splitlines()
    ids, labels, mapping = {}, {}, {}
    unmapped_v = Counter()
    for v in vertices:
        vid = str(v['id'])
        ids[vid] = v
        labels[vid] = str(v.get('label'))
        ln = scalar(v.get('properties', {}).get('LINE_NUMBER'))
        try:
            ln = int(ln)
        except (ValueError, TypeError):
            ln = None
        if ln is None or not (1 <= ln <= len(lines)):
            unmapped_v[labels[vid]] += 1
            continue
        mapping[vid] = ln
    deps = set(); same = unmapped_e = ret_excl = 0
    raw_cross = 0
    dep_types = {'CDG', 'REACHING_DEF'}
    for e in edges:
        typ = e.get('label')
        if typ not in dep_types:
            continue
        u, v = str(e['outV']), str(e['inV'])
        if u not in ids or v not in ids:
            raise ValueError('edge references absent vertex')
        if u not in mapping or v not in mapping:
            unmapped_e += 1
            continue
        if labels.get(v) == 'METHOD_RETURN':
            ret_excl += 1
            continue
        if mapping[u] == mapping[v]:
            same += 1
            continue
        raw_cross += 1
        deps.add((mapping[u], mapping[v], typ))
    nodes = sorted(set(mapping.values()))
    audit = dict(original_vertices=len(vertices), original_edges=len(edges),
                 unmapped_vertices=dict(unmapped_v), unmapped_dependency_edges=unmapped_e,
                 same_line_dependency_edges=same, excluded_return_agg_edges=ret_excl,
                 raw_cross_line_edges=raw_cross, dedup_line_edges=len(deps))
    return nodes, [list(e) for e in sorted(deps)], audit


def run(cmd, timeout):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(JOERN))
        return r.returncode, r.stderr[-2000:]
    except subprocess.TimeoutExpired:
        return -9, 'timeout'


def parse_batch(srcdir):
    return run([str(JOERN / 'joern-parse'), str(srcdir)], 3600)


def export_batch(outdir):
    # Joern 4.x: graphson 不支持默认的 Cpg14 repr，须显式 --repr cpg
    return run([str(JOERN / 'joern-export'), '--repr', 'cpg', '--format', 'graphson',
                '--out', str(outdir)], 3600)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    p.add_argument('--splits', nargs='+', default=['train', 'valid', 'test'])
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--limit-batches', type=int, default=0)
    a = p.parse_args()
    BASE = Path('/root/autodl-tmp/HAF-Vul')
    man = BASE / 'manifests' / 'cleaned' / f'{a.dataset}.jsonl'
    rows = [json.loads(l) for l in man.read_text(encoding='utf8').splitlines() if l.strip()]
    rows = [r for r in rows if r['split'] in a.splits]
    out = BASE / 'preprocessing' / 'cpg' / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    work = out / 'work'
    work.mkdir(exist_ok=True)
    fail_log = out / 'failures.jsonl'
    done = 0; fail = 0
    status_counts = Counter()
    batches = [rows[i:i + a.batch] for i in range(0, len(rows), a.batch)]
    if a.limit_batches:
        batches = batches[:a.limit_batches]
    t0 = time.time()
    for bi, batch in enumerate(batches):
        tag = f'{bi:05d}'
        src = work / f'src_{tag}'
        src.mkdir(exist_ok=True)
        pending = []
        for r in batch:
            if (out / f'{r["sample_id"]}.cpg.json.gz').exists():
                done += 1
                continue
            pending.append(r)
            (src / f'{r["sample_id"]}.c').write_text(r['source_code'], encoding='utf-8')
        if not pending:
            src.rmdir()
            continue
        rc, err = parse_batch(src)
        if rc != 0:
            for r in pending:
                with fail_log.open('a') as f:
                    f.write(json.dumps({'sample_id': r['sample_id'], 'stage': 'parse',
                                        'reason': err[:300]}, ensure_ascii=False) + '\n')
            fail += len(pending)
            print(f'batch {tag} PARSE_FAIL rc={rc}', flush=True)
            continue
        exdir = work / f'exp_{tag}'
        rc, err = export_batch(exdir)
        if rc != 0:
            for r in pending:
                with fail_log.open('a') as f:
                    f.write(json.dumps({'sample_id': r['sample_id'], 'stage': 'export',
                                        'reason': err[:300]}, ensure_ascii=False) + '\n')
            fail += len(pending)
            print(f'batch {tag} EXPORT_FAIL rc={rc}', flush=True)
            continue
        # 定位导出结果（Joern 4.x 布局）：{source_file}.c/<graph>.json/export.json，
        # 样本按其源文件目录归组，目录内全部图（_global_ + 各函数）取并集；
        # <includes>/<empty> 等共享伪图不匹配任何样本，自然跳过。
        by_file = {}
        for fd in exdir.iterdir():
            if not (fd.is_dir() and fd.name.endswith('.c')):
                continue
            verts_all, edges_all = [], []
            for gd in sorted(fd.iterdir()):
                if not (gd.is_dir() and gd.name.endswith('.json')):
                    continue
                ej = gd / 'export.json'
                if not ej.exists():
                    continue
                try:
                    verts, edges = load_graphson(ej)
                except Exception as e:
                    print(f'  skip {gd.name}: {e}', flush=True)
                    continue
                verts_all.extend(verts)
                edges_all.extend(edges)
            by_file[fd.name] = (verts_all, edges_all)
        for r in pending:
            key = f"{r['sample_id']}.c"
            if key not in by_file or not by_file[key][0]:
                with fail_log.open('a') as f:
                    f.write(json.dumps({'sample_id': r['sample_id'], 'stage': 'export_locate',
                                        'reason': 'no graph found in export'}, ensure_ascii=False) + '\n')
                fail += 1
                continue
            verts, edges = by_file[key]
            raw = json.dumps({'vertices': verts, 'edges': edges})
            nodes, deps, audit = pdg_projection(r['source_code'], verts, edges)
            cpg_status = 'ok' if len(verts) >= 10 else 'parse_collapsed'
            rec = dict(sample_id=r['sample_id'], dataset=a.dataset, split=r['split'], label=r['label'],
                       source_sha256=r['source_sha256'], cpg_status=cpg_status,
                       pdg_nodes=nodes, pdg_edges=deps, pdg_audit=audit,
                       cpg_export_sha256=hashlib.sha256(raw.encode('utf-8')).hexdigest())
            with gzip.open(out / f'{r["sample_id"]}.cpg.json.gz', 'wt', encoding='utf-8') as f:
                f.write(raw)
            (out / f'{r["sample_id"]}.pdg.json').write_text(json.dumps(rec, ensure_ascii=False))
            status_counts[cpg_status] += 1
            done += 1
        print(f'batch {tag} done={done} fail={fail} elapsed={time.time()-t0:.0f}s rate={(done)/(time.time()-t0):.1f}/s', flush=True)
        shutil.rmtree(src, ignore_errors=True)
        shutil.rmtree(exdir, ignore_errors=True)
    if fail == 0 and not a.limit_batches:
        (out / 'COMPLETE.json').write_text(json.dumps({'total': len(rows), 'done': done, 'fail': fail,
                                                       'joern': '4.0.399', 'protocol': 'full raw export; budgets at feature stage'}))
    print(f'FINISHED total={len(rows)} done={done} fail={fail} status={dict(status_counts)}', flush=True)


if __name__ == '__main__':
    main()
