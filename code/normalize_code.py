# -*- coding: utf-8 -*-
"""SCN 选择性代码规范化（protocol_step19_scn.json，2026-12-23 冻结）：
- 基础清洗：词法状态机剥单行/块注释（尊重字符串/字符字面量与转义）、统一换行、
  去控制字符、规范非语义空白；
- 标识符规范化（v1，利用 CPG 符号信息）：ARGUMENT 节点→PARAM_i（参数声明序）、
  LOCAL 节点→VAR_i（行序）、METHOD 名→FUNC；函数调用名、关键字、类型、
  数字/字符常量全部保留；字符串字面量内容替换为 STR、保留 % 格式说明符；
- 替换仅在词法 token 边界执行（字符串/字符字面量内的同名文本不替换）；
- 输出：features/scn/<ds>/<split>/<sid>.c（规范化源码）+ <sid>.json（标识符映射，
  供三模态一致性扩展）；Graph/Image 分支 v1 复用原始缓存不变。
"""
import argparse, gzip, json, time
from pathlib import Path

C_KEYWORDS = {
    'auto', 'break', 'case', 'char', 'const', 'continue', 'default', 'do', 'double',
    'else', 'enum', 'extern', 'float', 'for', 'goto', 'if', 'inline', 'int', 'long',
    'register', 'restrict', 'return', 'short', 'signed', 'sizeof', 'static', 'struct',
    'switch', 'typedef', 'union', 'unsigned', 'void', 'volatile', 'while', '_Bool',
    '_Complex', '_Imaginary', 'bool', 'true', 'false', 'NULL', 'size_t', 'ssize_t',
}

# 冻结保留清单（用户规则：标准库函数/操作系统 API 保留；其余自定义函数→FUN_i）
LIB_KEEP = {
    'printf', 'fprintf', 'sprintf', 'snprintf', 'scanf', 'sscanf', 'fscanf', 'puts',
    'fputs', 'fgets', 'fread', 'fwrite', 'fopen', 'fclose', 'fflush', 'fseek', 'ftell',
    'rewind', 'remove', 'rename', 'tmpfile', 'setbuf', 'setvbuf', 'perror', 'getc',
    'putc', 'getchar', 'putchar', 'ungetc', 'feof', 'ferror', 'clearerr', 'fileno',
    'memcpy', 'memmove', 'memset', 'memcmp', 'memchr', 'strcpy', 'strncpy', 'strcat',
    'strncat', 'strcmp', 'strncmp', 'strchr', 'strrchr', 'strstr', 'strlen', 'strtok',
    'strdup', 'strndup', 'strerror', 'strcasecmp', 'strncasecmp', 'strspn', 'strcspn',
    'strpbrk', 'strsep', 'strlcpy', 'strlcat', 'malloc', 'calloc', 'realloc', 'free',
    'atoi', 'atol', 'atoll', 'atof', 'strtol', 'strtoul', 'strtod', 'strtoll', 'abs',
    'labs', 'llabs', 'rand', 'srand', 'qsort', 'bsearch', 'exit', 'abort', 'getenv',
    'setenv', 'putenv', 'unsetenv', 'system', 'div', 'ldiv', 'sin', 'cos', 'tan',
    'asin', 'acos', 'atan', 'atan2', 'exp', 'log', 'log10', 'pow', 'sqrt', 'fabs',
    'floor', 'ceil', 'round', 'fmod', 'open', 'close', 'read', 'write', 'lseek',
    'stat', 'fstat', 'ioctl', 'fcntl', 'mmap', 'munmap', 'mprotect', 'socket', 'bind',
    'listen', 'accept', 'connect', 'send', 'recv', 'sendto', 'recvfrom', 'getsockname',
    'setsockopt', 'shutdown', 'gethostbyname', 'getaddrinfo', 'fork', 'execv', 'execve',
    'execl', 'execlp', 'execvp', 'wait', 'waitpid', 'kill', 'signal', 'sigaction',
    'getpid', 'getppid', 'sleep', 'usleep', 'nanosleep', 'pipe', 'dup', 'dup2', 'time',
    'clock', 'gettimeofday', 'localtime', 'gmtime', 'strftime', 'mktime', 'isalpha',
    'isdigit', 'isspace', 'isupper', 'islower', 'isalnum', 'toupper', 'tolower',
    'assert', 'getopt', 'getopt_long', 'atexit', 'raise', 'pthread_create', 'pthread_join',
    'pthread_mutex_lock', 'pthread_mutex_unlock', 'va_start', 'va_end', 'va_arg',
}


def strip_comments(code):
    """状态机剥注释（尊重字符串/字符字面量与转义），返回 (clean_code, n_comments)。"""
    out = []
    i, n, nc = 0, len(code), 0
    state = 'code'
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ''
        if state == 'code':
            if ch == '"':
                state = 'str'
                out.append(ch)
            elif ch == "'":
                state = 'char'
                out.append(ch)
            elif ch == '/' and nxt == '/':
                state = 'lcom'
                nc += 1
                i += 1
            elif ch == '/' and nxt == '*':
                state = 'bcom'
                nc += 1
                i += 1
            else:
                out.append(ch)
        elif state == 'str':
            out.append(ch)
            if ch == '\\' and i + 1 < n:
                out.append(code[i + 1])
                i += 1
            elif ch == '"':
                state = 'code'
        elif state == 'char':
            out.append(ch)
            if ch == '\\' and i + 1 < n:
                out.append(code[i + 1])
                i += 1
            elif ch == "'":
                state = 'code'
        elif state == 'lcom':
            if ch == '\n':
                state = 'code'
                out.append(ch)
        elif state == 'bcom':
            if ch == '*' and nxt == '/':
                state = 'code'
                i += 1
            elif ch == '\n':
                out.append(ch)
        i += 1
    return ''.join(out), nc


def mask_strings(code):
    """字符串字面量内容→STR（保留 % 格式说明符）；返回改写后代码。"""
    out = []
    i, n = 0, len(code)
    while i < n:
        ch = code[i]
        if ch == '"':
            j = i + 1
            parts = []
            plain = False
            while j < n:
                c = code[j]
                if c == '\\' and j + 1 < n:
                    j += 2
                    continue
                if c == '"':
                    break
                if c == '%' and j + 1 < n:
                    parts.append(c + code[j + 1])
                    j += 2
                    continue
                plain = True
                j += 1
            s = 'STR' if plain else ''
            if parts:
                s += (' ' if s else '') + ' '.join(parts)
            out.append('"' + s + '"')
            i = j + 1
        else:
            out.append(ch)
            i += 1
    return ''.join(out)


def apply_mapping(code, mapping):
    """在词法边界替换标识符（跳过字符串/字符字面量）。"""
    out = []
    i, n = 0, len(code)
    while i < n:
        ch = code[i]
        if ch == '"' or ch == "'":
            j = i + 1
            while j < n:
                if code[j] == '\\':
                    j += 2
                    continue
                if code[j] == ch:
                    break
                j += 1
            out.append(code[i:j + 1])
            i = j + 1
            continue
        if ch.isalpha() or ch == '_':
            j = i
            while j < n and (code[j].isalnum() or code[j] == '_'):
                j += 1
            tok = code[i:j]
            out.append(mapping.get(tok, tok))
            i = j
            continue
        out.append(ch)
        i += 1
    return ''.join(out)


def load_node_names(sample_id, dataset):
    """从 cpg.json.gz 提取 ARGUMENT/LOCAL/METHOD/CALL 名（保留出现顺序）。"""
    BASE = Path('/root/autodl-tmp/HAF-Vul')
    p = BASE / 'preprocessing' / 'cpg' / dataset / f'{sample_id}.cpg.json.gz'
    d = json.loads(gzip.open(p, 'rt').read())
    args, locals_, methods, calls = [], [], [], []
    for v in d['vertices']:
        lab = v.get('label')
        name = None
        props = v.get('properties', {})
        nm = props.get('NAME')
        if isinstance(nm, list) and nm:
            name = str(nm[0])
        if name is None:
            continue
        if lab in ('ARGUMENT', 'METHOD_PARAMETER_IN', 'METHOD_PARAMETER_OUT') and name not in args:
            args.append(name)
        elif lab == 'LOCAL' and name not in locals_:
            locals_.append(name)
        elif lab == 'METHOD' and name not in methods:
            methods.append(name)
        elif lab == 'CALL' and name not in calls and name not in LIB_KEEP:
            calls.append(name)
    return args, locals_, methods, calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--splits', nargs='+', default=['train', 'valid', 'test'])
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    BASE = Path('/root/autodl-tmp/HAF-Vul')
    rows = [json.loads(l) for l in (BASE / 'manifests' / 'cleaned' / f'{a.dataset}.jsonl')
            .read_text(encoding='utf8').splitlines() if l.strip()]
    for split in a.splits:
        outdir = BASE / 'features' / 'scn' / a.dataset / split
        outdir.mkdir(parents=True, exist_ok=True)
        rs = [r for r in rows if r['split'] == split]
        if a.limit:
            rs = rs[:a.limit]
        t0 = time.time()
        n_replaced = 0
        for i, r in enumerate(rs):
            sid = r['sample_id']
            code = r['source_code']
            code, _ = strip_comments(code)
            code = code.replace('\r\n', '\n').replace('\r', '\n')
            code = mask_strings(code)
            mapping = {}
            try:
                args, locals_, methods, calls = load_node_names(sid, a.dataset)
                for k, nm in enumerate(args, 1):
                    mapping[nm] = f'PARAM_{k}'
                for k, nm in enumerate(locals_, 1):
                    if nm not in mapping:
                        mapping[nm] = f'VAR_{k}'
                for k, nm in enumerate(calls, 1):
                    if nm not in mapping:
                        mapping[nm] = f'FUN_{k}'
                for nm in methods:
                    if nm not in mapping:
                        mapping[nm] = 'FUNC'
            except Exception:
                pass
            # 关键字/类型防护：映射只作用于非关键字标识符
            mapping = {k: v for k, v in mapping.items()
                       if k not in C_KEYWORDS and k.isidentifier()}
            code = apply_mapping(code, mapping)
            (outdir / f'{sid}.c').write_text(code, encoding='utf8')
            (outdir / f'{sid}.json').write_text(
                json.dumps({'sample_id': sid, 'identifier_mapping': mapping},
                           ensure_ascii=False, indent=1), encoding='utf8')
            n_replaced += len(mapping)
            if (i + 1) % 2000 == 0:
                print(f'{split} {i+1}/{len(rs)} elapsed={time.time()-t0:.0f}s', flush=True)
        print(f'{split} DONE n={len(rs)} avg_replacements={n_replaced/max(len(rs),1):.1f} '
              f'elapsed={time.time()-t0:.0f}s', flush=True)
    print(f'{a.dataset} ALL DONE', flush=True)


if __name__ == '__main__':
    main()
