#!/usr/bin/env python3
r"""Turn every value in the paper's generated LaTeX tables into a \pv{key} macro the text can cite.

Usage
  python paper_figures/table_values.py SRC [SRC ...] [-o values.tex]   write the macro file
  python paper_figures/table_values.py SRC [SRC ...] --list            print every key and value
  python paper_figures/table_values.py SRC [SRC ...] --audit paper.tex check a paper against them

SRC is a .tex file or a folder of them (not recursive). Every table environment with a
\label{tab:...} is read; a file with none (results_table.tex) is skipped. A folder may also hold
*.values.tsv files (header: key, val, lo, hi, sd, and an optional note that becomes the line's
comment) for numbers that come from figures, not tables; figure2.py writes figure2.values.tsv.
-o defaults to values.tex in the first SRC folder. Only the standard library is needed.

In the paper preamble, after \iqr and \iqrv:   \input{tables_rerun/values}
Then in the text:
  \pv{complex_cases.two}              0.92    the cell's main number (median, mean or plain entry)
  \pv[lo]{complex_cases.two}          0.88    fields: val (default), lo, hi (IQR or CI), sd (of a ±)
  $\pviqr{complex_cases.two}$         \iqr{0.92}{0.88}{0.94}
  $\pviqrv{complex_cases.two}$        \iqrv{0.92}{0.88}{0.94}
  $\pvpm{loss_full.osc.dino.full.velocity}$   0.73 \pm 0.02
The text prints exactly the string the table prints, so the two cannot disagree. A key that is not
defined prints a red ??key in the PDF and a LaTeX warning, like an undefined \ref.

Keys are <table>.<section>.<row>.<column>:
  table    the \label without "tab:"
  section  the current full-width section row (\multicolumn{n}{l}{\textit{...}}, or a row with only
           its first cell filled); left out when the table has none
  row      the row's label cells (the leading l columns), joined by "."; an empty label cell repeats
           the one above, and a row whose label cells are all empty continues the row above
           (<row>_2, <row>_3, ...)
  column   the header cells above the column, all header rows joined by "_"
The row part is left out when the table has a single data row, the column part when it has a single
data column. Text is slugged: LaTeX markup and (...) / [...] asides dropped, lower case,
non-alphanumerics to "_", then SLUG_ALIASES shortens common names (per part and after joining).
Extra keys:
  <table>.control (seg tables) or <table>.caption<N>   the N-th \iqr in the caption
  <table>.cap.<symbol>     each "$symbol = value$" in the caption (e.g. hparams.cap.h = 512)
  <table>.n                the seed/run count named in the caption ("over 20 seeds") or header ($n=20$)
  <table>.<section>.exponent.<column>   a "(\times 10^{k})" unit row (tab:loss_full)
Paired (setting, value) tables such as tab:arch_sweep key as <table>.<group>.<setting>, plus
<group>.ref for the dagger row and, over the non-dagger cells, <table>.min, .max, .n_cells and
.n_above_ref (cells whose value exceeds the dagger value).
"""
import argparse
import csv
import re
import sys
from pathlib import Path

SLUG_ALIASES = {
    # physical conditions and encoders
    'oscillatory_growth': 'osc', 'oscillation': 'osc', 'oscillating': 'osc', 'osc_growth': 'osc',
    'membrane_stiffness': 'mem', 'stiffness': 'mem',
    'differential_adhesion': 'adh', 'adhesion': 'adh',
    'linear_growth': 'lin', 'clusters': 'clu', 'continuous': 'cont',
    'dinov3': 'dino', 'cell_dino': 'celldino',
    # tab:complex_cases, tab:complex_params
    'two_parameters': 'two', 'three_parameters': 'three', 'real_cells': 'ctc',
    'combined_parameters_two': 'two', 'combined_parameters_three': 'three', 'live_cell_ctc': 'ctc',
    # tab:grok_recovery
    '40_epochs': 'ep40', '200_epochs': 'ep200', 'r2_lin': 'lin', 'r2_nl': 'nl',
    # seg tables
    'partial_mask': 'partial', 'boundary_offset': 'offset', 'missed_detection': 'missed',
    'merged_neighbor': 'merged', 'id_swap': 'idswap', 'delta_ari': 'delta', 'mde_80': 'mde',
    'n_80': 'n80', 'alpha_0_05': 'a05', 'alpha_0_05_24': 'bonf',
    # tab:timescales
    'four_periods_100_400_700_1000': 'periods', 'four_amplitudes_period_fixed': 'amplitudes',
    # hyperparameter rows
    'hidden_width_h': 'h', 'edge_message_dim_m': 'm', 'embedding_dim_d_lambda': 'd_lambda',
    'lr_multiplier_after_first_transition': 'lr_mult',
}
CAPTION_KEYS = {'seg_single': ['control'], 'seg_joint': ['control']}
FIELDS = ('val', 'lo', 'hi', 'sd')
EMPTY = {'', '-', '--', '---', '–', '—'}


# ---------------------------------------------------------------- LaTeX scanning helpers
def strip_comments(text):
    """Drop % comments and comment environments, keeping every newline (line numbers stay valid)."""
    text = re.sub(r'\\begin\{comment\}.*?\\end\{comment\}',
                  lambda m: '\n' * m.group(0).count('\n'), text, flags=re.S)
    return re.sub(r'(?<!\\)%.*', '', text)


def read_group(s, i):
    """Return (content, end) of the {...} group starting at s[i] (leading whitespace skipped)."""
    while s[i].isspace():
        i += 1
    if s[i] != '{':
        raise ValueError(f'expected {{ at {s[i:i + 30]!r}')
    depth, j = 0, i
    while j < len(s):
        c = s[j]
        if c == '\\':
            j += 2
            continue
        if c == '{':
            depth += 1
        elif c == '}':
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise ValueError('unbalanced braces')


def is_one_group(s):
    if not (s.startswith('{') and s.endswith('}')):
        return False
    try:
        return read_group(s, 0)[1] == len(s)
    except ValueError:
        return False


def env_spans(s, name_re):
    """(begin_start, body_start, body_end, end_end) of each outermost \\begin{name}...\\end{name}."""
    depth, start, body = 0, None, None
    for m in re.finditer(r'\\(begin|end)\{(' + name_re + r')\}', s):
        if m.group(1) == 'begin':
            if depth == 0:
                start, body = m.start(), m.end()
            depth += 1
        elif depth:
            depth -= 1
            if depth == 0:
                yield start, body, m.start(), m.end()


def split_top(s, sep):
    """Split on sep outside braces and outside nested environments."""
    parts, start, depth, env, i = [], 0, 0, 0, 0
    while i < len(s):
        m = re.match(r'\\(begin|end)\{[^}]*\}', s[i:])
        if m:
            env += 1 if m.group(1) == 'begin' else -1
            i += m.end()
            continue
        if depth == 0 and env == 0 and s.startswith(sep, i):
            parts.append(s[start:i])
            i += len(sep)
            start = i
            continue
        c = s[i]
        if c == '\\':
            i += 2
            continue
        if c == '{':
            depth += 1
        elif c == '}':
            depth -= 1
        i += 1
    parts.append(s[start:])
    return parts


def unwrap(s, cmd):
    r"""\cmd{X} -> X (balanced)."""
    while (m := re.search(r'\\' + cmd + r'\s*(?=\{)', s)):
        inner, end = read_group(s, m.end())
        s = s[:m.start()] + inner + s[end:]
    return s


def drop(s, cmd):
    r"""Remove \cmd{X} entirely."""
    while (m := re.search(r'\\' + cmd + r'\s*(?=\{)', s)):
        _, end = read_group(s, m.end())
        s = s[:m.start()] + s[end:]
    return s


def alias(s):
    return SLUG_ALIASES.get(s, s)


def slug(tex):
    s = re.sub(r'\\begin\{tabular\}(\[[^\]]*\])?\{(?:[^{}]|\{[^{}]*\})*\}|\\end\{tabular\}', ' ', tex)
    s = s.replace('\\\\', ' ')
    s = re.sub(r'\\(makebox|mbox|hbox)(\[[^\]]*\])*', ' ', s)
    s = drop(s, 'rlap')
    s = re.sub(r'\([^()]*\)', ' ', s)
    s = re.sub(r'\[[^\[\]]*\]', ' ', s)
    s = re.sub(r'\\(mathrm|text|textit|textbf|textsc|emph|mathbf|mathit|boldsymbol|bf|it)\b', ' ', s)
    s = re.sub(r'\\([A-Za-z]+)', r' \1 ', s)
    s = s.replace('^', '')
    s = re.sub(r'[^A-Za-z0-9]+', '_', s).strip('_').lower()
    return alias(s)


def tidy(s):
    s = s.strip()
    while is_one_group(s):
        s = s[1:-1].strip()
    if re.search(r'[\\^_<>]', s):
        s = '\\ensuremath{' + s + '}'
    return s


NUM = r'[-+]?\d*\.?\d+'


def parse_cell(cell):
    """-> (fields or None, has_dagger)."""
    s = cell.strip()
    dagger = '\\dagger' in s
    s = drop(s, 'rlap')
    s = re.sub(r'\^\{?\\dagger\}?', '', s).replace('$', '')
    for cmd in ('textbf', 'mathbf', 'ensuremath'):
        s = unwrap(s, cmd)
    s = re.sub(r'\\bf\b', '', s).strip()
    if (m := re.fullmatch(r'\\iqrv?\s*\{([^{}]*)\}\s*\{([^{}]*)\}\s*\{([^{}]*)\}', s)):
        return dict(val=m[1].strip(), lo=m[2].strip(), hi=m[3].strip()), dagger
    if (m := re.fullmatch(r'(.+?)\s*\\pm\s*(.+)', s)):
        return dict(val=tidy(m[1]), sd=tidy(m[2])), dagger
    if (m := re.fullmatch(rf'({NUM})\s*\\;\s*\[\s*({NUM})\s*,\s*({NUM})\s*\]', s)):
        return dict(val=m[1], lo=m[2], hi=m[3]), dagger
    s = tidy(s)
    return (None if s in EMPTY else dict(val=s)), dagger


def parse_spec(spec):
    while (m := re.search(r'\*\{(\d+)\}\{([^{}]*)\}', spec)):
        spec = spec[:m.start()] + m[2] * int(m[1]) + spec[m.end():]
    spec = re.sub(r'[@!<>]\{(?:[^{}]|\{[^{}]*\})*\}', '', spec)
    spec = re.sub(r'([pmbw])\{[^{}]*\}', r'\1', spec)
    return [c for c in spec if c in 'lcrpmbX']


MULTICOL = re.compile(r'^\s*\\multicolumn\s*\{(\d+)\}')


def expand_multicolumn(cells):
    out = []
    for c in cells:
        if (m := MULTICOL.match(c)):
            _, i = read_group(c, m.end())
            text, _ = read_group(c, i)
            out.extend([text] * int(m[1]))
        else:
            out.append(c)
    return out


def rows_of(segment):
    rows = []
    for r in split_top(segment, '\\\\'):
        r = re.sub(r'^\s*\[[^\]]*\]', '', r).strip()
        if r:
            rows.append(split_top(r, '&'))
    return rows


# ---------------------------------------------------------------- one table
class Table:
    def __init__(self, label, caption, spec, content, src):
        self.name = label[4:] if label.startswith('tab:') else label
        self.src = src
        self.values = {}          # key -> fields
        self.notes = {}           # key -> where it came from (comment in values.tex)
        cols = parse_spec(spec)
        self.ncols = len(cols)
        self.nlabel = next((i for i, c in enumerate(cols) if c != 'l'), len(cols))
        content = re.sub(r'\\cmidrule(\([^)]*\))?\{[^}]*\}', '', content)
        content = re.sub(r'\\(addlinespace|hline)(\[[^\]]*\])?', '', content)
        rules = list(re.finditer(r'\\(toprule|midrule|bottomrule)(\[[^\]]*\])?', content))
        mids = [m for m in rules if m[1] == 'midrule']
        top = next((m.end() for m in rules if m[1] == 'toprule'), 0)
        bottom = next((m.start() for m in rules if m[1] == 'bottomrule'), len(content))
        if mids:
            header_rows = rows_of(content[top:mids[0].start()])
            body = re.sub(r'\\midrule(\[[^\]]*\])?', '', content[mids[0].end():bottom])
        else:
            header_rows, body = [], content[top:bottom]
        self.header = [self.pad(expand_multicolumn(r)) for r in header_rows]
        self.body = rows_of(body)
        if self.paired():
            self.parse_pairs()
        else:
            self.parse_grid()
        self.parse_caption(caption)

    def pad(self, cells):
        return (cells + [''] * self.ncols)[:self.ncols]

    def put(self, key, fields, note):
        if key in self.values:
            if self.values[key] != fields:
                print(f'warning: {self.src}: duplicate key {key}; keeping the first', file=sys.stderr)
            return
        self.values[key] = fields
        self.notes[key] = note

    # -- ordinary row x column tables
    def col_keys(self):
        keys = []
        for j in range(self.nlabel, self.ncols):
            parts = [alias(slug(h[j])) for h in self.header]
            keys.append(alias('_'.join(p for p in parts if p)) or f'c{j + 1}')
        return keys

    def parse_grid(self):
        nlabel = max(self.nlabel, 1)
        self.nlabel = nlabel
        colkeys = self.col_keys()
        section, prev_label, cont = '', None, 1
        rows = []  # (section, rowkey, cells, note)
        for raw in self.body:
            filled = [c for c in raw if c.strip()]
            if not filled:
                continue
            if len(filled) == 1 and raw[0].strip():               # section row
                text = expand_multicolumn([raw[0]])[0]
                section, prev_label = slug(text), None
                continue
            cells = self.pad(expand_multicolumn(raw))
            labels = [c.strip() for c in cells[:nlabel]]
            data = cells[nlabel:]
            if not any(labels):
                exps = [re.fullmatch(r'\$?\s*\(\\times\s*(10\^\{?[-+]?\d+\}?)\)\s*\$?', d.strip())
                        for d in data]
                if any(exps) and all(e or not d.strip() for e, d in zip(exps, data)):
                    for e, ck in zip(exps, colkeys):
                        if e:
                            self.put('.'.join(p for p in (self.name, section, 'exponent', ck) if p),
                                     dict(val=tidy(e[1])), f'{section} unit row')
                    continue
                if prev_label is None:
                    continue
                cont += 1
                rowkey = f'{prev_label}_{cont}'
            else:
                prev = prev_label.split('.') if prev_label else []
                labels_slug = [slug(l) if l else (prev[i] if i < len(prev) else '')
                               for i, l in enumerate(labels)]
                rowkey = '.'.join(p for p in labels_slug if p)
                prev_label, cont = rowkey, 1
            rows.append((section, rowkey, data))
        single_row = len({(s, r) for s, r, _ in rows}) == 1
        single_col = len(colkeys) == 1
        for section, rowkey, data in rows:
            for d, ck in zip(data, colkeys):
                fields, _ = parse_cell(d)
                if fields is None:
                    continue
                parts = [self.name, section, '' if single_row else rowkey, '' if single_col else ck]
                self.put('.'.join(p for p in parts if p), fields, f'{section} / {rowkey} / {ck}')

    # -- (setting, value) pair tables, e.g. tab:arch_sweep
    def paired(self):
        if self.nlabel != 0 or self.ncols % 2 or not self.header:
            return False
        vals = {slug(self.header[-1][j]) for j in range(1, self.ncols, 2)}
        return len(vals) == 1 and vals != {''}

    def parse_pairs(self):
        groups = [slug(self.header[-1][j]) or slug(self.header[0][j]) for j in range(0, self.ncols, 2)]
        ref, cells = None, []
        for raw in self.body:
            row = self.pad(expand_multicolumn(raw))
            for g, group in enumerate(groups):
                setting, dag = parse_cell(row[2 * g])
                fields, _ = parse_cell(row[2 * g + 1])
                if setting is None or fields is None:
                    continue
                s = slug(setting['val'])
                self.put(f'{self.name}.{group}.{s}', fields, f'{group} = {setting["val"]}')
                if dag:
                    self.put(f'{self.name}.{group}.ref', fields, f'{group} = {setting["val"]} (dagger)')
                    ref = ref or fields
                else:
                    cells.append(fields)
        try:
            nums = [float(c['val']) for c in cells]
        except ValueError:
            return
        if not cells:
            return
        lo = min(range(len(nums)), key=nums.__getitem__)
        hi = max(range(len(nums)), key=nums.__getitem__)
        self.put(f'{self.name}.min', cells[lo], 'lowest non-dagger cell')
        self.put(f'{self.name}.max', cells[hi], 'highest non-dagger cell')
        self.put(f'{self.name}.n_cells', dict(val=str(len(cells))), 'non-dagger cells')
        if ref is not None:
            n = sum(x > float(ref['val']) for x in nums)
            self.put(f'{self.name}.n_above_ref', dict(val=str(n)), 'non-dagger cells above the dagger value')

    # -- caption
    def parse_caption(self, caption):
        names = CAPTION_KEYS.get(self.name, [])
        for i, m in enumerate(re.finditer(r'\\iqrv?\{([^{}]*)\}\{([^{}]*)\}\{([^{}]*)\}', caption)):
            key = names[i] if i < len(names) else f'caption{i + 1}'
            self.put(f'{self.name}.{key}', dict(val=m[1].strip(), lo=m[2].strip(), hi=m[3].strip()),
                     'caption')
        for m in re.finditer(r'\$([^$]*=[^$]*)\$', caption):
            *lhs, value = [p.strip() for p in m[1].split('=')]
            if not re.fullmatch(rf'{NUM}(\s*\\times\s*)?(10\^\{{?-?\d+\}}?)?|10\^\{{?-?\d+\}}?', value):
                continue
            for sym in lhs:
                if (s := slug(sym)):
                    self.put(f'{self.name}.cap.{s}', dict(val=tidy(value)), f'caption: ${sym} = {value}$')
        counts = set(re.findall(r'(?:over|across)\s+(\d+)\s+(?:random\s+)?(?:seeds|runs)', caption))
        if not counts:
            counts = {n for h in self.header for c in h for n in re.findall(r'n\s*=\s*(\d+)', c)}
        if len(counts) == 1:
            self.put(f'{self.name}.n', dict(val=counts.pop()), 'seed/run count')


def tables_in(path):
    text = strip_comments(path.read_text())
    out = []
    for _, body, end, _ in env_spans(text, r'table\*?'):
        block = text[body:end]
        if not (lab := re.search(r'\\label\{([^}]*)\}', block)):
            continue
        cap = ''
        if (cm := re.search(r'\\caption\s*(?=\{)', block)):
            cap, _ = read_group(block, cm.end())
        spans = list(env_spans(block, 'tabular'))
        if not spans:
            continue
        _, tbody, tend, _ = spans[0]
        inner = block[tbody:tend]
        i = 0
        while inner[i].isspace():
            i += 1
        if inner[i] == '[':
            i = inner.index(']', i) + 1
        spec, i = read_group(inner, i)
        out.append(Table(lab[1], cap, spec, inner[i:], path.name))
    return out


def collect(srcs):
    values, notes, origin = {}, {}, {}
    files = []
    for src in map(Path, srcs):
        files += sorted(src.glob('*.tex')) + sorted(src.glob('*.values.tsv')) if src.is_dir() else [src]
    for f in files:
        if f.name == 'values.tex':
            continue
        if f.suffix == '.tsv':
            with f.open() as fh:
                items = [(r['key'], {k: r[k] for k in FIELDS if r.get(k)}, r.get('note') or 'tsv') for r in
                         csv.DictReader(fh, delimiter='\t')]
            group = [(f.name, items)]
        else:
            group = [(f'{f.name}: tab:{t.name}', [(k, v, t.notes[k]) for k, v in t.values.items()])
                     for t in tables_in(f)]
        for where, items in group:
            for k, v, note in items:
                if k in values:
                    sys.exit(f'error: key {k} defined twice ({origin[k]} and {where})')
                values[k], notes[k], origin[k] = v, note, where
    return values, notes, origin


# ---------------------------------------------------------------- outputs
PREAMBLE = r"""% Table values for the text, generated by paper_figures/table_values.py; do not edit by hand.
%   \pv{key} -> value   \pv[lo|hi|sd]{key}   $\pviqr{key}$ / $\pviqrv{key}$ -> \iqr / \iqrv   $\pvpm{key}$ -> val \pm sd
% Sources: {sources}
\makeatletter
\ifdefined\pvdef\else
\newcommand\pvdef[5]{\@namedef{pv@#1@val}{#2}%
  \if\relax\detokenize{#3}\relax\else\@namedef{pv@#1@lo}{#3}\fi
  \if\relax\detokenize{#4}\relax\else\@namedef{pv@#1@hi}{#4}\fi
  \if\relax\detokenize{#5}\relax\else\@namedef{pv@#1@sd}{#5}\fi}
\DeclareRobustCommand\pv[2][val]{\ifcsname pv@#2@#1\endcsname\@nameuse{pv@#2@#1}\else\pv@missing{#2}{#1}\fi}
\newcommand\pv@missing[2]{\PackageWarning{table_values}{Undefined table value `#1' (field #2)}%
  \textbf{\ifdefined\textcolor\textcolor{red}{??\detokenize{#1}}\else??\detokenize{#1}\fi}}
\DeclareRobustCommand\pviqr[1]{\iqr{\pv{#1}}{\pv[lo]{#1}}{\pv[hi]{#1}}}
\DeclareRobustCommand\pviqrv[1]{\iqrv{\pv{#1}}{\pv[lo]{#1}}{\pv[hi]{#1}}}
\DeclareRobustCommand\pvpm[1]{\pv{#1}\pm\pv[sd]{#1}}
\fi
\makeatother
"""


def write_tex(values, notes, origin, out, srcs):
    lines = [PREAMBLE.replace('{sources}', ' '.join(srcs))]
    last = None
    for k, v in values.items():
        if origin[k] != last:
            lines.append(f'\n% ---- {origin[k]}')
            last = origin[k]
        args = ''.join('{' + v.get(f, '') + '}' for f in FIELDS)
        lines.append(f'\\pvdef{{{k}}}{args}  % {notes[k]}')
    out.write_text('\n'.join(lines) + '\n')
    print(f'wrote {out}: {len(values)} keys')


def fmt(v):
    s = v['val']
    if 'lo' in v:
        s += f' [{v["lo"]}, {v["hi"]}]'
    if 'sd' in v:
        s += f' ± {v["sd"]}'
    return s


def audit(values, paper):
    """Undefined \\pv keys, and hard-coded numbers in the prose that equal a table value."""
    text = strip_comments(Path(paper).read_text())
    for name in (r'table\*?', r'equation\*?', r'align\*?', r'gather\*?'):
        for a, _, _, b in reversed(list(env_spans(text, name))):
            text = text[:a] + re.sub(r'[^\n]', ' ', text[a:b]) + text[b:]
    lineno = lambda i: text.count('\n', 0, i) + 1
    by_val, by_triple = {}, {}
    for k, v in values.items():
        by_val.setdefault(v['val'], []).append(k)
        if 'lo' in v:
            by_triple.setdefault((v['val'], v['lo'], v['hi']), []).append(k)
    used = 0
    for m in re.finditer(r'\\pv(iqrv?|pm)?\s*(?:\[(\w+)\])?\s*\{([^}]*)\}', text):
        used += 1
        field = m[2] or 'val'
        need = {'iqr': ('val', 'lo', 'hi'), 'iqrv': ('val', 'lo', 'hi'), 'pm': ('val', 'sd')}.get(m[1], (field,))
        if m[3] not in values:
            print(f'L{lineno(m.start())}  UNDEFINED  {m[3]}')
        elif (miss := [f for f in need if f not in values[m[3]]]):
            print(f'L{lineno(m.start())}  NO FIELD {",".join(miss)}  {m[3]}')
    print(f'# {used} \\pv macros checked')
    covered = []
    for m in re.finditer(r'\\iqrv?\{([^{}]*)\}\{([^{}]*)\}\{([^{}]*)\}', text):
        covered.append((m.start(), m.end()))
        hits = by_triple.get((m[1].strip(), m[2].strip(), m[3].strip()), [])
        print(f'L{lineno(m.start())}  {m.group(0)}  -> {", ".join(hits) if hits else "no table cell"}')
    for m in re.finditer(r'(?<![\w.\\{])[-+]?\d*\.\d+', text):
        if any(a <= m.start() < b for a, b in covered):
            continue
        hits = by_val.get(m.group(0), [])
        more = f' (+{len(hits) - 4} more)' if len(hits) > 4 else ''
        print(f'L{lineno(m.start())}  {m.group(0)}  -> {", ".join(hits[:4]) + more if hits else "no table cell"}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src', nargs='+', help='.tex files or folders of them')
    ap.add_argument('-o', '--output', help='values.tex to write (default: <first folder>/values.tex)')
    ap.add_argument('--list', action='store_true', help='print every key and value instead of writing')
    ap.add_argument('--audit', metavar='PAPER', help='check PAPER.tex against the values instead of writing')
    a = ap.parse_args()
    values, notes, origin = collect(a.src)
    if a.list:
        w = max(map(len, values))
        for k, v in values.items():
            print(f'{k:<{w}}  {fmt(v)}')
    elif a.audit:
        audit(values, a.audit)
    else:
        first = Path(a.src[0])
        out = Path(a.output) if a.output else (first if first.is_dir() else first.parent) / 'values.tex'
        write_tex(values, notes, origin, out, a.src)


if __name__ == '__main__':
    main()
