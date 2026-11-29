"""Render existing Phase3 JSON only; no inference or source result changes."""
import json
from pathlib import Path
root = Path(__file__).resolve().parent
models = json.loads((root/'bfs_phase3_v2/all_models.json').read_text())
lines = ['# 三类状态转移：全部九模型', '',
         '行/列顺序：Invalid、Noncanonical、Exact。矩阵按行展开；条件概率以对应行总数为分母。零分母记NA。每张图128节点，共1024图。端点4→12不等于相邻轮事件之和。', '']
for r in models:
    lines += [f"## {r['group']} seed{r['seed']}", '']
    for mode in ['terminal','hint_aligned']:
        lines += [f'### {mode}', '', '|转移|计数矩阵（3行）|行分母|行条件概率（3行）|Invalid→Valid|Valid→Invalid|Noncanonical→Canonical|Canonical→Noncanonical|Invalid→Exact|', '|---|---|---|---|---:|---:|---:|---:|---:|']
        entries=[(f"{t['to_loop']-1}→{t['to_loop']}",t) for t in r['transitions'][mode]]
        entries.append(('4→12端点',r['late_4_to_12'][mode]))
        for label,m in entries:
            mat=' / '.join(str(x) for x in m['counts'])
            probs=' / '.join('NA' if n==0 else '['+', '.join(f'{p:.5f}' for p in row)+']' for n,row in zip(m['row_denominator'],m['row_probability']))
            keys=['invalid_to_valid','valid_to_invalid','noncanonical_to_canonical','canonical_to_noncanonical','invalid_to_exact']
            lines.append(f"|{label}|{mat}|{m['row_denominator']}|{probs}|"+'|'.join(str(m[k]) for k in keys)+'|')
        lines += ['']
(root/'TRANSITIONS.md').write_text('\n'.join(lines),encoding='utf8')
print('Rendered 234 transition matrices from frozen JSON.')
