"""Add a compact report overview and package completed, auditable results."""
import csv
import hashlib
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def read(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))

def write(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (ROOT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

def main():
    assert json.loads((ROOT / 'STEERING_STATUS.json').read_text())['status'] == 'complete'
    controls = read('STEERING_CONTROLS.csv')
    # Original alpha remains the frozen positive diagnostic magnitude. Make the
    # applied signed coefficient explicit, including no-intervention and patch.
    for name, rows in [('STEERING_RESULTS.csv', read('STEERING_RESULTS.csv')), ('STEERING_CONTROLS.csv', controls)]:
        for r in rows:
            c = r['control']
            r['applied_alpha'] = 'NA' if c == 'matched_canonical_patch' else (0 if c == 'no_steering' else (-1 if c == 'negative' else 1) * float(r['alpha']))
        write(name, rows)
    summary = ['<!-- FINAL_OVERVIEW_START -->', '## 主要发现', '',
        '已完成4L384的D/A/B/C四个冻结模型（seed42），每模型128张独立评价图、4种配对状态、8个干预/对照和Loop4–12曲线。64图拟合、32图选参、128图评价互不重叠；未扩展24模型。', '',
        '|模型|Dirty Loop12：无→正|Clean Loop12：无→正|Dirty曲线增益（95%配对区间）|开发推荐alpha|',
        '|---|---|---|---|---:|']
    for group in 'DABC':
        d = next(r for r in controls if r['group'] == group and r['subset'] == 'dirty' and r['control'] == 'positive')
        c = next(r for r in controls if r['group'] == group and r['subset'] == 'clean' and r['control'] == 'positive')
        summary.append(f"|{group}|{100*float(d['baseline_endpoint']):.2f}% → {100*float(d['endpoint']):.2f}%|{100*float(c['baseline_endpoint']):.2f}% → {100*float(c['endpoint']):.2f}%|{100*float(d['curve_difference']):+.2f} pp [{100*float(d['curve_ci_low']):+.2f}, {100*float(d['curve_ci_high']):+.2f}]|{d['policy_alpha']}|")
    summary += ['',
        '**不能据此宣称主动错误检测。** 这批状态在Loop5仅用 `parent != self 且 reach=1` 就能100%分类；非法状态使用self-parent，方向可能只是编码直接输入差异。打乱标签方向、随机方向、普通重算与分布偏移的解释仍须检验。后文提供正向减各对照的直接配对区间。',
        '曲线增益是Loop5–12平均目标有效率的百分点差，不能解释为Loop12最终恢复率的增益。区间为单一训练seed内按图bootstrap、未做多重比较校正。合法替代parent原指针保留、语义保持、祖先链和整图FS均单独报告。',
        '表格中 `alpha` 是冻结的正向诊断强度，`applied_alpha` 是对应控制实际使用的有符号强度；patching为NA。`policy_alpha=0` 表示开发集不推荐非零干预，即使正式评价仍执行了非零诊断。',
        '<!-- FINAL_OVERVIEW_END -->', '']
    report = ROOT / 'STEERING_PILOT_REPORT.md'
    old = report.read_text()
    if '<!-- FINAL_OVERVIEW_START -->' in old:
        a = old.index('<!-- FINAL_OVERVIEW_START -->')
        b = old.index('<!-- FINAL_OVERVIEW_END -->') + len('<!-- FINAL_OVERVIEW_END -->')
        old = old[:a] + old[b:].lstrip('\n')
    title, body = old.split('\n', 1)
    report.write_text(title + '\n\n' + '\n'.join(summary) + '\n' + body.lstrip('\n'))
    required = ['RECOVERY_FINAL_SUMMARY.md', 'STEERING_PROTOCOL.md', 'STEERING_PILOT_REPORT.md',
                'STEERING_RESULTS.csv', 'STEERING_CONTROLS.csv', 'STEERING_RECOVERY_RETENTION.png', 'STEERING_LAYER_LOOP_HEATMAP.png']
    assert all((ROOT / n).stat().st_size > 0 for n in required)
    for group in 'DABC':
        assert (ROOT / f'4L384_{group}_seed42' / 'DONE').exists()
    files = [p for p in ROOT.iterdir() if p.is_file() and p.suffix in ('.py', '.md', '.csv', '.json', '.png') and p.name != 'DELIVERABLE_SHA256.json']
    top_level_files = list(files)
    for group in 'DABC':
        d = ROOT / f'4L384_{group}_seed42'
        files += [p for p in d.iterdir() if p.is_file() and (p.suffix in ('.json', '.csv', '.pt') or p.name in ('DONE', 'per_graph_metrics.npz'))]
    # Large activation archives remain available in the remote model folders.
    with ThreadPoolExecutor(max_workers=8) as pool:
        contents = dict(zip(files, pool.map(lambda p: p.read_bytes(), files)))
    checksum = ROOT / 'DELIVERABLE_SHA256.json'
    checksum_data = json.dumps({p.name: hashlib.sha256(contents[p]).hexdigest() for p in top_level_files}, indent=2).encode()
    checksum.write_bytes(checksum_data)
    contents[checksum] = checksum_data
    archive = ROOT / 'BFS_RECOVERY_STEERING_DELIVERABLES.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for p, data in contents.items():
            z.writestr(str(p.relative_to(ROOT)), data)
    print('DELIVERABLES_PACKAGED', archive.stat().st_size, flush=True)

if __name__ == '__main__':
    main()
