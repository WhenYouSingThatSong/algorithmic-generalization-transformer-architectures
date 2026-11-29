"""Read-only compact status for the aligned BFS queue."""
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'runs/bfs_paper_aligned_v1'
for group in 'ABC':
    for seed in [42,1234,2025]:
        p=root/f'{group}_seed{seed}'
        row=dict(group=group,seed=seed,status='pending')
        if (p/'DONE').exists(): row['status']='complete'
        elif (p/'FAILED').exists(): row['status']='failed'
        elif (p/'console.log').exists(): row['status']='started'
        if (p/'console.log').exists():
            for line in (p/'console.log').read_text().splitlines():
                try: event=json.loads(line)
                except ValueError: continue
                row['last_event']=event
        print(json.dumps(row))
if (root/'BLOCKED').exists(): print((root/'BLOCKED').read_text())
