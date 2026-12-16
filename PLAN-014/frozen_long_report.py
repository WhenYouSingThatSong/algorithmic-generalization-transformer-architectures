"""Assemble the frozen delivery, preserving original case files and individual seed counts."""
from collections import defaultdict
from contextlib import ExitStack
import csv
import gzip
from pathlib import Path
import shutil
from statistics import median

import numpy as np

from frozen_long import (ARMS, D01, EXTRA, SEEDS, SPLITS, graphs, inventory, read, rows,
                         verify, write, write_csv)
from frozen_long_metrics import paired
from frozen_long_trace import ANCHORS, CUTS, check


def merge(paths, out, name):
    """Only one case in memory at a time. Keep all denominators and optional fields."""
    columns = {}
    for path, *info in paths:
        file = path/(name+".csv")
        if file.is_file():
            with file.open(newline="",encoding="utf8") as f:
                columns.update(dict.fromkeys(next(csv.reader(f))))
    if not columns:
        return
    with gzip.open(out/(name+".csv.gz"), "wt", newline="", encoding="utf8", compresslevel=5) as dest:
        writer = csv.DictWriter(dest,fieldnames=["case","seed","split",*columns])
        writer.writeheader()
        for path, arm, seed, split in paths:
            file = path/(name+".csv")
            if file.is_file():
                with file.open(newline="",encoding="utf8") as f:
                    for row in csv.DictReader(f):
                        writer.writerow(dict(case=arm,seed=seed,split=split,**row))


def table(header, values):
    def row(v):
        return "| "+" | ".join(map(str,v))+" |"
    return "\n".join([row(header),row(["---"]*len(header)),*map(row,values)])


def markdown(points, histories, pairs, branch, info, repeat):
    lines = ["# PLAN-014 · E10 冻结回读至 H+100",
             "七个训练种子，三套各 500 张固定图。A 用离散显式字段，C0 用软字段，二者均无跨轮 h。"
             "C 与 D 同架构，D 在训练期间接受单点同图同轮软字段与 h 联合替换，保留全部逐轮监督。"
             "TF-C 指训练时全程显式字段喂真值的 C。FR 和 TF 是评估方式，TF 下 h 仍跟随本分支滚动。"
             "全部取 E10 last.pt。每图 H 是精确算法首次距离稳定轮，+k 对齐每图 H+k。"
             "推理每轮重锚源点。主曲线无测试期注错，分支单列。",
             f"共 {len(info)} 个模型×划分单元。H+50 内每个单元都核对历史分母、距离、联合、前驱、可达与误改计数，"
             f"长轨迹复查 {sum(c['historical_checks'] for c in info):,} 个整数字段。"
             f"改变批大小后的首两图决策差异计 {sum(int(r['matches'])==0 for r in repeat)} 图次。"
             "这些差异见 repeat.csv.gz，保留原批次结果。",
             "距离分母为真实可达非源节点，无论预测可达与否。联合正确还要求可达位正确。"
             "各百分数先在种子内求比率，跨种子取中位数。配对差先在同种子同图作差。"
             "图在种子之间重复，节点轮次不作为独立实验重复。三个划分同时改变多项属性。"
             "后段趋势和短周期只描述实际窗口。未观察到的恢复可能发生在窗口外。"]
    for split in SPLITS:
        lines.extend(["## "+split,"### 距离准确率中位数（%）"])
        subset = [r for r in points if r["split"]==split]
        lines.append(table(["模型","推理","每轮分母",*("+"+str(k) if k else "H" for k in CUTS)],
            [[arm,mode,subset[0]["nodes"],*(f"{median(100*int(r['distance'])/int(r['nodes']) for r in subset if r['case']==arm and r['mode']==mode and int(r['offset'])==k):.3f}"
              for k in CUTS)] for arm in ARMS for mode in ("FR","TF")]))
        lines.append("### 自由运行，从 H+50 到 H+100")
        lines.append("两列差值都在同一种子内计算。各模型列为节点距离准确率（%），差值为 D 减 C 的百分点。")
        data = []
        for seed in SEEDS:
            acc = {(r["case"], int(r["offset"])): 100*int(r["distance"])/int(r["nodes"])
                   for r in subset if r["mode"]=="FR" and r["seed"]==seed}
            data.append([seed, *(f"{acc[a,k]:.3f}" for a in ("C","D") for k in (50,100)),
                         *(f"{acc['D',k]-acc['C',k]:+.3f}" for k in (50,100))])
        lines.append(table(["种子","C+50","C+100","D+50","D+100","差+50","差+100"],data))
        lines.append("### 同种子自由运行 H+100 分解")
        lines.append("后三列按 H+100 联合错误来源互斥拆分。前两类的 H 状态分别为对、错，第三类为 H 错且此后短暂答对过。")
        data = []
        for r in histories:
            if r["split"]==split and r["mode"]=="FR":
                data.append([r["seed"],r["case"],r["H_ok"],r["held"],r["H_bad"],r["end_new"],
                             r["end_never_fixed"],r["end_relapsed"]])
        lines.append(table(["种子","模型","H 对","此后全对","H 错","H 对末错","一直错","修回复发末错"],data))
        lines.append("### 同位置比较，末轮为 H+100")
        data = []
        for r in pairs:
            if r["split"] != split or r["group"] not in ("all","both_ok","both_bad") or r["offset"] != EXTRA:
                continue
            data.append([r["seed"],r["left"],r["group"],r["n"],r["left_final"],r["right_final"],
                         r["delta"],r["left_held"],r["right_held"],r["left_ever"],r["right_ever"]])
        lines.append(table(["种子","参照","H 子集","节点数","参照末对","D 末对","净差","参照全程对",
                            "D 全程对","参照曾对","D 曾对"],data))
        lines.extend(["### 干预分支",
                      "固定前 100 图，同一模型同图同轮与自然分支比较。每个数值为分种子计数的中位数。"
                      "站点资格与实际写入分别记录。记录不足的组不补零。呈现 H+50 分支后第 20 轮的全部非源节点，"
                      "含未编辑节点。下游、受损点、推进期、其他时点及逐种子分母见 branches.csv.gz。"])
        data = []
        for arm in ("C","D"):
            groups = defaultdict(list)
            for r in branch:
                if (r["case"],r["split"],r["anchor"],r["zone"],r["window"]) == (arm,split,str(ANCHORS[-1]),"all","20"):
                    groups[r["mode"],r["delta"]].append(r)
            for (name,d),group in groups.items():
                data.append([arm,name,d,len(group),*(median(int(r[k]) for r in group)
                            for k in ("n","clean","hits","rescued","harmed"))])
        lines.append(table(["模型","干预","Δ","种子数","节点数","自然对","分支对","救回","改坏"],data))
    lines.extend(["## 解释限制与复核",
            "H 分组取决于两个模型各自的历史，观察到的配对差无法消除这种选择。"
            "A 和 C0 在真值稳定后 TF 输入恒定，复核到批内最大 H+1 及后期检查点，其余时刻沿用相同结果。"
            "TF 和 FR 的显式字段及 h 历史不同。误改、恢复、延迟和传播均按记录描述。"
            "状态错配、注意力、隐态门值和单步算法参照不足以单独判别内部因果机制。",
            "points.csv 及 differences.csv 为各时点数值和配对百分点差。windows 按相对轮数分段，"
            "rounds 保留逐轮计数，advancement 记录推进期响应，paired 与 paired-graphs 为同种子配对。"
            "signals 为各分组总和与分母，slices 按图结构和底数分层。旧注入表保留原样，"
            "同一站点的参考与受扰结果详见原 S2-D01 报告。各表范围、缺失标记和原始文件格式见 LONG-FROZEN.md。"])
    return "\n\n".join(lines)+"\n"


def differences(points):
    idx = {(r["seed"],r["split"],r["mode"],r["offset"],r["case"]):r for r in points}
    for (s,x,m,k,arm),a in idx.items():
        if arm=="D":
            continue
        b = idx[s,x,m,k,"D"]
        check(a["nodes"]==b["nodes"], "paired point denominator mismatch")
        yield dict(seed=s, split=x, mode=m, offset=k, left=arm, right="D", nodes=a["nodes"],
                   left_hits=a["distance"],right_hits=b["distance"],
                   distance_pp=100*(int(b["distance"])-int(a["distance"]))/int(a["nodes"]),
                   joint_pp=100*(int(b["correct"])-int(a["correct"]))/int(a["nodes"]))


def deliver(root, spec_id):
    from types import SimpleNamespace
    out = root/"delivery"
    out.mkdir()
    spec = read(root/"spec.json")
    args = SimpleNamespace(data=Path(spec["data"]))
    inputs = {split:graphs(args,split) for split in SPLITS}
    for name in ("spec.json","pilot/done.json","prior-replay.json","cases/done.json"):
        shutil.copyfile(root/name,out/name.replace("/","-"))
    for split in SPLITS:
        shutil.copyfile(root/f"{split}-index.csv",out/f"{split}-index.csv")
    for name in ("paired-hard.csv","paired-soft.csv"):
        shutil.copyfile(D01/name,out/("previous-"+name))
    paths, info, points, histories, branch, repeat = [], [], [], [], [], []
    for seed in SEEDS:
        for split in SPLITS:
            for arm in ARMS:
                path = root/"cases"/f"{arm}-{seed}-{split}"
                case = verify(path,spec_id)
                check((case["seed"],case["split"],case["arm"],case["graphs"],case["through"])
                      == (seed,split,arm,500,EXTRA), "receipt/coverage mismatch")
                paths.append((path,arm,seed,split))
                info.append({k:v for k,v in case.items() if k != "files"})
                for source, dest in (("rounds",points),("history",histories),("repeat",repeat),("branches",branch)):
                    if (path/(source+".csv")).exists():
                        dest.extend(dict(case=arm,seed=seed,split=split,**r) for r in rows(path/(source+".csv"))
                                    if source!="rounds" or int(r["offset"]) in CUTS)
    check(len(points)==len(paths)*len(CUTS)*2 and len(histories)==len(paths)*2,"missing cross sections")
    combined = []
    with gzip.open(out/"paired-graphs.csv.gz","wt",encoding="utf8",newline="") as f:
        writer = None
        for seed in SEEDS:
            for split in SPLITS:
                for arm in ("C","C0"):
                    with ExitStack() as stack:
                        db = [stack.enter_context(np.load(root/"cases"/f"{a}-{seed}-{split}/FR.npz",
                                                        allow_pickle=False)) for a in (arm,"D")]
                        totals, details = paired(inputs[split], *db, EXTRA)
                    combined.extend(dict(seed=seed,split=split,left=arm,right="D",**r) for r in totals)
                    for r in details:
                        item = dict(seed=seed,split=split,reference=arm,**r)
                        if writer is None:
                            writer = csv.DictWriter(f,fieldnames=list(item))
                            writer.writeheader()
                        writer.writerow(item)
    fields = sorted({p.stem for path,*_ in paths for p in path.glob("*.csv")})
    for name in fields:
        merge(paths,out,name)
    for name, data in (("points",points),("paired",combined),("cases",info),
                       ("differences",list(differences(points)))):
        write_csv(out/f"{name}.csv",data,[])
    (out/"REPORT.md").write_text(markdown(points,histories,combined,branch,info,repeat),encoding="utf8")
    write(out/"manifest.json",inventory(out))
    print("PASS: frozen delivery",out,flush=True)
