"""Matched C/D contrasts and portable exports. Count sites within a seed."""
from collections import defaultdict
import gzip
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace

from stage1_codebook_eval import write_csv
from stage1_followup import artifacts, digest, read, write
from stage1_frozen_audit import table
from stage2_sites import exact_effect


def matched(pair, filename, keys):
    def index(arm):
        rows = read(pair/arm/filename)
        result = {tuple(r[k] for k in keys):r for r in rows}
        if len(result) != len(rows) or not result:
            raise ValueError(f"Empty or duplicate {arm} {filename}")
        return result
    c,d = index("C"),index("D")
    if c.keys() != d.keys():
        raise ValueError(f"Unpaired {filename} {list(c.keys() ^ d.keys())[:2]}")
    for key in c:
        yield c[key],d[key]


def clean_rows(pair,seed):
    for c,d in matched(pair,"follow-rollout.csv",("split","axis","index","bucket","distance_nodes","valid_nodes")):
        if c["bucket"] != "all" or c["axis"] not in ("overall","terminal","extra"):
            continue
        if c["axis"] == "extra" and c["index"] != "50":
            continue
        n = int(c["distance_nodes"])
        window = dict(overall="1..H",terminal="H",extra="H+50")[c["axis"]]
        row = dict(seed=seed,split=c["split"],window=window,n=n,valid=int(c["valid_nodes"]))
        for name,r in (("C",c),("D",d)):
            for field in ("fr_hits","tf_hits","fr_joint_hits","tf_joint_hits","fr_pred_hits","tf_pred_hits",
                          "fr_miscorrection_opportunities","fr_miscorrections"):
                row[f"{name}_{field}"] = int(r[field])
        for mode in ("fr","tf"):
            row[f"{mode}_pp"] = 100*(row[f"D_{mode}_hits"]-row[f"C_{mode}_hits"])/n
        yield row


def intervention_rows(pair,data,seed):
    by_graph = {(k,int(ex.seed)):ex for k in ("test_id","depth20") for ex in data[k]}
    keys = ("split","graph_seed","node","mode","delta","H","window","injected_distance","donor_node")
    groups = defaultdict(list)
    for c,d in matched(pair,"injection-cases.csv",keys):
        ex = by_graph[c["split"],int(c["graph_seed"])]
        site = SimpleNamespace(t=ex.depth,target=int(c["node"]))
        effect = exact_effect(ex,site,site.t+int(c["window"]),
                              overrides={site.target:int(c["injected_distance"])})
        oracle = sum(r["outside"] for r in effect)
        group = c["split"],c["mode"],int(c["delta"])
        groups[group].append((c,d,oracle))
    for (split,mode,delta),rows in sorted(groups.items()):
        for subset in ("all","both_correct_changed"):
            keep = rows if subset=="all" else [(c,d,o) for c,d,o in rows if all(
                int(r["initial_node_ok"]) and int(r["fields_changed"]) for r in (c,d))]
            result = dict(seed=seed,split=split,mode=mode,delta=delta,subset=subset,n=len(keep),
                          sites=len(rows),oracle_outside=sum(o for _,_,o in keep))
            for i,name in enumerate(("C","D")):
                for key in ("initial_node_ok","fields_changed","clean_next_node","next_node","end_node",
                            "end_graph","downstream_total","outside_directed_cone"):
                    result[f"{name}_{key}"] = sum(int(r[i][key]) for r in keep)
                result[f"{name}_excess"] = result[f"{name}_downstream_total"]-result["oracle_outside"]
            yield result


def soft_rows(pair,seed):
    keys = ("split","graph","mode","t","H","node","donor","edge","oracle_changes",
            "oracle_by_round","delta","targets","attempted")
    groups = defaultdict(list)
    for c,d in matched(pair,"soft-probes.csv",keys):
        groups[c["split"],c["mode"],int(c["delta"])].append((c,d))
    for (split,mode,delta),rows in sorted(groups.items()):
        for subset in ("all","both_correct_changed"):
            keep = rows if subset=="all" else [(c,d) for c,d in rows if all(
                int(r["initial_ok"]) and int(r["changed"]) for r in (c,d))]
            result = dict(seed=seed,split=split,mode=mode,delta=delta,subset=subset,n=len(keep),
                          sites=len(rows),attempted_per_mode=int(rows[0][0]["attempted"]),
                          oracle_outside=sum(int(c["oracle_outside"]) for c,_ in keep))
            for i,name in enumerate(("C","D")):
                for key in ("initial_ok","changed","next_ok","end_ok","clean_next_ok","clean_end_ok","new_outside"):
                    result[f"{name}_{key}"] = sum(int(r[i][key]) for r in keep)
            yield result


def compare(pair,data,seed):
    for name,rows in (("clean",clean_rows(pair,seed)),("hard",intervention_rows(pair,data,seed)),
                      ("soft",soft_rows(pair,seed))):
        write_csv(pair/f"{name}.csv",list(rows),[])


def markdown(clean,dose,hard,soft,hidden):
    lines = ["# PLAN-014 · S2-D01 七种子配对回读",
             "C 为存档常规权重，D 从头训练，同种子、同一批测试图，均读 E10。"
             "训练干预自 1876 步起，显式软码、可达概率和 h 一并替换，全部原题逐轮监督保留。"
             "各表逐种子报告，不按节点轮次计算独立样本显著性。已观察过的 OOD 划分仅作探索性比较。",
             "## 暴露与实际变化",
             table(["种子","开放期图次","有可用点对","移植","接收点决策改变"],
                   [[r[k] for k in ("seed","exposure_graphs","eligible","events","changed")] for r in dose]),
             "## 干净轨迹",
             "分母为真值可达非源节点轮次。表内为距离错误数，差值为 D 减 C 的精确率百分点。"
             "末两列为自由运行中误改次数及其机会数。可达性联合、前驱和完整逐轮表另存 CSV。"]
    for split in dict.fromkeys(r["split"] for r in clean):
        entries = []
        for r in clean:
            if r["split"] != split:
                continue
            entries.append([r["seed"],r["window"],r["n"],
                            *(int(r["n"])-int(r[f"{m}_{k}_hits"]) for k in ("fr","tf") for m in ("C","D")),
                            *(f"{float(r[k]):+.4f}" for k in ("fr_pp","tf_pp")),
                            *(r[f"{m}_fr_miscorrections"]+"/"+r[f"{m}_fr_miscorrection_opportunities"]
                              for m in ("C","D"))])
        lines.extend([f"### {split}",table(["种子","窗口","分母","C FR","D FR","C TF","D TF",
                                             "ΔFR","ΔTF","C 误改","D 误改"],entries)])
    lines.extend(["## 隐藏态干预","表内为 1..H 内各自干预分支的距离命中数。均值取本划分当轮有效节点。",
                  table(["种子","划分","处理","分母","C","D"],
                        [[a["seed"],a["split"],a["mode"],a["node_rounds"],a["distance_hits"],b["distance_hits"]]
                         for a,b in hidden])])
    for title,rows,next_key,end_key,out_key in [
        ("指定距离注入",hard,"next_node","end_node","downstream_total"),
        ("真实软状态移植与异源探针",soft,"next_ok","end_ok","new_outside")]:
        lines.extend(["## "+title,
            "全站点及共同子集均保留。共同子集要求 C、D 干预前目标均正确且干预改变目标。"
            "硬写按字段变化，软移植按解码后的距离或可达性变化。下表按种子、划分与处理汇总共同子集，"
            "分幅度和全站点计数见配对 CSV。次轮与窗末均计目标联合正确数。"
            "扩散列为干净分支正确而受扰分支新增错误的非受扰节点轮次，一跳列为真值轨迹施加对应指定偏差的精确算法参照。"
            "软移植的实际预测可以偏离指定值。硬写观察至注入后 ⌈1.5H⌉ 轮，软移植观察 30 轮。"])
        groups = defaultdict(list)
        for r in rows:
            if r["subset"]=="both_correct_changed":
                groups[r["seed"],r["split"],r["mode"]].append(r)
        fields = ["sites","n",*(m+"_"+k for k in (next_key,end_key,out_key) for m in ("C","D")),"oracle_outside"]
        lines.append(table(["种子","划分","处理","站点","共同","C 次","D 次","C 末","D 末","C 扩散","D 扩散","一跳"],
                           [[*k,*(sum(int(r[f]) for r in group) for f in fields)] for k,group in groups.items()]))
    lines.append("实际剂量分档、自然错误与复发、平移和 h 交换另见逐种子文件。"
                 "单组配对差异不能独立识别语义纠错、梯度截断或一般正则化。")
    return "\n\n".join(lines)+"\n"


def export(root,meta,out):
    out.mkdir()
    shutil.copyfile(root/"check.json",out/"check.json")
    tables = defaultdict(list)
    dose,bins,hidden = [],[],[]
    for seed,receipt in meta.items():
        name = f"seed-{seed}"
        pair = root/"pairs"/name
        training = receipt["training"]
        for file,sha in training["files"].items():
            if digest(root/"runs"/name/file) != sha:
                raise ValueError(f"Modified training file {name}/{file}")
        dose.append(dict(seed=seed,eligible=training["eligible"],events=training["events"],
                         exposure_graphs=training["exposure_graphs"],changed=sum(b["changed"] for b in training["bins"])))
        bins.extend(dict(seed=seed,**b) for b in training["bins"])
        for field in ("clean","hard","soft"):
            tables[field].extend(read(pair/f"{field}.csv"))
        for a,b in matched(pair,"hidden-ablation.csv",("split","mode","scope","node_rounds")):
            if a["scope"]=="all":
                hidden.append((dict(a,seed=seed),b))
        target = out/name
        target.mkdir()
        shutil.copyfile(pair/"done.json",target/"done.json")
        shutil.copyfile(root/"runs"/name/"training.jsonl",target/"training.jsonl")
        for source in [root/"runs"/name/"steps.jsonl",*sorted(pair.glob("[CD]/**/*.csv"))]:
            relative = source.relative_to(pair) if pair in source.parents else Path(source.name)
            dest = target/relative
            dest.parent.mkdir(parents=True,exist_ok=True)
            if source.stat().st_size > 200_000:
                with source.open("rb") as src,gzip.open(str(dest)+".gz","wb") as gz:
                    shutil.copyfileobj(src,gz)
            else:
                shutil.copyfile(source,dest)
    for key,rows in dict(tables,dose=dose,bins=bins).items():
        write_csv(out/f"paired-{key}.csv",rows,[])
    (out/"REPORT.md").write_text(markdown(tables["clean"],dose,tables["hard"],tables["soft"],hidden),encoding="utf8")
    files = artifacts(out)
    files.update({p.relative_to(out).as_posix():digest(p) for p in out.glob("*/done.json")})
    write(out/"manifest.json",files)


def deliver(root,meta):
    dest = root/"delivery"
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        out = Path(tmp)/"delivery"
        export(root,meta,out)
        out.rename(dest)
    print("Report:",dest/"REPORT.md")
