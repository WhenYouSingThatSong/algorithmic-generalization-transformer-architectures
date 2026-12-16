# 新对话启动语

在原对话分出三个对话，每个对话粘贴对应的一段。开始写代码前核对工作目录，若目录或分支不符就先停下，避免三个对话都改总协调目录。

### PLAN-015

> 这个对话只负责 PLAN-015。请先进入 `C:/Users/adam2/.codex/worktrees/plan-015/cross-round-information-contract`，确认分支为 `research/plan-015`，读 `ai-collab/plans/README.md` 和 `ai-collab/plans/PLAN-015.md`。先核对五个任务的进度与对错如何判定，列出已有材料能支持哪些观察。只做资料和数据核查，先汇报，暂不改主文档、推送或启动作业。

### PLAN-016

> 这个对话只负责 PLAN-016。请先进入 `C:/Users/adam2/.codex/worktrees/plan-016/cross-round-information-contract`，确认分支为 `research/plan-016`，读 `ai-collab/plans/README.md` 和 `ai-collab/plans/PLAN-016.md`。先复核随机稀疏图上 D 相对 C 的七种子差距，区分 H 之前和之后，列出机制分析的数据缺口。只做资料和数据核查，先汇报，暂不改主文档、推送或启动作业。

### PLAN-017

> 这个对话只负责 PLAN-017。请先进入 `C:/Users/adam2/.codex/worktrees/plan-017/cross-round-information-contract`，确认分支为 `research/plan-017`，读 `ai-collab/plans/README.md` 和 `ai-collab/plans/PLAN-017.md`。先查正常推理的改善空间，分开比较更难的题和同题多算几轮，整理保持与干扰实验的候选对照。只做资料和数据核查，先汇报，暂不改主文档、推送或启动作业。

### 查进度和资料

在任一工作区根目录运行以下命令，查看三份进度页和总协调的队列。可用 Python 3.9 及以上版本。

```powershell
& 'C:/Users/adam2/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe' ai-collab/plans/status.py
```

本机总协调目录为 `C:/Users/adam2/Desktop/办公/11.5语言所/cross-round-information-contract`。双击讨论稿或主文档前请确认版本。三个工作区保留创建时的副本，只有各自负责的进度页和计划文件在本分支维护。

**历史实验资料**　2026-12-16 只读核对了服务器项目 `algorithmic-generalization-transformer-architectures` 下的目录。若当前工作区没有历史结果，请通过只读入口查对应存档。目录存在不代表已核验全部行与哈希。

| 资料 | 相对服务器项目根目录 |
| --- | --- |
| Bellman–Ford H+100 | `PLAN-014/results-frozen-h100/`，先读 `manifest.json`，核对 `points.csv`、`paired.csv`、`paired-graphs.csv.gz` 的分母 |
| 七种子 D | `PLAN-014/results-s2-d01/`，含 `manifest.json`、`REPORT.md` 和逐种子目录 |
| Beyond 三任务 | `PLAN-012/results-beyond-cd/` 下的 `fsc-s16-f8-a100`、`poly-11`、`kg-r8-d8` |

[协作分工与记录要求](README.md)
