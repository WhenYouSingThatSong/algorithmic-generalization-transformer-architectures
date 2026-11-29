# 执行状态与存储阻塞记录

记录日期：2026-11-27。

远端目录：`/nfs-data/sdd/cuiyuehan/loop_self_correction/algorithmic-generalization-transformer-architectures/reports/bfs_steering_v1/`。

## 已完成并核验

- Recovery：72/72原始JSON、24模型、1,728条件、15,552曲线点；完整性错误0。24个eligible=0条件保留NA。
- `RECOVERY_FINAL_SUMMARY.md`已生成并下载到本目录。
- 4L384 D/A/B/C、seed42、n128 Steering Pilot已实际完成，输出`PILOT_COMPLETE`，四个逐模型目录均有DONE。
- 每模型64图拟合、32图选参、128图评价，四种匹配状态，8个干预/对照，Loop4–12。未扩展24模型。
- 所有逐模型权重前后SHA256检查通过；A/B没有hidden-feedback干预。
- 所需7个交付文件均已在远端生成；初版两张PNG尚未完成视觉验收。

## 已读出的正式评价结果

以下均为正向干预相对无干预；曲线指标是Loop5–12目标有效率均值。每模型128张图，dirty有invalid/pending两个条件，每条件128个目标。置信区间按图配对bootstrap，不代表跨训练seed不确定性。

|模型|Dirty Loop12 无→正|Clean Loop12 无→正|Dirty曲线增益及95%区间|开发推荐alpha|
|---|---|---|---|---:|
|D|100%→100%|100%→100%|+1.3672 pp [0.8301, 2.0020]|0.6|
|A|99.6094%→99.6094%|100%→100%|+0.3906 pp [0.1465, 0.6836]|0.6|
|B|81.6406%→82.4219%|99.6094%→99.6094%|+0.7813 pp [0, 1.9531]|0|
|C|100%→100%|100%→100%|0 pp [0, 0]|0|

D的负向干预曲线变化为−1.7578 pp，打乱标签方向为+0.9277 pp。A的打乱标签方向为+1.5625 pp，比选定正向方向更强。B/C开发集不推荐非零干预；正式评价非零配置仅用于冻结的机制诊断。

这些注入状态在Loop5仅凭`parent != self 且 reach=1`就可100%分类，不能把Probe高准确率解释为一般语义错误检测。非法self-parent、替代parent选择偏置、普通重算与连续模型状态/hidden不一致仍是混杂。当前不足以宣称发现主动错误检测机制，不直接扩展24模型。

## 存储阻塞及尚未完成的核验

NFS发生严重读写阻塞，小文件下载和目录列表也长时间等待。最终增强汇总已完成输入读取和计算，部分新表已写出，但整个落盘流程尚未确认结束。没有把这一状态报告为全部交付验收成功。

- 报告后处理进程PID：940969，命令`finalize_pilot_report.py`。输入快照47个文件已读入。
- 待该进程成功后，已有顺序执行器将运行`render_final_figures.py`和`package_final.py`；它们只处理已保存结果，不执行模型。
- 待确认`FINAL_DELIVERABLES_READY`，检查`STEERING_FINAL_VALIDATION.json`、两张PNG，下载最终ZIP并校验哈希。
- 不能假设该后处理或ZIP已经完成；恢复工作时先检查进程、日志和实际文件状态。
- 不需要重新运行Steering或Recovery实验。

最终脚本及当前本地Recovery报告均保存在本目录。正式训练、测试、Recovery原始结果没有被覆盖。
