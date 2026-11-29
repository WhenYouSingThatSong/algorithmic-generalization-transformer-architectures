# 分支整理记录

## 参考

- [reproduction](https://github.com/WhenYouSingThatSong/algorithmic-generalization-transformer-architectures/tree/ed0e505d78dd2715eafd697ade5a9f3273ac3137)：参考共享组件、训练/评测入口与研究记录分离。
- [well_ordered_experiments](https://github.com/WhenYouSingThatSong/algorithmic-generalization-transformer-architectures/tree/688ae509947870bf8127a65f99c44eeb970a4018)：参考每项实验有明确说明、运行命令、资产要求和结果边界。

这些分支主要研究其他算法任务；本分支参考其组织方式，未合并其训练配方或研究结论。

## 保留与移除

保留 BFS/DFS 正式 `core`、`models`、`configs`、数据工具、训练/评测/Recovery入口和测试，以及实际依赖的两个Transformer文件。保留原许可证。

移除插入排序、旧BFS训练原型、模运算任务的 `experiments`/`tools`、重复源码、协作日志、个人服务器队列、导出/打包工具和根目录临时脚本。历史分析通过[研究索引](RESEARCH_INDEX.md)访问，不在当前目录复制。

不改模型结构、正式训练/评测算法或配置。BFS测试中依赖旧训练器的历史权重等价测试以及旧架构对照测试保留在[历史提交](https://github.com/WhenYouSingThatSong/algorithmic-generalization-transformer-architectures/tree/b177d6ed9d69c6ad1719397788cb264aafec88ef/bfs_2x2_v1/tests)，不再列入当前测试入口；其余测试保留。旧Phase5的两个numpy语义函数原样提取为 `bfs_2x2_v1/tests/reference_semantics.py`，避免测试依赖已移除的大型旧评测脚本。

两套测试运行器会自行创建输出目录。所有代码整理在独立副本中完成，不移动服务器训练目录，不改checkpoint，不恢复已暂停的DFS任务。以普通提交更新 `cyh-new-task-code`，旧提交历史仍可访问。

两套测试运行器新增 `--basic`，只选择原有的无需冻结资产测试；不会将未执行的数据测试记作通过。队列专属测试随已删除的服务器队列移出当前分支，训练的 GPU 保护检查继续保留。
