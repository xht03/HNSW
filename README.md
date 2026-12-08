# NUMA 感知的 HNSW 续搜

在四路 NUMA 服务器上使用一份 HNSW 索引。v0 把图静态划成四区，区内使用 Gorder 重排并把记录页绑在所属节点。空闲线程可以领取初始任务；走完上层后，第 0 层入口所在区的节点负责整段续搜。interleave 对照使用原始编号、四路页交错，由领取任务的线程搜到底。

## 开始使用

在 hiperf-3 的仓库根目录执行：

```sh
make -j2
python3 run.py verify-inputs
python3 run.py check v0
python3 run.py check interleave
```

校验使用 BIGANN10M 的 4,000 条冻结查询，逐位核对 top-10 结果并检查每条查询的续搜位置。单次吞吐运行用 `python3 run.py perf v0` 或 `python3 run.py perf interleave`；每次单独生成 `runs/` 子目录，含实际命令、日志和 JSON 结果。单次结果不能代替同期配对测量。

## 数据与环境

`config/bigann10m.json` 列出索引、分段布局、重排 ID 映射、查询、原序与参考结果的文件名及 SHA-256。`config/local.json` 使用同样的键，值为本机实际路径，已在 hiperf-3 配好。新机器需提供相同输入并填写此文件。该工作负载针对 4 个节点、每节点 10 个物理核、CPU 0–39、80 条在途、ef=120。编译器为 g++-11。性能运行只使用关闭跟踪的二进制。

## 实现与设计

入口在 `src/hnsw_bench.cpp`。加载、配置和结果记录在 `src/bench/modes.cpp`，上层与第 0 层之间的交接在 `src/bench/handoff.cpp`。初始运行时提取自实验十冻结版本的 B 和 I0。底层调度器和参数结构保留共用代码，支持的研究配置由 `run.py` 给出。hnswlib 带本地分段加载与续搜修改，见 `third_party/hnswlib/`。

v1 是待验证的设计。每区设置主节点与伙伴节点，页数暂以 3∶1 为候选，通常由主节点续搜；主节点等待时间足以抵消伙伴执行的额外耗时且伙伴有空闲线程时，才允许伙伴领取完整续搜。距离由主持线程计算。

## 当前索引的来源

BIGANN10M 的静态分区和区内 Gorder 属于部署时预处理，当前运行入口直接读取校验过的产物。hiperf-3 的历史归档中，实验六 6b 的 `src/GORDER_PROVENANCE.md` 记录 Gorder 来源，`scripts/01_prepare_order.py` 组织区内重排，`src/reorder_partition_ordered.cpp` 与 `src/verify_partition_index_ordered.cpp` 用于写出和核验重排索引。新环境从零生成这些输入仍需对应的预处理工具和原始数据。
