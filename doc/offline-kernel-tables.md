# 用 Detail 离线采样，在 Fast Mode 按算子查表

> 历史记录。旧整批复用与离线估时表的配置已移除，当前运行入口见[执行说明](detail-acceleration.md)。

在需要查表的 Cell 中设置以下两项，同时在场景顶层使用 `compute_mode="fast_mode"`。没有表的 Cell 保留原有的 Fast 路径。对照组设置 `compute_mode="detail_mode"` 并省略表及相关策略。

```json
{
  "kernel_table_file": "tables/glm-tp2pp4.json.gz",
  "kernel_table_policy": "family"
}
```

相对路径以启动时的工作目录为准。相同部署的 Cell 可以共享只读数据，各自保留调度、路由和 KV 状态。表不含请求 ID 或历史 Batch 时延。使用 `family` 可利用已覆盖的输入区间，缺失的 Kernel 由原生预测补算。省略策略时默认为 `strict`，缺失的 Kernel 会导致报错。生成的表包放在仓库根目录的 `tables/` 下，按部署单独管理。

## 如何建表

从仓库根目录在 AsterMind 的 Linux 环境执行。用 H200 仿真 GLM-5.3 或 DeepSeek-V4-Flash 时，原生调度器要求显式提供对应的显存预算。以下是这两个模型的实验假设，每个 Rank 预留 2 GiB 额外空间。请按实际部署校核，V4-Pro 需要另用对应的策略文件。

```bash
export ORBITServe_GLM53_MEMORY_PROJECTION="$PWD/examples/kernel_tables/glm-5.3-h200-memory.json"
export ORBITServe_V4_EXPERIMENTAL_MEMORY_PROJECTION="$PWD/examples/kernel_tables/deepseek-v4-flash-h200-memory.json"
```

将下方的采样方案保存为 `recipes/glm-tp2pp4.json`。命令的第一个参数是采样方案，第二个参数是目标表文件。

```bash
python -m astermind.engine.compute.build_kernel_table recipes/glm-tp2pp4.json tables/glm-tp2pp4.json.gz --allow-partial
```

采样方案的 config 使用 MidlayerCellConfig 的字段，省略 root。owners 按物理 Rank 顺序记录所在卫星，长度等于 TP × PP × DP。EP 使用同一流水段已有的 Rank，不额外增加卡数。first_step 是生成专家路由的起始步号。grid 的每一项对应一次调度结果，每行依次给出本次新增的 Prefill Token 数、已计算的 Token 数及 DP 副本编号。新增为 0 表示一步 Decode。下面用 4 颗卫星各 2 张卡举例。

```json
{
  "config": {
    "model_file": "configs/model/glm-5.3.json",
    "hardware_file": "configs/hardware/nvidia_h200.yaml",
    "hardware_id": "nvidia_h200",
    "tensor_parallel_size": 2,
    "pipeline_parallel_size": 4,
    "expert_routing_seed": 42,
    "scheduler_adapter": "vllm_0_30",
    "max_requests": 32,
    "max_model_len": 40960,
    "max_batched_tokens": 4096,
    "num_kv_blocks": 4096,
    "kv_block_size_tokens": 16,
    "enable_chunked_prefill": true
  },
  "owners": [0, 0, 1, 1, 2, 2, 3, 3],
  "first_step": 1000,
  "grid": [
    [[512, 0, 0]],
    [[576, 0, 0]],
    [[0, 512, 0]],
    [[0, 576, 0]],
    [[0, 512, 0], [528, 0, 0]]
  ]
}
```

默认情况下只要原生模型拒绝某个样本，命令就会失败。使用 --allow-partial 时，表内 rejected 列出被原生路径拒绝的调度和原因。始终拒绝非法并行布局、空表和不合法的输入长度。可用 gzip 解压查看 JSON。时间以秒为单位。每条曲线含固定身份、固定形状、坐标轴及多个采样点。采样点含两个坐标、原生预测的时延及资源分解、观测次数、最小和最大时延。

## 在回放前编译算子图、KernelPlan 和执行依赖

可在已有的严格算子表中附加一段静态图。先在同一份采样方案里添加 `graph_prompts` 和可选的 `graph_grid`。两项只描述输入，不读取请求完成时刻或整批时延。

```json
{
  "graph_prompts": [512, 576],
  "graph_grid": [
    [[512, 0, 0]],
    [[0, 512, 0]],
    [[0, 512, 0], [528, 0, 0]],
    [[0, 513, 0], [0, 528, 0]]
  ]
}
```

下列命令读取已有表，生成另一个文件。建表所用的部署、放置、模型和硬件要与实际运行一致。采样方案里的 `grid` 应覆盖所需算子坐标，`graph_grid` 中的行不会自动补充价格。

```bash
python -m astermind.engine.compute.build_kernel_table recipes/glm-tp2pp4.json tables/glm-tp2pp4.graphs.json.gz --graphs-from tables/glm-tp2pp4.json.gz
```

把 Cell 的 `kernel_table_file` 指向生成的文件。预构建的图随表加载，每个 Cell 维护独立的运行状态。仅有普通表时，启动阶段也会尝试用离线输入中最常见的两个提示长度准备图。加载或准备发生在调度器收到第一条请求之前。建议用相同的网络竞争范围和调度参数做前后对照。

新生成的表在完整保存可归档程序时还会记录建表使用的提示长度。若 Cell 的部署契约、提示长度及顺序完全一致且程序全部恢复，启动时可省去对同一批默认输入的重复试建，包括已知无法定价的候选输入。旧表、不同提示长度或要求额外网格时继续执行必要的准备。这个记录不影响运行时的命中判定，也不阻止回退。

### 按五类 Batch 选择预构建执行图

将 Fast 模式下 Cell 的 `kernel_table_policy` 设为 `"family"`，并指定带有图的 `kernel_table_file`。部署相同的 Cell 在本次仿真中共用只读图结构。默认策略仍为 `strict`。在生成和验证图包的配方里也可将 `config.kernel_table_policy` 设为 `"family"`。

| 组成 | 判断条件 | 一项 graph_grid 示例 |
|---|---|---|
| Prefill 无已有 KV | 只有 Prefill，所有行从零开始 | `[[128,0,0]]` |
| Prefill 有已有 KV | 只有 Prefill，至少一行已有上下文 | `[[128,4096,0]]` |
| Decode | 全部请求都在解码 | `[[0,512,0]]` |
| Mixed 无已有 KV | 含 Decode，所有 Prefill 行从零开始 | `[[0,512,0],[128,0,0]]` |
| Mixed 有已有 KV | 含 Decode，至少一行 Prefill 已有上下文 | `[[0,512,0],[128,4096,0]]` |

五类只决定查找范围。每类可有多个输入形状和执行图，多个形状也可以共用依赖关系。离线阶段用 Detail 生成物理算子和资源依赖。图包对调用序列与依赖表去重，分开保留各输入的算子参数、通信描述和工作区。启动时恢复图，编译相同依赖和槽位的执行顺序，并建立查找索引。在线调度仍逐批进行，专家路由按本步产生，跨星传输使用当前的 ISLsim。

完整输入优先精确匹配。对于只有一行 Prefill、全部请求在 DP Rank 0 的普通输入，同一中间分块尚未调度的后续长度可以不同。若新查询长度位于两个相邻采样点之间，还会检查请求顺序、已有 KV、是否产生输出、压缩写入边界、算子曲线、依赖、资源、通信配置和专家分组。只允许常数或随查询数、总 Token 数按整数倍改变的尺寸，按本批实际大小重新绑定算子坐标、路由规模与传输字节。专家负载由当前路由给出。多个 Prefill 行、跨副本流量等复杂形状可使用精确条目。

相邻点匹配无法证明区间内部没有算法切换。建表时应在已知阈值两侧布点，并以独立的中间点做 Detail 校验。缺图或绑定失败会回到原生构图，缺算子价格时 `family` 用 Detail 补算缺失调用。不会保存整批时延。离线 `--verify-graphs` 会把需要回退的输入列为未命中。

请求级回放可用 `kernelplan_startup_graph_hits / batches` 统计预构建图命中率。`kernelplan_family_parameter_hits` 仅计入通过中间分块或长度参数命中的批次。所有 Decode 命中使用 `kernelplan_decode_graph_hits`，其中包括快速调度直接选图的批次。`kernelplan_graph_fallbacks` 和 `kernelplan_offline_miss` 分别统计图回退次数和缺失价格的算子调用次数。

### 离线补齐缺失形状

用同一个部署配方提供需要覆盖的 `graph_grid`，然后在回放前检查图包。下面的命令会保留原文件。

```bash
python -m astermind.engine.compute.build_kernel_table recipes/glm-tp2pp4.json tables/glm-tp2pp4.ready.json.gz --complete-graphs-from tables/glm-tp2pp4.graphs.json.gz
```

对缺失的输入调用 Detail，按相同的 KernelPlan 采集缺失的物理算子价格并编译执行图。已有采样点保留，新点可能影响相邻坐标的插值。输出包含初次检查的 `initial_misses`、补充的 `programs_added` 和 `points_added`。写入新表后再次读取验证。如仍有缺口，命令返回非零并列出缺失的输入。验收范围限于给定的输入、部署和专家路由步号，线上形成的其他组合仍可能回退。

### 回放前验证给定输入是否全覆盖

使用 `--verify-graphs` 只读检查已经打包的表。检查时不会启动请求回放、补建图、采集新价格或修改表文件。

```bash
python -m astermind.engine.compute.build_kernel_table recipes/glm-tp2pp4.json tables/glm-tp2pp4.graphs.json.gz --verify-graphs
```

- 采样方案需提供非空的 `graph_grid`，按实际预计调度顺序每批一项。可用 `graph_first_step` 设置起始步号，默认 0。该步号用于本批专家路由，和采集算子价格的 `first_step` 独立。DP1 对应 `main:vllm:N`，多副本对应 `main:dp-step-N`。
- 输出中的 `programs` 是成功恢复的物理图数，`schedules` 是待查批数，`hits` 是成功绑定的批数。任意批次未覆盖时退出码为 1，`misses` 给出从 0 开始的索引、步号、原因与该批输入。可按需补充 `graph_grid` 或原始算子采样网格再构建。
- 此检查核对静态结构、当前历史长度、路由工作量和算子坐标。实际 vLLM 可能因为队列到达顺序、前缀命中、抢占或 KV 迁移产生其他调度。实时链路可达性也需在仿真时确认。要判断实跑覆盖率，还需查看 `startup_graph_hits`、`graph_fallbacks` 和 `offline_miss`。

### 怎样指定分块和多副本

- `grid` 和 `graph_grid` 的每行都可以追加第四列，表示完整提示长度。三列保持原语义，Prefill 按最后一块处理。最后一块以前的原生输出数为 0。
- 对于 1,280 Token 的提示和 512 Token 的分块，依次写入三组 `[[512,0,0,1280]]`、`[[512,512,0,1280]]`、`[[256,1024,0,1280]]`。如果还有 Decode，再补充对应的历史长度和可能的压缩写入边界。
- 一个调度步里两个副本同时 Decode，可以写 `[[0,544,0],[0,560,1]]`。顺序和副本编号需与实际调度匹配。KV 历史、专家路由和跨星流量按当前步重新计算。

### 命中条件

Prefill、Decode 和 Mixed 是三个逻辑类别。物理图数量还取决于每个副本的请求行、分块位置、压缩 KV 写入次数、注意力实现和查表范围。一类可以对应多张物理图。一段连续的 Decode 历史在同一有效域内共用图，历史长度仍参与本次算子查价。跨星传输时长没有写入图。链路状态和竞争由当前网络帧的 ISLsim 决定。

普通跨星命中路径复用静态访存布局、物理 Kernel 调用和资源依赖，绑定当前操作数及动态状态。执行图仍按当前 Kernel 服务时间求解。单星的分数资源仲裁保留原生执行器。图归档适用于 colocated、SP1、vLLM 0.30、无主机启动轨迹、跨星放置和实时 ISLsim。只有同一 Case 内兼容的 CPU 调度器进程可共享库导入，调度队列和 KV 分配器彼此独立。

### 如何定位漏建

在 `measurement.kernel_tables` 或 `measurement.request_execution` 下查看这些计数。请求级 Worker 的键带 `kernelplan_` 前缀，多 Cell 计数为各 Cell 之和。没有产生的计数可能省略。

| 计数 | 含义 |
| --- | --- |
| `graphs_restored`、`graphs_prebuilt` | 从文件恢复的物理图数、启动阶段可用的物理图总数 |
| `startup_graph_hits` | 在回放之前已经有可用图的批次数 |
| `prefill_graph_hits`、`decode_graph_hits`、`mixed_graph_hits` | 对应类别的全部图命中，包含运行中补建的图 |
| `graph_shape_misses` | 有效输入缺少对应结构，可补充 `graph_grid` |
| `graph_bind_misses` | 结构存在，但当前历史、路由或算子坐标无法绑定 |
| `graph_ineligible` | 抢占、显式 KV 装卸、非长度输入等需要完整原生处理 |
| `graph_fallbacks` | 因以上原因回到完整构图的次数 |
| `archive_warmups_reused` | 完整恢复与本次启动输入匹配的归档，省去重复探测的次数，按 Cell 计 |
| `invariant_route_batches` | 单 Token 在完整专家集合上的两个查表坐标恒等于 Top‑K，省去不可见的专家编号抽样。涉及分片、DP 或流量矩阵时重新计算路由 |
| `graphs_compiled` | 回放时新编译成功的图数，近期图最多保留三种输入结构 |
| `graphs_unpriced`、`graphs_unsupported` | 缺少必要价格或当前结构无法编译 |
| `archive_mismatches` | 表中图的部署契约不符，已放弃这段归档 |

启动图命中率使用 `startup_graph_hits / 实际 Batch 总数`。应同时确认 `graph_fallbacks` 和 `offline_miss`。未知输入不能以另一批次的结果填补。若完整构图后仍缺少算子坐标，严格策略会报错。验证加速时分别比较旧版严格查表与新版的逐批时钟，再独立计算两者与无表 Detail 的差异。

## 哪些值来自表

| 对象 | 查表坐标 | 仍在运行时完成的工作 |
| --- | --- | --- |
| GEMM | M，固定 B、N、K、数据类型和算法 | 从当前分片取得矩阵形状 |
| Attention 和索引 | 新查询总长、已有上下文总长 | 原生前向仍选择算法和具体算子 |
| 向量与 KV | 元素数、行数或序列长度中的适用维度 | 原生前向仍生成对应规模 |
| MoE | 当前 Rank 的活跃专家数和本地分派行数 | 坐标不恒定或通信依赖专家编号时，按当前步计算原生路由 |
| 星内通信 | 参与卡数与协议固定后按字节数查表 | 依据物理放置识别是否跨星 |
| 星间通信 | 默认交给 ISLsim。可选按网络帧和通信操作精确查表 | 默认按实际发起时刻、路由和带宽竞争调度流 |

数据由无表的 Detail 创建，调用原生前向、访存绑定和算子预测。按算子物理特征聚合，不以端到端时延为输入。表项存储同一坐标的观测均值和范围。查表命中表示坐标命中，不保证原生每层的执行时间相同。特别是 MoE 未保留完整的每专家 Token 直方图，Attention 汇总了长度，存在近似误差。

一维使用分段线性插值。二维优先在矩形内插值。缺少矩形四角时，在能包围查询点的相邻采样列之间插值，所有权重均非负。查不到时，strict 会终止并打印第一个缺失算子的坐标。使用 detail 策略可仅对缺失的调用执行原生预测。两种策略都不在线扩表。补充采样时将缺失的调度加入 grid 并重新建表。

## 跨星算子也直接查表的对照实验

需要测出省去在线 ISL 算子估时后的开销时，给 Cell 额外指定一份独立通信表。

```json
{
  "kernel_table_file": "tables/glm-pp8.json.gz",
  "kernel_table_policy": "strict",
  "isolated_isl_table_file": "isl_tables/glm-pp8.json.gz"
}
```

独立通信表由 Detail 提供操作、参与设备、载荷和分区信息，再由 ISLsim 在指定网络帧内单独执行各操作。一个集合通信内部的并发流仍共享带宽。每次操作的时间按整数时钟刻度保存，要求算法、参与设备顺序、字节语义、载荷、分区和通信矩阵精确匹配。表不保存任务 ID。输入分发的跨星广播也用这张表。

这个选项假定不同操作彼此独立。推理通信之间、推理与网关或 KV 迁移之间不再竞争。网关与迁移仍走原有网络。需要这些竞争时省略 isolated_isl_table_file。只支持显式内嵌拓扑，配置或物理放置指纹不匹配会在加载时拒绝。时刻超出已采样范围、传输完成时间到达下一帧或操作形状缺失均会报错。默认实时路径没有这个时间限制。

可在配套包中运行 `isl_reference.py` 重建示例。它先用 Detail 的实际跨星操作构造输入，再用相同通信原语的采样字节数补充标量网格。分区及流量矩阵保留原值。每个输入单独发起一次，再同时发起两个相同操作，保留两种观测供核对。只有单独发起的时延用于独立通信表。若需要多个快照，可在同一网络指纹下追加按时间排列、互不重叠的 frames，不能把上一帧时延外推给下一帧。

## 运行约束和核对方法

- 目前接入 colocated、SP1 的原生前向。模型、硬件文件指纹、并行布局、调度器和相关长度上限必须与表匹配。更改硬件标定或预测代码后需要重新采样。
- 严格查表路径关闭整批时延复用。未命中物理图时仍可使用三个逻辑模板复用拓扑与顺序，完整生成当前批次的 KernelPlan 及访存绑定。
- 在 measurement.kernel_tables 中查看各 Cell 的策略和统计。请求级 Worker 的增量统计合并到 measurement.request_execution，键名前缀为 kernelplan_。offline_point 记录坐标命中，offline_linear 记录插值，offline_miss 记录缺失，offline_isl 记录交回通信层的跨星 Kernel。isolated_isl_hits 和 isolated_isl_misses 统计独立通信表，包括额外的输入分发广播。网关流量单独调度。
- 验证时用相同请求、种子、拓扑和 ISL 竞争域分别运行 `detail_mode` 和带表的 `fast_mode`。Detail 组省略所有表字段。先检查每批的请求集合和 Token 数，再按批计算相对 Detail 的时延绝对相对误差。仿真器的墙钟耗时与模拟出来的服务时延要分别报告。
