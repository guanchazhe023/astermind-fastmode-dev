# 从 Detail 逐算子执行开始加速

新场景显式设置顶层 `compute_mode`。场景编辑器和配置架构提供以下两个入口。

| 入口 | 用途 | Cell 配置 |
|---|---|---|
| `detail_mode` | 用原版 UniSim 生成对照结果 | 省略 Kernel 表，默认使用 Midlayer 预测 |
| `fast_mode` | 加速回放 | 默认使用 SysPrism dev Two-step，显式配置 `kernel_table_file` 时沿用离线表 |

带表 Fast 的配置与覆盖检查见[离线建表指南](offline-kernel-tables.md)。调度和连续 Decode 的条件见[实现说明](fast-runtime-plan.md)和[验证记录](fast-decode-validation.md)。主程序维护的会话信息见[KV 目录与迁移](engine-kv-decode-table.md)。

## SysPrism Fast

`compute_mode="detail_mode"` 直接使用仓库中原有的 UniSim（`compute/upstream`），不创建 SysPrism 上下文。旧的 `midlayer` 和未填模式也保持参考路径。

`compute_mode="fast_mode"` 默认接入 [SysPrism dev 8f3e0dc](https://github.com/Popuffu/midlayer_hw_model/tree/8f3e0dcb44fe2b7f92a9d9f563b84b6c2242a30a)，以 Two-step 预测。安装后运行 `python -m astermind.common.build_native` 编译本地运行库。切换到 Fast 时省略场景和 Cell 上的 `detail_prediction_method`。

### 运行方式

- 每个 Cell 独立维护预测上下文。vLLM 负责调度、KV 管理和回写。GLM 普通流水线的纯 Decode 在每个请求调度一个 Token 且结构相符时复用记录，重新绑定当前 KV、Token 和专家路由。结构不匹配时重新构图。
- 在请求级 DP1 同部署路径上，星内批次直接使用 SysPrism 的设备时间线。跨星批次复用依赖和资源约束，重新读取当前 Kernel 时长及通信量，通过轻量事件队列逐步执行。ISLsim 使用当前链路状态分配带宽。批次级回放仍提供完整记录。
- Fast 默认使用 `fast_isl_scope="cell"` 的独立推理带宽域。与迁移前的 Detail 做全局竞争对照时，使用 `fast_isl_scope="global"` 并固定相同的调度器、KV 配置、输出方式和输入。
- 新版缺少设备实现或不支持某批输入时，该批交给 UniSim 处理，不自动切换到 Roofline。两边都不支持时仍会报错。结果的 `measurement.fast_backends[Cell ID]` 包含 `commit`、`sysprism_batches`、`legacy_batches` 和 `reasons`。这些是预测批数，完成请求数需从请求结果读取。
- 为兼容已有实验，显式指定 `kernel_table_file`、`fast_roofline` 或 `fast_glm_dsa_score` 的 Cell 继续使用原专用路径。场景启用旧的 `fast_decode_reuse_window`、`fast_decode_table`、`fast_prefill_reuse`、`fast_approximate_decode` 或 `fast_approximate_prefill` 时保留旧 Fast 执行逻辑。这些路径不会产生新版后端计数。

### 模式切换验证

使用 H200、vLLM 0.30、单 Cell 请求级时间线，每组运行 10 批。比较逐批完成时刻、跨星发送顺序和参数、请求结果与完成记录。Detail 对照接入前的 `e676ab7`。Fast 对照迁移前包含 GLM 流水线复用和轻量队列的本地 dev 版本。

| 配置 | Detail 对照 | Fast 对照 | SysPrism / UniSim 回退 |
|---|---|---|---|
| GLM-5.3，4 星 TP2 × PP4，输入 39，输出 10 | 一致 | 一致 | 9 / 1，首批 Gather 缺少设备实现 |
| Qwen3-8B，2 星 TP2 × PP2，输入 21、22，输出 10、7 | 一致 | 一致 | 10 / 0 |

两种 Fast 带宽域在上述短测里得到相同结果。存在其他竞争流时，两种带宽域可能产生不同的时间线。

## 单进程运行

所有原生 Cell 在 Engine 所在的 Python 进程中运行。配置可省略 `cell_execution`，或写为 `"in_process"`。旧配置中的 `"multiprocess"` 需要移除。Cell 的进程布局与请求级、批次级时间线独立。DP 副本及 PD 两个池仍保留各自的原生调度器、KV 页池和执行状态。各 Cell 在仿真时间中可重叠，实际 CPU 在同一个解释器中依次推进它们。

- 在匹配的 Linux CPU SDK 解释器中运行。vLLM 0.30 要求当前 Python 对应 `ORBITServe_VLLM030_PYTHON`，另需配置 `ORBITServe_VLLM030_SOURCE`。同一个解释器内只能加载一种 vLLM 版本。一个 Case 可使用不同模型、硬件和并行方式。
- 每个解释器同时运行一个原生 Simulation，使用 `with Simulation(cfg) as sim:` 或在退出时调用 `sim.close()`。结束后恢复设备保护和环境，清理临时文件。跨 Case 冷启动计时应新建解释器。
- 保留旧构造参数 `cell_init_workers`、`preinspect_model` 和 `share_cpu_imports` 以兼容既有脚本，传入它们也不会派生调度进程。命令行已移除相关进程开关。
- 检查 `cells[*].scheduler_runtime.worker_pid` 或多副本的 `replicas[*].worker_pid`，应等于 Engine 的 PID。启动源码核验可能短暂执行 Git 等工具，单独的离线物理数据生成工具仍可设置自己的并行度。

## Fast 请求级保守推进

多 Cell 的 `fast_mode` 在 `fast_isl_scope="cell"` 下默认启用 `fast_cell_lookahead`。设为 `false` 可恢复原有分轮推进。同一轮按固定顺序依次调用各 Cell。Detail、Batch 时间线、单 Cell、全局推理链路竞争及不支持独立执行的配置沿用原有逻辑。

1. Engine 仍按仿真时间、优先级、入队顺序处理事件。已选中目标但还在等待输入、父请求或指定 KV 迁移的请求会阻止目标 Cell 提前推进。未选 Cell 的后续请求以公共事件堆的最近时间为保守上界。若选择重试绕过该事件堆，本次运行后续停用提前推进。
2. 已经有批次运行的 Cell 返回当前结果后，可在本地继续执行到第一次批次切换或更早的边界。相同时间戳的本地回调保持原来的顺序。遇到外部输入、拓扑有效期或截止时间的边界时停在该时刻之前。每段最多记录 8192 个不同的本地时刻，单个 Cell 最多持有一段。
3. 其他 Cell 提前产生了全局事件时，Engine 仍按原有顺序索取结果。若只允许推进部分本地时刻，Cell 仅返回该范围内的通信计数和之前可见的状态。批次结束、组批、KV 变化和请求结果随对应时刻一起发布。不会把将来的 KV 命中或淘汰用于当前调度。
4. 请求先到时在 Engine 等待必要的 KV 和父请求，在此期间不进入目标 vLLM。迁移先完成时由 Engine 登记可用前缀，等到准入再随请求交给 Cell。Cell 内已有页仍由 vLLM 确定实际命中。没有增加逐 Token 同步或复制全量 KV 页的操作。

在 `measurement.request_execution` 中查看 `lookahead_prefixes` 和 `lookahead_batches`。前者记录已消费的提前推进段数，后者记录其中完成的批次数。是否有机会提前算取决于请求与网络事件的边界，两个计数仅用于性能诊断。它们不表示命中批次时延缓存，也不保证固定的并行倍数。

## 当前契约

Fast 省略 `detail_prediction_method`。对照组使用 `compute_mode="detail_mode"` 和 `detail_prediction_method="midlayer"`。Detail 仍支持逐算子 Roofline 预测。加载旧配置时保留原有模式及缺省行为，避免改变已记录的实验。

比较入口时应保持同一模型、设备、并行、vLLM 版本、KV、路由和回传设置。旧场景的 vLLM 0.30 原生会话、离线拓扑与统计功能保留。原 Fast 专用的 `fast_roofline` 效率参数不再用于估时。显式的离线轨道帧仍按原帧语义传输。逐批返回选 `by_batch`，整请求返回选 `on_completion`。后者无法从一次收包得到流式 TPOT。

结果中的 `provenance.requested_compute_mode` 记录用户入口，`provenance.compute_mode` 记录实际执行模式，`provenance.compute_modes` 列出各 Cell 的预测方法。旧的整机性能数字只适用于历史版本。

## Fast 离线 Kernel 表

离线以 Detail 的原生 Kernel 预测生成部署专用时延表，按输入展开具体计划，编译执行图。在线使用 `kernel_table_policy="family"` 时，命中后直接绑定本批的 KV 历史、专家负载和通信参数，跳过完整算子图构建。未命中执行图可回退到原生构图，未覆盖的 Kernel 可以补算。默认的 `strict` 策略遇到缺失的 Kernel 价格会报错。

三个阶段模板保存 Prefill、Decode 和 Mixed 各自的依赖拓扑及顺序。执行图额外编码物理资源约束和时延槽位，同一阶段可以有多种结构。结构命中仍需结合本批输入确定时延。适用的请求级场景可以设置 `fast_stable_decode=true` 和 `fast_decode_burst=true` 复用稳定的调度状态。

## 无表 Fast 请求级算子执行

每个 Cell 逐批运行原生调度和 KV 管理。每个 Decode 步都要组批和回写。合并输出通知不会跳过中间批次。默认逐批估时，规则如下。

1. [算子耗时复用](../astermind/engine/compute/fast_mode/programs.py)仅在同一 Cell 内生效。稠密模型要求工作池、阶段、各请求新增长度和已计算长度、显式输入等一致。KV 长度增加一个 Token 也会使原来的耗时向量失效。MoE 在需要重新预测的批次中按当前输入生成专家负载。
2. [代表层与执行图](../astermind/engine/compute/fast_mode/phase_plans.py)可跨输入形状复用结构。当前批次重新生成代表层的算子输入，验证设备依赖和传输边界，调用原生预测器。结构不匹配时重新展开。每个逻辑层仍参与执行时间计算。
3. [Kernel 预测](../astermind/engine/compute/fast_mode/plans.py)使用当前硬件的 Midlayer 预测器。保留等价算子的结果复用，不对相邻长度插值。跨星节点只保存传输描述，使用当前链路状态计算时延。

旧配置仍可包含 `fast_approximate_decode` 和 `fast_approximate_prefill`。离线模式仍按原配置选择多副本结构复用、独立链路调度和统计选项。这两个字段无法开启算子近似或连续 Decode 折叠。

### Fast 的 MoE 专家负载

Fast 的均匀、无放回 Top-K 路由默认采用 [分组计数](../astermind/engine/compute/upstream/src/serving/workload/runtime_inputs.py)。一次构图中，相同路由策略和路由组共用一份专家计数，每一层仍然保留各自的调用标识和路由记录。缓存随本次构图结束而释放。不同模型、卡型和流水线段数共用这个入口。

- 设当前有 N 个 Token、E 个专家。若 `2*N < E`，保留原来的逐 Token 抽样，避免小批次遍历所有专家。否则，对还需要选择 r 个专家的 n 个 Token，在剩余 m 个专家中用 `Binomial(n, r/m)` 抽出分给当前专家的数量。从小到大更新 r，每个 Token 最多选同一专家一次。K 超过专家总数一半时等价地抽取被排除的专家。
- 这种方法保持均匀无放回模型下专家负载的联合分布，计数总和恒为 `N*K`。策略标识为 `uniform_topk_adaptive_pcg64_binomial_counts_v1`。分组采样的随机流由策略和路由组确定。同一配置可复现，和过去逐 Token 算法的同种子样本可能不同。逐批精度需按部署验证。
- Direct WideEP 需要具体 Token 的目的地来构造通信矩阵，继续采用原来的逐 Token 路由。Detail、非均匀分布、外部专家频率和路由回放也沿用原算法。

`measurement.request_execution` 中的 `fast_program_hits` 包含模板重新估时和等价耗时复用。`fast_phase_representative_hits` 单独统计代表层命中。

### Fast 整批复用的星间网络条件

在已启用整批复用的 Cell 私有 ISL 模式下，场景顶层的 `fast_isl_latency_tolerance` 默认为 `0.01`，允许设置为 0 到 0.01 的比例。设置为 `0` 恢复原有严格比较。此选项本身不启用整批复用，也不修改 Detail、路由或实际 ISL 求解。

- 每条记录以实际估时成功时的各有向星间链路传播时延为基准。每一条都要满足 `abs(当前值 - 基准值) ≤ 基准值 × 容差`。命中不更新基准，零时延仍需精确匹配。同一条记录每个网络版本只需成功核对一次。
- Cell 投影内的路由、链路方向、有效带宽、共享资源、节点、星内链路和可用性仍须一致。允许微小时延变化时，比较会排除 ISLsim 派生的接收功率、信噪比、路径损耗、未限速及信道速率报告和重复的时延报告。实际可用带宽仍单独严格比较，未知属性仍参与判定。
- 网络有活动流时不复用。跨版本命中需要在旧批时长之外预留相同比例的时间余量，达到或跨过网络有效期或仿真截止点就重新求解。重算期间发生网络版本变化也不写表。传播时延容差不代表整个 Batch 的误差上界。
- `fast_decode_reuse_latency_hits`、`fast_prefill_reuse_latency_hits` 和 `fast_mixed_reuse_latency_hits` 记录使用跨时延版本记录的成功命中次数，属于整批命中的子集。同一记录可能多次命中，不能把该计数当成相对旧版减少的预测次数。

### 可选的 Decode 整批时延复用

在 Fast 请求级仿真场景的顶层设置 `"fast_decode_table": true` 可以启用[时延复用](../astermind/engine/compute/fast_mode/batch_reuse.py)。省略该选项且 `fast_decode_reuse_window` 大于 1 时也启用在线表。每个 Cell 最多保存 1024 条记录，允许不同请求按并发和 KV 长度桶分布复用，MoE 要求并发数相同且 KV 桶宽最多 256。每批仍调用 vLLM，独立处理 KV、Token、完成事件和请求回传。

- 仅用于 DP1、未启用 EP 的原生 Cell 请求级时间线。要求工作池、KV 布局和输入来源一致。发生抢占、重算、加载或迁出 KV 时重新估时。普通页分配和释放仍由 vLLM 执行。
- 跨星批次必须在同一 Cell 私有网络帧内通过空闲链路求解，命中时网络仍须空闲，预计完成时间必须早于帧结束与仿真截止时间。复用范围包含输入分发和批内通信。共享全网竞争模式不允许开启。
- 显式设置 `"fast_decode_table": false` 且窗口大于 1 时使用旧连续窗口，要求请求顺序相同，每行 KV 恰好递增 1。初始窗口取 32 与配置上限中的较小值。窗口到期后完整运行一次 Fast 估时。相邻实估时延相对新值变化不超过 0.5% 时窗口翻倍，最多 128。变化在 0.5% 至 2% 之间时减半，超过 2% 时下一批也重新估时。窗口内的跳变无法提前检测，特别是专家路由和内核算法切换。该方法为近似估计，需分别用各配置的 Detail 结果检验精度。
- `fast_decode_reuse_hits` 统计直接沿用时延的批次，`fast_decode_reuse_predictions` 统计候选中重新估时的批次，`fast_decode_reuse_checks` 统计到期复测，`fast_decode_reuse_resets` 统计超过 2% 的复测。逻辑 ISL 算子数包括复用批次，实际求解数不包括它们。

### 可选的 Prefill 和 Mixed 整批时延复用

顶层设置 `"fast_prefill_reuse": true` 可单独启用，默认关闭。与纯 Decode 共用 DP1、无 EP、Cell 私有网络和完成时间边界检查。每个 Cell 最多保留 64 种输入组合，只保存成功完成的时延和通信计数。每种组合最多连续命中 31 次，随后重新估时。

- 仅用于长度仿真。各行的顺序、阶段、工作池、KV 布局、前缀命中量和输出标记均须相同。单 Token Prefill 回退到原流程。不同 Cell 不共享时延。
- Prefill 行的新增 Token 数与已有 KV 数各自分组。小于 256 或恰好为 128 倍数时逐值匹配，其余长度取最高 8 个有效二进制位，组宽最多 128。每组内最大长度差小于组内最小值的 1/128。零 KV 和已有 KV 分开，连续两个 4096 Token 分块不会因新增量相同而直接命中。
- Mixed 中每个 Decode 行的 KV 差不得超过 `max(32, min(当前KV, 实估KV) // 128)`。同一组 Prefill 可保留多组 Decode 上下文，合计仍受每 Cell 64 条上限约束。命中时保留实估输入，避免多次命中后逐步偏离原输入。
- 出现显式输入、重算、抢占、投机解码、KV 迁移或驱逐时重新预测。HBM 本地命中和缺失仍由 vLLM 逐批记账。输入长度差不能保证时延误差上限，尤其要验证算法切换、分块边界和专家路由变化。
- 在 `fast_prefill_reuse_hits` 和 `fast_mixed_reuse_hits` 分别查看命中数。命中时不重算专家路由或批内通信，只沿用历史时延。未启用 EP 的 MoE 仍可能有路由差异，使用前应按当前部署与 Detail 逐批对照。

### Fast 跨星执行与带宽竞争

[Cell](../astermind/engine/compute/fast_mode/relay.py) 将本地前驱、设备串行约束和尾部计算转为跨星算子之间的时间依赖。同一时刻可能竞争的分支保留独立释放和完成事件。

请求模式启用共享带宽时，`fast_isl_scope` 决定星间链路竞争的范围。

- `"cell"` 是默认值。主进程统一处理请求上传、结果回传和 KV 迁移的带宽竞争。各 Cell 在本地处理推理中的跨星 P2P 和集合通信，分别维护带宽占用。
- `"global"` 让推理通信和请求转发共用全局链路分配器。配置 KV 迁移时须使用 `"cell"`。

- [空闲窗口](../astermind/engine/compute/fast_mode/idle_windows.py) 只记录由共享分配器实际处理、期间没有外部事件介入的通信算子。记录包含算子内部各条流的分配过程，限定在当前路由和网络帧。其他流在用、帧变化、后续事件可能干扰时，交回实时分配器。
- [顺序执行](../astermind/engine/compute/fast_mode/ordered_waves.py) 要求相邻跨星算子之间存在依赖。每次重新计算各算子的开始和结束时刻，检查其他前驱与本地尾部。事件记录按需展开，保留原来的任务标识和时序。
- [连续执行](../astermind/engine/compute/fast_mode/grants.py) 只适用于 `first_then_rest` 或 `on_completion`，且当前仅有一个可推进的 Cell。Engine 限定下一外部事件、网络帧结束和仿真终点中最早的时刻。Cell 最多连续执行 128 次已验证的通信图，遇到首 token、请求完成、新计划或无法严格早于边界结束时停止。Engine 复算时间并核对网络状态。逐批回传仍走逐次交互。

通过 `measurement.request_execution` 中的 `worker_calls` 查看主循环调用本地 Cell 的次数，`isl_operations` 和 `isolated_isl_operations` 分别统计跨星算子总量和空闲窗口内加速的算子数，`granted_isl_programs` 统计连续执行的图数。算子数与图数不能相加。可运行 `python -m unittest tests.unit.runtime.test_fast_relay` 检查依赖、带宽竞争和边界。

### 单次冷启动

Engine 在一次初始化内准备 vLLM 类元数据和硬件描述。对 vLLM 0.30，能完整监测源码树时，同一 SDK 在启动时复用校验结果，并在开始回放前重新校验。监测覆盖链接和目标文件。无法监测时保留完整校验。

相同内容的离线表经过部署校验后共用只读价格曲线。相同配置、相同 Rank 分组、相同布局与时间线的 Cell 还可以共用静态算子图、KernelPlan 骨架和执行依赖。归档未包含的启动图也可以在第一份构建完成后复用。含本地可变计划、额外输入网格或独立时延表时按各自的约束处理。每个 Cell 持有独立的页表、最近命中记录、统计计数及实时竞争信息。查看 `shared_graph_loads` 可得从其他本地 Cell 复用的静态图数量，`startup_graph_hits` 是运行中实际命中次数。

### 未命中时的执行流程

1. 每个 Cell 从首次出现的批次建立[算子模板](../astermind/engine/compute/fast_mode/lowering.py)。按槽位查找上一批的静态参数，必须同时匹配原生算子描述和硬件。每批重新绑定请求、依赖、KV 和访存。槽位未命中时调用原生构建逻辑。
2. [FastPlans](../astermind/engine/compute/fast_mode/plans.py) 保存最近四种执行结构。每批对同组未绑定访存的算子重新检查等价性，按原生预测器的等价条件复用本批的值。FA3 和绑定访存的算子按当前输入走原生预测。保留 Uni³Sim 自带的预测复用机制，不保存 Batch 时间。
3. 模板保存重复块、回边、资源串行边和依赖顺序。同星独占资源按原有次序计算前驱结束时间的最大值，再加当前算子时间。请求模式下的 Cell 只发布整批完成事件。跨星图仍在前驱完成时逐次释放 ISL 操作，实时读取网络状态。带主机时序、特殊 FP8 分阶段算子、显式流量矩阵等情形保留原生执行，需共享带宽日历时保留原生时间线。

请求模式下可查看 `measurement.request_execution` 的 `fast_plan_builds`、`fast_plan_hits`、`fast_grouped_calls`、`fast_compact_plans`、`fast_isl_plans` 和 `fast_fallbacks`。未发生的计数可省略。模板仅随本次仿真的 Cell 存活。用 `python -m unittest tests.unit.runtime.test_fast_compiled` 逐项核对原生预测和依赖。

### Fast 校准内存

Fast 请求级路径的校准只保留有限数量的未绑定算子描述和按算子记录的标量服务时间。带访存绑定的算子在校准时直接使用原生预测公式，避免在预测完成后把完整访存树作为查找键保存。Detail 与 Fast 的原生回退保留原有预测逻辑。

本机 WSL 实验使用 128 Cell 单星 TP2、Qwen3-8B、H200 和 ShareChat 工作日 1× 前 600 秒。724 条请求全部完成，实际使用 18 个 Cell。653,640 批中有 812 批需要校准，回放 224.01 秒，含初始化和收尾 258.16 秒，分别为 0.343 和 0.395 ms/批。进程树峰值 PSS 为 5.57 GiB。校准内存改动前后的请求与 QoS 文件逐字节相同。此吞吐量只对应当前负载，包含大量实时星间传输或频繁出现未见过的形状时应单独测量。

### Fast 精度与速度复查

- `python -m tests.scripts.check_operator_programs` 对比独立 Midlayer 与 Fast，增加 `--project` 可检查未见过的预填充长度和对齐边界。用 `--model`、`--hardware`、`--tp`、`--pp`、`--ep` 切换配置。报告分开列出校准时间、目标时间及是否复用。样本误差按单批服务时间计算，检查平均绝对相对误差不超过 2%、最大单批误差不超过 5%。历史计时不适用于本次回退后的版本。
- 速度按回放墙钟时间除以实际执行批次数计算。另报含初始化的总墙钟时间。多 Cell 同时运行时，全局墙钟均值反映吞吐量，不能当作单个 Cell 的单批执行耗时。复测时保留原始请求时间、通信配置和回传方式。

## Detail 中一个 Batch 如何得到时间

1. vLLM 按到达请求和 KV 状态产生 ScheduleStep。Cell 通过 [DetailCompute.predict](../astermind/engine/compute/cell_compute.py) 将它展开为 KernelPlan。算子带有 rank、形状、内存访问、传输描述和依赖。
2. [predict_device_plan](../astermind/engine/compute/cell_compute.py) 根据每个通信节点的参与 rank 和实际卫星位置确定是否跨星。计算、访存和同星通信均走 Uni³Sim 的 [predict_kernel_plan](../astermind/engine/compute/upstream/src/serving/kernel_lowering/kernel_predict.py)。如果没有跨星节点，直接使用 Uni³Sim 的 build_execution_timeline 确定各次执行的时间区间及整张图的时长。
3. 有跨星节点时，[RuntimeBatchExecutor](../astermind/engine/compute/batch_executor.py) 依照依赖和资源约束推进执行图。跨星节点在前驱完成后才提交给 Engine 的共享 ISLsim，完成回调解锁后继。该节点不再计入 Uni³Sim 的本地通信预测。跨星输入分发在设备图之前处理。WideEP 依本批专家路由生成流量矩阵。批次级执行器可接收 TimedPlan。
4. 无额外主机启动约束时，节点在最后一个前驱完成后就绪。A、B 无依赖，分别耗时 3 ns、7 ns，C 依赖两者且耗时 3 ns。若 A、B 使用不同资源，结束时间为 10 ns。若它们争用同一串行资源，结束时间为 13 ns。输入广播可能早于图开始，完整 Batch 时间应从调度开始算到最后节点结束。存在启动间隔和主机就绪时间时仍执行完整约束。

## 版本对照与验证范围

V1 技术报告第 10 页表 2 的每个勾表示至少一个可运行配置。硬件、模型、并行组合和具体预测方法要一起记录。当前实现沿用各组合原有的 Midlayer 或 Roofline 支持范围，保留 HBM 和执行后端的校验。

Detail 的 Midlayer 基准是本机独立 Uni³Sim `ec4c797f3009f918b21df66555118e39430b8e46`。源版本和 V1 适配文件清单见 [snapshot](../astermind/engine/compute/upstream/.orbitserve_snapshot.json)。更新已有 Linux 部署时需在仓库根目录运行 `python -m astermind.common.build_native`，以重新编译接口已变化的 LRU 访存库。

下表为 H200 同星设备执行图的仿真时长，单位为毫秒，不含请求传输。Qwen3-8B 使用 TP2、PP2、TP2×PP2，Qwen3-30B-A3B 使用 TP2×EP2。每组测试一次 2 Token Prefill 和一次已有 2 Token 的单步 Decode。MoE 对照固定路由种子 42、步骤标识和输入。

| 部署 | 迁移前 Detail 的 Prefill / Decode | 当前 Detail 与独立 Uni³Sim 的 Prefill / Decode |
|---|---:|---:|
| TP2 | 2.197819 / 2.195235 | 2.281062 / 2.275609 |
| PP2 | 3.632506 / 3.629110 | 3.716702 / 3.710438 |
| TP2×PP2 | 2.198817 / 2.196175 | 2.282334 / 2.276823 |
| TP2×EP2 | 1.757659 / 1.457983 | 2.459652 / 2.094414 |

两个进程各自构图后，7,816 个 Kernel 的预测总时间（包含 508 个通信节点）和 8 个 DAG 时长逐项相等。迁移前的差异集中在 FlashAttention、FA3 元数据准备和 Fused MoE。H200 FA3 GQA 路径保留提交、初始 Q/K 就绪、初始 Metadata、参数读取和 KV 满空通知的原生处理。各项可能重叠，不能手工相加。其他硬件和算子按各自的原生预测器处理。

用 `python -m unittest tests.unit.runtime.test_detail_uni3sim` 检查同星时长、FA3 分项和 TP 同星、PP 跨星的分界。`tests/scripts/run_supported_compute.py` 检查支持矩阵和通信绑定。矩阵可运行性不代表所有组合均与独立版逐项对照过。

## 优化顺序（统一分发前的历史基线）

下表来自 Qwen3-8B、H200 TP2、512 输入和 32 输出的单 Cell 实测。占比以 16.844 秒回放为分母。表中范围存在包含关系，不应累加为预期收益。

| 顺序 | 处理对象 | 当前耗时 | 做法与边界 |
|---|---|---:|---|
| 1 | 算子预测外围 | 4.736 秒，约 28.1% | 先拆出输入绑定、规范化、分组和查找的互斥计时。将固定硬件、dtype、布局和算子属性放在初始化阶段。每批仍计算变化的访存描述和形状。 |
| 2 | KernelPlan 生成 | 4.107 秒，约 24.4% | 统计已有模板命中与失效原因。按模型、硬件、并行布局及执行路径复用不变的节点和依赖。混合批、分块预填充、动态专家路由和动态控制流必须重新绑定，结构不匹配就完整构图。 |
| 3 | 依赖解析与计划组织 | 1.494 秒，约 8.9% | 在结构一致时复用前驱、后继、资源编号和重复层展开顺序。只为本批创建可变计数和时间。保留同一 tick 的优先级与插入顺序。 |
| 4 | 通信计划准备 | 1.192 秒，约 7.1% | 只提前解析稳定的参与 rank、设备映射和通信类型。每批更新字节数、专家流量矩阵。路径变化、可用带宽与竞争均在释放时处理。 |

设备预测入口合计 8.953 秒，其中底层通用预测函数约 4.216 秒。先处理外围和构图，避免改变 GEMM、Attention、KV 及向量计算的预测公式。不启用旧 Fast 的 Batch 结果缓存。

## 已执行的第一项小改动

对未配置主机启动时序的运行，图内所有节点共享相同的主机就绪时刻，且启动间隔为零。复用这两个字段，并在最后一个前驱完成时直接按当前 tick 入队，省去逐节点构造零时间和重新遍历前驱。保留原始逐算子记录及调度事件。

在同一个 Qwen3-8B TP2 Decode 批次上，固定预测结果，交替执行新旧图调度各 16 次，前两次预热，计时区间关闭自动循环垃圾回收。1,026 个逻辑节点的完整记录一致。图执行线程 CPU 中位数从 10.961 ms 到 7.092 ms，降低约 35.3%。计时不含 vLLM、KernelPlan 生成和设备预测。独立整段运行中该项墙钟耗时波动明显，不能据此推断回放加速比例。

## 精确执行阶段的历史验收条件

- 在仓库根目录运行 `python -m unittest discover -s tests/unit/runtime -p "test_fast*.py"` 检查 Fast 的调度、KV、通信和执行图。运行 `python -m unittest tests.unit.runtime.test_cell_startup` 检查 Cell 启动。
- 保留同一时间粒度下的批次构成、逐算子预测值、执行顺序、起止整数 tick 和通信事件。请求级测试核对选址、首 token、计算完成、输出到达、TTFT、TPOT、E2E。允许改变墙钟耗时，仿真时刻必须精确相同。
- 当前核验包含 Qwen3-4B、Qwen3-8B，单星 TP2 和双星 PP2。之后每项优化需扩展到多模型、异构硬件、EP、混合批次、不同长度及链路竞争。未验证的动态结构保留完整 Detail 路径。
