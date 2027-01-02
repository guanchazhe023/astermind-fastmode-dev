# 从 Detail 逐算子执行开始加速

新场景显式设置顶层 `compute_mode`。场景编辑器和配置架构提供以下两个入口。

| 入口 | 用途 | Cell 配置 |
|---|---|---|
| `detail_mode` | 参考仿真 | Uni³Sim dev Two-step，保留原生结构复用 |
| `fast_mode` | 加速仿真 | 同一 Two-step 后端加上 Fast 优化，符合条件的 GLM-5.3 自动使用增量 Decode |

旧整批时间复用、离线 Kernel 查表和单独的 KernelPlan、LUT 模式已从场景配置移除。带这些开关的旧配置会被拒绝。历史实验记录中的旧命令只适用于对应版本。会话状态见 [KV 目录与迁移](engine-kv-decode-table.md)。

## SysPrism Fast

`detail_mode` 与 `fast_mode` 共用 [Uni³Sim dev 5a4509d4](https://github.com/Popuffu/uni3sim-internal/tree/5a4509d4a615e45bf2a30e1884607a5614ed8cd3) 的 Two-step。每个 Cell 保留部署、调度器和 KV 状态，由上游在运行时分别检查算子图、物理 KernelPlan 和执行时间线是否可复用。命中时重绑动态参数并计算当前批次的预测，未命中时重建对应结构。Detail 使用完整的执行对象和普通事件队列。跨星通信交给 ISLsim。显式指定旧的 Roofline 配置仍走原有兼容路径。

`measurement.detail_backends[Cell ID]` 和 `measurement.fast_backends[Cell ID]` 分别记录当前后端的 `commit`、成功批数 `sysprism_batches`、整批兼容回退次数 `legacy_batches` 及原因 `reasons`。两种模式仅对缺少设备实现的普通显存 Gather 调用原 UniSim 公式，单独计入 `detail_gather_predictions`。该计数表示公式求值次数，复用可减少求值。对照精度前应检查两边的整批回退次数，并固定调度器、路由种子、带宽竞争范围和输入。

Fast 在原生复用之外扩展了 GLM 流水线的单步 Decode，支持符合条件的 FP8 和 EP 配置。增量 Decode 命中时各段共享当前批次的专家负载，跨星消息仍由 ISLsim 估时。安装后运行 `python -m astermind.common.build_native` 编译本地运行库。切换到 Fast 时省略场景和 Cell 上的 `detail_prediction_method`。

### 运行方式

- 每个 Cell 独立维护预测上下文。vLLM 负责调度、KV 管理和回写。GLM 普通流水线的纯 Decode 在每个请求调度一个 Token 且结构相符时复用记录，重新绑定当前 KV、Token 和专家路由。结构不匹配时重新构图。
- 在请求级 DP1 同部署路径上，星内批次直接使用 Uni³Sim 的设备时间线。跨星批次复用依赖和资源约束，重新读取当前 Kernel 时长及通信量，通过轻量事件队列逐步执行。ISLsim 使用当前链路状态分配带宽。批次级回放仍提供完整记录。
- Fast 默认使用 `fast_isl_scope="cell"` 的独立推理带宽域。与 Detail 做全局竞争对照时，使用 `fast_isl_scope="global"` 并固定相同的调度器、KV 配置、输出方式和输入。
- 非 H200 的 GLM-5.2 BF16 部署可显式选择 `fast_glm_dsa_score` 的设备兼容实现。该受限配置没有 SysPrism 计数。

### 历史模式切换验证（升级 Detail 之前）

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

Fast 省略 `detail_prediction_method`。对照组使用 `compute_mode="detail_mode"` 和 `detail_prediction_method="midlayer"`。Detail 仍支持逐算子 Roofline 预测。旧的 `midlayer` 和 `roofline` 输入在加载时归一到 Detail 和对应的预测方法。

比较入口时应保持同一模型、设备、并行、vLLM 版本、KV、路由和回传设置。旧场景的 vLLM 0.30 原生会话、离线拓扑与统计功能保留。原 Fast 专用的 `fast_roofline` 效率参数不再用于估时。显式的离线轨道帧仍按原帧语义传输。逐批返回选 `by_batch`，整请求返回选 `on_completion`。后者无法从一次收包得到流式 TPOT。

结果中的 `provenance.requested_compute_mode` 记录用户入口，`provenance.compute_mode` 记录实际执行模式，`provenance.compute_modes` 列出各 Cell 的预测方法。旧的整机性能数字只适用于历史版本。

## Fast 的复用范围

普通 Fast 在运行时判断能否复用。请求级、同一 Cell 内的 DP1 部署满足条件时，可复用结果转换布局，用依赖计数和就绪队列推进执行。跨星算子交给 ISLsim 处理。路由缓存保留当前网络帧中不变的路径和参数，动态带宽仍按当前状态处理。

GLM-5.3 在 H200 上的请求级 Fast 使用 Cell 内增量预测。当前支持同部署、DP1、SP1、关闭 EP、均匀带种子专家路由和 Two-step。首个符合条件的纯 Decode 先走完整模型，用这一批校验代表算子的预测和执行结构。后续同池、同并发、同放置的单 Token Decode 使用当前 KV 长度、TopK 和专家分布重算动态算子。保留 78 层的实际顺序、固定算子价格和首次元数据开销。跨星发送仍等待 ISLsim。Prefill、Mixed、KV 页变动、抢占恢复以及结构不适配时使用原有预测流程。

增量预测每批重新抽样一次，PP 各段共享首段专家负载，可能和 Detail 逐段抽样有偏差。C 采样器不可用时使用同一分布的 Python 实现。查看 `measurement.fast_backends[CellID].glm_decode` 的 `builds`、`hits`、`native_routes`、`python_routes` 和 `fallbacks` 可区分建模、命中、采样及校验失败。未进入候选范围的批次不计入 `fallbacks`。

## Detail 中一个 Batch 如何得到时间

1. vLLM 按到达请求和 KV 状态产生 ScheduleStep。Cell 通过 [DetailCompute.predict](../astermind/engine/compute/cell_compute.py) 将它展开为 KernelPlan。算子带有 rank、形状、内存访问、传输描述和依赖。
2. [DetailBridge](../astermind/engine/compute/detail_bridge.py) 调用 Uni³Sim 的 [execute_step](../astermind/engine/compute/uni3sim/src/serving/execution.py)，按实际部署转换每个 Kernel。若无跨星节点，保留设备执行时间线。若有跨星节点，保留依赖与资源约束，将相应通信节点的时长留给 ISLsim 求解。
3. 有跨星节点时，[RuntimeBatchExecutor](../astermind/engine/compute/batch_executor.py) 依照依赖和资源约束推进执行图。跨星节点在前驱完成后才提交给 Engine 的共享 ISLsim，完成回调解锁后继。该节点不再计入 Uni³Sim 的本地通信预测。跨星输入分发在设备图之前处理。WideEP 依本批专家路由生成流量矩阵。批次级执行器可接收 TimedPlan。
4. 无额外主机启动约束时，节点在最后一个前驱完成后就绪。A、B 无依赖，分别耗时 3 ns、7 ns，C 依赖两者且耗时 3 ns。若 A、B 使用不同资源，结束时间为 10 ns。若它们争用同一串行资源，结束时间为 13 ns。输入广播可能早于图开始，完整 Batch 时间应从调度开始算到最后节点结束。存在启动间隔和主机就绪时间时仍执行完整约束。

## 历史版本对照与验证范围

V1 技术报告第 10 页表 2 的每个勾表示至少一个可运行配置。硬件、模型、并行组合和具体预测方法要一起记录。当前实现沿用各组合原有的 Midlayer 或 Roofline 支持范围，保留 HBM 和执行后端的校验。

以下历史实验的 Midlayer 基准是本机独立 Uni³Sim `ec4c797f3009f918b21df66555118e39430b8e46`。源版本和 V1 适配文件清单见 [snapshot](../astermind/engine/compute/upstream/.orbitserve_snapshot.json)。更新已有 Linux 部署时需在仓库根目录运行 `python -m astermind.common.build_native`，以重新编译接口已变化的 LRU 访存库。

下表为 H200 同星设备执行图的仿真时长，单位为毫秒，不含请求传输。Qwen3-8B 使用 TP2、PP2、TP2×PP2，Qwen3-30B-A3B 使用 TP2×EP2。每组测试一次 2 Token Prefill 和一次已有 2 Token 的单步 Decode。MoE 对照固定路由种子 42、步骤标识和输入。

| 部署 | 迁移前 Detail 的 Prefill / Decode | 旧版 Detail 与独立 Uni³Sim 的 Prefill / Decode |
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
