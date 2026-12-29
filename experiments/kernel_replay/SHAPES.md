# Prefill 和 Mixed 的在线模板

**复用三类代表层的节点、依赖和计算顺序，每批仍交给 dev 选动态 Kernel、tiling 和估时。** 限 GLM-5.3 FP8、H200、TP8、PP2/PP4、DP1 EP1。公开 fast_mode 和私有轨迹入口都启用。每个部署和工作池分别建模板，跨部署不共享。其他入口见 [PARALLEL.md](PARALLEL.md)。

## 一个具体例子

单请求且本批结束 Prefill，8192、5342、2048 个新 token 在三层样本中都有 546 个算子节点、944 条边，依赖摘要一致。

- 8192 和 2048 都有 690 次物理调用。QKV-A 的 GEMM tile 分别为 256×112×128 和 128×192×128。调用顺序相同也要重新选 tile。
- 5342 不能被 4 整除，FP8 缩放需要额外处理，调用增至 826 次。只按请求数选计划就会出错。

上述数据来自 probe_shapes.py。原始 dev 依据见 src/kernel/launch_config/nvidia_h200/fp8_quant_launch.py:46–62。三个长度的算子图都能复用，但物理调用数量和每个 Kernel 的参数受不同条件影响。

## 哪些条件决定复用

1. Layout.check_rows 先检查每个副本的请求数 ≤64、总新 token 数 T≤8192、每条历史加新增长度 ≤262144 和 KV 页池。非法输入报错。纯 Decode 单独走按宽度生成的计算计划。若前面全是单 token Decode，最后仅一条未完成的 Prefill 且 T=8192，优先走原有完整块路径。
2. 其余模板要求单 token Decode 排在前面，随后每条 Prefill 至少 2 个 token。合法但不满足时回到三层在线构建，如 Prefill 尾块仅 1 token。不能确认结构的异常会报错，不静默给价。
3. 模板键是总请求数 B、纯 Prefill 或 Mixed、T 的类别。T<32 时，纯 Prefill 至少需要 2B 个 token，B=1…15，Mixed 至少 B+1 个，B=2…30。T≥32 按能否整除 4 各分一类，每类有 64 个纯 Prefill 键和 63 个 Mixed 键。合计 298 个可达键。它是保守分组，未证明是最少的分组。并发 1 只存在纯 Prefill。
4. 每个键首次用 31、4096 或 4093 个合成 token 构建，计 shape_cold，此后计 shape。没有提前存 298 份真实执行计划。模板保留关键路径节点与展开顺序，不复用整批延时。

## 哪些条件必须逐批更新

- 相同 B 和 T 也可能有不同请求组成。例如 3 条 Decode 加 2 条长度 31 的 Prefill，与 1 条 Decode 加 4 条长度 16 的 Prefill，均为 B=5、T=65。多条 Prefill 先按 dev 的 vLLM 打包逻辑重排。逐行绑定查询数 q、历史 h、总长度 h+q、选中长度 min(h+q,2048)、阶段、索引分块、行选择与输出位置。分块是否结束影响路由和打包。依据见 src/serving/workload/runtime_inputs.py:4020 和 traced_operators.py:1938、2480，后者还检查查询长度是否一致、阈值和打包容量。这里的重映射容量 65 来自 traced_models.py:3113。
- 随 T 重绑矩阵行数、元素数、嵌入和 BMM/拼接/拷贝视图。调用 dev 的 _select_node_specs 重新选择。MoE 按当前步和 T 生成专家分布，调用 select_prepared_expert_source_launches。默认回放同批共享分布，验证用分段采样。按真实 PP 切分还原阶段首层元数据、接收节点和 78 层顺序。跨 Rank 通信交给网络模型。
- 代码入口见 [shape_projection.py](shape_projection.py)。验证范围、回放开销和对照口径见 [VALIDATION64.md](VALIDATION64.md)。
