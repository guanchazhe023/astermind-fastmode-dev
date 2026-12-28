# AsterMind Fast Mode 从 V1 到 V2

本文的 V1 是 W41 上的 GLM-5.3 OperatorPlan 逐批基线，V2 是本次独立加速实验。两者共用同一份模型表、请求、网络和 vLLM 源码。在同一入口比较 `base` 和 `span`。V1 仓库根目录的通用 Fast Mode 和正式实验仍按原方式运行。

**给协作者的摘要**　每个逻辑步依旧按最新 KV 长度估算计算、Host 和调度服务时间。通信条件不变时复用通信估时。连续 Decode 的调度决策确定时直接更新状态，直到可能改变决策的事件边界。新请求可在最后一个已开始的 Batch 内到达，不能越过下一次调度机会。

## 按 V1 文件名找代码

保留 V1 的 `prepare.py`、`runtime/`、`engine/astermind/engine/` 和 `reference/`。计算文件在 V1 的 `compute/fast_mode/` 下新增 `operator_plan/` 子包，同名文件可并排查看，无需替换原模块。下表以行为区分变化和沿用，Git 工作树只新增 `glm53-fast-v2/`。

| V1 对应位置 | 对齐后的代码 | 从逐批基线到加速版的变化 |
|---|---|---|
| runtime/replay.py | [replay.py](runtime/replay.py) | 接入六组开关，统一请求、时钟和输出。原型的 serial.py、operator_test.py 与 replay.py 合到这个入口 |
| fast_mode/executor.py | [executor.py](engine/astermind/engine/compute/fast_mode/operator_plan/executor.py) | Batch.estimate 每步重算，Batch.chain 按历史长度推进，并逐步检查 AdmissionFence |
| fast_mode/comm_reuse.py | [comm_reuse.py](engine/astermind/engine/compute/fast_mode/operator_plan/comm_reuse.py) | 从批内复用扩展到跨批，缓存按 Cell 隔离，只对纯 Decode 按新增 token 数和 logits 行数查找 |
| fast_mode/continuation.py | [continuation.py](engine/astermind/engine/compute/fast_mode/operator_plan/continuation.py) | 接入原有 fastrunner 的稳定调度和事件合并。沿用 V1 AdmissionFence，不改全局到达和准入逻辑 |
| fast_mode/predictor.py | [predictor.py](engine/astermind/engine/compute/fast_mode/operator_plan/predictor.py) 和 [plan.cc](engine/astermind/engine/compute/fast_mode/operator_plan/plan.cc) | 沿用五类典型层和逐步算子查表。相对截图原型，C++ 只保留通信的 Host 提交，通信服务时间在 Python 加一次。这项调整已同时用于本包的 base 和 span |
| fast_mode/comm_pricing.py | [comm_pricing.py](engine/astermind/engine/compute/fast_mode/operator_plan/comm_pricing.py) | 原 binding.py 中的星内 Ring 和星间 PP 求价。求价公式沿用原型 |
| comm/native_allocator.cc | [flow_replay.py](engine/astermind/engine/comm/flow_replay.py) 和 [flows.cc](engine/astermind/engine/comm/flows.cc) | 继续调用 V1 分配器，保留 Cell 内 ISL 与 Cell 外上下行流级竞争。原通用网络模块不动 |
| fast_mode/summary.py、token_bytes.py | [summary.py](engine/astermind/engine/compute/fast_mode/operator_plan/summary.py) 和 [token_bytes.py](engine/astermind/engine/compute/fast_mode/operator_plan/token_bytes.py) | 复用控制器进度、KV 最终状态摘要和 64-token 符号前缀处理 |
| prepare.py、runtime/start.sh | [prepare.py](prepare.py) 和 [start.sh](runtime/start.sh) | 替代原型的 compile.sh、wave.sh，移除工作站绝对路径，在新目录组装和编译 |
| 回放核验 | [verify.py](runtime/verify.py) | 各模式对照原逐批基准哈希，并互相核对逐批价格、请求时间和快速路径使用情况 |

## 评审时应区分的三个动作

1. **复用通信求解结果**。同一 Cell 固定两星、TP8×PP2，ISL 独占，无动态背景流。星间每波的 8 条并发流仍共享带宽。若改变放置、背景流或带宽，需要失效缓存并按新状态重新求解。Cell 外流不读这个缓存。
2. **跳过可推导的调度决策**。没有待接纳请求、抢占风险等，且各序列每步恰好生成一个 token 才可进入。页边界走单步，调用真实页分配器。到达、完成或资源不足可能改变决策时重新判断。模拟时钟仍包含拟合的调度服务时间。
3. **合并完成事件**。只在下一次到达比本步结束更晚且该 Cell 没有待接纳输入时，才能继续并入下一步。等时到达也会截断。逻辑步数保持不变。禁止跨步复用整批计算延时。

## 核验和边界

- [120 秒六组](reference/verified-120.json) 和 [1,800 秒两组](reference/verified-1800.json) 均与[归档基准](reference/expected.json)比对。检查对象包括逐批输入、计算与 Host、通信、调度估时、请求时间戳和最终状态摘要。该检查不等于硬件精度验证。
- 原始同窗无插桩中位轮为 324.52 → 40.07 µs/逻辑批。30 分钟对照为 291.76 → 44.86 µs/逻辑批。这里的检查模式会记录调用次数，时钟受机器和插桩影响，不能把历史值当作验收阈值。
- 适用范围为固定网络、离线已知到达、同步 vLLM、给定输出长度的两 Cell 回放。未接动态迁移、能源控制和实时外部输入。未验证全天运行。
