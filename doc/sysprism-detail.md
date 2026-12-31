# AsterMind 的 Detail 和 Fast 计算后端

`detail_mode` 与 `fast_mode` 共用 [Uni³Sim dev 5a4509d4](https://github.com/Popuffu/uni3sim-internal/tree/5a4509d4a615e45bf2a30e1884607a5614ed8cd3) 的 Two-step。每个 Cell 保留部署、调度器和 KV 状态，由上游在运行时分别检查算子图、物理 KernelPlan 和执行时间线是否可复用。命中时重绑动态参数并计算当前批次的预测，未命中时重建对应结构。Detail 使用完整的执行对象和普通事件队列。跨星通信交给 ISLsim。显式指定旧的 Roofline 配置仍走原有兼容路径。

`measurement.detail_backends[Cell ID]` 和 `measurement.fast_backends[Cell ID]` 分别记录当前后端的 `commit`、成功批数 `sysprism_batches`、整批兼容回退次数 `legacy_batches` 及原因 `reasons`。两种模式仅对缺少设备实现的普通显存 Gather 调用原 UniSim 公式，单独计入 `detail_gather_predictions`。该计数表示公式求值次数，复用可减少求值。对照精度前应检查两边的整批回退次数，并固定调度器、路由种子、带宽竞争范围和输入。

Fast 在原生复用之外扩展了 GLM-5.3 在 H200 上的非 EP 单步 Decode。命中时按每个 PP 阶段的 TP 组重算当前批次的专家负载，同时更新 KV、时间与[能耗](satellite-energy.md)，跨星消息仍由 ISLsim 估时。安装后运行 `python -m astermind.common.build_native` 编译本地运行库。切换到 Fast 时省略场景和 Cell 上的 `detail_prediction_method`。

## 运行方式

- 每个 Cell 独立维护预测上下文。vLLM 负责调度、KV 管理和回写。GLM 普通流水线的纯 Decode 在每个请求调度一个 Token 且结构相符时复用记录，重新绑定当前 KV、Token 和专家路由。结构不匹配时重新构图。
- 在请求级 DP1 同部署路径上，星内批次直接使用 Uni³Sim 的设备时间线。跨星批次复用依赖和资源约束，重新读取当前 Kernel 时长及通信量，通过轻量事件队列逐步执行。ISLsim 使用当前链路状态分配带宽。批次级回放仍提供完整记录。
- Fast 默认使用 `fast_isl_scope="cell"` 的独立推理带宽域。与 Detail 做全局竞争对照时，使用 `fast_isl_scope="global"` 并固定相同的调度器、KV 配置、输出方式和输入。

## 统一到 5a4509d4 的短测

在 WSL 上运行 GLM-5.3，单 Cell、8 张 H200、原生 vLLM 0.30、请求级时间线、全局 ISL 竞争，使用相同的路由种子 20261225。两条请求同时到达，输入和输出长度分别为 8/8 和 66/6。每组 8 批。下表记录单次 `Simulation.run()` 墙钟秒数，不含 Simulation 创建与关闭。旧版 Detail 强制绕过原生复用，旧版 Fast 使用 8f3e0dc。各版本按相同顺序运行，同进程导入、机器负载会影响短测，不能据此推算全天。

| 部署 | Detail 旧 → 新（秒） | Fast 旧 → 新（秒） | 新 Detail / Fast 各级命中批数 | 新 Fast 对新 Detail 最大单批相对误差 |
|---|---:|---:|---:|---:|
| TP2 × PP4，4 星，400 Gbps | 47.51 → 7.19 | 4.83 → 2.50 | 0 / 4 | 0% |
| TP8，单星 | 176.35 → 7.02 | 3.47 → 3.39 | 4 / 4 | 0% |

本次算子图、KernelPlan 和时间线的命中次数相同。对比同一批次从开始到完成的仿真时钟差值，以及每个请求首尾 Token 收到时刻，新旧各模式均一致。新版本每组整批回退 0 次，普通 Gather 补算 9 次。这里未启用独立 GLM 回放，未测全天、多 Cell、其他硬件的速度或精度。

## 历史模式切换验证（升级 Detail 之前）

使用 H200、vLLM 0.30、单 Cell 请求级时间线，每组运行 10 批。比较逐批完成时刻、跨星发送顺序和参数、请求结果与完成记录。Detail 对照接入前的 `e676ab7`。Fast 对照迁移前包含 GLM 流水线复用和轻量队列的本地 dev 版本。

| 配置 | Detail 对照 | Fast 对照 | SysPrism / UniSim 回退 |
|---|---|---|---|
| GLM-5.3，4 星 TP2 × PP4，输入 39，输出 10 | 一致 | 一致 | 9 / 1，首批 Gather 缺少设备实现 |
| Qwen3-8B，2 星 TP2 × PP2，输入 21、22，输出 10、7 | 一致 | 一致 | 10 / 0 |

两种 Fast 带宽域在上述短测里得到相同结果。存在其他竞争流时，两种带宽域可能产生不同的时间线。

## 历史数据（迁移前的 SysPrism 接入实验）

下文沿用当时的模式名称和单独指定的试验选项，不代表当前 Fast 的默认配置。


独立上游和接入后均用 H200、vLLM 0.30、BF16、14 Token Prefill 和随后的 1 Token Decode。MoE 路由种子为 42。下表是模拟的设备时间，单位为 ms，不是宿主机运行开销。六个结果分别与独立上游对照，绝对差均不超过 1e-15 秒。

| 模型 | 部署 | 逻辑调用数 / 批 | Prefill | Decode |
|---|---|---:|---:|---:|
| Qwen3-4B | 单卡 | 478 | 3.947781 | 3.834159 |
| Qwen3-4B | TP2 × PP2 | 1,040 | 2.497095 | 2.408173 |
| Qwen3-30B-A3B | TP2 × EP2 | 2,036 | 8.269512 | 3.638591 |

端到端短请求使用 1 Cell、4 星、每星 2 张 H200、TP2 × PP4、14 输入和 3 输出 Token。Qwen3-4B 在 Cell 和 Engine 两条路径均为 3 批新版。GLM-5.3 的普通短 Prefill 因 gather 缺少设备实现使用原版，2 批 Decode 使用新版。DeepSeek-V4-Flash 的默认方法因 mHC prenorm 缺少设备实现，3 批均使用原版，单独指定 Roofline 时 3 批使用新版。GLM 和 V4 的 Fast 原表短请求均完成。

另用 2 Token Prefill 和随后的单步 Decode 检查下表。每格为两批中成功使用 SysPrism 的批数。0/2 时两批都用原版生成计划。下表只检查计算入口，未包含完整请求回放。

| 硬件 | 模型与部署 | Midlayer | 显式 Roofline |
|---|---|---:|---:|
| NVIDIA A800 | Qwen3-4B 单卡 | 0/2 | 2/2 |
| MetaX C500 | Qwen3-4B 单卡 | 0/2 | 0/2 |
| Ascend 910B | Qwen3-4B 单卡 | 2/2 | 2/2 |
| NVIDIA H200 | DeepSeek-V3 DP2 × EP2 | 0/2 | 2/2 |

Midlayer 回退来自上游对原生设备实现的要求。C500 的 Roofline 回退来自额定 DRAM 带宽缺失。DeepSeek-V3 有一个空闲副本，显式 Roofline 产生跨星路由矩阵。测试未穷举部署组合、PD 分离、长上下文或全天请求，不能由此推断所有配置都能用新版。

## 源码与测试

两种模式共用 `astermind/engine/compute/uni3sim` 下的计算源码，保留上游许可证、源码、硬件和模型定义、参考数据以及 GEMM launch 数据。将上游 Python 的绝对 `src` 导入及按名称加载的模块改为同一个包内的 `src`，避免污染旧后端的模块缓存。硬件参考文件用上游 LF 字节，压缩表按清单的 SHA-256 校验。

适配器见 [detail_bridge.py](../astermind/engine/compute/detail_bridge.py)。可在已安装依赖并编译的环境中运行以下测试。

```bash
python -m pytest -q tests/unit/runtime/test_{sysprism_detail,detail_uni3sim,compute_wideep_idle,fast_cell_compute,fast_routed_moe}.py
```
