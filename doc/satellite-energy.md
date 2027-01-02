# A800 和 H200 的 GPU 与整星能耗

在场景顶层放入以下字段。支持的卡默认启用。旧场景显式使用 `cell_power` 或网关电池且没写 `energy` 时保留旧算法。显式设置 `energy.enabled` 可切换。仅含其他卡的场景不启用新模型。

```json
{
  "energy": {
    "enabled": true,
    "record_batches": true,
    "reuse": true,
    "intra_pj_per_byte": 20,
    "inter_pj_per_byte": 80,
    "default": {
      "area_m2": 52.64, "efficiency": 0.22,
      "temperature_factor": 1, "lifetime_factor": 1, "incidence_cosine": 1, "sunlit": true,
      "host_w": 200, "platform_w": 105, "eps_efficiency": 0.95,
      "isl": {"enabled": true, "off_w": 0, "idle_w": 20, "busy_w": 100},
      "gsl": {"enabled": true, "off_w": 0, "idle_w": 10, "busy_w": 50},
      "capacity_j": 72000000, "initial_soc": 0.8,
      "charge_efficiency": 0.95, "discharge_efficiency": 0.95
    }
  }
}
```

可用 `energy.satellites` 按卫星 ID 提供单独的 SatellitePower 配置。未填的子字段使用内置值。设置 `rack_w` 时 IT 侧使用整柜功率，GPU 分项仅供分析，主机不会重复计费。

## 计量边界

- [GPU 标定表和实现](../astermind/engine/compute/energy/) 沿用本地两张卡的微基准数据。A800 基线 66.2143 W/卡，H200 为 117.923 W/卡。使用预测器输出的张量、标量、共享存储、L1、L2 路径、HBM 增量和数据搬运工作量。复合服务不再逐项重复相加。通信按收发端分别计算，集合通信按逻辑环或流量矩阵换算。端口能耗和星载通信终端功耗分开统计。
- 计入全部 rank 的动态工作量，按 KernelPlan 或时间线的实际出现次数计。预测缓存要求预测对象和规格匹配。GLM-5.3 H200 非 EP 纯 Decode 命中快路径时重用各星固定部分，根据当前 KV、Top-K 选择长度、各 PP 阶段专家分布更新变化项。修复了多个阶段共用第一组路由的问题，旧 Fast 的部分时间结果也可能变化。批宽或布局变化会重新构建。详见 `measurement.fast_backends` 中的 `glm_decode` 和 `energy.fixed_replays`。关闭 `reuse` 仅关闭单项能耗缓存。
- `cell_energy` 的 `energy_j` 为 GPU 动态能耗加整段仿真各卡基线。只在 batch 完成时入账。打开 `record_batches` 后，`energy_batches` 中的基线只覆盖该批次所在池的活动时间，累加时还需考虑批次间空闲。按批次平均功率分摊动态能耗，不预测批内瞬时尖峰。缺失计划、失败或不支持的硬件要检查 `complete`。只做延迟查询的离线表无法恢复资源明细。对被时间上限截断的未完成批次不做部分计量。
- 已有完整资源计价的调用沿用原路径。对于原本按形状补算的调用，优先读取本次预测中的 L2、HBM 读写量。FP8 MoE、稀疏注意力及部分向量操作使用 `diagnostics.memory` 的各阶段路径。AsterMind 随附的 Uni³Sim 在 FP8 GEMM 和 DSA 索引器上额外导出 `diagnostics.directional_bytes`，保留估时用到的端口流量和分阶段 LRU 结果。能耗模块从两种来源选取一种，避免重复计价。缓存命中时沿用同一预测，不重放缓存模拟。原生流量属于仿真值。
- `memory_j` 包含新增的原生访存计价。`diagnostic_memory_calls` 及 `diagnostic_{l2,hbm}_{read,write}_bytes` 只统计这条新增路径，不能再加到总能耗中。明确给出的零字节写回保留为零。方向数据不全时，访存按形状补算并记录 `logical_memory_j` 和 `logical_memory_calls`。计算量仍可独立按形状估算，计入 `logical_compute_j`。同一调用可能同时有原生访存和补算的计算量。未单独标定的 FP8 计算仍用 BF16 单价。
- `partial_calls` 包括部分操作尚未独立定价的调用。`proxy_j` 为完全没有映射的调用按预测时间乘假设的动态功率，默认 A800 150 W、H200 250 W。可设置 `energy.unmapped_dynamic_w` 为空字典，在这些调用上直接报错。此项不计入形状补算比例。未发生的分项可能不输出，汇总时按零处理。
- [整星积分](../astermind/engine/energy.py) 使用轨道日照窗口，静态场景使用 sunlit。光伏功率为日照标志 × 1361 × 面积 × 效率 × 温度因子 × 寿命因子 × max(0, 入射余弦)。默认正对太阳，日照约 15.76 kW。每星各一组 ISL 和 GSL，关机用 off_w，上电时按各类传输时间并集选择忙碌或空闲。实时网络使用实际服务区间。静态模式缺少分跳数据时用整段传输时间估算。
- `satellite_energy` 中 `bus_j` 是 IT、通信终端与平台耗电之和除以 EPS 效率。默认平台 105 W 来自 15+10+45+5+15+15。主机、终端、端口、效率、容量和初始 SOC 为场景假设。按时间顺序先用光伏供负载，富余乘充电效率入库，缺口除以放电效率扣除。默认 20 kWh。电量限于 0 到容量，单报弃光 `curtailed_j` 和未满足的负载 `unserved_j`，耗尽后不强制停止请求。开启批次记录还会输出每段结束时刻、发电功率、总线功率和 SOC。

## CPU 一致性验证

使用仓库的原生运行库和 vLLM 0.30 环境，按项目说明配置 ORBITServe_VLLM030_PYTHON 和 ORBITServe_VLLM030_SOURCE。在仓库根目录执行以下命令。

```bash
export ORBITServe_GLM53_MEMORY_PROJECTION="$PWD/examples/kernel_tables/glm-5.3-h200-memory.json"
python -m unittest tests.unit.runtime.test_satellite_energy tests.unit.runtime.test_glm_auto_decode
python -m examples.native.validate_satellite_energy satellite_energy.csv
```

双星 DS03，单请求 16 输入、6 输出，共 6 批，使用全局 ISL 竞争。整星列是两星总线耗电之和，GPU 列含基线。形状补算占比为两项 logical 能耗之和除以 GPU 动态能耗。每行两模式的结果相同至表内精度。

| 模型 | 卡及并行 | 时长 ms | GPU 动态 J | GPU 合计 J | 两星合计 J | 形状补算占比 |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-4B | 4×A800 TP2 PP2 | 72.067 | 7.042 | 26.130 | 78.334 | 0.14% |
| Qwen3-4B | 4×H200 TP2 PP2 | 62.598 | 5.876 | 35.403 | 81.417 | 0% |
| GLM-5.3 | 8×H200 TP2 PP4 | 158.307 | 57.053 | 206.398 | 328.916 | 3.02% |

A800 的 vLLM 0.30 组合缺少原生 launch 描述，6 批使用既有兼容计划，仍按该计划计能。两组 H200 均使用新版 SysPrism。此处验证复用前后一致性，未在 GPU 上重新测量，也没有覆盖长时间轨道任务。

单星 8×H200、GLM-5.3 TP8、64 输入和 32 输出 Token、路由种子 42、初始地影。请求从第 50 ms 到最后一个 Token 返回，共 303.485 ms。32 批的 Detail 和 Fast 时间戳与接入前一致。请求期整星耗电 682.766 J，GPU 动态能耗 260.657 J，其中形状补算占 3.63%（计算 9.366 J、访存 0.099 J）。另有 2.379 J 的独立 FP8 量化调用沿用功率估算。形状补算比例描述资源数据来源，不能用作精度指标。
