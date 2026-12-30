# GLM-5.3 场景

`base.json`、`rack.json`、`projection.json` 和 `workloads/` 保留为场景输入。`scenes.scene(args)` 可生成单 Cell 配置，`fleet.py` 提供多 Cell 和请求轨迹工具。将生成的配置交给 AsterMind 的 `SimulationConfig` 和 `Simulation`，选择 `fast_mode` 或 `detail_mode`。

原有独立服务、实验调度器与启动脚本已移除。Fast 在当前 Cell 内自动识别可增量预测的 Decode，详见[复用范围](../../doc/detail-acceleration.md#fast-的复用范围)。GLM 显存配置仍沿用原场景设置。
