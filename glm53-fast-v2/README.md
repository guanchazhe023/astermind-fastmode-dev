# Operator-level Code · AsterMind Fast Mode V2

[逐文件改动说明](CHANGES.md)　[调度与估时入口](engine/astermind/engine/compute/fast_mode/operator_plan/executor.py)　[120 秒回执](reference/verified-120.json)　[30 分钟回执](reference/verified-1800.json)

本目录是针对 AsterMind V1 Fast W41 的独立扩展。本分支基于 `GLM53-Fast-TP8-PP2` 的 `014c90fb5bf4bda9fe91379ea865c46d2856a628`。检出本分支即可使用，只有下列入口启用 V2。原始独立验证使用本地 `891fb89` 的 W41 副本，组装时按源码摘要校验。

## 复核

使用与 [V1 复现实验](../glm53-fast/README.md) 相同的 Linux x86-64、Python 3.12、GCC/G++、NumPy、仓库依赖及 vLLM 0.30.0 CPU 调度环境。vLLM 源码提交 `ced6857afa0ea7b2e3f0846a62e1394e90f15607`，启动时校验实际 Python 源码。包中含两档短窗输入和算子表，无需全天轨迹、GPU、模型权重或本地实验目录。

在 V1 仓库根目录、已激活环境中执行。将下方 vLLM 路径换为本机绝对路径。每次用新的输出目录。

```bash
export ORBITServe_VLLM030_SOURCE=/path/to/vllm-0.30.0
export PYTHON="$(command -v python3.12)"
out="$(mktemp -d)"
"$PYTHON" -B glm53-fast-v2/prepare.py "$out/short"
bash "$out/short/runtime/start.sh" --all
cat "$out/short/verified.json"

"$PYTHON" -B glm53-fast-v2/prepare.py "$out/long"
bash "$out/long/runtime/start.sh" --seconds 1800
cat "$out/long/verified.json"
```

默认运行 `base`、`span`。加 `--all` 会一起运行 `wire`（仅通信复用）、`fast`（仅简化稳定调度）、`fastwire`（两项叠加）、`span3`（再合并至多三步）。所有模式启用相同的逐批记录和调度插桩。单次回放墙钟见各目录的 `results/<mode>/run.json`，批均微秒数为 `wall_s * 1e6 / n`。启动和事后验证分开计算。

## 输入和组装

- ShareChat 5× 的 Cell 105 前 120 秒或 1,800 秒到达，两份镜像，保留到达间隔、父子关系、输入字节及输入输出长度。只保留使用到的 119 条数字记录，不含文本或完整工作日数据。模拟双星独占 400 Gbit/s ISL 和按方向分开的共享上下行，链路参数固定。
- 使用 V1 的 `glm53-fast/reference/manifest.json` 选取文件。为匹配原型，`comm_reuse.py`、`token_bytes.py`、`native_cell_storage.py` 取仓库根源码，其余优先采用 V1 的 GLM 扩展。组装时仅在输出副本中处理空 PP 分区变量，沿用原型的 vLLM 进程内适配。两模式使用同一份组装结果。[source.json](reference/source.json) 记录基准源码校验值。
- [改动说明](CHANGES.md) 区分原型已有能力和 V2 新接入的路径。历史实验目录不属于运行依赖。本包单独验证，未替换正式实验版本。
