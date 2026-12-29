# Attention 和 P/M 模板核验

基线 Huangjinwen-Decode-PM b60b2aa，SysPrism 8f3e0dc，GLM-5.3 FP8 H200，TP8，DP1 EP1。脚本仅用于独立进程测试，临时替换 LRU 后端，退出时恢复。未改变 Fast Mode 默认计算。

## 复跑

按 README 准备 dev、vLLM、Python 与原生扩展。使用绝对路径和新的空目录。已有同版本离线目录时可以跳过 catalog 命令，Decode 只用宽度 4、16。P/M 模板在进程内首次出现时构建。

```bash
set -eu
K=experiments/kernel_replay
T=$(mktemp -d)
export SYSPRISM_INTERVAL_LRU="$T/lru.so"
bash "$K/build_lru.sh" "$SYSPRISM_INTERVAL_LRU"
bash "$K/run.sh" lru-check
bash "$K/run.sh" catalog "$T/p4.cat" --pp 4 --project --widths 4,16
bash "$K/run.sh" bench_attention "$T/p4.cat"
bash "$K/run.sh" bench_attention "$T/p4.cat" --pm
python3 "$K/shape_cases.py" > "$T/cases.json"
for pp in 2 4; do
  SYSPRISM_LRU_CHECK=1 bash "$K/run.sh" paired_shapes "$pp" "$T/cases.json" "$T/p$pp.jsonl"
  python3 - "$T/p$pp.jsonl" <<'PY'
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1])]
keys = {(n, pure, kind) for pure in (False, True) for kind in ("short", "aligned", "padded")
        for n in range(1 if pure else 2, 15 if kind == "short" else 17)}
assert len(rows) == 89 and {tuple(r["sk"]) for r in rows} == keys
assert all(r["delta_ps"] == 0 and not r["diffs"] for r in rows)
PY
done
```

## 结果与限制

- Decode 的 median_us 依次记录原生、仅区间 LRU、公式路径。关闭按选中行数缓存，公式条件不满足时回到完整 dev。lru_mean_us_per_input 单独对同一份访问序列双算，核对每阶段读请求、读未命中、写请求、写回、填充与最终脏数据量。P/M 的 median_indexer_us 只含同一规格下的 Indexer，两种后端各重复 6 次。计时均为主机墙钟，不含调度、MoE、通信或初始化。
- PP4 每组 20 个连续 KV 输入，共 160 个。BS4、起始 KV 8193，Attention 中位数 3777 / 3906 / 30 微秒。BS16、起始 KV 32769，LRU 内核均值 173 / 50 微秒，完整 Attention 中位数 4267 / 4378 微秒，公式 20 次都回退。其余 140 次走公式，所有 160 个最终值与 dev 一致。随机 LRU 程序 5000 组计数一致。4096 Token Mixed 的 Indexer 约 13.28 / 16.03 ms。机器并发负载会使耗时波动。
- P/M 的 89 个键来自短输入 14 种纯 Prefill 和 13 种 Mixed，另外两档各 16 种纯 Prefill 和 15 种 Mixed。每个键用一个非训练输入，Token 总数选 30、64、65。PP2 和 PP4 各 89 次，按段路由，对照三层在线构建的关键路径 KernelSpec、价格及投影设备时间，全部一致。这只覆盖键集合，未穷举各键内部的 KV、请求顺序、长度、最后一块与非最后一块组合，也不代表全模型硬件精度。模板门槛见 SHAPES.md。
