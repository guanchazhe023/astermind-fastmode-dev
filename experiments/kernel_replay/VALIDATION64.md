# GLM-5.3 短窗核对与开销

**新范围消除了这批存档中的模板回退。短窗主要花在 P/M 的建图和动态 Kernel 求价。** 旧版是已含 Decode 化简和 P/M 模板的 52c15e0。SysPrism 固定在 8f3e0dc，未改动外部源码。三个 [Attention 条件](ATTENTION_AUDIT.md) 和 [模板条件](SHAPES.md) 需要同时满足相应部署约束。以下是模拟器间对照，没有硬件精度结论。

## 逐批对照

最终运行 40 项单元测试和 11 项边界检查，均通过。

- Decode 每个宽度 1…64，PP2、PP4 分开验证。覆盖 KV 页、128/256、2048、16384、L2 临界、同批异长及顺序反转。3047 个有效输入中 2388 次化简，分别核对 logits、TopK、加权 sparse 和 Attention 总时间。另 659 次回退，核对总时间。均与直接调用 dev 严格相等。PP2 另 11 个超出页池的输入未运行。
- 每种 PP 各 298 个模板键加 67 个键内边界样本，共 730 批。逐项比较三层在线构建的关键路径 KernelSpec、价格及设备总时间，差异 0 ps。另按原始分段专家采样，每种 PP 各 23 批对照完整 78 层 dev，包含各 2 次单 token Prefill 回退，设备时间差异 0 ps，通信操作及 Rank 顺序通过检查。覆盖全部模板键不等于穷举键内所有组合。
- 历史三地区各 30 秒预热、60 秒到达的归档中，普通 P/M 共 1373 批，含 PP2 716 批、PP4 657 批，最高并发分别 23、37。按旧规则可用 1310 批，现为 1373 批。新增部分有 58 批并发超过 16，5 批为短输入。只对新增的 63 批重放三层对照，沿用输入行、重新指定相同步号给两条路径。均一致。38…64 由构造输入覆盖。以上分母不含独立的完整块路径。
- 这 63 批在线构建共 41.93 s，模板求价 21.64 s，另有 36 次首次生成共 18.01 s。排除建模板约 1.94 倍，加首次生成仅节省 5.5%。PP2 单独 7 批首次建 6 个模板，合计 7.82 s，慢于原来的 5.47 s。冷门类型不宜强制预建。
- PP4 同输入微测每组 20 步，B=4、KV 从 8193 开始，dev / 区间 LRU / 化简的 Attention 中位墙钟为 7552 / 7953 / 57 µs。B=16、KV 从 32769 开始的 20 步全部回退。8 组共 160 个结果一致。上述收益相对原始 dev，旧版本来已有化简。与 52c15e0 同进程交替测量，B=4、KV 起始 1080 时化简本身的 CPU 时间从 1.21 增至 3.39 µs，起始 4096 时从 19.47 增至 19.51 µs。这个开销包含新增检查和调用原始访存函数。

## 实际请求轨迹，固定合成拓扑

同一份 391826 请求源中取东、中、西占比最高的小时，各从第 28 分钟开始。对应 04、22、19 时。每个布局 53+44+65=162 条，含 5 秒预热、12 秒到达并排空。预热也计入主机成本，窗口前历史截断。256 张 H200，TP8×PP2 部署 16 个 Cell，TP8×PP4 部署 8 个。vLLM 0.30 加稳定 Decode 推进，前缀缓存开启。同批各段共享专家负载，这是两版共有的建模假设，与上面的分段 dev 对照分开。星内解析，每段跨星两波、每波 8 条流共享 400 Gbps 链路，带宽按 max-min 分配。仅在独占 Cell 网络帧、放置和流量不变时复用。Cell 外另有共享网络。未测动态背景流或全天。

- 六组逐 Cell 有序计算和通信价格摘要、批数、请求结果及事件计数全部一致。没有保存逐事件全量日志。实际 Decode 共 248527 批，其中 188268 批走单请求精确表，其余 60259 批走化简，无容量回退。P/M 共 605 批，其中 337 批完整块，268 批普通模板里首次 104、复用 164。最高并发 PP2 为 6、PP4 为 13，无法衡量扩至 64 的端到端收益。
- PP2 共 138169 批，主循环 118.77 s，折合 860 µs/批。按全部批次摊销，P/M 后端 617、Decode 后端 13、Cell 内通信估时 3、引擎及其他 226 µs。三次初始化另计 189.61 s。
- PP4 共 110963 批，主循环 195.56 s，折合 1762 µs/批。对应 1165、36、8、553 µs。三次初始化另计 237.22 s。引擎及其他是扣除上述部分的余量，含调度、KV、进程通信、等待、外部网络、未提交的候选计算等。
- 普通 P/M 热模板单批后端在 PP2 / PP4 分别为 235 / 337 ms，首次含建图为 734 / 1029 ms。完整块热路径为 121 / 189 ms。两布局普通 P/M 首建共 51.54 s，绑定 10.68 s，普通 Kernel 等 64.94 s，MoE 8.22 s。下一步优先复用高频模板，并对规格、启动配置、硬件和内存上下文完全一致的普通 Kernel 做精确缓存。
- 六个进程组同时跑，分别绑核。按各窗口主循环墙钟相加除以批数，首次建 P/M 已含，预先生成 Decode 目录和初始化不含。旧版首轮为 669 / 894 µs，同机复跑为 969 / 1899 µs，两轮对照的逐 Cell 摘要及请求结果都匹配。不同轮机器负载差异明显，不能把两轮墙钟差值归因于改动。未观察到稳定的整机提速。

## 复跑

按 [README](README.md) 准备 Python、SysPrism、vLLM、SYSPRISM_EXPERT_DRAWS 和 SYSPRISM_INTERVAL_LRU。每一版本单独构建离线目录，旧目录会因代码哈希不匹配被拒。以下在仓库根目录执行，旧版只需用同一套 variant.sh prepare 和 replay 命令生成另一组结果。

~~~bash
set -eu
K=experiments/kernel_replay
T=$(mktemp -d)
bash "$K/run.sh" check_boundaries -v
python3 "$K/shape_cases.py" > "$T/keys.json"
python3 "$K/pm_edges.py" > "$T/edge.json"
for pp in 2 4; do
  bash "$K/variant.sh" prepare "$T/cert" "$pp"
  bash "$K/run.sh" audit_decode "$T/cert/p$pp.cat" "$pp" > "$T/attn$pp.jsonl"
  for g in keys edge; do
    SYSPRISM_LRU_CHECK=1 bash "$K/run.sh" paired_shapes "$pp" "$T/$g.json" "$T/$g$pp.jsonl"
  done
  bash "$K/run.sh" probe_shapes "$pp" > "$T/full$pp.jsonl"
  for region in central east west; do
    bash "$K/variant.sh" replay "$T/cert" "$pp" "$T/new/p$pp-$region" "$region" 5-12
  done
done
bash "$K/run.sh" bench_attention "$T/cert/p4.cat"
bash "$K/run.sh" review_cases "$T"
# OLD 指向旧版六组 p2-central 等文件前缀所在目录
python3 "$K/review_profile.py" "$OLD" "$T/new"
~~~

可选的历史归档不在仓库中。用 v6p2、v6tail2 以及 v6p4 的 JSONL 中 available 为假的 r 字段按布局组成两个输入数组，分别执行 paired_shapes，命名输出为 next2.jsonl、next4.jsonl，再将归档目录作为 review_cases 第二个参数。汇总只存统计量，详见 [validation64.json](validation64.json)。
