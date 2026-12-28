"""NVIDIA A800 NCCL collective selection rules."""

from astermind.engine.compute.sysprism.src.kernel.launch_config.collective_selection import (
    CollectiveRuleInterval as _Band,
    CollectiveRuleSet as _RuleSet,
    CollectiveRuleTier as _Tier,
)


_MAX_COLLECTIVE_BYTES = 128 * 1024 * 1024

# NCCL v2.27.3-1 computes protocol cost as latency_us +
# nBytes/(1000*bandwidth_GB_s) in graph/tuning.cc.  For this two-rank
# single-node A800 AllGather topology, its static ring table is LL 7.2/160.0,
# LL128 15.9/294.4, and SIMPLE 11.8/320.0.  getAlgoInfo() uses two times the
# per-rank input for AllGather; LL128 is dominated, and LL ties SIMPLE at a
# per-rank input of 736,000 bytes.  topoGetAlgoInfo() visits LL first and only
# replaces the winner on a strict cost decrease, so the tie remains LL.  BF16
# permits only even byte counts, making 736,002 the first SIMPLE input.
_ALL_GATHER_TWO_RANK_LL_MAX_BYTES = 736_000

# The same NCCL cost calculation gives the two-rank AllReduce ring costs as
# LL 7.8 + nBytes/(1000*80.0) and SIMPLE
# 15.2 + nBytes/(1000*160.0).  LL128 and the tree candidates are dominated at
# their crossing.  LL and SIMPLE tie at 1,184,000 bytes; the strict comparison
# and protocol traversal order retain LL at the tie, so the next BF16 byte
# count is the first SIMPLE input.
_ALL_REDUCE_TWO_RANK_LL_MAX_BYTES = 1_184_000

# Four-rank AllGather uses 16 compute channels after connect.cc duplication.
# Ring search bandwidths consistent with the retained protocol observations
# yield 8 channels at 20 GB/s. tuning.cc gives 8.4/19.7/18.6 us for
# LL/LL128/SIMPLE, and 80/147.2/160 GB/s times 4/3 algorithm bandwidth.
# LL128 is slower than SIMPLE at every size. For nBytes=4*input, NCCL's
# float comparison retains LL at 544000 B and selects SIMPLE at 544002 B.
_ALL_GATHER_FOUR_RANK_LL_MAX_BYTES = 544_000

# Eight-rank AllGather on the same observed node has 16 compute channels
# (8 search channels before connect.cc doubles them).  The Ampere search.cc
# speed candidates and the observed LL/LL128/SIMPLE choices uniquely retain
# 20 GB/s per search channel: 160 GB/s aggregate.  tuning.cc then gives ring
# latencies 10.8/27.3/32.2 us and bus bandwidths 80/147.2/160 GB/s.  The
# AllGather algorithm bandwidth is bus bandwidth * 8/7, with nBytes=8*input.
# The ideal LL/LL128 crossing is 20,240,000/49 input bytes; the last aligned
# LL input is 413060.  LL128/SIMPLE ideally tie at 1288000, but NCCL's float
# arithmetic also ties at 1288002.  enqueue.cc's strict comparison retains
# the earlier LL128 protocol there; 1288004 is the first SIMPLE BF16 input.
# These constants resolve discrete selection only, never Forward prices.
_ALL_GATHER_EIGHT_RANK_LL_MAX_BYTES = 413_060
_ALL_GATHER_EIGHT_RANK_LL128_MAX_BYTES = 1_288_002

# For the same eight-rank topology, AllReduce uses nBytes=input and the
# 8/14 ring bandwidth ratio. LL128/SIMPLE selector costs are 40.6/56.0 us
# plus input/(1000*B), with B=(147.2 or 160.0)*8/14 respectively. The ideal crossing is
# 16,192,000 B, but pinned NCCL float arithmetic has small tie islands:
# 16,192,026 selects SIMPLE while 16,192,028 ties and retains LL128.
# 16,192,030 is the first byte-aligned input after the last such tie.
# Extend only the proven contiguous SIMPLE domain. The remaining bracket
# above observed LL128 stays unsupported rather than assigning a false
# continuous LL128 band through the nonmonotonic float comparisons.
_ALL_REDUCE_EIGHT_RANK_SIMPLE_MIN_BYTES = 16_192_030


# Eight-rank AllReduce on the same source-bound graph uses nBytes=input and
# the 8/14 ring bandwidth ratio. Its LL/LL128 costs are 15/40.6 us plus
# input/(1000*B), with B=(80 or 147.2)*8/14 respectively. The ideal crossing is 376832000/147 B.
# Pinned float expression order ties at both 2563482 and 2563483, retaining
# the earlier LL protocol; LL128 first wins at 2563484. All integer bytes
# in the old lower bracket were checked, not only BF16-aligned inputs.
# The public BF16 alignment guard and the unresolved upper bracket remain.
_ALL_REDUCE_EIGHT_RANK_LL_MAX_BYTES = 2_563_483

# The same pinned AllReduce costs keep LL128 through 16192007 bytes.
# SIMPLE first wins at 16192008; later float ties return to LL128 before
# the separately proven contiguous SIMPLE domain. Extend only this first
# contiguous LL128 region, preserving the nonmonotonic crossing bracket.
_ALL_REDUCE_EIGHT_RANK_LL128_MAX_BYTES = 16_192_007


def _nccl_ring(*bands):
    # Intervals exclude boundary brackets that remain unresolved to an exact
    # byte; a message between two bands raises the bracket message.
    return (_Tier(minimum_bytes=2, alignment_bytes=2, intervals=tuple(
        _Band(lower, upper, "ring", protocol, None, "selected")
        for lower, upper, protocol in bands)),)


# NCCL 2.27.3 collective selection on one A800 NVLink node, excluding vLLM
# custom AllReduce.  Observed bands are extended only by source-derived
# adjacent boundaries; unresolved domains below remain bracketed.
COLLECTIVE_RULES = _RuleSet(
    hardware_id="nvidia_a800",
    label="A800",
    library="NCCL",
    library_version="2.27.3",
    topology="single_node_nvlink",
    rule_version="nccl-2.27.3-a800-nvlink-profile-20260826-v1",
    participant_counts=(2, 4, 8),
    max_message_bytes=_MAX_COLLECTIVE_BYTES,
    tiers={
        ("all_reduce", 2): _nccl_ring(
            (2, _ALL_REDUCE_TWO_RANK_LL_MAX_BYTES, "ll"),
            (_ALL_REDUCE_TWO_RANK_LL_MAX_BYTES + 2,
             _MAX_COLLECTIVE_BYTES, "simple")),
        ("all_reduce", 4): _nccl_ring(
            (2, 1_572_864, "ll"),
            (1_835_008, 3_932_160, "ll128"),
            (4_194_304, _MAX_COLLECTIVE_BYTES, "simple")),
        ("all_reduce", 8): _nccl_ring(
            (2, _ALL_REDUCE_EIGHT_RANK_LL_MAX_BYTES, "ll"),
            (_ALL_REDUCE_EIGHT_RANK_LL_MAX_BYTES + 1,
             _ALL_REDUCE_EIGHT_RANK_LL128_MAX_BYTES, "ll128"),
            (_ALL_REDUCE_EIGHT_RANK_SIMPLE_MIN_BYTES,
             _MAX_COLLECTIVE_BYTES, "simple")),
        ("all_gather", 2): _nccl_ring(
            (2, _ALL_GATHER_TWO_RANK_LL_MAX_BYTES, "ll"),
            (_ALL_GATHER_TWO_RANK_LL_MAX_BYTES + 2,
             _MAX_COLLECTIVE_BYTES, "simple")),
        ("all_gather", 4): _nccl_ring(
            (2, _ALL_GATHER_FOUR_RANK_LL_MAX_BYTES, "ll"),
            (_ALL_GATHER_FOUR_RANK_LL_MAX_BYTES + 2, _MAX_COLLECTIVE_BYTES, "simple")),
        ("all_gather", 8): _nccl_ring(
            (2, _ALL_GATHER_EIGHT_RANK_LL_MAX_BYTES, "ll"),
            (_ALL_GATHER_EIGHT_RANK_LL_MAX_BYTES + 2,
             _ALL_GATHER_EIGHT_RANK_LL128_MAX_BYTES, "ll128"),
            (_ALL_GATHER_EIGHT_RANK_LL128_MAX_BYTES + 2,
             _MAX_COLLECTIVE_BYTES, "simple")),
    },
    evidence_run_ids={
        ("all_reduce", 2): (
            "20260826_nccl_profiler_ar_pow2_v2",
            "20260826_nccl_profiler_ar_w2_boundary_v1",
            "nccl-v2.27.3-1-72d2432094d6-tuning.cc",
        ),
        ("all_reduce", 4): (
            "20260826_nccl_profiler_ar_w4_pow2_v1",
            "20260826_nccl_profiler_ar_w4_boundary_v1",
        ),
        ("all_reduce", 8): (
            "20260826_nccl_profiler_ar_w8_pow2_v1",
            "20260826_nccl_profiler_ar_w8_boundary_v1",
            "nccl-v2.27.3-1-72d2432094d6-tuning.cc",
            "nccl-v2.27.3-1-72d2432094d6-search-connect.cc",
        ),
        ("all_gather", 2): (
            "20260826_nccl_profiler_ag_pow2_v1",
            "20260826_nccl_profiler_ag_w2_boundary_v1",
            "nccl-v2.27.3-1-72d2432094d6-tuning.cc",
        ),
        ("all_gather", 4): (
            "20260826_nccl_profiler_ag_w4_pow2_v1",
            "20260826_nccl_profiler_ag_w4_boundary_v1",
            "nccl-v2.27.3-1-72d2432094d6-tuning.cc",
            "nccl-v2.27.3-1-72d2432094d6-search-connect.cc",
        ),
        ("all_gather", 8): (
            "20260826_nccl_profiler_ag_w8_pow2_v1",
            "20260826_nccl_profiler_ag_w8_boundary_v1",
            "nccl-v2.27.3-1-72d2432094d6-tuning.cc",
            "nccl-v2.27.3-1-72d2432094d6-search-connect.cc",
        ),
    },
    bracket_messages={
        key: ("A800 NCCL protocol boundary remains bracketed for "
              "operation={operation!r}, participant_count="
              "{participant_count}, message_bytes={message_bytes}")
        for key in (("all_reduce", 2), ("all_reduce", 4), ("all_reduce", 8),
                    ("all_gather", 2), ("all_gather", 4), ("all_gather", 8))
    },
)
