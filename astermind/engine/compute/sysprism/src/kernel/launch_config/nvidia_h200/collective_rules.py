"""NCCL's automatic selector on the observed two-rank H200 NV18 pair.

The 20260927_221848 host profile's nccl_ring_protocol_ws2/ auto logs record
NCCL 2.27.3, devices 4/5 and 24 collective channels on both ranks. Rank 0
prints the internal tuner's latency/bandwidth table and the selected kernels.
Rank 1 records the matching BF16 operations and counts. The campaign's
SHA256SUMS binds both logs and provenance/nvidia-smi-topo.txt.

NCCL v2.27.3-1 src/graph/tuning.cc and src/enqueue.cc select a single,
ungrouped collective by comparing float32 costs, keeping the first tie.
The tuner coefficients below determine the discrete choice only.
"""

from astermind.engine.compute.sysprism.src.kernel.launch_config.collective_selection import (
    CollectiveRuleInterval, CollectiveRuleSet, CollectiveRuleTier,
)


OBSERVED_POINTS_RULE_VERSION = "nccl-2.27.3-h200-observed-pair-ws2-auto-points-20260927-v1"
RULE_VERSION = "nccl-2.27.3-h200-observed-pair-ws2-source-20260927-v2"
OBSERVED_TOPOLOGY = "single_node_h200_observed_pair_4_5_20260927"
_MIN_BYTES = 256
_MAX_BYTES = 1 << 28

# The rank-0 table's Ring/Simple bus bandwidth is 360 GB/s, consistent
# with 12 graph channels at 30 GB/s before connect.cc doubles the channel
# count. Ring/LL is capped at the single-node Hopper limit of 141 GB/s.
# Ring/LL128 has higher latency and lower bandwidth than Ring/Simple for
# both operations. Tree/LL loses to Ring/LL, and Tree/LL128 and Tree/Simple
# lose to Ring/Simple even before NCCL's <=1 AllReduce tree correction.
# All other algorithm candidates have zero bandwidth on this communicator.
#
# tuning.cc forms the Ring latencies as base + nsteps * intra in float32
# (base LL/Simple 6.6/8.4 us, NVLink hop 0.6/3.4 us). getAlgoInfo uses
# per-rank input bytes for AllReduce (2 steps, 141/360 GB/s) and twice that
# input for AllGather (1 step, 282/720 GB/s). ncclTopoGetAlgoTime adds
# nBytes/(1000*bw). LL wins the float32 AllReduce tie at 1,715,178 B;
# AllGather's comparison switches between adjacent BF16-aligned inputs.
_LL_MAX_BYTES = {"all_reduce": 1_715_178, "all_gather": 1_066_190}

COLLECTIVE_RULES = CollectiveRuleSet(
    hardware_id="nvidia_h200", label="H200 two-rank observed pair",
    library="NCCL", library_version="2.27.3", topology=OBSERVED_TOPOLOGY,
    rule_version=RULE_VERSION, participant_counts=(2,), max_message_bytes=_MAX_BYTES,
    tiers={
        (op, 2): (CollectiveRuleTier(_MIN_BYTES, 2, (
            CollectiveRuleInterval(_MIN_BYTES, ll_max, "ring", "ll", None, "selected"),
            CollectiveRuleInterval(ll_max + 2, _MAX_BYTES, "ring", "simple", None, "selected"),
        )),)
        for op, ll_max in _LL_MAX_BYTES.items()
    },
    evidence_run_ids={
        (op, 2): ("20260927_221848_nccl_ring_protocol_ws2_auto",
                  "nccl-v2.27.3-1-72d2432094d6-search-connect-tuning-enqueue")
        for op in _LL_MAX_BYTES
    },
    bracket_messages={
        (op, 2): "H200 two-rank NCCL selector requires at least 256 per-rank input bytes"
        for op in _LL_MAX_BYTES
    },
)
