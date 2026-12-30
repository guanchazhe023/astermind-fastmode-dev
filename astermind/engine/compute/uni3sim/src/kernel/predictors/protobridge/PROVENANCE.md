# ProtoBridge schedule surrogate provenance

- Upstream repository: `https://github.com/Hazuyuki/ProtoBridge.git`
- Upstream commit: `029522fea5bd5c539d6816afb1081390b6965d6e`
- Upstream path: `surrogate/__init__.py`
- Source SHA256: `7f9b56da69f2738278e39af8cc828d95d25693eae133d99680ef7b29ca22163c`
- Package SHA256: `f9669b5fbe68e4f124d95eb30869bc746b5b67d694b38aa8afb8918884560d74`
- License SHA256: `e01cda1cbedde03ba8154ecbdea6b42c14dd330eef498b462f97ca781b027b6e`
- Theory source SHA256: `7be5cf1a56b0163a8dd5b2c6bfbd5254c8946876bbd8bdfbac759d19408896e4`
- Upstream authorship: ProtoBridge GPU Cluster Simulator Team
- License: GPL-2.0-only

The `third_party/protobridge` gitlink pins an unmodified snapshot of
`feat/surrogate-multidomain`. It supersedes `408d4703a86535dc6d2242a88fa64036b6ea92bd`.
The earlier theory source at `surrogate/theory/whitebox_surrogate_v2.py` remains
verbatim in the submodule. Only the schedule package runs in Midlayer.

`upstream.py` verifies the entry point, its sibling Python modules, the license
and the checked-out revision before importing the package. A source archive
without Git metadata can still be verified by content. To reproduce the
package digest in `third_party/protobridge/surrogate`, run
`LC_ALL=C bash -c 'sha256sum *.py | sha256sum'`. Update the gitlink and this
record together. The profile digest identifies the hardware inputs and selector
policy. Record the gitlink separately when comparing results across revisions.

## Mapping the existing development profiles

`adapter.py` validates the transfer, profile digest and vendor selection before
calling `Surrogate.estimate()`. The adapter can reuse a simulator configured
with identical flags. It recomputes every schedule and duration. All registered
profiles retain their `development_only` status. Results are marked
`projected_with_protobridge_development_only` and remain unsupported for
accuracy, publication, hardware comparisons and DSE. No upstream fitted
preset or end-to-end workload timing is used to set parameters.

- AllGather supplies the complete tensor to ProtoBridge by multiplying one
  rank's input by the rank count once. AllReduce, pairwise AllToAll and
  Send/Recv preserve the original byte count.
- NVLink Ring uses the profile's effective rate and fixed latency for one
  logical step. The per-rank rate is divided across lanes and converted from
  B/µs to integer Gbit/s per lane. Protocol selection precedes byte expansion.
  LL and LL128 framing, packet headers, chunking and credit windows now
  contribute to the schedule. The selected startup is charged once.
- Native H200 two-rank SIMPLE AllReduce uses the reciprocal of
  `simple_ring_bandwidth.measured_slope_us_per_byte` in
  `microbench/nvidia_h200/references/nccl_ring_protocol_ws2_protobridge_inputs_sm90.json`.
  Two half-tensor sends transfer one input tensor per rank. The earlier
  coefficient included the theory model's volume and credit factors.
  The same 64/128 MiB scan gives 308.79 GB/s across 18 lanes, rounded to
  137 Gbit/s per lane. The historical startup inputs remain fixed. The two
  native H200 suites use the updated profile digests. The A800 proxy retains
  its donor profile and sensitivity rules.
- MetaXLink FC2 and HCCS Mesh use FullMesh with one path per peer. HCCS uses
  the upstream non-NCCL SIMPLE transfer format as a proxy. This does not
  model HCCL-specific packets. The profile still determines startup and
  wire efficiency. Tree uses the tree schedule on the local fabric.
- The projected scale-out `infiniband` Send/Recv entry represents RoCEv2
  with one 400 Gbit/s NIC per endpoint and one modeled hop. This is an
  uncalibrated projection. A P2P estimate covers transport.
  Midlayer adds the profile's startup once for local and remote P2P.
- The execution timeline owns cross-call contention. The adapter passes no
  background traffic or link errors. Local credit limits remain active.
  Legacy profile fields for unused algorithms and disabled impairments are
  retained for input identity and external profile readers.

With explicit communication selection, the adapter uses upstream PCIe read
and posted-write schedules for host DMA and the two GPUDirect endpoints.
An isolated network prediction covers one transport. The physical path uses
the maximum of streaming services including those endpoints. Shared ports
charge payload at the declared rate, including the registered network wire
efficiency. Host traffic uses a root path unless a switch is specified.

Multi-host AllReduce and AllGather use the upstream hierarchical schedule
with the local profile and the registered remote Send/Recv link. Ranks are
contiguous and evenly distributed. For `H` hosts, `R` ranks per host and
`B` input bytes per rank, the directed payloads follow `_hierarchy` in the
pinned surrogate's `model.py` and `traffic.py`. AllReduce sends and receives
`2 (H - 1) ceil(B / (H R))` bytes across hosts and `2 (R - 1) ceil(B / R)`
bytes locally per rank. The largest stripe bounds each stage for uneven
inputs. AllGather first exchanges `(R - 1) B` bytes locally, then sends
the concatenated node chunk to matching remote ranks, `(H - 1) R B` bytes
per rank in each direction.
Physical NICs with several stripes accumulate their demand. This bounds
sustained load on arbitrary shared ports.
Within-phase stalls for an arbitrary rank-to-NIC map remain unmodeled.
H200 groups larger than two use the registered A800 proxy under explicit
selection. The proxy assumptions and the two-rank native observations
remain distinct.

Direct AllGatherV and ReduceScatterV use pairwise rounds. Each round
visits each nonempty shard once on disjoint directed GPU ports. The slowest
upstream P2P schedule bounds the round. AllGatherV sends the source shard.
ReduceScatterV sends the destination shard. Multi-host AllToAll exchanges
one equal chunk per peer. For these multi-host exchanges the adapter
selects local or remote P2P for each pair and sums only remote bytes on
each NIC. It assumes equal NIC line rates. This models communication only.
No mean shard or padded exchange is introduced.

DP metadata and decode-context AllGather use the declared NCCL ring
and profile size thresholds. The observed two-rank BF16 tensor selector
does not cover the small metadata or FP32 log-sum-exp messages. These
are development approximations. No new parameters were fit to workloads.
