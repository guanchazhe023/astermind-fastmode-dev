"""Bandwidth/finite-wave estimate of V4.1 decode routed experts on slide-41 FPGA cards.

Input and return packs, staging, and explicit source-group transfers follow
traced_heterogeneous_moe. One chip/microbatch expert block is indivisible in
this estimate. The shared GPU expert and the router/weighted merge belong to
the caller. No production durations or launch observations enter the model.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from heapq import heapify, heappop, heappush

from astermind.engine.compute.sysprism.src.kernel.hardware_spec import HWSpec
from astermind.engine.compute.sysprism.src.kernel.kernel_base import predict
from astermind.engine.compute.sysprism.src.kernel.kernel_spec import KernelType, KernelSpec, PhysicalTransferConfig
from astermind.engine.compute.sysprism.src.serving.workload.runtime_inputs import seeded_expert_routes


class _ResourceGraph:
    """Nonpreemptive earliest-ready service with exclusive physical resources."""

    def __init__(self):
        self.nodes = []
        self.children = []

    def add(self, work, resources, *parents):
        node = len(self.nodes)
        self.nodes.append((work, resources, len(parents)))
        self.children.append([])
        for parent in parents:
            self.children[parent].append(node)
        return node

    def seconds(self, price):
        # Group this layer's identical, stateless physical programs just as
        # predict_physical_kernel_plan groups complete KernelSpec/HWSpec inputs. Each
        # DAG occurrence has its own resource reservations and multiplicity.
        tasks = {task for work, _, _ in self.nodes for task, _ in work}
        task_seconds = {task: price(*task) for task in sorted(tasks)}
        durations = [sum(task_seconds[task] * count for task, count in work) for work, _, _ in self.nodes]
        remaining = [node[2] for node in self.nodes]
        ready_at = [0.] * len(self.nodes)
        ready = [(0., i) for i, count in enumerate(remaining) if count == 0]
        heapify(ready)
        free = defaultdict(float)
        completion = 0.
        while ready:
            start, node = heappop(ready)
            _, resources, _ = self.nodes[node]
            available = max(free[r] for r in resources)
            if available > start:
                heappush(ready, (available, node))
                continue
            end = start + durations[node]
            for resource in resources:
                free[resource] = end
            completion = max(completion, end)
            for child in self.children[node]:
                ready_at[child] = max(ready_at[child], end)
                remaining[child] -= 1
                if remaining[child] == 0:
                    heappush(ready, (ready_at[child], child))
        return completion


def _math_spec(hardware, kind, variant, dtype, shape, attributes):
    return KernelSpec(kind, hardware.hardware_id, variant=variant, dtype=dtype,
        shape=shape, attributes=attributes, execution_support="unsupported",
        unsupported_reason="launch_selector_unavailable")


class _ExpertEstimator:
    def __init__(self, model, gpu, fpga, concurrency, microbatches, cards, seed):
        if (model.model_type != "deepseek_v41" or model.num_experts_per_tok != 6
                or model.expert_dtype != "fp4" or model.compute_dtype != "bf16"):
            raise ValueError("FPGA estimate requires V4.1 routed MXFP4, BF16 rows and top-6")
        if (not HWSpec.source_contract_supported("aggregate_gpu_source_roofline", gpu.hardware_id)
                or not HWSpec.source_contract_supported(
                    "programmed_mxfp4_fp8_expert_service", fpga.hardware_id)):
            raise ValueError("FPGA estimate requires aggregate GPU and programmed expert hardware")
        if (type(concurrency) is not int or concurrency < 1
                or type(microbatches) is not int or microbatches not in (1, 2, 3)
                or type(cards) is not int or cards not in (8, 16)
                or type(seed) is not int or seed < 0):
            raise ValueError("invalid fixed GPU/FPGA case dimensions or routing seed")
        self.chips = cards * fpga.fpga_execution["chips_per_card"]
        if model.num_experts % self.chips or gpu.interconnect["roce_devices_per_nic"] != 2:
            raise ValueError("scenario requires equal contiguous expert shards and one NIC per GPU pair")
        self.model, self.gpu, self.fpga = model, gpu, fpga
        self.concurrency, self.seed = concurrency, seed
        groups = min(concurrency, microbatches)
        self.batches = tuple(range(i * concurrency // groups, (i + 1) * concurrency // groups)
            for i in range(groups))
        # Cache only validated structural KernelSpecs. Each layer freshly
        # prices its distinct shapes; identical chip work is counted by multiplicity.
        self.specs = lru_cache(maxsize=None)(self._specs)

    def _specs(self, operation, rows):
        h, inter = self.model.hidden_size, self.model.moe_intermediate_size
        gpu, fpga = self.gpu, self.fpga
        if operation in ("gpu_gather", "chip_gather"):
            is_gpu = operation == "gpu_gather"
            hw = gpu if is_gpu else fpga
            attrs = {"gather_factor": 1, "index_count": rows if is_gpu else 0,
                "index_bytes": 4, "scattered": is_gpu, "materialized_output": True}
            if is_gpu:
                attrs["mathematical_program"] = "materialized_bf16_gather_bytes_v1"
            spec = _math_spec(hw, KernelType.VECTOR, "gather", "bf16",
                {"element_count": rows*h, "rows": rows, "hidden": h}, attrs)
            return hw, (spec,)
        if operation == "expert":
            def quant(width):
                return _math_spec(fpga, KernelType.VECTOR, "fp8_group_quant", "bf16",
                    {"element_count": rows*width, "rows": rows, "columns": width},
                    {"group_size": 128, "input_resource": "dram"})

            def matrix(k, n):
                return _math_spec(fpga, KernelType.GEMM, "gemm", "fp8",
                    {"b": 1, "m": rows, "k": k, "n": n},
                    {"weight_dtype": "mxfp4", "weight_group_size": 32, "has_bias": False,
                     "output_dtype": "bf16", "mathematical_program": "mxfp4_fp8_flops_bytes_v1"})

            activate = _math_spec(fpga, KernelType.VECTOR, "silu", "bf16",
                {"element_count": rows*inter, "tok": rows, "intermediate": inter},
                {"swiglu_limit": self.model.swiglu_limit})
            return fpga, (quant(h), matrix(h, 2*inter), activate, quant(inter), matrix(inter, h))
        payload = rows * h * 2
        if operation == "wire":
            # Every directed GPU/chip pair has the same endpoint service;
            # the actual ports for each message are reserved in the layer DAG.
            transfer = PhysicalTransferConfig(algorithm="send_recv", bytes=payload,
                direction="point_to_point", link="roce", topology="point_to_point",
                participants=(0, 8), operation="send_recv", bytes_semantics="payload",
                source_rank=0, destination_rank=8, backend="communication_roofline",
                resource_id="heterogeneous_roce_switch0", participant_nic_ids=("gpu-nic:0", "fpga-nic:0"))
            return fpga, (KernelSpec(KernelType.COMMUNICATION, fpga.hardware_id, transfer=transfer),)
        if operation not in ("network_to_ddr", "ddr_to_buffer", "hbm_to_ddr", "ddr_to_network"):
            raise ValueError(f"unknown expert service {operation!r}")
        transfer = PhysicalTransferConfig(algorithm="fpga_staging", bytes=payload, direction=operation, link="ddr")
        return fpga, (KernelSpec(KernelType.MEMCPY, fpga.hardware_id, transfer=transfer),)

    def _layer(self, round_index, layer_index):
        m = self.model
        routes = seeded_expert_routes(self.concurrency, m.num_experts, m.num_experts_per_tok,
            source_id="user_uniform_flash_gpu_fpga", root_seed=self.seed,
            moe_invocation_id=f"step-{round_index}:layer-{layer_index}:decode")
        shard = m.num_experts // self.chips
        graph = _ResourceGraph()

        def price(operation, rows):
            hw, specs = self.specs(operation, rows)
            return sum(predict(spec, hw, "operator_roofline").t_total_s for spec in specs)

        def service(operation, rows):
            return (((operation, rows), 1),)

        for tokens in self.batches:
            mappings = defaultdict(lambda: (Counter(), Counter()))
            for token in tokens:
                for expert in routes[token]:
                    sources, experts = mappings[expert // shard]
                    sources[token % 8] += 1
                    experts[expert] += 1
            for chip, (sources, experts) in sorted(mappings.items()):
                compute, hbm, ddr = ("compute", chip), ("hbm", chip), ("ddr", chip)
                input_stages = []
                for gpu_rank, rows in sorted(sources.items()):
                    pack = graph.add(service("gpu_gather", rows), (("gpu_compute", gpu_rank),))
                    receive = graph.add(service("wire", rows),
                        (("gpu_tx", gpu_rank // 2), ("chip_rx", chip)), pack)
                    write = graph.add(service("network_to_ddr", rows), (ddr,), receive)
                    input_stages.append(graph.add(service("ddr_to_buffer", rows), (ddr,), write))
                packed = graph.add(service("chip_gather", sum(sources.values())), (compute, hbm), *input_stages)
                # Each active expert loads its own two matrices. Multiple tokens
                # selecting the same expert in this batch share those weights.
                expert_counts = Counter(experts.values())
                work = tuple((("expert", rows), count) for rows, count in expert_counts.items())
                finished = graph.add(work, (compute, hbm), packed)
                for gpu_rank, rows in sorted(sources.items()):
                    packed_back = graph.add(service("chip_gather", rows), (compute, hbm), finished)
                    store = graph.add(service("hbm_to_ddr", rows), (hbm, ddr), packed_back)
                    send = graph.add(service("ddr_to_network", rows), (ddr,), store)
                    graph.add(service("wire", rows), (("chip_tx", chip), ("gpu_rx", gpu_rank // 2)), send)
        return graph.seconds(price)

    def layer_seconds(self, round_index):
        if type(round_index) is not int or round_index < 0:
            raise ValueError("decode round index must be a nonnegative integer")
        return tuple(self._layer(round_index, layer) for layer in range(self.model.num_hidden_layers))

    def __call__(self, round_index):
        return sum(self.layer_seconds(round_index))


def make_expert_estimator(model, gpu, fpga, *, concurrency, microbatches, cards, seed):
    """Build a callable returning seconds spent on the routed path of one decode round."""
    return _ExpertEstimator(model, gpu, fpga, concurrency, microbatches, cards, seed)
