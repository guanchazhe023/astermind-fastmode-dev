"""Complete-spec KV cache tier load and eviction prediction."""

from astermind.engine.compute.uni3sim.src.kernel.kernel_base import KernelPredictor
from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import KernelType, KernelSpec
from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import transfer_memory_access_program
from astermind.engine.compute.uni3sim.src.kernel.memory_path_solver import logical_byte_copy_payload
from astermind.engine.compute.uni3sim.src.kernel.predictors.common import prediction_from_ns


class KVOffloadPredictor(KernelPredictor):
    kind = KernelType.KV_OFFLOAD

    def _latency(self, kernel: KernelSpec, hardware, include_latency: bool) -> float:
        transfer = kernel.transfer
        payload_bytes = logical_byte_copy_payload(
            transfer_memory_access_program(kernel, hardware))
        if transfer.communication == "protobridge_surrogate":
            from astermind.engine.compute.uni3sim.src.kernel.predictors.protobridge.adapter import host_transfer_ns
            return host_transfer_ns(transfer, hardware, payload_bytes)
        if transfer.link == "nvlink_c2c":
            return 1e9 * payload_bytes / hardware.c2c_bandwidth_bytes_s(transfer)
        link = transfer.link.lower()
        bandwidth_key = f"{link}_bw_bytes_s"
        latency_key = f"{link}_latency_ns"
        if link not in ("pcie", "nvlink"):
            raise ValueError(f"unknown KV_OFFLOAD link: {transfer.link!r}")
        if not payload_bytes and (not include_latency or transfer.communication == "communication_roofline"):
            return 0.
        bandwidth = hardware.interconnect[bandwidth_key]
        if bandwidth is None:
            raise KeyError(f"KV_OFFLOAD requires interconnect.{bandwidth_key}")
        latency = 0.0
        if include_latency and transfer.communication is None:
            latency_value = hardware.interconnect[latency_key]
            if latency_value is None:
                raise KeyError(f"KV_OFFLOAD requires interconnect.{latency_key}")
            latency = float(latency_value)
        return latency + payload_bytes / float(bandwidth) * 1e9

    def two_step(self, kernel: KernelSpec, hardware):
        return prediction_from_ns(self._latency(kernel, hardware, True), "kv_offload")

    def operator_roofline(self, kernel: KernelSpec, hardware):
        return prediction_from_ns(self._latency(kernel, hardware, False), "kv_offload")
