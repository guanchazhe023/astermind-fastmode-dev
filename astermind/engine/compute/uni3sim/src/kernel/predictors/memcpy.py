"""Complete-spec device and host memory-copy prediction."""
import math

from astermind.engine.compute.uni3sim.src.kernel.kernel_base import KernelPredictor
from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import KernelType, KernelSpec
from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import _implicit_tile_work, transfer_memory_access_program
from astermind.engine.compute.uni3sim.src.kernel.memory_path_solver import logical_byte_copy_payload
from astermind.engine.compute.uni3sim.src.kernel.predictors.common import build_forward_demand, gpu_cache_scope_dram_bytes, prediction_from_ns, roofline_ns


_NATIVE_D2D_FLASH_ATTENTION_COPY = "native_d2d_flash_attention_copy"
_NATIVE_D2D_MEDIUM_FIELDS = (
    "memcpy_dtod_native_flash_attention_copy_medium_min_bytes",
    "memcpy_dtod_native_flash_attention_copy_medium_max_bytes",
    "memcpy_dtod_native_flash_attention_copy_medium_floor_ns",
)


def _native_d2d_copy_floor_ns(
        kernel: KernelSpec, hardware, generic_floor_ns: float,
        payload_bytes: int) -> float:
    """Apply the independently measured contiguous BF16 D2D residual."""
    algorithm = kernel.transfer.algorithm
    if algorithm == "maca_contiguous_bf16_graph_copy":
        # Exact medium payloads in bf16_dtod_copy_task_floor_maca_3_7_2.json.
        # The graph replay differential already contains one read and one
        # write. The configured fixed floor has both payload terms removed.
        if payload_bytes not in (256 * 1024, 1024 * 1024, 4 * 1024 * 1024):
            return generic_floor_ns
    elif algorithm != _NATIVE_D2D_FLASH_ATTENTION_COPY:
        return generic_floor_ns
    subsystem = hardware.memory_subsystem
    missing = tuple(name for name in _NATIVE_D2D_MEDIUM_FIELDS
                    if subsystem[name] is None)
    if missing:
        raise ValueError(
            "native FlashAttention D2D copy floor is incomplete: "
            f"{list(missing)!r}")
    minimum_bytes, maximum_bytes, medium_floor_ns = tuple(
        subsystem[name] for name in _NATIVE_D2D_MEDIUM_FIELDS)
    if (isinstance(minimum_bytes, bool)
            or not isinstance(minimum_bytes, int)
            or minimum_bytes <= 0):
        raise TypeError("native FlashAttention D2D minimum bytes is invalid")
    if (isinstance(maximum_bytes, bool)
            or not isinstance(maximum_bytes, int)
            or maximum_bytes < minimum_bytes):
        raise ValueError("native FlashAttention D2D byte range is invalid")
    if (isinstance(medium_floor_ns, bool)
            or not isinstance(medium_floor_ns, (int, float))
            or not math.isfinite(float(medium_floor_ns))
            or float(medium_floor_ns) <= 0):
        raise ValueError("native FlashAttention D2D medium floor is invalid")
    if minimum_bytes <= payload_bytes <= maximum_bytes:
        return max(generic_floor_ns, float(medium_floor_ns))
    return generic_floor_ns


def stream_copy_key(transfer) -> str:
    direction = transfer.direction.lower()
    if direction in ("d2d", "dtod", "device_to_device"):
        return "d2d"
    host = {"stream_copy_pinned": "pinned",
            "stream_copy_pageable": "pageable"}[transfer.algorithm]
    if direction in ("h2d", "host_to_device"):
        return f"h2d_{host}"
    if direction in ("d2h", "device_to_host") and host == "pinned":
        return "d2h_pinned"
    raise ValueError(
        f"no measured stream copy for {direction!r} from {host} memory")


def stream_memset_zero_peak(size, hardware):
    """Aligned device write, including the partial last sector, without command latency."""
    from astermind.engine.compute.uni3sim.src.kernel.predictors.peak import stage_peak

    volume = 32 * -(-size // 32)
    return stage_peak(hardware, {"dram": volume, "l2_write": volume}, blocks=None)


def stream_memset_zero_seconds(size, hardware):
    """SM90 aligned stream zero write; command acceptance latency is unmeasured."""
    sectors = 32 * -(-size // 32)
    return sectors / min(hardware.resource_by_role("l2_cache").capacity,
        hardware.resource_by_role("dram").capacity,
        hardware.dram_write_capacity_per_clk * hardware.nominal_dram_freq_hz)


def _cost(kernel: KernelSpec, hardware, include_latency: bool) -> float:
    transfer = kernel.transfer
    if transfer.algorithm == "stream_memset":
        if not include_latency:
            return 1e9 * stream_memset_zero_peak(transfer.bytes, hardware).t_total_s
        return 1e9 * stream_memset_zero_seconds(transfer.bytes, hardware)
    if transfer.algorithm == "fpga_engram_hbm_read":
        if include_latency:
            raise NotImplementedError("FPGA Engram indexed read has no bound native service")
        # The packed records are logical HBM reads into the response path.
        # A first-record HBM latency is independent of unknown indexed burst efficiency.
        return (1e9 * transfer.bytes / hardware.resource_by_role("dram").capacity
                + hardware.fpga_execution["hbm_latency_ns"])
    payload_bytes = _implicit_tile_work(
        kernel, hardware, transfer_memory_access_program, logical_byte_copy_payload)
    if transfer.communication == "protobridge_surrogate":
        from astermind.engine.compute.uni3sim.src.kernel.predictors.protobridge.adapter import host_transfer_ns
        return host_transfer_ns(transfer, hardware, payload_bytes)
    if transfer.communication == "communication_roofline":
        include_latency = False
    if not include_latency and not payload_bytes:
        return 0.
    if transfer.algorithm == "d2d_dram_payload_bound":
        return 1e9 * 2 * payload_bytes / hardware.roofline_dram_peak_bytes_per_s
    if (hardware.is_specification_projection and not include_latency and transfer.algorithm in ("dma", "stream_copy")
            and transfer.direction == "d2d" and transfer.link == "dram"):
        # The declared DRAM-payload model counts a source read and destination write.
        return 1e9 * 2 * payload_bytes / hardware.roofline_dram_peak_bytes_per_s
    if transfer.algorithm == "aclrt_sdma_d2d":
        from astermind.engine.compute.uni3sim.src.kernel.memory_backend import resolve_copy_payload_time
        startup_ns, bytes_per_s = hardware.aclrt_sdma_d2d_parameters(payload_bytes)
        engine_s = payload_bytes / bytes_per_s
        # A separately modelled memory path can delay this one DMA task.
        return 1e9 * max(engine_s, resolve_copy_payload_time(engine_s)) + (startup_ns if include_latency else 0.0)
    if transfer.algorithm == "fpga_staging":
        if include_latency:
            raise NotImplementedError("FPGA staging controller/DMA startup is unbound; only explicit DDR bandwidth work is available")
        seconds = payload_bytes / hardware.resource_by_role("ddr").capacity
        if transfer.direction == "hbm_to_ddr":
            seconds = max(seconds, payload_bytes / hardware.resource_by_role("dram").capacity)
            seconds += hardware.fpga_execution["hbm_latency_ns"] / 1e9
        return seconds * 1e9
    if include_latency and transfer.algorithm == "stream_copy_bulk_d2d":
        return hardware.bulk_stream_d2d_service_ns(payload_bytes)
    if include_latency and transfer.algorithm.startswith("stream_copy"):
        # Measured cost of one eager cudaMemcpyAsync between kernels on the
        # same stream (latency and payload together).
        return hardware.stream_memcpy_service_ns(
            stream_copy_key(transfer), payload_bytes)
    direction = transfer.direction.lower()
    if direction in ("d2d", "dtod", "device_to_device"):
        if (not include_latency and hardware.kernel_memory_model == "gpu_mshr"
                and hardware.memory_subsystem["roofline_l2_read_peak_bytes_per_s"] is not None):
            # A D2D copy must read and write each byte at the cache interface.
            # Up to one L2 of input may already reside there, and one L2 of
            # dirty output may remain at completion if the hardware permits.
            rates = hardware.memory_subsystem
            dram_bytes = gpu_cache_scope_dram_bytes(kernel, hardware, payload_bytes, payload_bytes)
            dram_ns = roofline_ns(build_forward_demand(0, 0, True, {}), hardware, dram_bytes)
            return max(dram_ns,
                1e9 * payload_bytes / rates["roofline_l2_read_peak_bytes_per_s"],
                1e9 * payload_bytes / rates["roofline_l2_write_peak_bytes_per_s"])
        read_bandwidth = hardware.dram_capacity_for_access(
            "read",
            active_units=hardware.num_compute_units,
            sm_freq_hz=hardware.nominal_sm_freq_hz,
            dram_freq_hz=hardware.nominal_dram_freq_hz,
        )
        write_bandwidth = hardware.dram_capacity_for_access(
            "write",
            active_units=hardware.num_compute_units,
            sm_freq_hz=hardware.nominal_sm_freq_hz,
            dram_freq_hz=hardware.nominal_dram_freq_hz,
        )
        from astermind.engine.compute.uni3sim.src.kernel.memory_backend import resolve_copy_payload_time
        payload_time_s = payload_bytes * (1.0 / read_bandwidth + 1.0 / write_bandwidth)
        transfer_time_ns = resolve_copy_payload_time(payload_time_s) * 1e9
        if include_latency:
            configured_latency = hardware.memory_subsystem[
                "memcpy_dtod_floor_ns"]
            if configured_latency is None:
                raise KeyError(
                    "MEMCPY requires memory_subsystem.memcpy_dtod_floor_ns")
            latency = _native_d2d_copy_floor_ns(
                kernel, hardware, float(configured_latency), payload_bytes)
        else:
            latency = 0.0
    elif direction in ("h2d", "d2h", "host_to_device", "device_to_host"):
        bandwidth = hardware.interconnect["pcie_bw_bytes_s"]
        if bandwidth is None:
            raise KeyError("MEMCPY requires interconnect.pcie_bw_bytes_s")
        transfer_time_ns = payload_bytes / bandwidth * 1e9
        if include_latency:
            latency = hardware.interconnect["pcie_latency_ns"]
            if latency is None:
                raise KeyError("MEMCPY requires interconnect.pcie_latency_ns")
        else:
            latency = 0.0
    else:
        raise ValueError(f"unknown MEMCPY direction: {transfer.direction!r}")
    return transfer_time_ns + float(latency)


class MemcpyPredictor(KernelPredictor):
    kind = KernelType.MEMCPY

    def two_step(self, kernel: KernelSpec, hardware):
        return prediction_from_ns(_cost(kernel, hardware, True), "memcpy")

    def operator_roofline(self, kernel: KernelSpec, hardware):
        return prediction_from_ns(_cost(kernel, hardware, False), "memcpy")
