"""Device peaks and launch-constrained peaks for physical stages."""

from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import DTYPE_BYTES, KernelCost
from astermind.engine.compute.uni3sim.src.kernel.model_contract import PredictionDiagnostics


def directional_l2_gap(hardware, operation, *, reads=True, writes=True):
    """Check only the ports that carry traffic in this stage."""
    for direction, required in (("read", reads), ("write", writes)):
        key = f"roofline_l2_{direction}_peak_bytes_per_s"
        if required and hardware.memory_subsystem[key] is None:
            return f"{operation} requires memory_subsystem.{key}"
    return None


def add_tiled_l2_bounds(times, hardware, total_bytes, write_bytes):
    """Price the two directions independently, without assuming a duplex rate."""
    if not 0 <= write_bytes <= total_bytes:
        raise ValueError("tiled writes must be part of the L2 request volume")
    read_peak, write_peak = hardware.projected_l2_peaks
    times["l2_read"] = (total_bytes - write_bytes) / read_peak
    times["l2_write"] = write_bytes / write_peak


def peak_prediction(times, *, limitations=()):
    """Attach diagnostics to one physical stage without introducing latency."""
    critical = max(times, key=times.__getitem__)
    duration = times[critical]
    diagnostics = PredictionDiagnostics(
        compute_time_s={k: t for k, t in times.items()
                        if k.startswith("compute_") or k in ("warp_issue", "scalar_aiv")},
        memory=(), memory_access_classes=(), memory_arbitration=(), pipeline=None,
        critical_path=(critical,), support_level="aggregate_only",
        limitations=limitations)
    return KernelCost(duration, {"upper_bound": duration}, 0., critical, times, diagnostics=diagnostics)


def dense_peak(spec, hardware, *, has_bias):
    """Count external operands once, without looking up a launch or a cache state."""
    b, m, n, k = (spec.shape[key] for key in ("b", "m", "n", "k"))
    dtype = spec.dtype
    out = spec.attributes["output_dtype"] if spec.attributes["output_dtype"] is not None else dtype
    matrices = b if spec.variant == "batched_gemm" else 1
    elements = b * m * n
    volume = (b * m * k + matrices * n * k) * DTYPE_BYTES[dtype] + elements * DTYPE_BYTES[out]
    extra = 0
    if spec.attributes["beta"] != 0:
        volume += elements * DTYPE_BYTES[out]
        extra += elements
    if has_bias:
        volume += n * DTYPE_BYTES[out]
        extra += elements
    role = hardware.dense_tensor_role_for_dtype(dtype)
    times = {"compute_tensor": 2 * elements * k / hardware.roofline_tensor_peak_for_role(role),
             "dram": volume / hardware.roofline_dram_peak_bytes_per_s}
    if extra:
        if "compute_fma" not in hardware._role_map:
            raise NotImplementedError(f"{hardware.hardware_id}: no declared compute_fma peak for beta or bias")
        times["compute_fma"] = extra / hardware.roofline_compute_peak_for_role("compute_fma")
    critical = max(times, key=times.__getitem__)
    duration = times[critical]
    return KernelCost(duration, {"operator_roofline": duration}, 0., critical, times)


def device_peak(hardware, role):
    """Return the full-device rate in operations or bytes per second."""
    if role.startswith("compute_tensor_"):
        return hardware.roofline_tensor_peak_for_role(role)
    if role.startswith("compute_"):
        return hardware.roofline_compute_peak_for_role(role)
    if role in ("warp_issue", "l1_cache", "smem"):
        return hardware.roofline_sm_resource_peak_per_s(role, hardware.num_compute_units)
    if role == "dram":
        return hardware.roofline_dram_peak_bytes_per_s
    if role in ("l2_read", "l2_write"):
        field = f"roofline_{role}_peak_bytes_per_s"
        rate = hardware.memory_subsystem[field]
        if rate is None:
            from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import MissingRatedBandwidth
            raise MissingRatedBandwidth(
                f"{hardware.hardware_id}: directional {role} demand requires memory_subsystem.{field}")
        return rate
    return hardware.resource_by_role(role).capacity


def stage_peak(hardware, demand, *, blocks, task_kind="generic", block_max=None, limitations=()):
    """Price one stage with an upper bound on its participating blocks.

    A block can use at most one unit's local pipes at a time. Multiple
    residents cannot multiply them. A persistent block can do many jobs,
    and a cluster's blocks are already included in the launch grid.
    """
    if blocks is None:
        if block_max is not None:
            raise ValueError("per-block demand requires a bounded stage")
        local = ()
    else:
        if type(blocks) is not int or blocks <= 0:
            raise ValueError("a bounded stage requires a positive block count")
        units = hardware.execution_units_for_task(task_kind)
        local = hardware.roofline_local_roles(task_kind)
        fraction = min(blocks, units) / units
    if block_max is not None:
        for role, amount in block_max.items():
            if role not in demand or not 0 < amount <= demand[role]:
                raise ValueError("per-block work must be within the matching stage demand")
    times = {}
    bounded = False
    for role, work in demand.items():
        if not work:
            times[role] = 0.
            continue
        peak = device_peak(hardware, role)
        if role not in local or role in ("dram", "xbar", "l2_cache", "l2_read", "l2_write"):
            times[role] = work / peak
            continue
        # A single block cannot pool its assigned work across units.
        # Take the tighter of the two bounds without charging a wave.
        duration = work / (peak * fraction)
        bounded |= fraction < 1
        if block_max is not None and role in block_max and block_max[role] * units > work:
            duration = max(duration, block_max[role] / (peak / units))
            bounded = True
        times[role] = duration
    scope = ("launch_limited_local_peak_without_scheduling" if bounded
             else "whole_device_peak_service_without_scheduling")
    return peak_prediction(times, limitations=(*limitations, scope))


def mapped_peak(inp, hardware, *, block_max=None):
    """Use the very same demand as the solver, before occupancy or service delays."""
    work = {c.resource_role: c.operations for c in inp.compute_demands if c.operations}
    demand = inp.demand_per_resource
    work["dram"] = demand["dram"]
    # AIV read ingress is carried by a path node, outside the scalar
    # demand ledger. L2 hits still cross this port. Mixed Cube/Vector
    # submissions can have different worker counts on their read paths.
    if inp.launch_task_kind in ("aiv", "mix_aiv"):
        ingress = sum(node.bytes for path in inp.memory_paths if path.access_kind == "read"
                      for node in path.nodes if node.resource_role == "mte2")
        if ingress:
            work["mte2"] = ingress
    if demand["l2_cache"]:
        directions = {"read": 0., "write": 0.}
        for path in inp.memory_paths:
            directions[path.access_kind] += sum(node.bytes for node in path.nodes if node.resource_role == "l2_cache")
        if sum(directions.values()) and all(
                hardware.memory_subsystem[f"roofline_l2_{key}_peak_bytes_per_s"]
                for key, volume in directions.items() if volume):
            for key, volume in directions.items():
                work["l2_" + key] = volume
        else:
            work["l2_cache"] = demand["l2_cache"]
    for role in ("l1_cache", "smem", "xbar", "mte3"):
        if demand[role] and role in hardware._role_map:
            work[role] = demand[role]
    return stage_peak(hardware, work, blocks=inp.work_blocks, task_kind=inp.launch_task_kind,
                      block_max=block_max, limitations=inp.limitations)
