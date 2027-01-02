"""Deterministic worker-aware tile pipeline evaluator."""

from astermind.engine.compute.uni3sim.src.kernel.prediction_cache import (
    _current_plan_storage, has_prediction_preparation, runtime_lru_cache, RuntimeCache,
)

from array import array
import ctypes
from functools import lru_cache, wraps
import struct
from types import MappingProxyType

from collections import OrderedDict
import dataclasses
import heapq
import itertools
import math
import threading

import numpy as np

from astermind.engine.compute.uni3sim.src.kernel._numeric import _library
from astermind.engine.compute.uni3sim.src.kernel._service_program import _Scalar, _SEQUENCE_LAYOUTS, lower_chain, lowering_services
from astermind.engine.compute.uni3sim.src.kernel.model_contract import (
    ATTENTION_CTA_LOCAL_BARRIER,
    AttentionPipelineEnvelope,
    BarrierPipelineEnvelope,
    MemoryDiagnostics,
    PipelineBuffer,
    PipelineDiagnostics,
    PipelinePlan,
    PipelineWorkPlan,
    PipelineTask,
    PipelineTaskDemand,
    PipelineTaskDiagnostic,
    PipelineTaskProgram,
    PipelineTaskProgramDemand,
    PipelineTaskSequence,
    PipelineStage,
    PipelineStageDemand,
    PipelineTaskSequenceDemand,
    _WorkerTaskOrder,
    _reuse_pipeline_task_stages,
)


@lru_cache(maxsize=1)
def _row_solver():
    solve = _library("maxplus").midlayer_maxplus_rows
    solve.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_char_p,
                      ctypes.c_void_p, ctypes.c_void_p)
    solve.restype = ctypes.c_int
    return solve


@dataclasses.dataclass(frozen=True, slots=True)
class _MaxPlusProgram:
    """Immutable row dependencies. The numeric service vector is never retained."""

    width: int
    code: bytes

    def transition(self, prices):
        return tuple(map(tuple, self.transition_array(prices).tolist()))

    def transition_array(self, prices):
        width = self.width
        if (type(width) is not int or not 0 < width < 2**31
                or type(self.code) is not bytes):
            raise ValueError("invalid max-plus program layout")
        count, remainder = divmod(len(self.code) - 4 * width, 16)
        if remainder or not 0 <= count < 2**31 - width:
            raise ValueError("invalid max-plus program length")
        values = array("d", prices)
        if not 0 < len(values) < 2**31:
            raise ValueError("invalid max-plus service count")
        result = np.empty((width, width), dtype=np.float64)
        status = _row_solver()(width, count, len(values), self.code,
                               values.buffer_info()[0], result.ctypes.data)
        if status == 3:
            raise MemoryError("max-plus transition workspace")
        if status:
            raise ValueError(f"invalid max-plus dependency or service (status {status})")
        result.setflags(write=False)
        return result


class _MaxPlusRows:
    """Build max(A, B, C) + service rows, starting at the identity."""

    def __init__(self, width):
        self.width = width
        self.code = bytearray()

    def after(self, price_index, first, second=None, third=None):
        index = self.width + len(self.code) // 16
        self.code.extend(struct.pack("=4i", first,
            first if second is None else second, first if third is None else third, price_index))
        return index

    def program(self, outputs):
        if len(outputs) != self.width:
            raise ValueError("max-plus transition needs one output per row")
        rows = struct.pack(f"={self.width}i", *outputs)
        return _MaxPlusProgram(self.width, bytes(self.code) + rows)


def single_panel_cta_overlap_time(plan, active_units):
    """Compatibility entry for the source-level one-buffer prototype."""
    return source_cta_overlap_time(plan, active_units, 1)


def source_cta_overlap_time(plan, active_units, buffer_slots, *, ingress_latency_s=0.0,
                            entry_latency_s=0.0, serialize_operand_reads=False,
                            matrix_inflight_groups=1, shared_dram_diagnostics=None,
                            prefetch_panels=None, refill_matrix_wait_groups=None,
                            pool_dram_bandwidth=False, operand_dram_partition=None):
    """Tile-level SM resource queue with bounded K prefetch and ordered dots.

    Read bursts must already use a full SM's share of global bandwidth.
    Other resolved costs retain the resident-lane budget and are rescaled to
    full SM service. Uniform SM assignment and ready-operation FIFO are
    analytical assumptions. An optional input-latency estimate ties shared
    ingress service to data arrival instead of early capacity reservation.
    No warp/instruction scheduling is reconstructed.

    serialize_operand_reads is a coarse dependency envelope: all shared
    operand reads of one K panel precede its dot. The default retains the
    earlier capacity envelope that overlaps their services. Neither endpoint
    reconstructs the compiler's possible sub-panel register pipeline.

    An explicitly bound asynchronous matrix queue can issue ordered K groups
    before earlier groups retire. Operand slots and preparation queue entries
    remain owned until the consuming group completes. No new completion price
    is inferred from the queue's capacity.

    Optional resolved memory diagnostics add the HWSpec shared directional
    DRAM constraint. This remains a whole-burst FIFO approximation, with the
    old path service retained. DRAM contention delays only that branch's
    return; coherent L2 stores can retire while downstream writes still
    occupy the shared DRAM server. No packet or cache-state replay is inferred.

    An explicit source producer window separates initial prefill from storage
    capacity. Each K issue then passes its matrix wait before replenishing one
    panel and advancing CTA loop control. Physical slots remain completion
    released; a passing matrix wait alone cannot overwrite a live operand.

    Optional pooled DRAM gives outstanding transfers equal per-request shares
    of one device capacity, reclaiming idle SM shares. Identical SM profiles
    advance together with their physical multiplicity. This is a fluid
    arbitration approximation, not measured native packet/queue ordering.
    L2 directions retain their previous model and are not newly serialized.

    An optional operand partition carries (B L2 bytes per K panel, A DRAM/L2
    fraction, B DRAM bytes per panel). A follows each CTA's valid rows while
    B retains its source N-tile footprint. These are conserved traffic facts,
    not new service rates or observed per-CTA cache hits. Each K panel still
    joins A/B through the same aggregate request and shared hardware ports.
    """
    if (not isinstance(plan, PipelinePlan) or any(isinstance(v, bool)
            or not isinstance(v, int) or v <= 0
            for v in (active_units, buffer_slots, matrix_inflight_groups))):
        raise ValueError("resolved source plan and positive SM/buffer counts required")
    if any(isinstance(v, bool) or not isinstance(v, (int, float))
           or not math.isfinite(v) or v < 0 for v in (ingress_latency_s, entry_latency_s)):
        raise ValueError("source dependency latencies must be finite nonnegative times")
    if not isinstance(serialize_operand_reads, bool):
        raise ValueError("source operand ordering must be explicit boolean")
    if not isinstance(pool_dram_bandwidth, bool) or (
            pool_dram_bandwidth and shared_dram_diagnostics is None):
        raise ValueError("pooled source DRAM requires resolved memory diagnostics")
    if operand_dram_partition is not None:
        if (not pool_dram_bandwidth or not isinstance(operand_dram_partition,tuple)
                or len(operand_dram_partition)!=3
                or any(isinstance(v,bool) or not isinstance(v,(int,float))
                       or not math.isfinite(v) for v in operand_dram_partition)):
            raise ValueError("source operand partition requires pooled DRAM and explicit finite traffic")
        b_l2_bytes,a_dram_fraction,b_dram_bytes=operand_dram_partition
        if b_l2_bytes<=0 or not 0<=a_dram_fraction<=1 or not 0<=b_dram_bytes<=b_l2_bytes:
            raise ValueError("source operand partition must conserve physical byte domains")
    source_producer = prefetch_panels is not None
    if source_producer != (refill_matrix_wait_groups is not None):
        raise ValueError("source producer prefill and matrix wait must be bound together")
    if source_producer:
        if (isinstance(prefetch_panels, bool) or not isinstance(prefetch_panels, int)
                or not 1 <= prefetch_panels <= buffer_slots
                or isinstance(refill_matrix_wait_groups, bool)
                or not isinstance(refill_matrix_wait_groups, int)
                or refill_matrix_wait_groups < 0
                or refill_matrix_wait_groups + 1 != matrix_inflight_groups
                or matrix_inflight_groups <= 1):
            raise ValueError("source producer requires bounded prefill and its async matrix wait")
    initial_panels = prefetch_panels if source_producer else buffer_slots
    memory_paths = {}
    if shared_dram_diagnostics is not None:
        if (not isinstance(shared_dram_diagnostics, tuple)
                or any(not isinstance(m, MemoryDiagnostics) for m in shared_dram_diagnostics)):
            raise ValueError("source DRAM sharing requires resolved memory diagnostics")
        for memory in shared_dram_diagnostics:
            key = f"memory:{memory.path_name}"
            if key in memory_paths:raise ValueError("duplicate source memory path")
            if (memory.rate_unit != "transactions"
                    or tuple(n.resource_role for n in memory.nodes)
                    not in (("l2_cache",), ("l2_cache", "dram"))):
                raise ValueError("source DRAM sharing requires the explicit L2/DRAM hierarchy")
            for node in memory.nodes:
                values = (node.transactions, node.service_capacity_per_s,
                          node.capacity_time_s, node.unloaded_latency_s)
                if (any(isinstance(v, bool) or not isinstance(v, (int, float))
                        or not math.isfinite(v) for v in values)
                        or any(v <= 0 for v in values[:3]) or values[3] < 0):
                    raise ValueError("source DRAM sharing requires positive finite node work/service")
            memory_paths[key] = memory
    preparation_slots = None
    for buffer in plan.buffers:
        if buffer.scope != "worker" or buffer.release != "completion":
            raise ValueError("source evaluator requires private completion-released buffers")
        pair = buffer.producer_stage, buffer.consumer_stage
        if pair in (("operand_load", "matrix"), ("operand_load", "operand_shared_read")):
            if buffer.slots != buffer_slots:raise ValueError("source operand window disagrees")
        elif pair == ("matrix_preparation_issue", "matrix"):
            if preparation_slots is not None:raise ValueError("duplicate preparation queue")
            preparation_slots = buffer.slots
        else:raise ValueError("unsupported source buffer cannot be omitted")
    if matrix_inflight_groups > 1:
        if serialize_operand_reads:
            raise ValueError("async matrix groups require a shared-operand consumer")
        if preparation_slots != matrix_inflight_groups:
            raise ValueError("async matrix groups require their bound preparation queue")
    scale = active_units / plan.worker_count
    profiles = {}
    def dram_service(stage, occupancy):
        if shared_dram_diagnostics is None or stage.name not in (
                "operand_load", "source_post_read", "output_store"):
            return None, 0.0
        memory = memory_paths[stage.resource]
        if memory.access_kind != ("write" if stage.name == "output_store" else "read"):
            raise ValueError("source memory stage direction disagrees with its diagnostics")
        if len(memory.nodes) == 1:return None, 0.0
        l2, dram = memory.nodes
        base = (l2.capacity_time_s if memory.access_kind == "write" else
                max(n.transactions / n.service_capacity_per_s for n in memory.nodes))
        if base <= 0:raise ValueError("source memory burst has no physical byte work")
        fraction = occupancy / (base * active_units)
        transactions = dram.transactions * fraction
        if operand_dram_partition is not None and stage.name == "operand_load":
            a_l2_bytes = l2.bytes*fraction-b_l2_bytes
            if a_l2_bytes<=0:
                raise ValueError("source operand partition lost positive valid-row A work")
            transactions = (a_l2_bytes*a_dram_fraction+b_dram_bytes)/(dram.bytes/dram.transactions)
        rate = dram.service_capacity_per_s / (1 if pool_dram_bandwidth else active_units)
        busy = transactions / rate
        completion = max(busy, min(1.0, transactions) * dram.unloaded_latency_s
            + max(transactions - 1.0, 0.0) / rate)
        prefix = min(1.0, l2.transactions * fraction) * l2.unloaded_latency_s
        # Under changing shares, the final transaction's propagation starts
        # when all but its byte work has been served. It cannot be a fixed
        # delay appended after the last byte's service completes.
        if pool_dram_bandwidth:
            return (busy,min(1.0,transactions)/rate,
                min(1.0,transactions)*dram.unloaded_latency_s), prefix
        return PipelineStage("source_dram_service", "source_shared_dram",
            completion, occupancy_s=busy), prefix
    def profile(sequence):
        key = id(sequence)
        if key in profiles:return profiles[key]
        if not isinstance(sequence, PipelineTaskSequence):raise ValueError("source CTA sequence required")
        tasks = sequence.tasks
        if tuple(t.name for t in tasks) not in (
                ("first_k_tile", "remaining_k_tiles", "store"), ("first_k_tile", "store")):
            raise ValueError("source requires K loop followed by output")
        first = tasks[0]; store = tasks[-1]; steady = tasks[1] if len(tasks) == 3 else first
        required = {"operand_load", "matrix"}
        optional = {"operand_shared_ingress_bound", "operand_shared_read", "operand_shared", "matrix_preparation_issue", "operand_copy_issue"}
        first_names = {v.name for v in first.stages};steady_names = {v.name for v in steady.stages}
        if (not required <= first_names or not required <= steady_names
                or first_names - required - optional - {"source_entry_issue"}
                or steady_names - required - optional - ({"source_entry_issue"} if len(tasks) == 2 else set())
                or first_names - {"source_entry_issue"} != steady_names - {"source_entry_issue"}
                or {v.name for v in store.stages} - {"source_post_read", "source_post_compute"}
                    not in ({"output_store"}, {"output_shared", "output_store"})
                or (("source_post_read" in {v.name for v in store.stages})
                    != ("source_post_compute" in {v.name for v in store.stages}))
                or {"operand_shared_read", "operand_shared"} <= first_names):
            raise ValueError("unsupported source stage work cannot be omitted")
        if ("matrix_preparation_issue" in first_names) != (preparation_slots is not None):
            raise ValueError("source preparation work and queue must be bound together")
        if matrix_inflight_groups > 1 and not (
                {"operand_shared_read", "operand_shared"} & first_names):
            raise ValueError("async matrix groups require explicit shared-consumer work")
        steps = 1 + (steady.repeat_count if len(tasks) == 3 else 0)
        def stages(task):
            result = []
            for v in task.stages:
                factor = 1 if v.name in ("operand_load", "source_post_read") else scale
                duration = v.duration_s * factor
                occupancy = (v.duration_s if v.occupancy_s is None else v.occupancy_s) * factor
                dram, prefix = dram_service(v, occupancy)
                if pool_dram_bandwidth and dram is not None and v.name != "output_store":
                    # Replace the old static DRAM share inside the read path;
                    # otherwise its fixed reservation would prevent reclaim.
                    # Preserve the full original L2 branch and its latency.
                    memory = memory_paths[v.resource]
                    l2, _ = memory.nodes
                    old_base = max(n.transactions / n.service_capacity_per_s for n in memory.nodes)
                    fraction = occupancy / (old_base * active_units)
                    transactions = l2.transactions * fraction
                    rate = l2.service_capacity_per_s / active_units
                    occupancy = transactions / rate
                    duration = max(occupancy, min(1.0, transactions) * l2.unloaded_latency_s
                        + max(transactions - 1.0, 0.0) / rate)
                result.append((v.name, duration, occupancy, dram, prefix))
            return tuple(result)
        value = steps, stages(first), stages(steady), stages(store)
        profiles[key] = value
        return value
    if (any(not isinstance(p, PipelineTaskProgram) for p in plan.tasks)
            or sorted(w for p in plan.tasks for w in p.physical_workers) != list(range(plan.worker_count))):
        raise ValueError("source programs must cover every physical CTA worker exactly once")
    by_sm = [[] for _ in range(active_units)]
    for program in plan.tasks:
        order = program.order * program.repeat_count + program.tail_order
        jobs = tuple(profile(sequence) for index in order
            for sequence in (program.patterns[index],) for _ in range(sequence.repeat_count))
        for worker in program.physical_workers:
            by_sm[worker % active_units].extend((i * plan.worker_count + worker, job)
                for i, job in enumerate(jobs))
    dram_work_by_job = {};expected_dram_total = 0.0
    maximum = 0.0;residents = math.ceil(plan.worker_count / active_units)
    ports = {"operand_load":"read", "operand_shared_ingress_bound":"shared",
        "matrix":"tensor", "operand_shared_read":"shared", "operand_shared":"shared",
        "output_shared":"shared", "output_store":"write", "source_entry_issue":"issue",
        "matrix_preparation_issue":"issue", "source_post_read":"read",
        "source_post_compute":"vector", "operand_copy_issue":"issue"}
    grouped_profiles = {}
    for ordered in by_sm:
        jobs = tuple(job for _, job in sorted(ordered))
        if not jobs:continue
        # Run-length keys avoid repeatedly hashing long homogeneous CTA runs.
        key = tuple((job, sum(1 for _ in run)) for job, run in itertools.groupby(jobs))
        if key in grouped_profiles:
            previous, count = grouped_profiles[key]
            grouped_profiles[key] = previous, count + 1
        else:grouped_profiles[key] = jobs, 1
    batches = ((tuple(grouped_profiles.values()),) if pool_dram_bandwidth else
        tuple(((jobs, count),) for jobs, count in grouped_profiles.values()))
    for batch in batches:
        expected_dram_busy = 0.0
        if shared_dram_diagnostics is not None:
            for jobs, multiplicity in batch:
                for job, run in itertools.groupby(jobs):
                    count = sum(1 for _ in run)
                    if job not in dram_work_by_job:
                        steps, first, steady, store = job
                        def busy(stages):
                            return math.fsum((m[0] if pool_dram_bandwidth else m.occupancy_s)
                                for _,_,_,m,_ in stages if m is not None)
                        dram_work_by_job[job] = busy(first) + (steps-1)*busy(steady) + busy(store)
                    expected_dram_busy += count * multiplicity * dram_work_by_job[job]
            expected_dram_total += expected_dram_busy
        queue = [];next_job = [0]*len(batch);serial = 0;contexts = {};finished = 0.0;completed = 0
        context_serial = 0
        availability = {(group,port):0.0 for group in range(len(batch)) for port in ports.values()}
        availability[0,"source_shared_dram"] = 0.0
        memory_operations = {}
        actual_dram_busy = 0.0
        dram_pending = [];dram_weight = 0;dram_clock = 0.0;dram_at = 0.0
        pooled_operations = {};dram_occupied_s = 0.0
        def push(at, event, index, panel=0):
            nonlocal serial
            heapq.heappush(queue, (at, serial, event, index, panel));serial += 1
        def finish_pooled(at, operation):
            request = pooled_operations[operation]
            if request["service_done"] and (request["name"] == "output_store" or request["latency_done"]):
                if request["name"] != "output_store":
                    push(max(at,request["baseline_finish"]),"finish:"+request["name"],
                        request["context"],request["panel"])
                del pooled_operations[operation]
        def load_next(at, index):
            context = contexts[index]
            if context["next_load"] < context["steps"]:
                panel = context["next_load"];context["next_load"] += 1
                context["done"][panel] = set()
                first = "operand_copy_issue" if "operand_copy_issue" in context["first"] else "operand_load"
                push(at,"start:"+first,index,panel)
        def panel_ready(at,index,panel):
            context=contexts[index]
            required={"operand_load"}
            required.update(n for n in ("operand_shared_ingress_bound","operand_copy_issue")
                if n in context["first"])
            if required<=context["done"][panel]:
                context["ready"].add(panel);prepare_ready(at,index)
        def launch_prefetch(at,index):
            context=contexts[index]
            if context["launched"] or not context["entry_issue_done"] or not context["entry_data_done"]:return
            context["launched"]=True
            for _ in range(min(initial_panels,context["steps"])):load_next(at,index)
        def advance_producer(at, index):
            context = contexts[index]
            if not source_producer or not context["issue_waiting"]:return
            if context["pending"] > refill_matrix_wait_groups:return
            if (context["next_load"] < context["steps"]
                    and context["next_load"] - context["completed"] >= buffer_slots):return
            load_next(at, index)
            context["issue_waiting"] = False
            context["control_panel"] += 1
            prepare_ready(at, index)
        def consume_ready(at, index):
            context = contexts[index]
            while context["pending"] < matrix_inflight_groups:
                panel = context["consume"]
                if source_producer and panel != context["control_panel"]:return
                if panel == context["steps"] or panel not in context["ready"]:return
                if "operand_shared_read" in context["first"]:read = "operand_shared_read"
                elif "operand_shared" in context["first"]:read = "operand_shared"
                else:read = None
                if serialize_operand_reads:
                    if read is None:context["read_done"].add(panel)
                    elif panel not in context["read_started"]:
                        context["read_started"].add(panel)
                        push(at, "start:"+read, index, panel)
                    if panel not in context["read_done"]:return
                if panel not in context["prepared"]:return
                context["pending"] += 1;context["consume"] += 1
                push(at, "start:matrix", index, panel)
                if not serialize_operand_reads:
                    if read is None:context["read_done"].add(panel)
                    else:push(at, "start:"+read, index, panel)
        def prepare_ready(at, index):
            context = contexts[index]
            while context["prepare"] in context["ready"]:
                panel = context["prepare"]
                if source_producer and panel > context["control_panel"]:break
                if "matrix_preparation_issue" in context["first"]:
                    if context["preparing"] == preparation_slots:break
                    context["preparing"] += 1;push(at,"start:matrix_preparation_issue",index,panel)
                else:context["prepared"].add(panel)
                context["prepare"] += 1
            consume_ready(at,index)
        def admit(at, group):
            nonlocal context_serial
            jobs, _ = batch[group]
            if next_job[group] == len(jobs):return
            job = next_job[group];next_job[group] += 1
            index = context_serial;context_serial += 1;steps,first,steady,store = jobs[job]
            contexts[index] = dict(steps=steps,first={n:(d,o,m,p) for n,d,o,m,p in first},
                steady={n:(d,o,m,p) for n,d,o,m,p in steady},store={n:(d,o,m,p) for n,d,o,m,p in store},
                consume=0,completed=0,pending=0,prepare=0,preparing=0,next_load=0,
                control_panel=0,issue_waiting=False,
                group=group,
                launched=False,entry_issue_done=False,entry_data_done=entry_latency_s==0,
                done={},ready=set(),prepared=set(),read_started=set(),read_done=set(),matrix_done=set())
            if "source_entry_issue" in contexts[index]["first"]:push(at,"start:source_entry_issue",index)
            else:
                contexts[index]["entry_issue_done"]=True
                if entry_latency_s:push(at+entry_latency_s,"finish:source_entry_data",index)
                launch_prefetch(at,index)
        for group,(jobs,_) in enumerate(batch):
            for _ in range(min(residents,len(jobs))):admit(0.0,group)
        while queue or dram_pending:
            next_dram = (dram_at + max(0.0, dram_pending[0][0]-dram_clock)*dram_weight
                if dram_pending else math.inf)
            at = min(queue[0][0] if queue else math.inf,next_dram)
            if pool_dram_bandwidth:
                if dram_weight:
                    elapsed = max(0.0,at-dram_at)
                    dram_clock += elapsed/dram_weight;dram_occupied_s += elapsed
                dram_at = at
                if next_dram <= (queue[0][0] if queue else math.inf):
                    deadline,_,weight,operation,endpoint = heapq.heappop(dram_pending)
                    dram_clock = max(dram_clock, deadline)
                    if endpoint == "last_transaction":
                        push(at+pooled_operations[operation]["propagation"],
                            "finish:source_dram_latency",operation)
                    elif endpoint == "service":
                        dram_weight -= weight
                        pooled_operations[operation]["service_done"] = True
                        finish_pooled(at,operation)
                    else:raise ValueError("unknown pooled DRAM endpoint")
                    continue
            at,_,event,index,panel = heapq.heappop(queue)
            if event == "finish:source_dram_latency":
                pooled_operations[index]["latency_done"] = True;finish_pooled(at,index)
                continue
            if event == "start:source_shared_dram":
                context_index, name, panel, baseline_finish, service, group = memory_operations.pop(index)
                weight = batch[group][1]
                if pool_dram_bandwidth:
                    busy,last_packet,propagation = service
                    pooled_operations[index] = dict(context=context_index,name=name,panel=panel,
                        baseline_finish=baseline_finish,propagation=propagation,
                        latency_done=False,service_done=False)
                    if name != "output_store":
                        heapq.heappush(dram_pending,(dram_clock+max(0.0,busy-last_packet),
                            serial,weight,index,"last_transaction"));serial += 1
                    heapq.heappush(dram_pending,(dram_clock+busy,serial,
                        weight,index,"service"));serial += 1
                    dram_weight += weight
                else:
                    busy = service.occupancy_s
                    port = 0,service.resource
                    start = max(at, availability[port])
                    availability[port] = start + service.occupancy_s
                    if name != "output_store":
                        push(max(baseline_finish, start + service.duration_s),
                            "finish:"+name, context_index, panel)
                actual_dram_busy += busy * weight
                continue
            context = contexts[index]
            group = context["group"]
            action,name = event.split(":",1)
            if action == "start":
                table = context["store"] if name in ("output_shared","output_store",
                    "source_post_read","source_post_compute") else (
                    context["first"] if panel == 0 else context["steady"])
                duration,occupancy,dram,prefix = table[name];port = group,ports[name]
                start = max(at,availability[port]);availability[port] = start+occupancy
                if name == "operand_copy_issue":
                    # Transport may begin with the first issued copy, while
                    # the full panel still needs all copy instructions issued.
                    push(start,"start:operand_load",index,panel)
                if source_producer and name == "matrix":
                    push(start,"finish:source_matrix_issue",index,panel)
                if dram is None:
                    push(start+duration,"finish:"+name,index,panel)
                else:
                    operation = serial
                    memory_operations[operation] = index, name, panel, start+duration, dram, group
                    push(start+prefix,"start:source_shared_dram",operation)
                    if name == "output_store":push(start+duration,"finish:"+name,index,panel)
                if name == "source_entry_issue" and entry_latency_s:
                    push(start+entry_latency_s,"finish:source_entry_data",index)
                if name == "operand_load" and "operand_shared_ingress_bound" in table:
                    push(start+ingress_latency_s,"start:operand_shared_ingress_bound",index,panel)
            elif action == "finish":
                if name == "source_matrix_issue":
                    if panel != context["control_panel"] or context["issue_waiting"]:
                        raise ValueError("source producer control order violated")
                    context["issue_waiting"] = True;advance_producer(at,index)
                elif name == "source_entry_issue":
                    context["entry_issue_done"]=True;launch_prefetch(at,index)
                elif name == "source_entry_data":
                    context["entry_data_done"]=True;launch_prefetch(at,index)
                elif name in ("operand_load","operand_shared_ingress_bound","operand_copy_issue"):
                    context["done"][panel].add(name)
                    panel_ready(at,index,panel)
                elif name == "matrix_preparation_issue":
                    context["prepared"].add(panel);consume_ready(at,index)
                elif name in ("matrix","operand_shared_read","operand_shared"):
                    (context["matrix_done"] if name == "matrix" else context["read_done"]).add(panel)
                    if serialize_operand_reads and name != "matrix":consume_ready(at,index)
                    if panel in context["matrix_done"] and panel in context["read_done"]:
                        if panel != context["completed"]:raise ValueError("source accumulator order violated")
                        context["completed"] += 1;context["pending"] -= 1
                        if "matrix_preparation_issue" in context["first"]:context["preparing"] -= 1
                        for collection in ("ready","prepared","read_done","matrix_done"):
                            context[collection].remove(panel)
                        context["read_started"].discard(panel)
                        del context["done"][panel]
                        if context["completed"] == context["steps"]:
                            output = ("source_post_read" if "source_post_read" in context["store"] else
                                "output_shared" if "output_shared" in context["store"] else "output_store")
                            push(at,"start:"+output,index)
                        else:
                            if source_producer:advance_producer(at,index)
                            else:load_next(at,index)
                            prepare_ready(at,index)
                elif name == "output_shared":push(at,"start:output_store",index)
                elif name == "source_post_read":push(at,"start:source_post_compute",index)
                elif name == "source_post_compute":
                    output = "output_shared" if "output_shared" in context["store"] else "output_store"
                    push(at,"start:"+output,index)
                elif name == "output_store":
                    finished = max(finished,at);completed += 1;del contexts[index];admit(at,group)
                else:raise ValueError("unknown source stage")
            else:raise ValueError("unknown source event")
        if (any(next_job[group] != len(jobs) for group,(jobs,_) in enumerate(batch))
                or completed != sum(len(jobs) for jobs,_ in batch) or memory_operations or pooled_operations):
            raise ValueError("source CTA admission/completion incomplete")
        if not math.isclose(actual_dram_busy, expected_dram_busy, rel_tol=1e-9, abs_tol=1e-15):
            raise ValueError("source DRAM events did not conserve their physical service work")
        if pool_dram_bandwidth and not math.isclose(dram_occupied_s,actual_dram_busy,
                rel_tol=1e-9,abs_tol=1e-15):
            raise ValueError("pooled source DRAM did not conserve shared busy time")
        maximum = max(maximum,finished)
    if shared_dram_diagnostics is not None:
        physical_dram_work = (1 if pool_dram_bandwidth else active_units) * math.fsum(n.transactions / n.service_capacity_per_s
            for memory in shared_dram_diagnostics for n in memory.nodes if n.resource_role == "dram")
        if not math.isclose(expected_dram_total, physical_dram_work, rel_tol=1e-9, abs_tol=1e-15):
            raise ValueError("source DRAM profiles did not conserve the input memory paths")
    return maximum


def _stage_predecessors(task, stage_index):
    """Resolve the legacy linear default or one explicit source DAG edge set."""

    stage = task.stages[stage_index]
    if stage.predecessors is None:
        return () if stage_index == 0 else (task.stages[stage_index - 1].name,)
    return stage.predecessors


def _stage_start_predecessors(task, stage_index):
    """Return explicit source issue-order dependencies for one stage."""

    return task.stages[stage_index].start_predecessors


def _stage_prior_resources(task, stage_index):
    """Return resource completions captured before the logical task starts."""

    return task.stages[stage_index].prior_resources


def materialize_pipeline_tasks(plan):
    """Yield physical worker, sequence ordinal, task ordinal and source task.

    Demand and resolved plans have identical occurrence geometry. Exporting
    accesses needs that geometry, without first solving stage durations.
    """
    for entry in plan.tasks:
        workers = (entry.physical_workers or (entry.worker,)) if isinstance(
            entry, (PipelineTaskProgram, PipelineTaskProgramDemand)) else (entry.worker,)
        for worker in workers:
            sequence_index = 0
            if isinstance(entry, (PipelineTaskProgram, PipelineTaskProgramDemand)):
                sequences = (entry.patterns[index] for index in (
                    entry.order * entry.repeat_count + entry.tail_order))
            elif isinstance(entry, (PipelineTaskSequence, PipelineTaskSequenceDemand)):
                sequences = (entry,)
            else:
                for task_index in range(entry.repeat_count):
                    yield worker, 0, task_index, entry
                continue
            for sequence in sequences:
                for _ in range(sequence.repeat_count):
                    task_index = 0
                    for task in sequence.tasks:
                        for _ in range(task.repeat_count):
                            yield worker, sequence_index, task_index, task
                            task_index += 1
                    sequence_index += 1


def _single_task_source(plan, resources, layout):
    """Identify one physical recurrence with no later buffer consumer."""
    if plan.ready_ctas_per_worker is not None or plan.initial_resource_availability_s:
        return None
    if layout is not None:
        if len(layout.leaders) != 1:
            return None
        index, lane = layout.leaders[0]
        task = plan.tasks[index]
        if task.repeat_count != 1:
            return None
        return _reuse_pipeline_task_stages(task, task.name, lane, 1), None
    if len(plan.tasks) != 1:
        return None
    entry = plan.tasks[0]
    if type(entry) is PipelineTaskDemand and entry.repeat_count == 1:
        return entry, None
    if (type(entry) is PipelineTaskProgramDemand and _single_program_task(entry, resources)
            and all(r.scope == "worker" for r in resources)
            and all(b.scope == "worker" for b in plan.buffers)):
        return entry.patterns[0].tasks[0], entry
    return None


def _single_program_task(entry, resources):
    return (entry.repeat_count == 1 and not entry.tail_order and entry.order == (0,)
            and len(entry.patterns) == 1 and entry.patterns[0].repeat_count == 1
            and len(entry.patterns[0].tasks) == 1 and entry.patterns[0].tasks[0].repeat_count == 1
            and all(r.name != ATTENTION_CTA_LOCAL_BARRIER for r in resources))


def _evaluate_single_task(plan, task, *, program=None, expand_workers=False,
                          prices=None, layout=None):
    """Apply the source DAG once, with no prior task or future buffer user.

    A single slot per resource reduces arbitration to its last issue. Preserve
    the explicit scheduler's tie order and the program's endpoint labels.
    """
    initial = dict(plan.initial_resource_availability_s)
    ready = dict(initial)
    last = {}
    starts, ends, parents, service = {}, {}, {}, {}
    multiplicity = 1 if program is None else program.worker_multiplicity
    for index, stage in enumerate(task.stages):
        start, parent = 0.0, None
        for name in _stage_predecessors(task, index):
            if parent is None or ends[name] > start:
                start, parent = ends[name], name
        for name in stage.start_predecessors:
            if parent is None or starts[name] > start:
                start, parent = starts[name], name
        if program is not None:
            for resource in stage.prior_resources:
                if resource in initial and initial[resource] > start:
                    start = initial[resource]
        if prices is None:
            resource, duration, occupancy = stage.resource, stage.duration_s, stage.occupancy_s
        else:
            resource = stage.service
            duration, occupancy = prices[index]
        if resource in ready and (ready[resource] > start
                                  or (program is None and parent is None)):
            start = ready[resource]
            parent = last[resource] if resource in last else None
        starts[stage.name] = start
        ends[stage.name] = start + duration
        parents[stage.name] = parent
        ready[resource] = start + occupancy
        last[resource] = stage.name
        service[stage.name] = duration * multiplicity

    terminal = max(ends, key=ends.__getitem__)
    elapsed = ends[terminal]
    if program is None:
        label = task.name
        reverse_path = []
        while terminal is not None:
            reverse_path.append(f"{label}/{terminal}")
            terminal = parents[terminal]
        critical_path = tuple(reversed(reverse_path))
    else:
        pattern = program.patterns[0].name
        label = f"{program.name}/first/{pattern}/{task.name}"
        critical_path = tuple(f"{program.name}/{pattern}/{task.name}/{name}" for name in ends)
    diagnostic = PipelineTaskDiagnostic(label, task.worker, starts, ends)
    if layout is not None:
        # All live workers execute exactly this task. Retain the launch
        # order of the service additions, including floating-point rounding.
        workers = {name: elapsed if key is not None else 0.0 for name, key in layout.worker_keys}
        service = _worker_service_totals(layout, list(service.values()))
        result = PipelineDiagnostics(elapsed, 0.0, workers, service, critical_path, (diagnostic,))
        return layout.bind_diagnostics(result, plan.tasks)
    values = [0.0] * plan.worker_count
    values[task.worker] = elapsed
    return _worker_diagnostics(plan, values, expand_workers, elapsed, 0.0,
                               service, critical_path, (diagnostic,))


def _evaluate_explicit_pipeline(plan: PipelinePlan) -> PipelineDiagnostics:
    """Schedule a structured pipeline without wave-efficiency correction.

    Stages obey intra-tile order, finite buffer reuse, and explicit shared or
    worker-local service slots.  Task order is launch order and therefore also
    defines deterministic arbitration when multiple stages become ready at the
    same time.
    """

    if not isinstance(plan, PipelinePlan):
        raise TypeError("evaluate_pipeline requires PipelinePlan")
    if len(plan.tasks) == 1 and all(r.slots == 1 for r in plan.resources):
        return _evaluate_single_task(plan, plan.tasks[0])
    resources = {resource.name: resource for resource in plan.resources}
    shared_availability = {}
    shared_predecessors = {}
    worker_availability = {}
    worker_predecessors = {}
    for resource in plan.resources:
        if resource.scope == "shared":
            shared_availability[resource.name] = [0.0] * resource.slots
            shared_predecessors[resource.name] = [None] * resource.slots
        elif resource.scope == "worker":
            worker_availability[resource.name] = {
                worker: [0.0] * resource.slots
                for worker in range(plan.worker_count)
            }
            worker_predecessors[resource.name] = {
                worker: [None] * resource.slots
                for worker in range(plan.worker_count)
            }
        else:
            raise AssertionError(
                f"unhandled pipeline resource scope: {resource.scope!r}")
    initial_availability = dict(plan.initial_resource_availability_s)
    for resource in plan.resources:
        if resource.name not in initial_availability:
            continue
        duration_s = initial_availability[resource.name]
        if resource.scope == "shared":
            shared_availability[resource.name] = (
                [duration_s] * resource.slots)
        else:
            worker_availability[resource.name] = {
                worker: [duration_s] * resource.slots
                for worker in range(plan.worker_count)
            }

    worker_tasks = {worker: [] for worker in range(plan.worker_count)}
    global_tasks = []
    stage_start = {}
    stage_end = {}
    predecessor = {}
    task_diagnostics = []
    worker_makespan = {
        str(worker): 0.0 for worker in range(plan.worker_count)
    }
    stage_service = {}
    first_stage_starts = {
        worker: [] for worker in range(plan.worker_count)
    }

    for task in plan.tasks:
        per_task_start = {}
        per_task_end = {}
        worker_index = len(worker_tasks[task.worker])
        global_index = len(global_tasks)
        for stage_index, stage in enumerate(task.stages):
            stage_key = (task.name, stage.name)
            # Keep the first real edge in a tie. Within-task edges
            # already have their endpoints in the diagnostic maps.
            start = 0.0
            critical_predecessor = None
            for name in _stage_predecessors(task, stage_index):
                time = per_task_end[name]
                if time > start or critical_predecessor is None:
                    start, critical_predecessor = time, (task.name, name)
            for name in _stage_start_predecessors(task, stage_index):
                time = per_task_start[name]
                if time > start or critical_predecessor is None:
                    start, critical_predecessor = time, (task.name, name)
            for buffer in plan.buffers:
                if buffer.producer_stage != stage.name:
                    continue
                if buffer.scope == "worker":
                    history = worker_tasks[task.worker]
                    history_index = worker_index - buffer.slots
                elif buffer.scope == "shared":
                    history = global_tasks
                    history_index = global_index - buffer.slots
                else:
                    raise AssertionError(
                        f"unhandled pipeline buffer scope: {buffer.scope!r}")
                if history_index >= 0:
                    prior_task = history[history_index]
                    prior_key = (prior_task.name, buffer.consumer_stage)
                    release_time = (
                        stage_start[prior_key]
                        if buffer.release == "start" else stage_end[prior_key])
                    if release_time > start or critical_predecessor is None:
                        start, critical_predecessor = release_time, prior_key

            resource = resources[stage.resource]
            if resource.scope == "shared":
                availability = shared_availability[resource.name]
                resource_predecessors = shared_predecessors[resource.name]
            elif resource.scope == "worker":
                availability = worker_availability[resource.name][task.worker]
                resource_predecessors = worker_predecessors[
                    resource.name][task.worker]
            else:
                raise AssertionError(
                    f"unhandled pipeline resource scope: {resource.scope!r}")
            slot = (0 if resource.slots == 1 else
                    min(range(resource.slots), key=availability.__getitem__))
            if availability[slot] > start or critical_predecessor is None:
                start = availability[slot]
                critical_predecessor = resource_predecessors[slot]
            end = start + stage.duration_s
            per_task_start[stage.name] = start
            per_task_end[stage.name] = end
            stage_start[stage_key] = start
            stage_end[stage_key] = end
            predecessor[stage_key] = critical_predecessor
            availability[slot] = start + stage.occupancy_s
            resource_predecessors[slot] = stage_key
            stage_service[stage.name] = (
                stage_service[stage.name] + stage.duration_s
                if stage.name in stage_service else stage.duration_s)
            if stage_index == 0:
                first_stage_starts[task.worker].append(start)
        worker_tasks[task.worker].append(task)
        global_tasks.append(task)
        task_end = max(per_task_end.values())
        worker_makespan[str(task.worker)] = max(
            worker_makespan[str(task.worker)], task_end)
        task_diagnostics.append(PipelineTaskDiagnostic(
            task_name=task.name,
            worker=task.worker,
            stage_start_s=per_task_start,
            stage_end_s=per_task_end,
        ))

    execution_time = max(worker_makespan.values())
    intervals = []
    for starts in first_stage_starts.values():
        if len(starts) < 2:
            continue
        intervals.append(
            (starts[-1] - starts[0]) / (len(starts) - 1))
    initiation_interval = max(intervals) if intervals else 0.0

    terminal_key = max(stage_end, key=lambda key: stage_end[key])
    reverse_path = []
    cursor = terminal_key
    while cursor is not None:
        reverse_path.append(f"{cursor[0]}/{cursor[1]}")
        cursor = predecessor[cursor]
    critical_path = tuple(reversed(reverse_path))
    return PipelineDiagnostics(
        execution_time_s=execution_time,
        initiation_interval_s=initiation_interval,
        worker_makespan_s=worker_makespan,
        stage_service_s=stage_service,
        critical_path=critical_path,
        tasks=tuple(task_diagnostics),
    )


_NEGATIVE_INFINITY = float("-inf")
_ATTENTION_ENVELOPE_CACHE_SIZE = 8
_attention_envelope_cache = RuntimeCache()
_attention_envelope_cache_lock = threading.Lock()


class _AttentionEnvelopeCacheKey:
    """Hash the launch geometry, then check all phase programs on a match."""

    __slots__ = ("payload", "programs", "cached_hash")

    def __init__(self, payload, *, programs=()):
        self.payload = payload
        self.programs = programs
        self.cached_hash = hash(payload)

    def __hash__(self):
        return self.cached_hash

    def __eq__(self, other):
        return (
            isinstance(other, _AttentionEnvelopeCacheKey)
            and self.payload == other.payload
            and self.programs == other.programs)


_ATTENTION_PHASE_TRANSITION_CACHE_SIZE = 512
_attention_phase_transition_cache = RuntimeCache()
_attention_phase_transition_cache_lock = threading.Lock()
_ATTENTION_SOURCE_ORDINAL_RESOURCE = "__source_ordinal__"


def attention_round_robin_signatures(class_counts, lane_count):
    """Return class-count signatures without enumerating physical lanes.

    A class-major CTA stream assigns ordinal ``i`` to lane ``i % W``.  Each
    class therefore contributes a base quotient to every lane and one extra
    CTA on a circular interval.  Interval endpoints partition the lane ring
    into at most ``2 * class_count`` distinct signatures.
    """

    if (isinstance(lane_count, bool) or not isinstance(lane_count, int)
            or lane_count <= 0):
        raise ValueError("attention pipeline lane count must be positive")
    if (not isinstance(class_counts, tuple) or not class_counts
            or any(isinstance(value, bool) or not isinstance(value, int)
                   or value <= 0 for value in class_counts)):
        raise ValueError(
            "attention pipeline class counts must be positive integers")
    sparse = _attention_round_robin_sparse_signatures(
        class_counts, lane_count)
    grouped = []
    for entries, multiplicity in sparse:
        counts = [0] * len(class_counts)
        for class_index, count in entries:
            counts[class_index] = count
        grouped.append((tuple(counts), multiplicity))
    return tuple(grouped)


@runtime_lru_cache(maxsize=8)
def _attention_round_robin_sparse_signatures(class_counts, lane_count):
    """Return only source classes assigned to each distinct physical lane."""

    if (isinstance(lane_count, bool) or not isinstance(lane_count, int)
            or lane_count <= 0):
        raise ValueError("attention pipeline lane count must be positive")
    if (not isinstance(class_counts, tuple) or not class_counts
            or any(isinstance(value, bool) or not isinstance(value, int)
                   or value <= 0 for value in class_counts)):
        raise ValueError(
            "attention pipeline class counts must be positive integers")
    entries_by_lane = [[] for _ in range(lane_count)]
    start = 0
    for class_index, count in enumerate(class_counts):
        base, remainder = divmod(count, lane_count)
        if base:
            for lane, entries in enumerate(entries_by_lane):
                extra = int((lane - start) % lane_count < remainder)
                entries.append((class_index, base + extra))
        else:
            for offset in range(remainder):
                lane = (start + offset) % lane_count
                entries_by_lane[lane].append((class_index, 1))
        start = (start + remainder) % lane_count
    grouped = {}
    for entries in entries_by_lane:
        if not entries:
            continue
        signature = tuple(entries)
        grouped[signature] = (
            grouped[signature] + 1 if signature in grouped else 1)
    if sum(grouped.values()) != min(lane_count, sum(class_counts)):
        raise RuntimeError(
            "attention round-robin signatures lost active lanes")
    return tuple(grouped.items())


def _shortest_exact_period(tokens):
    """Return the shortest period only when it tiles the complete sequence."""

    prefix = [0] * len(tokens)
    for index in range(1, len(tokens)):
        length = prefix[index - 1]
        while length and tokens[index] != tokens[length]:
            length = prefix[length - 1]
        if tokens[index] == tokens[length]:
            length += 1
        prefix[index] = length
    period = len(tokens) - prefix[-1]
    return period if len(tokens) % period == 0 else len(tokens)


@runtime_lru_cache(maxsize=8, structural=True)
def _attention_lane_program(counts, repeats, lanes, period, transient_limit):
    """Group independent lane streams by length, keeping their ordinal order.

    Slots refer to source classes, never to their transition matrices. A block
    of singleton entries uses the original left-composed matrix. Other blocks
    advance each CTA in order. Long runs retain the affine proof and interval.
    """
    signatures = _attention_round_robin_sparse_signatures(counts * repeats, lanes)
    if len(signatures) == 1 or any(count > transient_limit for entries, _ in signatures
                                   for _, count in entries):
        return signatures, (), ()
    blocks = {}
    streams = []
    for lane, (entries, _) in enumerate(signatures):
        stream = []
        parts = (itertools.groupby(entries, lambda entry: entry[0] // period)
                 if period else ((None, entries),))
        for _, part in parts:
            block = tuple(part)
            if period and all(count == 1 for _, count in block):
                key = tuple(index % len(counts) for index, _ in block)
                if key not in blocks:
                    blocks[key] = len(blocks)
                stream.append(blocks[key])
            else:
                for index, count in block:
                    key = (index % len(counts),)
                    if key not in blocks:
                        blocks[key] = len(blocks)
                    stream.extend([blocks[key]] * count)
        streams.append((lane, stream))
    streams.sort(key=lambda item: -len(item[1]))
    columns = tuple(tuple(index for index in column if index is not None)
                    for column in itertools.zip_longest(*(row for _, row in streams)))
    return signatures, tuple(blocks), (tuple(lane for lane, _ in streams), columns)


@lru_cache(maxsize=1)
def _dense_product():
    compose = _library("maxplus").midlayer_maxplus_product
    compose.argtypes = ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
    compose.restype = ctypes.c_int
    return compose


def _array_product(left, right):
    if (type(left) is np.ndarray and type(right) is np.ndarray
            and left.ndim == 2 and left.shape == right.shape and left.shape[0] == left.shape[1]
            and left.dtype == right.dtype == np.float64
            and left.flags.c_contiguous and left.flags.aligned
            and right.flags.c_contiguous and right.flags.aligned):
        product = np.empty(left.shape, dtype=np.float64)
        if _dense_product()(len(left), left.ctypes.data, right.ctypes.data, product.ctypes.data) == 0:
            product.setflags(write=False)
            return product
    product = (left[:, :, None] + right[None, :, :]).max(axis=1)
    product.setflags(write=False)
    return product


def _maxplus_product(left, right):
    """Compose two max-plus linear state transitions."""

    size = len(left)
    if size >= 4:
        # Controller transitions are dense once their pipeline credits have
        # propagated. Keep the inner reduction in the same order as NumPy.
        left_array = _maxplus_matrix_array(left)
        right_array = _maxplus_matrix_array(right)
        product_array = _array_product(left_array, right_array)
        return tuple(map(tuple, product_array.tolist()))
    right_sparse = _maxplus_sparse_rows(right)
    product = []
    for left_row in left:
        output_row = [_NEGATIVE_INFINITY] * size
        for inner, lhs in enumerate(left_row):
            if lhs == _NEGATIVE_INFINITY:
                continue
            for column, rhs in right_sparse[inner]:
                candidate = lhs + rhs
                if candidate > output_row[column]:
                    output_row[column] = candidate
        product.append(tuple(output_row))
    return tuple(product)


def _maxplus_sparse_rows(matrix):
    """Pre-index finite coefficients of a max-plus matrix."""

    return tuple(
        tuple(
            (inner, coefficient)
            for inner, coefficient in enumerate(row)
            if coefficient != _NEGATIVE_INFINITY)
        for row in matrix)


def _maxplus_sparse_apply(matrix, vector):
    """Apply pre-indexed max-plus rows to one numeric state vector."""

    return tuple(
        max(coefficient + vector[column] for column, coefficient in row)
        for row in matrix)


def _maxplus_left_sparse_product(left_sparse, right):
    """Compose a sparse left transition with a dense right transition."""

    size = len(left_sparse)
    product = []
    for row in range(size):
        output_row = []
        for column in range(size):
            best = _NEGATIVE_INFINITY
            for inner, lhs in left_sparse[row]:
                rhs = right[inner][column]
                if rhs == _NEGATIVE_INFINITY:
                    continue
                best = max(best, lhs + rhs)
            output_row.append(best)
        product.append(tuple(output_row))
    return tuple(product)


def _cache_maxplus_matrix(builder):
    """Preserve signed zeros when caching a transition or its powers.

    Tuple equality merges +0.0 and -0.0, but the ladder's native arithmetic
    checks the sign bit. Keep the original rows for the scalar arithmetic.
    """
    @runtime_lru_cache(maxsize=4096)
    def cached(matrix, bits, *args, **kwargs):
        return builder(matrix, *args, **kwargs)

    @wraps(builder)
    def lookup(matrix, *args, **kwargs):
        size = len(matrix)
        if any(not isinstance(row, tuple) or len(row) != size for row in matrix):
            raise ValueError("max-plus vectorized transition must be square tuples")
        bits = struct.pack(f"={size * size}d", *itertools.chain.from_iterable(matrix))
        return cached(matrix, bits, *args, **kwargs)

    lookup.cache_clear = cached.cache_clear
    lookup.cache_info = cached.cache_info
    return lookup


@_cache_maxplus_matrix
def _maxplus_matrix_array(matrix):
    """Materialize one immutable square transition for vectorized application."""

    array = np.ascontiguousarray(matrix, dtype=np.float64)
    array.setflags(write=False)
    return array


def _maxplus_apply(matrix, vector):
    """Apply one max-plus matrix to one numeric state vector."""

    size = len(matrix)
    if (isinstance(matrix, tuple) and size > 0 and len(vector) == size
            and all(isinstance(row, tuple) and len(row) == size
                    for row in matrix)):
        matrix_array = _maxplus_matrix_array(matrix)
        vector_array = np.ascontiguousarray(vector, dtype=np.float64)
        return tuple((matrix_array + vector_array).max(axis=1).tolist())
    output = []
    for row in matrix:
        best = _NEGATIVE_INFINITY
        for coefficient, value in zip(row, vector):
            if (coefficient == _NEGATIVE_INFINITY
                    or value == _NEGATIVE_INFINITY):
                continue
            best = max(best, coefficient + value)
        output.append(best)
    return tuple(output)


@lru_cache(maxsize=1)
def _square_ladder():
    square = _library("maxplus").midlayer_square_ladder
    square.argtypes = ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p
    square.restype = ctypes.c_int
    return square


def _extend_maxplus_powers(powers, exponent):
    """Keep a ladder in one numeric format until it is applied or composed."""
    steps = exponent.bit_length() - len(powers)
    current = powers[-1]
    if (steps > 1 and type(current) is np.ndarray and current.ndim == 2
            and current.shape[0] == current.shape[1] and current.dtype == np.float64):
        # One allocation for the complete ladder. These are live costs and
        # stay strictly inside the same prediction scope as the scalar path.
        layers = np.empty((steps + 1, *current.shape), dtype=np.float64)
        layers[0] = current
        if _square_ladder()(len(current), steps, layers.ctypes.data) == 0:
            layers.setflags(write=False)
            return tuple(powers[:-1]) + tuple(layers)
    while len(powers) < exponent.bit_length():
        current = powers[-1]
        product = _array_product if type(current) is np.ndarray else _maxplus_product
        powers.append(product(current, current))
    return tuple(powers)


def _first_power(matrix):
    return _maxplus_matrix_array(matrix) if len(matrix) >= 4 else matrix


@_cache_maxplus_matrix
def _maxplus_powers(matrix, exponent):
    if exponent <= 0:
        return ()
    return _extend_maxplus_powers([_first_power(matrix)], exponent)


def _maxplus_identity(size):
    return tuple(
        tuple(0.0 if row == column else _NEGATIVE_INFINITY
              for column in range(size))
        for row in range(size))


def _maxplus_matrix_power(matrix, exponent):
    """Return one exact binary max-plus power."""

    if exponent < 0:
        raise ValueError("max-plus exponent must be non-negative")
    if type(matrix) is np.ndarray:
        if exponent == 0:
            return np.asarray(_maxplus_identity(len(matrix)), dtype=np.float64)
        powers = _extend_maxplus_powers([matrix], exponent)
        return _maxplus_power_matrix(powers, exponent, len(matrix), as_array=True)
    return _maxplus_power_matrix(
        _maxplus_powers(matrix, exponent), exponent, len(matrix))


@dataclasses.dataclass(frozen=True)
class _CompiledPipelineTopology:
    """Static, duration-free source DAG compiled for max-plus binding.

    A topology deliberately retains source names instead of concrete state
    indexes.  That lets the same finite source DAG bind to a different
    hardware resource layout (or a different resolved duration vector)
    without caching a prediction or relaxing the source-program contract.
    """

    stage_signature: tuple
    buffer_signature: tuple
    uses_source_ordinal: bool
    predecessor_indexes: tuple
    start_predecessor_indexes: tuple
    producer_buffer_indexes: tuple
    consumer_stage_indexes: tuple
    source_ordinal_producer_stages: tuple


@dataclasses.dataclass(frozen=True)
class _CompiledPipelineBindingSkeleton:
    """Static state layout for one duration-free source topology.

    ``_CompiledPipelineTopology`` owns source-DAG facts.  This companion
    records how that DAG is embedded in one max-plus state vector.  It is
    deliberately independent of the current stage duration and occupancy:
    those remain dynamic prediction inputs to ``_bind_pipeline_topology``.
    Keeping this split means a source program is compiled once while a
    fill/steady/drain envelope can price every shape afresh.
    """

    stage_resource_indexes: tuple
    stage_prior_resource_indexes: tuple
    buffer_indexes: tuple
    constant_index: int
    source_ordinal_index: object


def _pipeline_stage_topology_signature(stages):
    """Normalize one ordered source DAG without its dynamic scalar values."""

    if not isinstance(stages, tuple) or not stages:
        raise TypeError("pipeline topology stages must be a non-empty tuple")
    prior_names = set()
    signature = []
    for stage in stages:
        if stage.name in prior_names:
            raise ValueError("pipeline topology stage names must be unique")
        predecessors = stage.predecessors
        if predecessors is None:
            predecessors = (signature[-1][0],) if signature else ()
        if (not prior_names.issuperset(predecessors)
                or not prior_names.issuperset(stage.start_predecessors)):
            unknown_predecessors = set(predecessors) - prior_names
            unknown_start_predecessors = set(stage.start_predecessors) - prior_names
            raise ValueError(
                "pipeline topology stage predecessors must name earlier "
                "stages: "
                f"end={sorted(unknown_predecessors)}, "
                f"start={sorted(unknown_start_predecessors)}")
        signature.append((
            stage.name,
            stage.resource,
            predecessors,
            stage.start_predecessors,
            stage.prior_resources,
        ))
        prior_names.add(stage.name)
    return tuple(signature)


def _pipeline_buffer_topology_signature(buffers):
    """Return source-visible buffer lifetimes without state indexes."""

    if not isinstance(buffers, tuple):
        raise TypeError("pipeline topology buffers must be a tuple")
    return tuple(
        (
            buffer.name,
            buffer.producer_stage,
            buffer.consumer_stage,
            buffer.slots,
            buffer.release,
        )
        for buffer in buffers)


@runtime_lru_cache(maxsize=4096, structural=True)
def _compile_pipeline_topology(
        stage_signature, buffer_signature, uses_source_ordinal):
    """Compile a finite source DAG once, independent of duration binding.

    The output contains only immutable topology: stage dependencies, producer
    credits, consumer releases, and the optional source-order gate.  Dynamic
    stage duration and occupancy are bound by ``_bind_pipeline_topology`` for
    every prediction, so this cache is neither a duration model nor a lookup
    table.
    """

    if not isinstance(stage_signature, tuple) or not stage_signature:
        raise TypeError("pipeline topology signature must be non-empty tuple")
    if not isinstance(buffer_signature, tuple):
        raise TypeError("pipeline buffer signature must be a tuple")
    if not isinstance(uses_source_ordinal, bool):
        raise TypeError("pipeline source-ordinal policy must be boolean")
    stage_names = tuple(item[0] for item in stage_signature)
    if len(stage_names) != len(set(stage_names)):
        raise ValueError("pipeline topology stage names must be unique")
    stage_indexes = {
        name: index for index, name in enumerate(stage_names)}
    predecessor_indexes = []
    start_predecessor_indexes = []
    # Each stage can refer only to the prefix already checked. Build it
    # once for plain names. Custom names can run code when rehashed.
    earlier = set() if all(type(name) is str for name in stage_names) else None
    for stage_index, item in enumerate(stage_signature):
        if not isinstance(item, tuple) or len(item) != 5:
            raise TypeError("pipeline topology stage signature is malformed")
        _, _, predecessors, start_predecessors, _ = item
        if earlier is None:
            unknown_predecessors = set(predecessors) - set(stage_names[:stage_index])
            unknown_start_predecessors = set(start_predecessors) - set(stage_names[:stage_index])
        else:
            unknown_predecessors = set(predecessors) - earlier
            unknown_start_predecessors = set(start_predecessors) - earlier
        if unknown_predecessors or unknown_start_predecessors:
            raise ValueError(
                "pipeline topology dependencies must name earlier stages: "
                f"end={sorted(unknown_predecessors)}, "
                f"start={sorted(unknown_start_predecessors)}")
        predecessor_indexes.append(
            tuple(stage_indexes[name] for name in predecessors))
        start_predecessor_indexes.append(
            tuple(stage_indexes[name] for name in start_predecessors))
        if earlier is not None:
            earlier.add(stage_names[stage_index])

    buffer_names = []
    producer_buffer_indexes = [[] for _ in stage_signature]
    consumer_stage_indexes = []
    source_ordinal_producer_stages = [False] * len(stage_signature)
    for buffer_index, item in enumerate(buffer_signature):
        if not isinstance(item, tuple) or len(item) != 5:
            raise TypeError("pipeline topology buffer signature is malformed")
        name, producer_stage, consumer_stage, slots, release = item
        if name in buffer_names:
            raise ValueError("pipeline topology buffer names must be unique")
        if (isinstance(slots, bool) or not isinstance(slots, int)
                or slots <= 0):
            raise ValueError("pipeline topology buffer slots must be positive")
        if release not in ("start", "completion"):
            raise ValueError("pipeline topology buffer release is unknown")
        buffer_names.append(name)
        if producer_stage in stage_indexes:
            producer_index = stage_indexes[producer_stage]
            producer_buffer_indexes[producer_index].append(buffer_index)
            if uses_source_ordinal:
                source_ordinal_producer_stages[producer_index] = True
        consumer_stage_indexes.append(
            stage_indexes[consumer_stage]
            if consumer_stage in stage_indexes else None)
    return _CompiledPipelineTopology(
        stage_signature=stage_signature,
        buffer_signature=buffer_signature,
        uses_source_ordinal=uses_source_ordinal,
        predecessor_indexes=tuple(predecessor_indexes),
        start_predecessor_indexes=tuple(start_predecessor_indexes),
        producer_buffer_indexes=tuple(
            tuple(indexes) for indexes in producer_buffer_indexes),
        consumer_stage_indexes=tuple(consumer_stage_indexes),
        source_ordinal_producer_stages=tuple(source_ordinal_producer_stages),
    )


@runtime_lru_cache(maxsize=4096, structural=True)
def _compile_pipeline_binding_skeleton(
        topology, resource_layout, buffer_layout, constant_index,
        source_ordinal_index):
    """Compile one checked source-DAG/state-vector embedding.

    The cache key contains topology and state *layout* only.  In particular,
    it contains neither a prediction duration nor a workload shape, so this
    is not a result or duration cache.
    """

    if not isinstance(topology, _CompiledPipelineTopology):
        raise TypeError("pipeline binding skeleton requires compiled topology")
    if (not isinstance(resource_layout, tuple)
            or any(not isinstance(item, tuple) or len(item) != 2
                   for item in resource_layout)):
        raise TypeError("pipeline binding resource layout is malformed")
    if (not isinstance(buffer_layout, tuple)
            or len(buffer_layout) != len(topology.buffer_signature)):
        raise TypeError("pipeline binding buffer layout is malformed")
    if (isinstance(constant_index, bool) or not isinstance(constant_index, int)
            or constant_index < 0):
        raise ValueError("pipeline topology constant index is invalid")
    if topology.uses_source_ordinal != (source_ordinal_index is not None):
        raise ValueError(
            "pipeline topology source-ordinal policy does not match binding")
    if source_ordinal_index is not None:
        if (isinstance(source_ordinal_index, bool)
                or not isinstance(source_ordinal_index, int)
                or source_ordinal_index < 0
                or source_ordinal_index >= constant_index):
            raise ValueError("pipeline source-ordinal index is invalid")

    resource_indexes = dict(resource_layout)
    if len(resource_indexes) != len(resource_layout):
        raise ValueError("pipeline topology binding resources cannot repeat")
    required_resources = set()
    for _, service, _, _, prior_resources in topology.stage_signature:
        if service != ATTENTION_CTA_LOCAL_BARRIER:
            required_resources.add(service)
        required_resources.update(prior_resources)
    missing_resources = required_resources - set(resource_indexes)
    if missing_resources:
        raise ValueError(
            "pipeline topology binding is missing resources: "
            f"{sorted(missing_resources)}")

    stage_resource_indexes = []
    stage_prior_resource_indexes = []
    for _, resource, _, _, prior_resources in topology.stage_signature:
        if resource == ATTENTION_CTA_LOCAL_BARRIER:
            resource_index = constant_index
        else:
            resource_index = resource_indexes[resource]
            if (isinstance(resource_index, bool) or not isinstance(resource_index, int)
                    or resource_index < 0 or resource_index >= constant_index):
                raise ValueError(
                    "pipeline topology binding resource index is invalid: "
                    f"{resource!r}")
        stage_resource_indexes.append(resource_index)
        prior_indexes = []
        for prior_resource in prior_resources:
            prior_index = resource_indexes[prior_resource]
            if (isinstance(prior_index, bool)
                    or not isinstance(prior_index, int)
                    or prior_index < 0 or prior_index >= constant_index):
                raise ValueError(
                    "pipeline topology binding resource index is invalid: "
                    f"{prior_resource!r}")
            prior_indexes.append(prior_index)
        stage_prior_resource_indexes.append(tuple(prior_indexes))

    buffer_indexes = []
    for (name, _, _, slots, _), indexes in zip(
            topology.buffer_signature, buffer_layout):
        if (not isinstance(indexes, tuple) or len(indexes) != slots
                or any(isinstance(index, bool) or not isinstance(index, int)
                       or index < 0 or index >= constant_index
                       for index in indexes)):
            raise ValueError(
                "pipeline topology binding buffer state indexes are invalid: "
                f"{name!r}")
        buffer_indexes.append(indexes)
    return _CompiledPipelineBindingSkeleton(
        stage_resource_indexes=tuple(stage_resource_indexes),
        stage_prior_resource_indexes=tuple(stage_prior_resource_indexes),
        buffer_indexes=tuple(buffer_indexes),
        constant_index=constant_index,
        source_ordinal_index=source_ordinal_index,
    )


def _bind_pipeline_topology(
        topology, stages, resource_indexes, buffer_state_indexes,
        constant_index, *, source_ordinal_index=None, _stage_signature=None,
        as_array=False):
    """Bind resolved stage scalars to one compiled source topology exactly."""

    if not isinstance(topology, _CompiledPipelineTopology):
        raise TypeError("pipeline topology binding requires compiled topology")
    stage_signature = (
        _pipeline_stage_topology_signature(stages)
        if _stage_signature is None else _stage_signature)
    if stage_signature != topology.stage_signature:
        raise ValueError(
            "pipeline topology binding stage DAG does not match template")
    if not isinstance(resource_indexes, dict):
        raise TypeError("pipeline topology resource indexes must be a dict")
    if not isinstance(buffer_state_indexes, dict):
        raise TypeError("pipeline topology buffer indexes must be a dict")
    required_buffers = tuple(item[0] for item in topology.buffer_signature)
    unexpected_buffers = set(buffer_state_indexes) - set(required_buffers)
    missing_buffers = set(required_buffers) - set(buffer_state_indexes)
    if unexpected_buffers or missing_buffers:
        raise ValueError(
            "pipeline topology binding buffer names disagree: "
            f"missing={sorted(missing_buffers)}, "
            f"unexpected={sorted(unexpected_buffers)}")
    buffer_layout = []
    for name, _, _, slots, _ in topology.buffer_signature:
        indexes = buffer_state_indexes[name]
        buffer_layout.append(indexes)
    skeleton = _compile_pipeline_binding_skeleton(
        topology,
        tuple(sorted(resource_indexes.items())),
        tuple(buffer_layout),
        constant_index,
        source_ordinal_index,
    )

    program = _pipeline_row_program(topology, skeleton)
    prices = [0.]
    for resource_index, stage in zip(skeleton.stage_resource_indexes, stages, strict=True):
        if resource_index == constant_index and stage.occupancy_s != 0:
            raise ValueError("CTA-local barrier cannot reserve an AP service")
        prices.extend((stage.duration_s, stage.occupancy_s))
    return program.transition_array(prices) if as_array else program.transition(prices)


@runtime_lru_cache(maxsize=1024, structural=True)
def _pipeline_row_program(topology, skeleton, *, endpoints=False):
    """Compile a duration-free max-plus transition for this source DAG."""
    size = skeleton.constant_index + 1
    state = list(range(size))
    rows = _MaxPlusRows(size)
    starts, ends = [], []
    for i, resource in enumerate(skeleton.stage_resource_indexes):
        requirements = [state[resource]]
        if not topology.predecessor_indexes[i]:
            requirements.append(state[skeleton.constant_index])
        else:
            requirements.extend(ends[j] for j in topology.predecessor_indexes[i])
        requirements.extend(starts[j] for j in topology.start_predecessor_indexes[i])
        # Identity rows represent the resource state at task entry.
        requirements.extend(skeleton.stage_prior_resource_indexes[i])
        requirements.extend(state[skeleton.buffer_indexes[j][0]]
                            for j in topology.producer_buffer_indexes[i])
        if topology.source_ordinal_producer_stages[i]:
            requirements.append(state[skeleton.source_ordinal_index])
        start = requirements[0]
        for j in range(1, len(requirements), 2):
            start = rows.after(0, start, *requirements[j:j + 2])
        starts.append(start)
        ends.append(rows.after(1 + 2 * i, start))
        if resource != skeleton.constant_index:
            state[resource] = rows.after(2 + 2 * i, start)
        if topology.source_ordinal_producer_stages[i]:
            state[skeleton.source_ordinal_index] = start
    for i, (_, _, _, _, release) in enumerate(topology.buffer_signature):
        consumer = topology.consumer_stage_indexes[i]
        if consumer is None:
            continue
        indexes = skeleton.buffer_indexes[i]
        for destination, source in zip(indexes, indexes[1:]):
            state[destination] = state[source]
        state[indexes[-1]] = starts[consumer] if release == "start" else ends[consumer]
    state[skeleton.constant_index] = skeleton.constant_index
    if endpoints:
        return tuple(struct.iter_unpack("=4i", rows.code)), tuple(state + starts + ends)
    return rows.program(state)


def _compile_pipeline_transition(
        stages, resource_indexes, buffer_state_indexes, buffer_signature,
        constant_index, *, source_ordinal_index=None, as_array=False):
    """Compile then dynamically bind one exact finite max-plus transition."""

    stage_signature = _pipeline_stage_topology_signature(stages)
    topology = _compile_pipeline_topology(
        stage_signature,
        buffer_signature,
        source_ordinal_index is not None,
    )
    return _bind_pipeline_topology(
        topology, stages, resource_indexes, buffer_state_indexes,
        constant_index, source_ordinal_index=source_ordinal_index,
        _stage_signature=stage_signature, as_array=as_array)


# A replaced compiler must see the next binding, even if the source
# signature is already present in the current preparation.
_ATTENTION_ROW_BUILDERS = tuple(
    (fn.__name__, fn, fn.__code__) for fn in (
        _compile_pipeline_transition, _pipeline_stage_topology_signature,
        _compile_pipeline_topology, _bind_pipeline_topology,
        _compile_pipeline_binding_skeleton, _pipeline_row_program))


@runtime_lru_cache(maxsize=256, structural=True)
def _attention_phase_rows(stage_signature, resource_layout, buffers, constant_index):
    """Compile a checked attention phase without retaining any stage prices."""
    resources = dict(resource_layout)
    ordinal = (resources[_ATTENTION_SOURCE_ORDINAL_RESOURCE]
               if _ATTENTION_SOURCE_ORDINAL_RESOURCE in resources else None)
    lifetimes = tuple(
        (name, producer, consumer, len(slots), "completion")
        for name, slots, producer, consumer in buffers)
    topology = _compile_pipeline_topology(stage_signature, lifetimes, ordinal is not None)
    skeleton = _compile_pipeline_binding_skeleton(
        topology, resource_layout, tuple(item[1] for item in buffers), constant_index, ordinal)
    barriers = tuple(i for i, index in enumerate(skeleton.stage_resource_indexes)
                     if index == constant_index)
    return _pipeline_row_program(topology, skeleton), barriers


def _bind_attention_phase_rows(stages, resource_layout, buffers, constant_index):
    """Bind fresh formula inputs to a duration-free program in source order."""
    if type(stages) is not tuple or not stages:
        return None
    signature = []
    prices = [0.]
    for stage in stages:
        if (type(stage) is not PipelineStage or type(stage.duration_s) is not float
                or type(stage.occupancy_s) is not float or type(stage.name) is not str
                or type(stage.resource) is not str):
            return None
        predecessors = stage.predecessors
        if predecessors is None:
            predecessors = (signature[-1][0],) if signature else ()
        start, prior = stage.start_predecessors, stage.prior_resources
        for names in (predecessors, start, prior):
            if type(names) is not tuple:
                return None
            for name in names:
                if type(name) is not str:
                    return None
        signature.append((stage.name, stage.resource, predecessors, start, prior))
        prices.extend((stage.duration_s, stage.occupancy_s))
    # The compiler checks uniqueness and both kinds of dependencies on
    # every new signature. Barrier occupancy is a live value on every hit.
    program, barriers = _attention_phase_rows(
        tuple(signature), resource_layout, buffers, constant_index)
    for index in barriers:
        if stages[index].occupancy_s != 0:
            raise ValueError("CTA-local barrier cannot reserve an AP service")
    return program.transition_array(prices) if constant_index + 1 >= 4 else program.transition(prices)


def _cached_attention_phase_base(phase, resources, buffer_indexes, constant_index):
    """Compare the complete priced stages within this prediction scope."""
    cache_key = _AttentionEnvelopeCacheKey((
        phase.stages,
        tuple(sorted(resources.items())),
        buffer_indexes,
        constant_index,
    ))
    with _attention_phase_transition_cache_lock:
        if cache_key in _attention_phase_transition_cache:
            matrix = _attention_phase_transition_cache[cache_key]
            _attention_phase_transition_cache.move_to_end(cache_key)
        else:
            matrix = None
    if matrix is not None:
        return matrix
    source_ordinal_index = None
    if _ATTENTION_SOURCE_ORDINAL_RESOURCE in resources:
        source_ordinal_index = resources[
            _ATTENTION_SOURCE_ORDINAL_RESOURCE]
    attention_buffer_signature = tuple(
        (name, producer_stage, consumer_stage, len(indexes),
         "completion")
        for name, indexes, producer_stage, consumer_stage in buffer_indexes)
    attention_buffer_indexes = {
        name: indexes
        for name, indexes, _, _ in buffer_indexes}
    matrix = _compile_pipeline_transition(
        phase.stages, resources, attention_buffer_indexes,
        attention_buffer_signature, constant_index,
        source_ordinal_index=source_ordinal_index, as_array=constant_index + 1 >= 4)
    with _attention_phase_transition_cache_lock:
        if cache_key in _attention_phase_transition_cache:
            matrix = _attention_phase_transition_cache[cache_key]
            _attention_phase_transition_cache.move_to_end(cache_key)
        else:
            _attention_phase_transition_cache[cache_key] = matrix
            if (len(_attention_phase_transition_cache)
                    > _ATTENTION_PHASE_TRANSITION_CACHE_SIZE):
                _attention_phase_transition_cache.popitem(last=False)
    return matrix


def _attention_phase_transition_matrix(
        phase, resources, buffer_indexes, constant_index,
        base_phase_transitions=None, *, resource_layout=None):
    """Compile one finite source phase without constructing a task object."""

    stages_identity = id(phase.stages)
    if (base_phase_transitions is not None
            and stages_identity in base_phase_transitions):
        matrix = base_phase_transitions[stages_identity]
    else:
        matrix = None
        if resource_layout is not None:
            matrix = _bind_attention_phase_rows(
                phase.stages, resource_layout, buffer_indexes, constant_index)
        if matrix is None:
            matrix = _cached_attention_phase_base(
                phase, resources, buffer_indexes, constant_index)
        if base_phase_transitions is not None:
            base_phase_transitions[stages_identity] = matrix
    if phase.repeat_count == 1:
        return matrix
    return _maxplus_matrix_power(matrix, phase.repeat_count)


def _attention_class_transition_matrix(
        work_class, resources, buffer_indexes, constant_index,
        phase_transitions=None, base_phase_transitions=None, *, resource_layout=None):
    """Compile one complete CTA-class source program into one transition."""

    if not work_class.phases:
        if work_class.query_rows != 0 or work_class.panel_count != 0:
            raise ValueError(
                "phase-free attention class must be a source-ordinal marker")
        if len(buffer_indexes) != 1:
            raise ValueError(
                "attention source-ordinal marker requires one lifecycle "
                "buffer")
        transition = list(_maxplus_identity(constant_index + 1))
        source_ordinal_index = resources[_ATTENTION_SOURCE_ORDINAL_RESOURCE]
        _, indexes, _, _ = buffer_indexes[0]
        admission = _expression_max((
            _expression_basis(constant_index + 1, source_ordinal_index),
            _expression_basis(constant_index + 1, indexes[0]),
            _expression_basis(constant_index + 1, constant_index),
        ))
        for current, following in zip(indexes, indexes[1:]):
            transition[current] = _expression_basis(
                constant_index + 1, following)
        transition[indexes[-1]] = admission
        transition[source_ordinal_index] = admission
        return tuple(transition)
    # Keep the same dense inner reduction as _maxplus_product. Compose
    # phases in source order without encoding intermediate matrices as
    # tuple keys or materializing them again for each following phase.
    result = None
    for phase in work_class.phases:
        phase_key = (id(phase.stages), phase.repeat_count)
        if (phase_transitions is not None
                and phase_key in phase_transitions):
            matrix = phase_transitions[phase_key]
        else:
            matrix = _attention_phase_transition_matrix(
                phase, resources, buffer_indexes, constant_index,
                base_phase_transitions, resource_layout=resource_layout)
            if phase_transitions is not None:
                phase_transitions[phase_key] = matrix
        if result is None:
            result = matrix
        elif type(matrix) is np.ndarray:
            result = _array_product(matrix, result)
        else:
            result = _maxplus_product(matrix, result)
    if result is None:
        raise RuntimeError("attention pipeline class has no source phases")
    return result


def _ulp_close(left, right, *, ulps=64):
    if left == right:
        return True
    if not math.isfinite(left) or not math.isfinite(right):
        return False
    tolerance = ulps * max(math.ulp(left), math.ulp(right))
    return abs(left - right) <= tolerance


def _attention_affine_shift(first, second, constant_index):
    """Return the common physical-state shift, or ``None`` if non-affine."""

    if first[constant_index] != 0.0 or second[constant_index] != 0.0:
        raise RuntimeError("attention affine coordinate must remain zero")
    if any(value == _NEGATIVE_INFINITY
           for value in first[:constant_index]):
        return None
    delta = second[0] - first[0]
    if delta < 0.0:
        return None
    if all(_ulp_close(
            second[index], first[index] + delta)
           for index in range(constant_index)):
        return delta
    return None


def _attention_dynamic_terms_dominate(
        transition, state, constant_index):
    """Prove an affine shift cannot return to a startup-only branch."""

    for row in range(constant_index):
        dynamic_terms = tuple(
            transition[row][column] + state[column]
            for column in range(constant_index)
            if transition[row][column] != _NEGATIVE_INFINITY
            and state[column] != _NEGATIVE_INFINITY)
        constant = transition[row][constant_index]
        if constant == _NEGATIVE_INFINITY:
            continue
        if not dynamic_terms:
            return False
        dynamic = max(dynamic_terms)
        tolerance = 64 * max(math.ulp(dynamic), math.ulp(constant))
        if dynamic + tolerance < constant:
            return False
    return True


def _attention_transient_limit(state_size):
    # The source phase graph bounds both startup and period detection.
    return 4 * state_size + max(1, state_size - 1)


def _apply_attention_closed_form(
        transition, repeat_count, initial_state, constant_index):
    """Apply a repeated CTA class as startup + steady state + residue.

    The affine regime is accepted only after a complete physical state repeats
    with one common shift and the corresponding transition's dynamic terms
    dominate its constant startup column.  Those two conditions make the
    extrapolation inductive; no observed duration or heuristic convergence
    threshold enters the result.
    """

    if repeat_count < 0:
        raise ValueError("attention class repeat count cannot be negative")
    if repeat_count == 0:
        return initial_state, 0.0
    state_size = constant_index + 1
    maximum_period = max(1, constant_index)
    # The state dimension is fixed by the finite source phase graph.  Four
    # state widths cover the transient of the supported SM80 envelopes while
    # keeping the proof work independent of the launch grid.
    transient_limit = 4 * state_size
    states = [initial_state]
    for _ in range(min(repeat_count, _attention_transient_limit(state_size))):
        states.append(_maxplus_apply(transition, states[-1]))
    if repeat_count < len(states):
        return states[repeat_count], 0.0

    period_transitions = {}
    current = _maxplus_identity(state_size)
    for period in range(1, maximum_period + 1):
        current = _maxplus_product(transition, current)
        period_transitions[period] = current

    for transient in range(1, transient_limit + 1):
        for period in range(1, maximum_period + 1):
            later = transient + period
            if later >= len(states):
                continue
            delta = _attention_affine_shift(
                states[transient], states[later], constant_index)
            if delta is None:
                continue
            period_transition = period_transitions[period]
            if not _attention_dynamic_terms_dominate(
                    period_transition, states[transient], constant_index):
                continue
            quotient, residue = divmod(repeat_count - transient, period)
            shifted = tuple(
                value + quotient * delta
                if index < constant_index else value
                for index, value in enumerate(states[transient]))
            for _ in range(residue):
                shifted = _maxplus_apply(transition, shifted)
            return shifted, delta / period
    raise RuntimeError(
        "attention pipeline did not prove a finite startup/steady/tail "
        "envelope")


def _attention_envelope_cache_key(envelope, *, fresh=False):
    program_indexes = {}
    programs = []
    classes = []
    for work_class in envelope.classes:
        identity = id(work_class.phases)
        if identity not in program_indexes:
            program_indexes[identity] = len(programs)
            programs.append(work_class.phases)
        classes.append((
            work_class.count,
            work_class.query_rows,
            work_class.panel_count,
            program_indexes[identity],
        ))
    geometry = (
        envelope.active_lane_count,
        tuple(classes),
        envelope.source_repeat_count,
        envelope.cta_admission_policy,
        envelope.buffers,
        envelope.resident_tail_latency_s_per_panel,
        envelope.resident_tail_group_interval_panels,
        envelope.resident_tail_latency_s_per_group,
    )
    # Only the formula hands over newly resolved stages. Hash the complete
    # programs again for caller-owned envelopes, which may be resubmitted.
    if not fresh:
        return _AttentionEnvelopeCacheKey((geometry, tuple(programs)))
    return _AttentionEnvelopeCacheKey(geometry, programs=tuple(programs))


def evaluate_attention_pipeline_envelope(
        envelope: AttentionPipelineEnvelope) -> PipelineDiagnostics:
    """Evaluate and reuse an identical immutable attention source envelope."""

    return _evaluate_cached_attention_envelope(envelope, fresh=False)


def _evaluate_cached_attention_envelope(envelope, *, fresh):
    if not isinstance(envelope, AttentionPipelineEnvelope):
        raise TypeError(
            "evaluate_attention_pipeline_envelope requires "
            "AttentionPipelineEnvelope")
    key = _attention_envelope_cache_key(envelope, fresh=fresh)
    with _attention_envelope_cache_lock:
        if key in _attention_envelope_cache:
            result = _attention_envelope_cache[key]
            _attention_envelope_cache.move_to_end(key)
            return result
    result = _evaluate_attention_pipeline_envelope_uncached(envelope, fresh=fresh)
    with _attention_envelope_cache_lock:
        if key in _attention_envelope_cache:
            result = _attention_envelope_cache[key]
            _attention_envelope_cache.move_to_end(key)
            return result
        _attention_envelope_cache[key] = result
        if len(_attention_envelope_cache) > _ATTENTION_ENVELOPE_CACHE_SIZE:
            _attention_envelope_cache.popitem(last=False)
    return result


def _attention_resident_makespans(
        envelope, class_arrays, initial, oldest_slot, constant_index, count):
    """Admit queued CTAs in source order, using lane order to break ties."""
    lanes = envelope.active_lane_count
    paired = envelope.cta_admission_policy == "paired_resident_fifo"
    prefix = 2 * lanes if paired else count - 2 * lanes
    source = (
        matrix
        for _ in range(envelope.source_repeat_count)
        for matrix, work_class in zip(class_arrays, envelope.classes)
        for _ in range(work_class.count))
    # Equal inputs here are the same immutable matrix and the same incoming
    # state in this evaluation. Keep every state alive until the last CTA.
    initial_state = np.asarray(initial, dtype=np.float64)
    states = [initial_state] * lanes
    transitions = {}

    def advance(lane, matrix):
        previous = states[lane]
        key = id(matrix), id(previous)
        if key not in transitions:
            transitions[key] = (matrix + previous).max(axis=1)
        states[lane] = transitions[key]

    # Paired admission starts two adjacent CTAs on every SM. The bounded
    # suffix policy balances its fixed prefix before draining the last cohort.
    for ordinal in range(prefix):
        lane = ordinal // 2 if paired else ordinal % lanes
        advance(lane, next(source))
    available = [(state[oldest_slot], lane) for lane, state in enumerate(states)]
    heapq.heapify(available)
    for matrix in source:
        lane = available[0][1]
        advance(lane, matrix)
        heapq.heapreplace(available, (states[lane][oldest_slot], lane))
    return {
        f"lane{lane}": float(max(state[:constant_index]))
        for lane, state in enumerate(states)
    }


def _evaluate_attention_pipeline_envelope_uncached(
        envelope: AttentionPipelineEnvelope, *, fresh=False) -> PipelineDiagnostics:
    """Evaluate finite attention classes without CTA or worker expansion."""

    if not isinstance(envelope, AttentionPipelineEnvelope):
        raise TypeError(
            "evaluate_attention_pipeline_envelope requires "
            "AttentionPipelineEnvelope")
    phase_by_identity = {}
    multiplier_by_phase_identity = {}
    for work_class in envelope.classes:
        for phase in work_class.phases:
            identity = id(phase)
            phase_by_identity[identity] = phase
            multiplier = (
                envelope.source_repeat_count
                * work_class.count
                * phase.repeat_count)
            multiplier_by_phase_identity[identity] = (
                multiplier_by_phase_identity[identity] + multiplier
                if identity in multiplier_by_phase_identity
                else multiplier)
    service_names = tuple(sorted({
        stage.resource
        for phase in phase_by_identity.values()
        for stage in phase.stages if stage.resource != ATTENTION_CTA_LOCAL_BARRIER
    }))
    if any(not work_class.phases for work_class in envelope.classes):
        if _ATTENTION_SOURCE_ORDINAL_RESOURCE in service_names:
            raise ValueError(
                "attention source ordinal resource name is reserved")
        service_names += (_ATTENTION_SOURCE_ORDINAL_RESOURCE,)
    resources = {
        name: index for index, name in enumerate(service_names)}
    next_index = len(resources)
    buffer_indexes = []
    for buffer in envelope.buffers:
        indexes = tuple(range(next_index, next_index + buffer.slots))
        next_index += buffer.slots
        buffer_indexes.append((
            buffer.name, indexes,
            buffer.producer_stage, buffer.consumer_stage))
    constant_index = next_index
    state_size = constant_index + 1
    initial = [0.0] * state_size
    for _, indexes, _, _ in buffer_indexes:
        for index in indexes:
            initial[index] = _NEGATIVE_INFINITY
    initial[constant_index] = 0.0
    initial = tuple(initial)

    array_by_program = {}
    long_transitions = {}
    phase_transitions = {}
    base_phase_transitions = {}
    buffer_indexes = tuple(buffer_indexes)
    resource_layout = None
    if (fresh and has_prediction_preparation() and not lowering_services()
            and type(envelope) is AttentionPipelineEnvelope
            and all(globals()[name] is fn and fn.__code__ is code
                    for name, fn, code in _ATTENTION_ROW_BUILDERS)
            and type(envelope.buffers) is tuple
            and all(type(buffer) is PipelineBuffer and type(buffer.slots) is int
                    for buffer in envelope.buffers)
            and all(type(name) is str for name in resources)
            and all(type(name) is str and type(producer) is str and type(consumer) is str
                    for name, _, producer, consumer in buffer_indexes)):
        resource_layout = tuple(sorted(resources.items()))
    class_arrays = []
    class_programs = []
    for work_class in envelope.classes:
        program = tuple(id(phase) for phase in work_class.phases)
        if program not in array_by_program:
            matrix = _attention_class_transition_matrix(
                work_class, resources, buffer_indexes, constant_index,
                phase_transitions, base_phase_transitions, resource_layout=resource_layout)
            array_by_program[program] = np.asarray(matrix, dtype=np.float64)
        class_arrays.append(array_by_program[program])
        class_programs.append(program)
    class_arrays = tuple(class_arrays)
    base_class_count = len(envelope.classes)
    resident_fifo = envelope.cta_admission_policy in (
        "paired_resident_fifo", "bounded_resident_suffix_fifo")
    blocks = order = ()
    if resident_fifo:
        if (len(buffer_indexes) != 1
                or len(buffer_indexes[0][1]) != 2):
            raise ValueError(
                "resident FIFO admission requires exactly one "
                "two-slot lifecycle buffer")
        source_class_count = envelope.source_repeat_count * sum(
            work_class.count for work_class in envelope.classes)
        if source_class_count > 512:
            raise ValueError(
                "paired resident FIFO admission exceeds its 512-CTA "
                "mechanism bound")
        if source_class_count <= 2 * envelope.active_lane_count:
            raise ValueError(
                "resident FIFO admission requires a queued CTA tail")
        if (envelope.resident_tail_latency_s_per_panel > 0
                or envelope.resident_tail_latency_s_per_group > 0):
            raise ValueError(
                "resident FIFO admission already resolves the finite "
                "resident tail")
        signatures = ()
        compact_source_order = False
    else:
        class_period = (
            base_class_count
            if envelope.source_repeat_count > 1
            else _shortest_exact_period(tuple(
                (class_programs[index], work_class.count,
                 work_class.query_rows, work_class.panel_count)
                for index, work_class in enumerate(envelope.classes))))
        compact_source_order = class_period < len(envelope.classes)
        if envelope.source_repeat_count > 1:
            compact_source_order = True
        signatures, blocks, order = _attention_lane_program(
            tuple(work_class.count for work_class in envelope.classes),
            envelope.source_repeat_count, envelope.active_lane_count,
            class_period if compact_source_order else 0, _attention_transient_limit(state_size))
    composed_blocks = {}
    makespans = {}
    entries_by_key = {}
    maximum_initiation_interval = 0.0

    def _apply_entries_exact(entries, state):
        nonlocal maximum_initiation_interval
        # Execute the same short transient as _apply_attention_closed_form
        # in a contiguous state. Long repeats still require the affine proof.
        state = np.asarray(state, dtype=np.float64)
        for class_index, count in entries:
            class_index %= base_class_count
            if count <= _attention_transient_limit(state_size):
                matrix = class_arrays[class_index]
                for _ in range(count):
                    state = (matrix + state).max(axis=1)
            else:
                # Only the long-repeat proof needs immutable scalar rows.
                program = class_programs[class_index]
                if program not in long_transitions:
                    long_transitions[program] = tuple(map(
                        tuple, class_arrays[class_index].tolist()))
                state, interval = _apply_attention_closed_form(
                    long_transitions[program], count,
                    tuple(state.tolist()), constant_index)
                state = np.asarray(state, dtype=np.float64)
                maximum_initiation_interval = max(
                    maximum_initiation_interval, interval)
        return tuple(state.tolist())

    def _source_block_matrix(indices):
        if len(indices) == 1:
            return class_arrays[indices[0]]
        signature = tuple(class_programs[index] for index in indices)
        if signature not in composed_blocks:
            combined = class_arrays[indices[0]]
            for index in indices[1:]:
                combined = _array_product(class_arrays[index], combined)
            composed_blocks[signature] = combined
        return composed_blocks[signature]

    def _advance_stream(entries):
        if not compact_source_order:
            return _apply_entries_exact(entries, initial)
        state = initial
        for _, part in itertools.groupby(entries, lambda entry: entry[0] // class_period):
            block = tuple(part)
            if all(count == 1 for _, count in block):
                matrix = _source_block_matrix(tuple(i % base_class_count for i, _ in block))
                state = (matrix + state).max(axis=1)
            else:
                state = _apply_entries_exact(block, state)
        return state

    def _add_resident_tail(makespan, entries):
        if (envelope.resident_tail_latency_s_per_panel <= 0
                and envelope.resident_tail_latency_s_per_group <= 0):
            return makespan
        largest_panel_count = 0
        second_panel_count = 0
        for class_index, count in entries:
            work_class = envelope.classes[class_index % base_class_count]
            panel_count = work_class.panel_count
            if panel_count >= largest_panel_count:
                if count >= 2:
                    second_panel_count = panel_count
                else:
                    second_panel_count = largest_panel_count
                largest_panel_count = panel_count
            elif panel_count > second_panel_count:
                second_panel_count = panel_count
        makespan += (
            largest_panel_count - second_panel_count
        ) * envelope.resident_tail_latency_s_per_panel
        if envelope.resident_tail_group_interval_panels > 0:
            interval = envelope.resident_tail_group_interval_panels
            makespan += (
                math.ceil(largest_panel_count / interval)
                - math.ceil(second_panel_count / interval)
            ) * envelope.resident_tail_latency_s_per_group
        return makespan

    if resident_fifo:
        makespans = _attention_resident_makespans(
            envelope, class_arrays, initial, buffer_indexes[0][1][0],
            constant_index, source_class_count)

    batched_states = None
    if blocks:
        # The longest stream comes first, so every column updates a prefix.
        # No padding CTA or extra arithmetic is needed on shorter lanes.
        lane_order, columns = order
        matrices = np.asarray([_source_block_matrix(block) for block in blocks])
        states = np.tile(np.asarray(initial, dtype=np.float64), (len(signatures), 1))
        for indices in columns:
            live = states[:len(indices)]
            live[:] = (matrices[list(indices)] + live[:, None, :]).max(axis=2)
        batched_states = [None] * len(signatures)
        for lane, state in zip(lane_order, states.tolist(), strict=True):
            batched_states[lane] = state

    for signature_index, (entries, multiplicity) in enumerate(signatures):
        state = (batched_states[signature_index] if batched_states is not None
                 else _advance_stream(entries))
        key = f"signature{signature_index}_x{multiplicity}"
        makespans[key] = _add_resident_tail(
            max(state[:constant_index]), entries)
        entries_by_key[key] = entries

    if compact_source_order:
        approximate_maximum = max(makespans.values())
        tolerance = (
            1024 * max(len(entries) for entries, _ in signatures)
            * math.ulp(max(1.0, abs(approximate_maximum))))
        for key, makespan in tuple(makespans.items()):
            if approximate_maximum - makespan > tolerance:
                continue
            entries = entries_by_key[key]
            exact_state = _apply_entries_exact(entries, initial)
            makespans[key] = _add_resident_tail(
                max(exact_state[:constant_index]), entries)
    execution_time = max(makespans.values())

    stage_service = {}
    for identity, phase in phase_by_identity.items():
        multiplier = multiplier_by_phase_identity[identity]
        for stage in phase.stages:
            stage_service[stage.name] = (
                stage_service[stage.name]
                + multiplier * stage.duration_s
                if stage.name in stage_service
                else multiplier * stage.duration_s)
    return PipelineDiagnostics(
        execution_time_s=execution_time,
        initiation_interval_s=maximum_initiation_interval,
        worker_makespan_s=makespans,
        stage_service_s=stage_service,
        critical_path=(
            "attention_envelope/startup",
            "attention_envelope/steady_state",
            "attention_envelope/tail",
        ),
        tasks=(),
    )


def evaluate_barrier_pipeline_envelope(
        envelope: BarrierPipelineEnvelope) -> PipelineDiagnostics:
    """Evaluate independent tile classes without materializing CTAs.

    Every class has a source-proven full resource barrier at its entry.  Its
    duration can therefore be evaluated once, then summed exactly according to
    the physical class histogram of every worker.
    """

    if not isinstance(envelope, BarrierPipelineEnvelope):
        raise TypeError(
            "evaluate_barrier_pipeline_envelope requires "
            "BarrierPipelineEnvelope")
    class_count = len(envelope.classes)
    if not class_count:
        raise ValueError("barrier pipeline envelope has no classes")
    class_durations = (
        envelope.class_durations_s
        if envelope.class_durations_s else tuple(
            _evaluate_barrier_pipeline_sequence(sequence, envelope.buffers)
            for sequence in envelope.classes))
    class_totals = tuple(
        sum(counts[index] for counts in envelope.counts_by_worker)
        for index in range(class_count))
    worker_makespan = {
        str(worker): math.fsum(
            count * class_durations[index]
            for index, count in enumerate(counts))
        for worker, counts in enumerate(envelope.counts_by_worker)
    }
    execution_time = max(worker_makespan.values())
    stage_service = {}
    if envelope.class_stage_service_s:
        for services, total in zip(
                envelope.class_stage_service_s, class_totals):
            for name, duration in services:
                stage_service[name] = (
                    stage_service[name] + total * duration
                    if name in stage_service else total * duration)
    else:
        for sequence, total in zip(envelope.classes, class_totals):
            for task in sequence.tasks:
                multiplier = total * task.repeat_count * sequence.repeat_count
                for stage in task.stages:
                    stage_service[stage.name] = (
                        stage_service[stage.name]
                        + multiplier * stage.duration_s
                        if stage.name in stage_service
                        else multiplier * stage.duration_s)
    critical_class = max(
        range(class_count), key=lambda index: class_durations[index])
    return PipelineDiagnostics(
        execution_time_s=execution_time,
        initiation_interval_s=0.0,
        worker_makespan_s=worker_makespan,
        stage_service_s=stage_service,
        critical_path=(
            "barrier_pipeline_envelope/"
            f"{envelope.classes[critical_class].name}",),
        tasks=(),
    )


def _evaluate_barrier_pipeline_sequence(sequence, buffers):
    """Return one full-resource-barrier tile class makespan exactly.

    Barrier envelopes run classes independently and then sum their complete
    worker-local spans.  A direct local replay avoids constructing a dense
    max-plus plan for every tile class while retaining each source stage,
    dependency, buffer credit, and compressed K-loop repetition.
    """

    resource_completion = {}
    buffer_completion = {
        buffer.name: [_NEGATIVE_INFINITY] * buffer.slots
        for buffer in buffers}
    for task in sequence.tasks:
        for _ in range(task.repeat_count):
            prior_resource_completion = dict(resource_completion)
            stage_start = {}
            stage_end = {}
            old_buffer_completion = {
                name: tuple(values)
                for name, values in buffer_completion.items()}
            for stage_index, stage in enumerate(task.stages):
                if stage.resource in resource_completion:
                    resource_start = resource_completion[stage.resource]
                else:
                    resource_start = 0.0
                candidates = [resource_start]
                predecessors = _stage_predecessors(task, stage_index)
                if not predecessors:
                    candidates.append(0.0)
                else:
                    candidates.extend(
                        stage_end[name] for name in predecessors)
                candidates.extend(
                    stage_start[name]
                    for name in _stage_start_predecessors(task, stage_index))
                for name in _stage_prior_resources(task, stage_index):
                    if name in prior_resource_completion:
                        candidates.append(prior_resource_completion[name])
                    else:
                        candidates.append(0.0)
                for buffer in buffers:
                    if buffer.producer_stage == stage.name:
                        candidates.append(old_buffer_completion[
                            buffer.name][0])
                start = max(candidates)
                end = start + stage.duration_s
                stage_start[stage.name] = start
                stage_end[stage.name] = end
                resource_completion[stage.resource] = (
                    start + stage.occupancy_s)
            for buffer in buffers:
                if buffer.consumer_stage not in stage_end:
                    continue
                values = old_buffer_completion[buffer.name]
                buffer_completion[buffer.name] = list(values[1:]) + [
                    (stage_start[buffer.consumer_stage]
                     if buffer.release == "start"
                     else stage_end[buffer.consumer_stage])]
    if not resource_completion:
        raise RuntimeError("barrier pipeline class has no resource stages")
    return max(resource_completion.values())


def _maxplus_power_matrix(powers, exponent, size, *, as_array=False):
    result = None
    arrays = exponent > 0 and type(powers[0]) is np.ndarray
    product = _array_product if arrays else _maxplus_product
    bit = 0
    remaining = exponent
    while remaining > 0:
        if remaining & 1:
            result = (
                powers[bit] if result is None
                else product(powers[bit], result))
        bit += 1
        remaining >>= 1
    if arrays and not as_array:
        return tuple(map(tuple, result.tolist()))
    return _maxplus_identity(size) if result is None else result


def _maxplus_power_apply(powers, exponent, vector):
    if exponent > 0 and type(powers[0]) is np.ndarray:
        state = np.ascontiguousarray(vector, dtype=np.float64)
        for bit in range(exponent.bit_length()):
            if exponent & (1 << bit):
                state = (powers[bit] + state).max(axis=1)
        return tuple(state.tolist())
    output = tuple(vector)
    bit = 0
    remaining = exponent
    while remaining > 0:
        if remaining & 1:
            output = _maxplus_apply(powers[bit], output)
        bit += 1
        remaining >>= 1
    return output


class _DenseTransition:
    """Invocation-local controller state. Avoid tuple/array round trips.

    The row program produces a square matrix. Keep its powers only while
    advancing the current set of workers, in the same binary order as the
    general max-plus evaluator.
    """
    __slots__ = ("powers",)

    def __init__(self, matrix):
        self.powers = [matrix]

    def permuted(self, indices):
        matrix = self.powers[0]
        result = np.empty_like(matrix)
        result[np.ix_(indices, indices)] = matrix
        result.setflags(write=False)
        return _DenseTransition(result)

    @staticmethod
    def compose(transitions):
        first = transitions[0]
        if len(transitions) == 1:
            return first
        result = first.powers[0]
        for other in transitions[1:]:
            result = _array_product(other.powers[0], result)
        return _DenseTransition(result)

    def advance(self, count, state):
        if count.bit_length() > len(self.powers):
            self.powers = _extend_maxplus_powers(list(self.powers), count)
        return _maxplus_power_apply(self.powers, count, state)


def apply_repeated_maxplus_transition(transition, repeat_count, state):
    """Advance a fixed-size analytical recurrence without loop expansion."""

    if (isinstance(repeat_count, bool)
            or not isinstance(repeat_count, int)
            or repeat_count < 0):
        raise ValueError("max-plus repeat count must be a non-negative integer")
    if repeat_count == 0:
        return tuple(state)
    if not isinstance(transition, tuple) or not transition:
        raise TypeError("max-plus transition must be a non-empty tuple")
    size = len(transition)
    if len(state) != size or any(
            not isinstance(row, tuple) or len(row) != size
            for row in transition):
        raise ValueError("max-plus transition and state dimensions disagree")
    return _maxplus_power_apply(
        _maxplus_powers(transition, repeat_count), repeat_count, tuple(state))


def apply_maxplus_transition_programs(programs, states):
    """Advance independent same-size max-plus programs in one array batch.

    Each program is an ordered tuple of ``(transition, repeat_count)`` pairs.
    Binary powers retain the exact logarithmic recurrence used by
    :func:`apply_repeated_maxplus_transition`; only independent worker states
    share one vectorized reduction.
    """

    if not isinstance(programs, tuple) or not isinstance(states, tuple):
        raise TypeError("max-plus programs and states must be tuples")
    if len(programs) != len(states):
        raise ValueError("max-plus program and state counts differ")
    if not programs:
        return ()
    state_size = None
    power_programs = []
    validated_transition_ids = set()
    for program_index, (program, state) in enumerate(
            zip(programs, states, strict=True)):
        if not isinstance(program, tuple) or not isinstance(state, tuple):
            raise TypeError("max-plus programs and states must contain tuples")
        if state_size is None:
            state_size = len(state)
            if state_size <= 0:
                raise ValueError("max-plus states must be non-empty")
        elif len(state) != state_size:
            raise ValueError("max-plus program state dimensions disagree")
        power_sequence = []
        for transition, repeat_count in program:
            if (isinstance(repeat_count, bool)
                    or not isinstance(repeat_count, int)
                    or repeat_count < 0):
                raise ValueError(
                    "max-plus program repeat counts must be non-negative integers")
            if repeat_count == 0:
                continue
            transition_id = id(transition)
            if transition_id not in validated_transition_ids:
                if (not isinstance(transition, tuple)
                        or len(transition) != state_size
                        or any(not isinstance(row, tuple)
                               or len(row) != state_size
                               for row in transition)):
                    raise ValueError(
                        "max-plus program transition and state dimensions "
                        "disagree")
                validated_transition_ids.add(transition_id)
            powers = _maxplus_powers(transition, repeat_count)
            bit = 0
            remaining = repeat_count
            while remaining > 0:
                if remaining & 1:
                    matrix = powers[bit]
                    power_sequence.append(matrix if type(matrix) is np.ndarray
                                          else _maxplus_matrix_array(matrix))
                bit += 1
                remaining >>= 1
        power_programs.append(tuple(power_sequence))
    state_array = np.ascontiguousarray(states, dtype=np.float64)
    positions = [0] * len(power_programs)
    while True:
        active = tuple(
            index for index, program in enumerate(power_programs)
            if positions[index] < len(program))
        if not active:
            break
        matrices = np.stack(tuple(
            power_programs[index][positions[index]]
            for index in active))
        vectors = state_array[np.asarray(active)]
        state_array[np.asarray(active)] = np.max(
            matrices + vectors[:, np.newaxis, :], axis=2)
        for index in active:
            positions[index] += 1
    return tuple(tuple(row.tolist()) for row in state_array)


def compose_maxplus_transitions(transitions):
    """Compose an ordered finite program of fixed-size max-plus steps."""

    if not isinstance(transitions, tuple) or not transitions:
        raise TypeError(
            "max-plus transition program must be a non-empty tuple")
    size = len(transitions[0])
    if size <= 0:
        raise ValueError("max-plus transition dimension must be positive")
    for transition in transitions:
        if (not isinstance(transition, tuple)
                or len(transition) != size
                or any(not isinstance(row, tuple) or len(row) != size
                       for row in transition)):
            raise ValueError(
                "max-plus transition program dimensions disagree")
    result = transitions[0]
    for transition in transitions[1:]:
        result = _maxplus_product(transition, result)
    return result


def _expression_basis(size, index):
    values = [_NEGATIVE_INFINITY] * size
    values[index] = 0.0
    return tuple(values)


def _expression_max(expressions):
    return tuple(max(values) for values in zip(*expressions))




def _state_layout(plan):
    resource_index = {
        resource.name: index
        for index, resource in enumerate(plan.resources)
    }
    next_index = len(resource_index)
    buffer_indexes = {}
    for buffer in plan.buffers:
        indexes = tuple(range(next_index, next_index + buffer.slots))
        buffer_indexes[buffer.name] = indexes
        next_index += buffer.slots
    constant_index = next_index
    return resource_index, buffer_indexes, constant_index


def _task_transition_matrix(
        task, plan, resource_index, buffer_indexes, constant_index,
        topology=None):
    """Build the exact max-plus recurrence for one logical task."""

    if topology is not None:
        return _bind_pipeline_topology(
            topology,
            task.stages,
            resource_index,
            buffer_indexes,
            constant_index,
            _stage_signature=topology.stage_signature,
        )
    return _compile_pipeline_transition(
        task.stages,
        resource_index,
        buffer_indexes,
        _pipeline_buffer_topology_signature(plan.buffers),
        constant_index,
    )


def _advance_one_task(
        task, state, topology, skeleton):
    """Advance one logical task and retain its concrete stage timestamps."""

    output = list(state)
    stage_start_values = [None] * len(task.stages)
    stage_end_values = [None] * len(task.stages)
    for stage_index, stage in enumerate(task.stages):
        resource_index = skeleton.stage_resource_indexes[stage_index]
        start = output[resource_index]
        predecessors = topology.predecessor_indexes[stage_index]
        if not predecessors:
            start = max(start, output[skeleton.constant_index])
        else:
            for index in predecessors:
                start = max(start, stage_end_values[index])
        for index in topology.start_predecessor_indexes[stage_index]:
            start = max(start, stage_start_values[index])
        for index in skeleton.stage_prior_resource_indexes[stage_index]:
            start = max(start, state[index])
        for index in topology.producer_buffer_indexes[stage_index]:
            start = max(start, state[skeleton.buffer_indexes[index][0]])
        end = start + stage.duration_s
        stage_start_values[stage_index] = start
        stage_end_values[stage_index] = end
        output[resource_index] = start + stage.occupancy_s
    for buffer_index, (_, _, _, _, release) in enumerate(
            topology.buffer_signature):
        consumer_index = topology.consumer_stage_indexes[buffer_index]
        if consumer_index is None:
            continue
        indexes = skeleton.buffer_indexes[buffer_index]
        for destination, source in zip(indexes, indexes[1:]):
            output[destination] = state[source]
        output[indexes[-1]] = (
            stage_start_values[consumer_index]
            if release == "start"
            else stage_end_values[consumer_index])
    output[skeleton.constant_index] = 0.0
    names = tuple(item[0] for item in topology.stage_signature)
    return (
        tuple(output),
        dict(zip(names, stage_start_values)),
        dict(zip(names, stage_end_values)),
    )


@lru_cache(maxsize=1)
def _maxplus_chain():
    solve = _library("maxplus").midlayer_maxplus_chain
    solve.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_char_p,
                      ctypes.c_void_p, ctypes.c_void_p)
    solve.restype = ctypes.c_int
    return solve


@dataclasses.dataclass(frozen=True, slots=True)
class _SequenceSteps:
    """Integer operand indexes for a repeated sequence and its endpoints."""

    code: bytes
    inputs: int
    operations: int
    fields: tuple

    def apply(self, sequence, state):
        if (type(self.code) is not bytes or len(self.code) % 4
                or not 0 < self.inputs < 2**31 or not 0 <= self.operations < 2**31):
            raise ValueError("invalid max-plus sequence layout")
        recording = lowering_services()
        values = [0., *state] if recording else array("d", (0., *state))
        for task in sequence.tasks:
            for stage in task.stages:
                values.extend((stage.duration_s, stage.occupancy_s))
        count = len(self.code) // 4 - 2 * self.operations
        if len(values) != self.inputs or not len(state) <= count < 2**31:
            raise ValueError("inconsistent pipeline sequence layout")
        operands = array("d", values) if recording else values
        result = array("d", [0.]) * count
        status = _maxplus_chain()(len(values), self.operations, count, self.code,
                                  operands.buffer_info()[0], result.buffer_info()[0])
        if status == 3:
            raise MemoryError("max-plus sequence workspace")
        if status == 2:
            return None  # Preserve the general solver's overflow and signed-zero handling.
        if status:
            raise ValueError("invalid pipeline sequence dependency")
        outputs = (lower_chain(self.code, self.operations, values, result)
                   if recording else result.tolist())
        after = tuple(outputs[:len(state)])
        first, last = [], []

        def endpoints(task, names, start, end):
            return (task, dict(zip(names, outputs[start:start + len(names)])),
                    dict(zip(names, outputs[end:end + len(names)])))

        for task, (names, a, b, c, d) in zip(sequence.tasks, self.fields, strict=True):
            first.append(endpoints(task, names, a, b))
            last.append(first[-1] if a == c else endpoints(task, names, c, d))
        return after, tuple(first), tuple(last), outputs[-2], outputs[-1]


@runtime_lru_cache(maxsize=256, structural=True)
def _sequence_steps(bindings, repeats, program_runs):
    """Spend compilation work only after the same schedule occurs twice."""
    seen = compiled = False
    steps = None

    def prepare():
        nonlocal compiled, seen, steps
        layouts = _SEQUENCE_LAYOUTS.get()
        if not seen:
            seen = True
        elif not compiled:
            # The ordinary budget is smaller. Its accepted layout is valid
            # for lowering, while a rejected layout still needs the larger
            # budget check. Only the current solve supplies these bindings.
            if layouts is not None and lowering_services() and (bindings, repeats, program_runs) in layouts:
                steps = layouts[bindings, repeats, program_runs]
            else:
                steps = _compile_sequence_steps(bindings, repeats, program_runs)
            compiled = True
        if layouts is not None and steps is not None and not lowering_services():
            layouts[bindings, repeats, program_runs] = steps
        return steps

    return prepare


def _compile_sequence_steps(bindings, repeats, program_runs):
    """Lower a bounded binary max-plus recurrence to scalar operations.

    Slot 0 is zero, -1 is an unreachable matrix coefficient. Other leaves
    read the caller's state and current stage durations and occupancies.
    Only the topology and repetition counts enter this builder.
    """
    width = bindings[0][1].constant_index + 1
    inputs = 1 + width + 2 * sum(len(t.stage_signature) for t, _, _ in bindings)
    # Keep large state spaces in matrix form. A dense square costs width^3
    # candidates. Limit the size and construction cost of each scalar program.
    levels = repeats.bit_length() - 1 + sum(n.bit_length() for _, _, n in bindings)
    # A one-off scalar lowering can fold repeated expressions before
    # enforcing its own instruction bound. Keep the direct path smaller.
    budget = 262144 if lowering_services() else 65536
    if width ** 3 * levels > budget or inputs > 256:
        return None
    code, nodes = [], {}

    def emit(left, right, *, add):
        if left == -1 or right == -1:
            return -1 if add else max(left, right)
        if add and (left == 0 or right == 0):
            return max(left, right)
        if not add and left == right:
            return left
        key = (left if add else ~left, right)
        if key in nodes:
            return nodes[key]
        index = inputs + len(nodes)
        nodes[key] = index
        code.extend(key)
        return index

    def maximum(items):
        value = -1
        for item in items:
            value = emit(value, item, add=False)
        return value

    def apply(matrix, column):
        # Fold the reachable pairs directly in row order. The first pair
        # already wins against the unreachable initial coefficient.
        result = []
        for row in matrix:
            value = -1
            for a, b in zip(row, column):
                if a != -1 and b != -1:
                    term = emit(a, b, add=True)
                    value = term if value == -1 else emit(value, term, add=False)
            result.append(value)
        return tuple(result)

    def product(left, right):
        return tuple(zip(*(apply(left, column) for column in zip(*right))))

    def power(matrix, count, vector=None):
        # Preserve the least-significant-bit-first reduction, including the
        # distinction between a matrix power and its application to a state.
        current = vector
        while count:
            if count & 1:
                if vector is not None:
                    current = apply(matrix, current)
                else:
                    current = matrix if current is None else product(matrix, current)
            count >>= 1
            if count:
                matrix = product(matrix, matrix)
        return current

    def run(dag, state, prices):
        operations, slots = dag
        values = list(state)
        for a, b, c, price in operations:
            values.append(emit(maximum((values[a], values[b], values[c])), prices[price], add=True))
        return tuple(values[i] for i in slots)

    identity = tuple(tuple(0 if i == j else -1 for i in range(width)) for j in range(width))
    tasks = []
    offset = 1 + width
    body = None
    for topology, skeleton, n in bindings:
        names = tuple(item[0] for item in topology.stage_signature)
        prices = (0, *range(offset, offset + 2 * len(names)))
        offset += 2 * len(names)
        dag = _pipeline_row_program(topology, skeleton, endpoints=True)
        matrix = None
        if repeats > 1 or program_runs > 2 or n > 1:
            matrix = tuple(zip(*(run(dag, column, prices)[:width] for column in identity)))
            if repeats > 1 or program_runs > 2:
                full = power(matrix, n)
                body = full if body is None else product(full, body)
        tasks.append((dag, prices, names, matrix, n))

    def occurrence(state):
        diagnostics = []
        for dag, prices, names, matrix, n in tasks:
            first = run(dag, state, prices)
            final = first if n == 1 else run(dag, power(matrix, n - 1, state), prices)
            state = final[:width]
            diagnostics.append((first[width:width + len(names)], final[width + len(names):]))
        return state, diagnostics, final[width]

    initial = tuple(range(1, width + 1))
    state, first, last_start = occurrence(initial)
    last = first
    if program_runs > 1:
        # A sparse program advances the first sequence directly. Each
        # interior occurrence applies the full matrix once, in order.
        # The last occurrence again exposes the exact task endpoints.
        for _ in range(program_runs - 2):
            state = apply(body, state)
        state, last, last_start = occurrence(state)
    elif repeats > 1:
        state, last, last_start = occurrence(power(body, repeats - 1, initial))
    fields = []
    outputs = list(state)
    for (_, _, names, _, _), a, b in zip(tasks, first, last):
        pos, size = len(outputs), len(names)
        outputs.extend(a[0] + a[1])
        end = pos
        if first is not last:
            end = len(outputs)
            outputs.extend(b[0] + b[1])
        fields.append((names, pos, pos + size, end, end + size))
    outputs.extend((first[0][0][0], last_start))
    if 4 * (len(code) + len(outputs)) > budget:
        return None
    code.extend(outputs)
    instructions = struct.pack(f"={len(code)}i", *code)
    return _SequenceSteps(instructions, inputs, len(nodes), tuple(fields))


@lru_cache(maxsize=1)
def _task_run_solver():
    solve = _library("maxplus").midlayer_task_run
    solve.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_char_p,
                      ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p)
    solve.restype = ctypes.c_int
    return solve


@runtime_lru_cache(maxsize=256, structural=True)
def _task_run_program(topology, skeleton):
    """Pack the source rows once, independently of services or repetition count."""
    ops, outputs = _pipeline_row_program(topology, skeleton, endpoints=True)
    names = tuple(stage[0] for stage in topology.stage_signature)
    code = b"".join(struct.pack("=4i", *op) for op in ops)
    code += struct.pack(f"={len(outputs)}i", *outputs)
    return names, len(ops), code


def _task_run_endpoints(task, state, topology, skeleton):
    """Return the same worker state and named endpoints as advance_pattern."""
    # The ordinary solver compares a buffer's release on each occurrence.
    # Only an exact string fixes this comparison for the compiled rows.
    if topology.buffer_signature and any(type(item[4]) is not str for item in topology.buffer_signature):
        return None
    names, count, code = _task_run_program(topology, skeleton)
    width, stages = skeleton.constant_index + 1, len(names)
    outputs = width + 2 * stages
    if (type(code) is not bytes or len(code) != 16 * count + 4 * outputs
            or not 0 < width < 2**31 or not 0 <= count < 2**31 - width
            or not 0 < stages < 2**30 or len(task.stages) != stages or len(state) != width):
        raise ValueError("invalid repeated task layout")
    prices = [0.]
    for stage in task.stages:
        duration, occupancy = stage.duration_s, stage.occupancy_s
        if type(duration) is not float or type(occupancy) is not float:
            return None
        prices.extend((duration, occupancy))
    values = array("d", (*prices, *state))
    result = array("d", [0.]) * (2 * outputs)
    status = _task_run_solver()(width, count, len(prices), code, task.repeat_count - 1,
                                values.buffer_info()[0], result.buffer_info()[0])
    if status == 2:
        return None
    if status == 3:
        raise MemoryError("repeated task workspace")
    if status:
        raise ValueError("invalid repeated task dependency")
    # Each occurrence emits state, stage starts and stage ends, in order.
    clocks = result.tolist()
    first_start = dict(zip(names, clocks[width:width + stages]))
    last_end = dict(zip(names, clocks[-stages:]))
    diagnostics = ((task, first_start, last_end),)
    return (tuple(clocks[outputs:outputs + width]), diagnostics,
            clocks[width], clocks[outputs + width])


def _linear_task_endpoints(task, state, resources, constant, ports=None):
    """Advance a single worker-local chain without building a transition DAG."""
    if (type(task.stages) is not tuple or not task.stages
            or not all(type(value) is float for value in state)):
        return None
    output, starts, ends = list(state), {}, {}
    previous, end = None, state[constant]
    for stage in task.stages:
        if ports is not None and (identity := id(stage)) in ports:
            name, port = ports[identity]
        else:
            if type(stage) is not PipelineStage:
                return None
            name, resource = stage.name, stage.resource
            if (type(name) is not str or type(resource) is not str or resource not in resources
                    or type(stage.start_predecessors) is not tuple or stage.start_predecessors
                    or type(stage.prior_resources) is not tuple or stage.prior_resources):
                return None
            port = resources[resource]
            if ports is not None:
                ports[identity] = name, port
        duration, occupancy = stage.duration_s, stage.occupancy_s
        if name in starts or type(duration) is not float or type(occupancy) is not float:
            return None
        parents = stage.predecessors
        if parents is not None:
            # An explicit empty tuple on a later stage opens a new branch.
            if type(parents) is not tuple:
                return None
            if previous is None:
                if parents:
                    return None
            elif len(parents) != 1 or type(parents[0]) is not str or parents[0] != previous:
                return None
        # Preserve the first operand of max in a tie and each live addition.
        available = output[port]
        start = end if end > available else available
        end = start + duration
        output[port] = end if occupancy is duration else start + occupancy
        starts[name], ends[name] = start, end
        previous = name
    output[constant] = 0.0
    first = starts[task.stages[0].name]
    return tuple(output), ((task, starts, ends),), first, first


def _task_run_binding(task, buffer_signature, resource_layout, buffer_layout, constant_index):
    signature = _pipeline_stage_topology_signature(task.stages)
    topology = _compile_pipeline_topology(signature, buffer_signature, False)
    skeleton = _compile_pipeline_binding_skeleton(
        topology, resource_layout, buffer_layout, constant_index, None)
    return topology, skeleton


def _repeated_timing(worker_makespan, first_stage_first_start, first_stage_last_start,
                     worker_logical_tasks, terminal_task):
    """Select the same terminal label and interval for every repeated worker schedule."""
    execution_time = max(worker_makespan)
    intervals = []
    for worker in first_stage_first_start:
        task_count = worker_logical_tasks[worker]
        if task_count < 2:
            continue
        intervals.append((
            first_stage_last_start[worker]
            - first_stage_first_start[worker]
        ) / (task_count - 1))
    initiation_interval = max(intervals) if intervals else 0.0
    if terminal_task is None:
        raise RuntimeError("repeated pipeline produced no terminal task")
    terminal_entry_name, terminal_logical_task, terminal_outer_repeats = (
        terminal_task)
    total_terminal_repeats = (
        terminal_logical_task.repeat_count * terminal_outer_repeats)
    base_label = (
        terminal_logical_task.name
        if terminal_entry_name is None
        else f"{terminal_entry_name}/{terminal_logical_task.name}")
    repeat_label = (
        base_label if total_terminal_repeats == 1
        else f"{base_label}[repeat={total_terminal_repeats}]")
    critical_path = tuple(
        f"{repeat_label}/{stage.name}"
        for stage in terminal_logical_task.stages)
    if not math.isfinite(execution_time):
        raise RuntimeError("repeated pipeline produced a non-finite makespan")
    return execution_time, initiation_interval, critical_path


def _evaluate_repeated_pipeline(plan: PipelinePlan, *, expand_workers=False,
                                worker_layout=None) -> PipelineDiagnostics:
    """Evaluate repeated worker-local tasks without expanding logical tiles."""

    non_worker_resources = {
        resource.name for resource in plan.resources
        if resource.scope != "worker" or resource.slots != 1
    }
    non_worker_buffers = {
        buffer.name for buffer in plan.buffers
        if buffer.scope != "worker"
    }
    if non_worker_resources or non_worker_buffers:
        raise ValueError(
            "repeated pipeline tasks require one-slot worker-local resources "
            "and worker-local buffers: "
            f"resources={sorted(non_worker_resources)}, "
            f"buffers={sorted(non_worker_buffers)}")

    if len(plan.tasks) == 1 and type(plan.tasks[0]) is PipelineTaskProgram:
        entry = plan.tasks[0]
        if _single_program_task(entry, plan.resources):
            return _evaluate_single_task(plan, entry.patterns[0].tasks[0],
                                         program=entry, expand_workers=expand_workers)

    resource_index, buffer_indexes, constant_index = _state_layout(plan)
    initial_state = [0.0] * (constant_index + 1)
    for name, duration_s in plan.initial_resource_availability_s:
        initial_state[resource_index[name]] = duration_s
    for indexes in buffer_indexes.values():
        for index in indexes:
            initial_state[index] = _NEGATIVE_INFINITY
    initial_state[constant_index] = 0.0
    # Every advance returns a new tuple. Idle and equivalent lanes need
    # no per-worker copy of the original state or of its string labels.
    worker_state = [tuple(initial_state)] * plan.worker_count
    worker_makespan = [0.0] * plan.worker_count
    first_stage_first_start = {}
    first_stage_last_start = {}
    worker_logical_tasks = [0] * plan.worker_count
    stage_service = {}
    task_diagnostics = []
    terminal_task = None
    terminal_end = -1.0
    transition_cache = {}
    power_cache = {}
    task_matrix_cache = {}
    pattern_matrix_cache = {}
    sequence_matrix_cache = {}
    sequence_sparse_rows_cache = {}
    sequence_power_cache = {}
    program_trie_roots = {}
    program_trie_edges = {}
    next_program_node_id = 0
    program_count_cache = {}

    task_key_cache = {}
    task_binding_cache = {}
    buffer_signature = _pipeline_buffer_topology_signature(plan.buffers)
    resource_layout = tuple(sorted(resource_index.items()))
    buffer_layout = tuple(
        buffer_indexes[item[0]] for item in buffer_signature)

    def task_binding(task):
        cache_key = id(task.stages)
        if cache_key in task_binding_cache:
            source_stages, binding = task_binding_cache[cache_key]
            if source_stages is not task.stages:
                raise RuntimeError(
                    "pipeline task-binding identity cache collision")
            return binding
        binding = _task_run_binding(task, buffer_signature, resource_layout, buffer_layout, constant_index)
        task_binding_cache[cache_key] = (task.stages, binding)
        return binding

    def task_key(task):
        cache_key = id(task.stages)
        if cache_key in task_key_cache:
            source_stages, key = task_key_cache[cache_key]
            if source_stages is not task.stages:
                raise RuntimeError("pipeline task-key identity cache collision")
            return key
        topology, _ = task_binding(task)
        key = tuple(
            (
                signature[0], signature[1], stage.duration_s,
                stage.occupancy_s, signature[2], signature[3], signature[4],
            )
            for signature, stage in zip(
                topology.stage_signature, task.stages))
        task_key_cache[cache_key] = (task.stages, key)
        return key

    def task_powers(task, exponent):
        key = task_key(task)
        if key not in transition_cache:
            topology, _ = task_binding(task)
            transition_cache[key] = _task_transition_matrix(
                task, plan, resource_index, buffer_indexes, constant_index,
                topology)
        if (key not in power_cache
                or len(power_cache[key]) < exponent.bit_length()):
            power_cache[key] = _maxplus_powers(
                transition_cache[key], exponent)
        return power_cache[key]

    def task_run_matrix(task):
        key = (task_key(task), task.repeat_count)
        if key in task_matrix_cache:
            return task_matrix_cache[key]
        transition_key = key[0]
        if transition_key not in transition_cache:
            topology, _ = task_binding(task)
            transition_cache[transition_key] = _task_transition_matrix(
                task, plan, resource_index, buffer_indexes, constant_index,
                topology)
        if task.repeat_count == 1:
            matrix = transition_cache[transition_key]
        else:
            matrix = _maxplus_power_matrix(
                task_powers(task, task.repeat_count),
                task.repeat_count,
                constant_index + 1,
            )
        task_matrix_cache[key] = matrix
        return matrix

    def pattern_key(pattern):
        return tuple(
            (task_key(task), task.repeat_count) for task in pattern)

    def sequence_key(sequence):
        return (pattern_key(sequence.tasks), sequence.repeat_count)

    def cached_sequence_powers(key, matrix, exponent):
        required = exponent.bit_length()
        if key not in sequence_power_cache:
            sequence_power_cache[key] = (_first_power(matrix),)
        if len(sequence_power_cache[key]) < required:
            sequence_power_cache[key] = _extend_maxplus_powers(
                list(sequence_power_cache[key]), exponent)
        return sequence_power_cache[key]

    def advance_task_run(task, state):
        topology, skeleton = task_binding(task)
        state_after_first, first_start, first_end = _advance_one_task(
            task, state, topology, skeleton)
        if task.repeat_count == 1:
            return state_after_first, first_start, first_start, first_end
        powers = task_powers(task, task.repeat_count - 1)
        state_before_last = _maxplus_power_apply(
            powers, task.repeat_count - 1, state)
        state_after, last_start, last_end = _advance_one_task(
            task, state_before_last, topology, skeleton)
        return state_after, first_start, last_start, last_end

    def pattern_matrix(pattern):
        key = pattern_key(pattern)
        if key in pattern_matrix_cache:
            return pattern_matrix_cache[key]
        result = None
        for task in pattern:
            task_matrix = task_run_matrix(task)
            result = (
                task_matrix if result is None
                else _maxplus_product(task_matrix, result))
        if result is None:
            raise RuntimeError("pipeline pattern has no logical task")
        pattern_matrix_cache[key] = result
        return result

    def sequence_matrix(sequence):
        key = sequence_key(sequence)
        if key in sequence_matrix_cache:
            return sequence_matrix_cache[key]
        matrix = pattern_matrix(sequence.tasks)
        if sequence.repeat_count > 1:
            powers = cached_sequence_powers(
                ("sequence_body", key), matrix, sequence.repeat_count)
            matrix = _maxplus_power_matrix(
                powers, sequence.repeat_count, constant_index + 1)
        sequence_matrix_cache[key] = matrix
        return matrix

    def sequence_sparse_rows(sequence, matrix):
        key = sequence_key(sequence)
        if key not in sequence_sparse_rows_cache:
            sequence_sparse_rows_cache[key] = _maxplus_sparse_rows(matrix)
        return sequence_sparse_rows_cache[key]

    def advance_pattern(pattern, state):
        output = state
        diagnostics = []
        first_logical_start = None
        last_logical_start = None
        for task in pattern:
            output, first_start, last_start, last_end = advance_task_run(
                task, output)
            first_stage = task.stages[0].name
            if first_logical_start is None:
                first_logical_start = first_start[first_stage]
            last_logical_start = last_start[first_stage]
            diagnostics.append((task, first_start, last_end))
        if first_logical_start is None or last_logical_start is None:
            raise RuntimeError("pipeline sequence has no logical task")
        return (
            output, tuple(diagnostics),
            first_logical_start, last_logical_start)

    prepare_sequence = has_prediction_preparation() and ATTENTION_CTA_LOCAL_BARRIER not in resource_index
    direct_chains = (
        prepare_sequence and type(plan) is PipelinePlan and not lowering_services()
        and type(plan.buffers) is tuple and not plan.buffers
        and all(type(name) is str and 0 <= slot < constant_index
                for name, slot in resource_index.items()))

    # The reduced plan owns the plain stage records for this entire solve.
    # Reuse only their port numbers. Read the service and predecessor at
    # every visit, including when a stage belongs to different chains.
    ports = {} if direct_chains and worker_layout is not None else None

    def prepared_sequence(sequence, state, program_runs=1):
        bindings = tuple((*task_binding(t), t.repeat_count) for t in sequence.tasks)
        prepare = _sequence_steps(bindings, sequence.repeat_count, program_runs)
        steps = prepare()
        if steps is None and lowering_services():
            steps = prepare()
        if steps is not None:
            return steps.apply(sequence, state)
        return None

    def advance_sequence(sequence, state):
        """Advance one complete sequence occurrence with exact endpoints."""

        if prepare_sequence and (sequence.repeat_count > 1 or any(t.repeat_count > 1 for t in sequence.tasks)):
            result = prepared_sequence(sequence, state)
            if result is not None:
                return result
        if sequence.repeat_count == 1:
            output, diagnostics, first_start, last_start = advance_pattern(
                sequence.tasks, state)
            return (
                output, diagnostics, diagnostics, first_start, last_start)
        matrix = pattern_matrix(sequence.tasks)
        powers = cached_sequence_powers(
            ("sequence_endpoint", pattern_key(sequence.tasks)),
            matrix,
            sequence.repeat_count - 1,
        )
        _, first_diagnostics, first_start, _ = advance_pattern(
            sequence.tasks, state)
        state_before_last_pattern = _maxplus_power_apply(
            powers, sequence.repeat_count - 1, state)
        output, last_diagnostics, _, last_start = advance_pattern(
            sequence.tasks, state_before_last_pattern)
        return (
            output, first_diagnostics, last_diagnostics,
            first_start, last_start)

    def ordered_program_matrix(
            pattern_keys, order, pattern_matrices, pattern_sparse_rows):
        nonlocal next_program_node_id
        if pattern_keys not in program_trie_roots:
            next_program_node_id += 1
            program_trie_roots[pattern_keys] = next_program_node_id
        node_id = program_trie_roots[pattern_keys]
        matrix = None
        for pattern_index in order:
            edge = (node_id, pattern_index)
            if edge in program_trie_edges:
                node_id, matrix = program_trie_edges[edge]
                continue
            next_matrix = pattern_matrices[pattern_index]
            if matrix is None:
                matrix = next_matrix
            else:
                matrix = _maxplus_left_sparse_product(
                    pattern_sparse_rows[pattern_index], matrix)
            next_program_node_id += 1
            node_id = next_program_node_id
            program_trie_edges[edge] = (node_id, matrix)
        if matrix is None:
            raise RuntimeError("pipeline program has no sequence occurrence")
        return (pattern_keys, node_id), matrix

    def apply_program_power(matrix_key, matrix, exponent, state):
        if exponent == 0:
            return state
        powers = cached_sequence_powers(
            ("program_repeat", matrix_key), matrix, exponent)
        return _maxplus_power_apply(powers, exponent, state)

    def apply_program_prefix(
            pattern_keys, order, pattern_matrices, pattern_sparse_rows, state):
        if not order:
            return state
        _, matrix = ordered_program_matrix(
            pattern_keys, order, pattern_matrices, pattern_sparse_rows)
        return _maxplus_apply(matrix, state)

    def advance_program_order(
            entry, order, pattern_matrices, pattern_sparse_rows, state):
        """Advance an order without retaining endpoint diagnostics."""

        run_start = 0
        while run_start < len(order):
            pattern_index = order[run_start]
            run_end = run_start + 1
            while (run_end < len(order)
                   and order[run_end] == pattern_index):
                run_end += 1
            run_length = run_end - run_start
            if run_length == 1:
                state = _maxplus_sparse_apply(
                    pattern_sparse_rows[pattern_index], state)
            else:
                powers = cached_sequence_powers(
                    (
                        "program_run",
                        sequence_key(entry.patterns[pattern_index]),
                    ),
                    pattern_matrices[pattern_index],
                    run_length,
                )
                state = _maxplus_power_apply(powers, run_length, state)
            run_start = run_end
        return state

    def advance_program_once(
            entry, order, pattern_matrices, pattern_sparse_rows, state):
        first_sequence = entry.patterns[order[0]]
        (
            state, first_diagnostics, first_last_diagnostics,
            first_start, first_last_start,
        ) = advance_sequence(first_sequence, state)
        if len(order) == 1:
            return (
                state, first_sequence, first_diagnostics,
                first_sequence, first_last_diagnostics,
                first_start, first_last_start)
        state = advance_program_order(
            entry, order[1:-1],
            pattern_matrices, pattern_sparse_rows, state)
        last_sequence = entry.patterns[order[-1]]
        state, _, last_diagnostics, _, last_start = advance_sequence(
            last_sequence, state)
        return (
            state, first_sequence, first_diagnostics,
            last_sequence, last_diagnostics, first_start, last_start)

    def advance_program_sparse(
            entry, pattern_matrices, pattern_sparse_rows, state):
        """Advance body repetitions and tail with only global endpoints."""

        first_sequence = entry.patterns[entry.order[0]]
        (
            state, first_diagnostics, _, first_start, _,
        ) = advance_sequence(first_sequence, state)
        state = advance_program_order(
            entry, entry.order[1:],
            pattern_matrices, pattern_sparse_rows, state)
        for repeat_index in range(1, entry.repeat_count):
            if (not entry.tail_order
                    and repeat_index == entry.repeat_count - 1):
                state = advance_program_order(
                    entry, entry.order[:-1],
                    pattern_matrices, pattern_sparse_rows, state)
                last_sequence = entry.patterns[entry.order[-1]]
                state, _, last_diagnostics, _, last_start = advance_sequence(
                    last_sequence, state)
                return (
                    state, first_sequence, first_diagnostics,
                    last_sequence, last_diagnostics, first_start, last_start)
            state = advance_program_order(
                entry, entry.order,
                pattern_matrices, pattern_sparse_rows, state)
        if entry.tail_order:
            state = advance_program_order(
                entry, entry.tail_order[:-1],
                pattern_matrices, pattern_sparse_rows, state)
            last_sequence = entry.patterns[entry.tail_order[-1]]
        else:
            last_sequence = entry.patterns[entry.order[-1]]
        state, _, last_diagnostics, _, last_start = advance_sequence(
            last_sequence, state)
        return (
            state, first_sequence, first_diagnostics,
            last_sequence, last_diagnostics, first_start, last_start)

    def dense_program_groups():
        """Select matrix execution only when shared structural cost is lower."""

        groups = {}
        for entry in plan.tasks:
            if (not isinstance(entry, PipelineTaskProgram)
                    or (entry.repeat_count == 1 and not entry.tail_order)):
                continue
            pattern_keys = tuple(
                sequence_key(sequence) for sequence in entry.patterns)
            if pattern_keys not in groups:
                groups[pattern_keys] = []
            groups[pattern_keys].append(entry)

        selected = set()
        state_size = constant_index + 1
        dense_apply_cost = state_size * state_size
        dense_product_cost = dense_apply_cost * state_size
        for pattern_keys, entries in groups.items():
            representative = entries[0]
            pattern_matrices = tuple(
                sequence_matrix(sequence)
                for sequence in representative.patterns)
            pattern_sparse_rows = tuple(
                sequence_sparse_rows(sequence, matrix)
                for sequence, matrix in zip(
                    representative.patterns, pattern_matrices))
            nonzero_counts = tuple(
                sum(len(row) for row in rows)
                for rows in pattern_sparse_rows)

            edges = {}
            next_node = 0
            dense_cost = 0
            dense_power_bits = {}
            sparse_cost = 0
            sparse_power_bits = {}

            def visit(order):
                nonlocal dense_cost, next_node
                node = 0
                for pattern_index in order:
                    edge = (node, pattern_index)
                    if edge not in edges:
                        next_node += 1
                        edges[edge] = next_node
                        if node != 0:
                            dense_cost += (
                                state_size * nonzero_counts[pattern_index])
                    node = edges[edge]
                return node

            def add_sparse_order_cost(entry, order, multiplicity):
                nonlocal sparse_cost
                if multiplicity <= 0 or not order:
                    return
                run_start = 0
                while run_start < len(order):
                    pattern_index = order[run_start]
                    run_end = run_start + 1
                    while (run_end < len(order)
                           and order[run_end] == pattern_index):
                        run_end += 1
                    run_length = run_end - run_start
                    if run_length == 1:
                        run_cost = nonzero_counts[pattern_index]
                    else:
                        run_cost = (
                            run_length.bit_count() * dense_apply_cost)
                        power_key = sequence_key(
                            entry.patterns[pattern_index])
                        current_power_bits = 0
                        if power_key in sparse_power_bits:
                            current_power_bits = sparse_power_bits[power_key]
                        sparse_power_bits[power_key] = max(
                            current_power_bits,
                            run_length.bit_length(),
                        )
                    sparse_cost += multiplicity * run_cost
                    run_start = run_end

            for entry in entries:
                full_node = visit(entry.order)
                if entry.tail_order:
                    prefix = entry.tail_order[:-1]
                    exponent = entry.repeat_count
                else:
                    prefix = entry.order[:-1]
                    exponent = entry.repeat_count - 1
                visit(prefix)
                if exponent > 0:
                    current_power_bits = 0
                    if full_node in dense_power_bits:
                        current_power_bits = dense_power_bits[full_node]
                    dense_power_bits[full_node] = max(
                        current_power_bits,
                        exponent.bit_length(),
                    )
                    dense_cost += exponent.bit_count() * dense_apply_cost
                if prefix:
                    dense_cost += dense_apply_cost

                add_sparse_order_cost(entry, entry.order[1:], 1)
                if entry.tail_order:
                    add_sparse_order_cost(
                        entry, entry.order, entry.repeat_count - 1)
                    add_sparse_order_cost(
                        entry, entry.tail_order[:-1], 1)
                else:
                    add_sparse_order_cost(
                        entry, entry.order,
                        max(entry.repeat_count - 2, 0))
                    add_sparse_order_cost(entry, entry.order[:-1], 1)

            dense_cost += sum(
                max(0, bit_length - 1) * dense_product_cost
                for bit_length in dense_power_bits.values())
            sparse_cost += sum(
                max(0, bit_length - 1) * dense_product_cost
                for bit_length in sparse_power_bits.values())
            if dense_cost < sparse_cost:
                selected.add(pattern_keys)
        return selected

    # When every program contains only endpoints, the sparse path has
    # zero interior work and must win the group cost comparison. Check all
    # programs together: a longer peer could otherwise share matrix costs.
    endpoints_only = ATTENTION_CTA_LOCAL_BARRIER not in resource_index and all(
        not isinstance(entry, PipelineTaskProgram)
        or (not entry.tail_order and len(entry.order) * entry.repeat_count <= 2
            and len(set(entry.order)) == len(entry.patterns))
        for entry in plan.tasks)
    # With one sequence per repetition and no tail, sparse evaluation
    # applies at most N-2 matrices. For 2..4 repetitions this is at most
    # popcount(N-1), the number of dense applications alone. This holds
    # even if peers share all matrix products. Longer peers can change
    # the group decision, so check the whole plan before skipping it.
    short_runs = prepare_sequence and not endpoints_only and all(
        not isinstance(entry, PipelineTaskProgram)
        or (len(entry.patterns) == 1 and len(entry.order) == 1
            and not entry.tail_order and entry.repeat_count <= 4)
        for entry in plan.tasks)
    matrix_program_groups = set() if endpoints_only or short_runs else dense_program_groups()

    for entry in plan.tasks:
        if isinstance(entry, PipelineTaskProgram):
            single_pass = entry.repeat_count == 1 and not entry.tail_order
            state_before = worker_state[entry.worker]
            prepared = None
            if (prepare_sequence and (endpoints_only or short_runs) and not single_pass
                    and len(entry.order) == 1 and entry.patterns[0].repeat_count == 1):
                prepared = prepared_sequence(entry.patterns[0], state_before, entry.repeat_count)
            # Both endpoints run with their concrete worker state to produce
            # diagnostics. With no interior occurrence there is no use for
            # the sequence matrices. Nested repeats still build their own
            # powers in advance_sequence. Keep the full checks for unused
            # patterns and CTA barriers with special occupancy semantics.
            if prepared is not None or endpoints_only or (short_runs and entry.repeat_count <= 2) or (
                    single_pass and len(entry.order) <= 2
                    and len(set(entry.order)) == len(entry.patterns)
                    and ATTENTION_CTA_LOCAL_BARRIER not in resource_index):
                pattern_keys = pattern_matrices = pattern_sparse_rows = ()
            else:
                pattern_matrices = tuple(
                    sequence_matrix(sequence) for sequence in entry.patterns)
                pattern_sparse_rows = tuple(
                    sequence_sparse_rows(sequence, matrix)
                    for sequence, matrix in zip(
                        entry.patterns, pattern_matrices))
                pattern_keys = tuple(
                    sequence_key(sequence) for sequence in entry.patterns)
            if prepared is not None:
                first_sequence = last_sequence = entry.patterns[0]
                state, first_diagnostics, last_diagnostics, first_start, last_start = prepared
            elif single_pass:
                (
                    state, first_sequence, first_diagnostics,
                    last_sequence, last_diagnostics, first_start, last_start,
                ) = advance_program_once(
                    entry, entry.order,
                    pattern_matrices, pattern_sparse_rows, state_before)
            elif pattern_keys in matrix_program_groups:
                first_sequence = entry.patterns[entry.order[0]]
                _, first_diagnostics, _, first_start, _ = advance_sequence(
                    first_sequence, state_before)
                matrix_key, matrix = ordered_program_matrix(
                    pattern_keys, entry.order,
                    pattern_matrices, pattern_sparse_rows)
                if entry.tail_order:
                    state_before_tail = apply_program_power(
                        matrix_key, matrix, entry.repeat_count, state_before)
                    last_sequence = entry.patterns[entry.tail_order[-1]]
                    state_before_last = apply_program_prefix(
                        pattern_keys, entry.tail_order[:-1],
                        pattern_matrices, pattern_sparse_rows,
                        state_before_tail)
                else:
                    state_before_last_program = apply_program_power(
                        matrix_key, matrix,
                        entry.repeat_count - 1, state_before)
                    last_sequence = entry.patterns[entry.order[-1]]
                    state_before_last = apply_program_prefix(
                        pattern_keys, entry.order[:-1],
                        pattern_matrices, pattern_sparse_rows,
                        state_before_last_program)
                state, _, last_diagnostics, _, last_start = advance_sequence(
                    last_sequence, state_before_last)
            else:
                (
                    state, first_sequence, first_diagnostics,
                    last_sequence, last_diagnostics, first_start, last_start,
                ) = advance_program_sparse(
                    entry, pattern_matrices, pattern_sparse_rows, state_before)
            worker_state[entry.worker] = state

            count_key = (
                len(entry.patterns), entry.order,
                entry.repeat_count, entry.tail_order)
            if count_key not in program_count_cache:
                pattern_counts = [0] * len(entry.patterns)
                for pattern_index in entry.order:
                    pattern_counts[pattern_index] += entry.repeat_count
                for pattern_index in entry.tail_order:
                    pattern_counts[pattern_index] += 1
                program_count_cache[count_key] = tuple(pattern_counts)
            logical_task_count = 0
            for pattern, count in zip(
                    entry.patterns, program_count_cache[count_key]):
                if count == 0:
                    continue
                for task in pattern.tasks:
                    multiplier = (
                        task.repeat_count * pattern.repeat_count * count)
                    logical_task_count += multiplier
                    aggregate_multiplier = (
                        multiplier * entry.worker_multiplicity)
                    for stage in task.stages:
                        stage_service[stage.name] = (
                            stage_service[stage.name]
                            + stage.duration_s * aggregate_multiplier
                            if stage.name in stage_service
                            else stage.duration_s * aggregate_multiplier)
            if entry.worker not in first_stage_first_start:
                first_stage_first_start[entry.worker] = first_start
            first_stage_last_start[entry.worker] = last_start
            worker_logical_tasks[entry.worker] += logical_task_count

            final_task, _, final_end = last_diagnostics[-1]
            task_end = max(final_end.values())
            worker_makespan[entry.worker] = max(
                worker_makespan[entry.worker], task_end)
            if task_end > terminal_end:
                terminal_end = task_end
                terminal_task = (
                    f"{entry.name}/{last_sequence.name}", final_task,
                    last_sequence.repeat_count)

            endpoint_diagnostics = [(
                first_sequence, first_diagnostics, "first")]
            if (len(entry.order) * entry.repeat_count
                    + len(entry.tail_order) > 1):
                endpoint_diagnostics.append((
                    last_sequence, last_diagnostics, "last"))
            for sequence, diagnostics, endpoint in endpoint_diagnostics:
                for task, task_start, task_end_map in diagnostics:
                    task_diagnostics.append(PipelineTaskDiagnostic(
                        task_name=(
                            f"{entry.name}/{endpoint}/"
                            f"{sequence.name}/{task.name}"),
                        worker=entry.worker,
                        stage_start_s=task_start,
                        stage_end_s=task_end_map,
                        repeat_count=(task.repeat_count * sequence.repeat_count),
                    ))
            continue
        if isinstance(entry, PipelineTaskSequence):
            pattern = entry.tasks
            outer_repeats = entry.repeat_count
            entry_name = entry.name
            worker = entry.worker
        else:
            pattern = (entry,)
            outer_repeats = 1
            entry_name = None
            worker = entry.worker
        state_before = worker_state[worker]
        if isinstance(entry, PipelineTaskSequence):
            (
                state_after, first_diagnostics, last_diagnostics,
                first_start, last_start,
            ) = advance_sequence(entry, state_before)
        elif prepare_sequence and lowering_services() and entry.repeat_count > 1:
            # A repeated task is one pattern of length one. Keep the same
            # first task, final task and binary exponentiation order.
            sequence = PipelineTaskSequence(entry.name, entry.worker, pattern)
            (state_after, first_diagnostics, last_diagnostics,
             first_start, last_start) = advance_sequence(sequence, state_before)
        else:
            endpoints = None
            if (direct_chains and type(entry) is PipelineTask
                    and type(entry.repeat_count) is int and entry.repeat_count == 1):
                endpoints = _linear_task_endpoints(entry, state_before, resource_index, constant_index, ports)
            elif (prepare_sequence and type(entry) is PipelineTask
                    and type(entry.repeat_count) is int and 1 < entry.repeat_count <= 2**64
                    and type(entry.stages) is tuple
                    and all(type(stage) is PipelineStage for stage in entry.stages)
                    and all(type(clock) is float for clock in state_before)):
                if ports:
                    ports.clear()
                endpoints = _task_run_endpoints(entry, state_before, *task_binding(entry))
            if endpoints is None:
                if ports:
                    ports.clear()
                endpoints = advance_pattern(pattern, state_before)
            state_after, first_diagnostics, first_start, last_start = endpoints
            last_diagnostics = first_diagnostics
        worker_state[worker] = state_after

        logical_tasks_per_pattern = sum(
            task.repeat_count for task in pattern)
        logical_task_count = logical_tasks_per_pattern * outer_repeats
        if worker not in first_stage_first_start:
            first_stage_first_start[worker] = first_start
        first_stage_last_start[worker] = last_start
        worker_logical_tasks[worker] += logical_task_count

        final_task, _, final_end = last_diagnostics[-1]
        task_end = max(final_end.values())
        worker_makespan[worker] = max(
            worker_makespan[worker], task_end)
        if task_end > terminal_end:
            terminal_end = task_end
            terminal_task = (entry_name, final_task, outer_repeats)

        if worker_layout is None:
            for task in pattern:
                multiplier = task.repeat_count * outer_repeats
                for stage in task.stages:
                    stage_service[stage.name] = (
                        stage_service[stage.name]
                        + stage.duration_s * multiplier
                        if stage.name in stage_service
                        else stage.duration_s * multiplier)
        for first_item, last_item in zip(
                first_diagnostics, last_diagnostics):
            task, first_task_start, _ = first_item
            last_task, _, last_task_end = last_item
            if task.name != last_task.name:
                raise RuntimeError(
                    "pipeline sequence diagnostic order changed")
            diagnostic_name = (
                task.name if entry_name is None
                else f"{entry_name}/{task.name}")
            task_diagnostics.append(PipelineTaskDiagnostic(
                task_name=diagnostic_name,
                worker=worker,
                stage_start_s=first_task_start,
                stage_end_s=last_task_end,
                repeat_count=task.repeat_count * outer_repeats,
            ))

    execution_time, initiation_interval, critical_path = _repeated_timing(
        worker_makespan, first_stage_first_start, first_stage_last_start, worker_logical_tasks, terminal_task)
    if worker_layout is not None:
        # Read services after the solve in physical launch order. The
        # representative-only totals would otherwise be discarded.
        stage_service = _worker_service_totals(worker_layout, [
            s.duration_s * t.repeat_count for t in plan.tasks for s in t.stages])
    return _worker_diagnostics(
        plan, worker_makespan, expand_workers,
        execution_time_s=execution_time,
        initiation_interval_s=initiation_interval,
        stage_service_s=stage_service,
        critical_path=critical_path,
        tasks=tuple(task_diagnostics),
    )


def _ready_cta_worker(stages, repetitions, slots):
    """Run the identical CTA pattern on one SM; record the actual terminal CTA."""
    names = {stage.name: index for index, stage in enumerate(stages)}
    after_start = [[] for _ in stages]
    after_end = [[] for _ in stages]
    required = []
    roots = []
    for index, stage in enumerate(stages):
        parents = stage.predecessors
        if parents is None:
            parents = (stages[index - 1].name,) if index else ()
        for parent in parents:
            after_end[names[parent]].append(index)
        for parent in stage.start_predecessors:
            after_start[names[parent]].append(index)
        required.append(len(parents) + len(stage.start_predecessors))
        if required[index] == 0:
            roots.append(index)

    # Each event is a stage endpoint or a byte/compute-port release.
    # Only predecessor-ready stages compete for a port. A waiting warp
    # cannot reserve the port for a future loop while a peer is ready.
    events, ready, active = [], {}, {}
    free_at = {stage.resource: 0.0 for stage in stages}
    last_user, critical_parent = {}, {}
    now = 0.0
    admitted = 0
    first_start = last_start = 0.0
    terminal = None
    last_starts = last_ends = None

    def admit(parent):
        nonlocal admitted
        cta = admitted
        admitted += 1
        active[cta] = (required.copy(), {}, {})
        for index in roots:
            ready[cta, index] = (now, parent)

    def release_successors(cta, index, successors):
        remaining = active[cta][0]
        for successor in successors[index]:
            remaining[successor] -= 1
            if remaining[successor] == 0:
                ready[cta, successor] = (now, (cta, index))

    for _ in range(min(slots, repetitions)):
        admit(None)
    while active:
        while events and events[0][0] == now:
            _, completion, cta, index = heapq.heappop(events)
            if not completion:
                continue
            _, starts, ends = active[cta]
            ends[stages[index].name] = now
            release_successors(cta, index, after_end)
            if len(ends) == len(stages):
                last_starts, last_ends, terminal = starts, ends, (cta, index)
                del active[cta]
                if admitted < repetitions:
                    admit(terminal)

        # Launch-order arbitration only breaks ties among stages that can
        # issue at this instant. Start edges may enable another port now.
        while ready:
            eligible = [key for key in ready if free_at[stages[key[1]].resource] <= now]
            if not eligible:
                break
            cta, index = min(eligible)
            stage = stages[index]
            ready_at, parent = ready.pop((cta, index))
            if ready_at < now:
                parent = last_user[stage.resource]
            critical_parent[cta, index] = parent
            starts = active[cta][1]
            if not starts:
                if cta == 0:
                    first_start = now
                last_start = max(last_start, now)
            starts[stage.name] = now
            free_at[stage.resource] = now + stage.occupancy_s
            last_user[stage.resource] = (cta, index)
            release_successors(cta, index, after_start)
            if stage.occupancy_s < stage.duration_s:
                heapq.heappush(events, (free_at[stage.resource], False, cta, index))
            heapq.heappush(events, (now + stage.duration_s, True, cta, index))
        if events:
            now = events[0][0]
        elif active:
            raise ValueError("ready CTA program has no reachable completion")

    path = []
    while terminal is not None:
        cta, index = terminal
        path.append((cta, stages[index].name))
        terminal = critical_parent[terminal]
    interval = (last_start - first_start) / (repetitions - 1) if repetitions > 1 else 0.0
    return now, interval, last_starts, last_ends, tuple(reversed(path))


def _evaluate_ready_ctas(plan):
    # Identical SMs with the same number of CTAs share an event simulation.
    # Work is per source stage on a representative SM, independent of lane
    # count. Only the final CTA timeline is materialized for each worker.
    workers, classes, service, diagnostics = {}, {}, {}, []
    by_stage_identity, class_diagnostics = {}, {}
    paths = {}
    initiation = 0.0
    for task in plan.tasks:
        identity = (task.repeat_count, id(task.stages))
        if identity not in by_stage_identity:
            # Resolved worker tasks commonly share one immutable stage tuple.
            # Keep the full value comparison for separately constructed tuples.
            signature = (task.repeat_count, task.stages)
            if signature not in classes:
                classes[signature] = _ready_cta_worker(task.stages, task.repeat_count, plan.ready_ctas_per_worker)
                for stage in task.stages:
                    if stage.name not in service or stage.duration_s > service[stage.name]:
                        service[stage.name] = stage.duration_s
            by_stage_identity[identity] = classes[signature]
        result = by_stage_identity[identity]
        end, interval, starts, ends, path = result
        worker = str(task.worker)
        if worker in workers:
            # Drain the preceding pattern at the boundary between physical
            # CTA classes (e.g. full and partial grid-stride iterations).
            offset = workers[worker]
            starts = {name: offset + value for name, value in starts.items()}
            ends = {name: offset + value for name, value in ends.items()}
            workers[worker] += end
            diagnostic = PipelineTaskDiagnostic(task.name, task.worker, starts, ends, task.repeat_count)
        else:
            workers[worker] = end
            paths[worker] = []
            result_identity = id(result)
            if result_identity in class_diagnostics:
                diagnostic = class_diagnostics[result_identity]._for_equivalent_worker(task)
            else:
                diagnostic = PipelineTaskDiagnostic(task.name, task.worker, starts, ends, task.repeat_count)
                class_diagnostics[result_identity] = diagnostic
        paths[worker].append((task.name, path))
        diagnostics.append(diagnostic)
        initiation = max(initiation, interval)
    terminal = max(workers, key=workers.__getitem__)
    critical = tuple(f"{name}[cta={cta}]/{stage}" for name, path in paths[terminal] for cta, stage in path)
    return PipelineDiagnostics(workers[terminal], initiation, workers, service, critical, tuple(diagnostics))


@dataclasses.dataclass(frozen=True, slots=True)
class _WorkerLayout:
    """Indices of equivalent launch streams, with no resolved service times."""

    leaders: tuple
    lane_count: int
    worker_keys: tuple
    task_indices: tuple
    totals: tuple | None
    source: tuple | None
    order: _WorkerTaskOrder | None
    fractional_rows: tuple | None = None

    def stage_amounts(self, values):
        """Apply each leader's repeat count before the physical launch gather."""
        ordered, repeats = self.fractional_rows
        return np.asarray(values, dtype=np.float64)[ordered] * repeats

    def fraction_totals(self, tasks, *, indexed=None):
        """Check fractional work in launch order, once per physical stage."""
        if self.source is not tasks or self.totals is None:
            return None
        # The repeat counts already match each leader's sequence. Only use
        # the same *objects* for conservation, even for value-equal stages.
        for task, slot in zip(tasks, self.task_indices, strict=True):
            if task.stages is not tasks[self.leaders[slot][0]].stages:
                return None
        if indexed is not None and self.fractional_rows is not None:
            # This solve already validated the scalar stages and indexed
            # each layout. Expand the service labels, not the objects. A
            # stage name can refer to different services in different tasks.
            _, stages = indexed
            names = _column_indices(stage.service for stage in stages)
            buckets = np.asarray([names[s.service] for s in stages], dtype=np.intp)
            amounts = self.stage_amounts([s.work_fraction for s in stages])
            ordered, _ = self.fractional_rows
            gather = self.totals[2]
            sums = np.bincount(buckets[ordered[gather]], weights=amounts[gather])
            return dict(zip(names, sums.tolist(), strict=True))
        names, buckets, amounts = {}, [], []
        for pos, _ in self.leaders:
            task = tasks[pos]
            if type(task.stages) is not tuple:
                return None
            for stage in task.stages:
                if (type(stage) is not PipelineStageDemand or type(stage.service) is not str
                        or type(stage.work_fraction) not in (float, _Scalar)):
                    return None
                if stage.service not in names:
                    names[stage.service] = len(names)
                buckets.append(names[stage.service])
                # This total feeds only the current isclose check. Keep
                # the traced fractions themselves for service arithmetic.
                amounts.append(float(stage.work_fraction) * task.repeat_count)
        # Stage names can differ while drawing from the same service.
        # Gather before adding so ties and rounding follow the full launch.
        gather = self.totals[2]
        sums = np.bincount(np.asarray(buckets, dtype=np.intp)[gather],
                           weights=np.asarray(amounts, dtype=np.float64)[gather])
        return dict(zip(names, sums.tolist(), strict=True))

    def compact_tasks(self, tasks, resolve):
        compact = []
        for index, lane in self.leaders:
            task = resolve(tasks[index])
            compact.append(_reuse_pipeline_task_stages(
                task, task.name, lane, task.repeat_count))
        return tuple(compact)

    def bind_diagnostics(self, result, tasks):
        """Bind the current class times to the verified physical task order."""
        representatives = result.tasks
        if (self.order is not None and tasks is self.source
                and len(representatives) == len(self.leaders)
                and all(type(row) is PipelineTaskDiagnostic and row.repeat_count == tasks[i].repeat_count
                        for row, (i, _) in zip(representatives, self.leaders, strict=True))):
            # Each leader's complete repeat sequence was checked by _worker_layout.
            object.__setattr__(result, "_worker_order", self.order)
        else:
            expanded = tuple(representatives[i]._for_equivalent_worker(task)
                             for task, i in zip(tasks, self.task_indices, strict=True))
            object.__setattr__(result, "tasks", expanded)
        return result


def _column_indices(names):
    return {name: i for i, name in enumerate(dict.fromkeys(names))}


def _worker_layout(worker_count, tasks, stage_keys, *, prepare=False, indexed=None):
    """Compare full streams, keeping the first launch in a critical-path tie."""
    streams = {}
    for index, task in enumerate(tasks):
        if task.worker not in streams:
            streams[task.worker] = []
        streams[task.worker].append(index)
    classes = {}
    assignment = {}
    leaders = []
    representatives = [None] * len(tasks)
    for worker, stream in streams.items():
        if len(stream) == 1:
            i = stream[0]
            signature = ((stage_keys[i], tasks[i].repeat_count),)
        else:
            signature = tuple((stage_keys[i], tasks[i].repeat_count) for i in stream)
        if signature not in classes:
            classes[signature] = len(classes)
            leaders.append(stream)
        lane = classes[signature]
        assignment[worker] = lane
        head = leaders[lane]
        if len(stream) == 1:
            # Streams are visited in order of their first launch.
            representatives[stream[0]] = head[0]
        else:
            # A rotation could change which worker supplies the critical
            # predecessor label in a tie. Keep the original full arbitration.
            for i, j in zip(stream, head, strict=True):
                if i < j:
                    return None
                representatives[i] = j
    if len(classes) == len(streams):
        return None

    positions = tuple(sorted(itertools.chain.from_iterable(leaders)))
    leader_workers = tuple((i, assignment[tasks[i].worker]) for i in positions)
    slots = {pos: slot for slot, pos in enumerate(positions)}
    indices = tuple(map(slots.__getitem__, representatives))
    keys = tuple((str(w), str(assignment[w]) if w in assignment else None)
                 for w in range(worker_count))
    totals = fractional_rows = None
    if prepare:
        # Gather each live class contribution in the original launch order.
        # Multiplying it by the class population would change rounding.
        names, spans, sources = {}, [], []
        if indexed is not None:
            stage_indices, stages = indexed
            names = _column_indices(stage.name for stage in stages)
            columns = np.asarray([names[s.name] for s in stages], dtype=np.min_scalar_type(len(names) - 1))
            rows = [stage_indices[id(tasks[i].stages)] for i in positions]
            lengths = list(map(len, rows))
            # Both conservation and pricing consume this same ordered
            # projection. Byte codes suffice only through stage index 255.
            if len(stages) <= 256:
                ordered = np.frombuffer(b"".join(map(bytes, rows)), np.uint8)
            else:
                ordered = np.fromiter(itertools.chain.from_iterable(rows), dtype=np.intp)
            repeats = np.repeat([float(tasks[i].repeat_count) for i in positions], lengths)
            repeats.setflags(write=False)
            ordered.setflags(write=False)
            fractional_rows = ordered, repeats
            sources = columns[ordered]
            end = 0
            for length in lengths:
                spans.append((end, end + length))
                end += length
        else:
            for pos in positions:
                start = len(sources)
                for stage in tasks[pos].stages:
                    if stage.name not in names:
                        names[stage.name] = len(names)
                    sources.append(names[stage.name])
                spans.append((start, len(sources)))
        # Pack each leader's contiguous stage indices once. Repeating the
        # immutable spans preserves interleaving without boxing each index.
        dtype = np.intp if indexed is None else np.min_scalar_type(len(sources) - 1)
        ids = np.arange(len(sources), dtype=dtype)
        chunks = [ids[start:stop].tobytes() for start, stop in spans]
        gather = np.frombuffer(b"".join(map(chunks.__getitem__, indices)), dtype=dtype)
        buckets = np.asarray(sources)[gather]
        buckets.setflags(write=False)
        totals = tuple(names), buckets, gather
    order = None
    if (prepare and type(tasks) is tuple and all(type(task) is PipelineTaskDemand
            and type(task.name) is str and type(task.worker) is int and type(task.repeat_count) is int
            for task in tasks)):
        order = _WorkerTaskOrder(tuple((i, task.name, task.worker)
                                 for i, task in zip(indices, tasks, strict=True)))
    return _WorkerLayout(leader_workers, len(classes), keys, indices, totals,
                         tasks if order is not None else None, order, fractional_rows)


@dataclasses.dataclass(frozen=True, slots=True)
class _WorkerClassPlan:
    """Current prices for class representatives and the full launch binding."""

    reduced: PipelinePlan
    tasks: tuple
    layout: _WorkerLayout


def _worker_service_totals(layout, values):
    names, buckets, gather = layout.totals
    if lowering_services():
        totals = [0.] * len(names)
        for i, j in zip(buckets.tolist(), gather.tolist(), strict=True):
            totals[i] += values[j]
        return dict(zip(names, totals, strict=True))
    sums = np.bincount(buckets, weights=np.asarray(values, dtype=np.float64)[gather])
    return dict(zip(names, sums.tolist(), strict=True))


@lru_cache(maxsize=1)
def _stage_slots():
    lib = _library("service_ops", python_api=True)
    make = lib.midlayer_stage_slots
    make.argtypes = (ctypes.py_object,)
    make.restype = ctypes.py_object
    return make(lib)


def _shared_stage_rows(tasks):
    """Index exact objects once for the untimed check and the service contract.

    Only the current prediction scope owns this handoff. Distinct, equal
    objects still undergo their own validation before value grouping.
    """
    if type(tasks) is not tuple or len(tasks) < 2 or lowering_services():
        return None
    current = _current_plan_storage()
    if current is not None and _shared_stage_rows in current:
        source, rows = current[_shared_stage_rows]
        if source is tasks:
            return rows
    layouts = {}
    for task in tasks:
        if (type(task) is not PipelineTaskDemand or type(task.stages) is not tuple or not task.stages
                or type(task.worker) is not int or type(task.repeat_count) is not int):
            return None
        layouts[id(task.stages)] = task.stages
    # A common first instruction across different sequences is evidence
    # that the producer shares individual stages as well as whole layouts.
    if len(layouts) < 2 or len({id(row[0]) for row in layouts.values()}) == len(layouts):
        return None
    unique, codes = _stage_slots()(tuple(layouts.values()))
    rows = dict(zip(layouts, codes, strict=True)), tuple(unique)
    if current is not None:
        current[_shared_stage_rows] = tasks, rows
    return rows


@lru_cache(maxsize=1)
def _indexed_task_clock():
    lib = _library("service_ops", python_api=True)
    make = lib.midlayer_indexed_task_clock
    make.argtypes = (ctypes.py_object,)
    make.restype = ctypes.py_object
    return make(lib)


def _evaluate_indexed_chains(plan, layout, indices, sources, prices, resolve):
    """Bind a checked, unbuffered launch directly to this solve's stage prices.

    The source plan already checked task identities and worker assignments.
    Only the private scalar index has one worker-local port per service.
    Resolve repeated runs normally. For a single visit, verify the source
    order while advancing the same port clocks, without another task copy.
    """
    if (type(plan) is not PipelineWorkPlan or plan.buffers or plan.initial_resource_availability_s
            or plan.ready_ctas_per_worker is not None or not has_prediction_preparation()
            or lowering_services() or layout.source is not plan.tasks or layout.order is None
            or layout.fractional_rows is None
            or not any(plan.tasks[i].repeat_count > 1 for i, _ in layout.leaders)
            or not any(plan.tasks[i].repeat_count == 1 for i, _ in layout.leaders)):
        return None
    resources = sorted({s.service for s in sources})
    if ATTENTION_CTA_LOCAL_BARRIER in resources:
        return None
    ports = {name: i for i, name in enumerate(resources)}
    records = []
    for source, stage in zip(sources, prices, strict=True):
        if (type(stage) is not PipelineStage or type(stage.resource) is not str
                or stage.resource != source.service or type(stage.name) is not str
                or not stage.name or stage.name.strip() != stage.name
                or type(stage.duration_s) is not float or type(stage.occupancy_s) is not float
                or not 0. < stage.duration_s < math.inf or not 0. <= stage.occupancy_s < math.inf
                or type(stage.prior_resources) is not tuple or stage.prior_resources
                or type(stage.start_predecessors) is not tuple or stage.start_predecessors):
            return None
        parents = stage.predecessors
        if parents is not None and (type(parents) is not tuple or len(parents) != 1
                                    or type(parents[0]) is not str):
            return None
        records.append((source, stage.name, ports[stage.resource], stage.duration_s,
                        stage.occupancy_s, None if parents is None else parents[0]))
    table = tuple(records)
    solve = _indexed_task_clock()
    states = [(0.0,) * (len(ports) + 1)] * layout.lane_count
    makespans = [0.0] * layout.lane_count
    counts = [0] * layout.lane_count
    first, last, bindings = {}, {}, {}
    tasks = []
    terminal, terminal_end = None, -1.0
    for pos, lane in layout.leaders:
        task = plan.tasks[pos]
        repeat = task.repeat_count
        row = indices[id(task.stages)]
        if repeat == 1:
            value = solve(task.stages, states[lane], table, row)
            if value is None:
                return None
            states[lane], endpoints, begin, elapsed = value
            finish = begin
            diagnostic = task.name, lane, row, endpoints
        else:
            if not 1 < repeat <= 2**64:
                return None
            actual = resolve(task, row)
            if row not in bindings:
                bindings[row] = _task_run_binding(actual, (), tuple(ports.items()), (), len(ports))
            value = _task_run_endpoints(actual, states[lane], *bindings[row])
            if value is None:
                return None
            states[lane], ((_, starts, ends),), begin, finish = value
            elapsed = max(ends.values())
            diagnostic = PipelineTaskDiagnostic(task.name, lane, starts, ends, repeat)
        if lane not in first:
            first[lane] = begin
        last[lane] = finish
        counts[lane] += repeat
        makespans[lane] = max(makespans[lane], elapsed)
        if elapsed > terminal_end:
            terminal, terminal_end = (None, task, 1), elapsed
        tasks.append(diagnostic)

    elapsed, interval, critical = _repeated_timing(makespans, first, last, counts, terminal)
    workers = {name: makespans[int(key)] if key is not None else 0.0 for name, key in layout.worker_keys}
    service = layout.stage_amounts([s.duration_s for s in prices])
    result = PipelineDiagnostics(elapsed, interval, workers, _worker_service_totals(layout, service),
                                 critical, tuple(tasks))
    # Keep this solve's complete single-visit clocks on its diagnostics.
    # Only the order of physical assignments can be shared between solves.
    object.__setattr__(result, "_stage_names", tuple(s.name for s in prices))
    object.__setattr__(result, "_worker_order", layout.order)
    return result


def _evaluate_worker_classes(plan):
    reduced, tasks, layout = plan.reduced, plan.tasks, plan.layout
    physical = None
    if any(task.repeat_count > 1 for task in reduced.tasks):
        if (layout.totals is not None and layout.source is tasks and not lowering_services()
                and not reduced.buffers and not reduced.initial_resource_availability_s
                and all(type(t) is PipelineTask and type(t.name) is str and type(t.worker) is int
                        and type(t.repeat_count) is int and type(t.stages) is tuple
                        and all(type(s) is PipelineStage and type(s.name) is str and type(s.duration_s) is float
                                for s in t.stages) for t in reduced.tasks)):
            physical = layout
        result = _evaluate_repeated_pipeline(reduced, worker_layout=physical)
    else:
        result = _evaluate_explicit_pipeline(reduced)
    makespans = {name: result.worker_makespan_s[key] if key is not None else 0.0
                 for name, key in layout.worker_keys}
    if layout.totals is None:
        service = {}
        for task in tasks:
            for stage in task.stages:
                contribution = stage.duration_s * task.repeat_count
                if stage.name in service:
                    service[stage.name] += contribution
                else:
                    service[stage.name] = contribution
    elif physical is not None:
        service = result.stage_service_s
    else:
        service = _worker_service_totals(layout, [
            s.duration_s * t.repeat_count for t in reduced.tasks for s in t.stages])
    current = dataclasses.replace(result, worker_makespan_s=makespans, stage_service_s=service)
    return layout.bind_diagnostics(current, tasks)


def _evaluate_independent_workers(plan):
    """Direct callers can share only identical resolved stage tuples."""
    if (plan.worker_count == 1 or len(plan.tasks) == 1
            or any(type(task) is not PipelineTask for task in plan.tasks)
            or any(r.scope != "worker" for r in plan.resources)
            or any(b.scope != "worker" for b in plan.buffers)):
        return None
    layout = _worker_layout(plan.worker_count, plan.tasks,
                            tuple(id(t.stages) for t in plan.tasks))
    if layout is None:
        return None
    tasks = layout.compact_tasks(plan.tasks, lambda task: task)
    reduced = dataclasses.replace(plan, worker_count=layout.lane_count, tasks=tasks)
    return _evaluate_worker_classes(_WorkerClassPlan(reduced, plan.tasks, layout))


def evaluate_pipeline(plan: PipelinePlan | _WorkerClassPlan) -> PipelineDiagnostics:
    """Schedule explicit or compact repeated tile tasks exactly."""

    if type(plan) is _WorkerClassPlan:
        return _evaluate_worker_classes(plan)
    if not isinstance(plan, PipelinePlan):
        raise TypeError("evaluate_pipeline requires PipelinePlan")
    if plan.ready_ctas_per_worker is not None:
        return _evaluate_ready_ctas(plan)
    independent = _evaluate_independent_workers(plan)
    if independent is not None:
        return independent
    equivalent_program_plan = _equivalent_worker_program_plan(plan)
    if equivalent_program_plan is not None:
        compact_plan, physical_to_compact = equivalent_program_plan
        diagnostics = _evaluate_repeated_pipeline(compact_plan)
        values = [diagnostics.worker_makespan_s[str(physical_to_compact[worker])]
                  for worker in range(plan.worker_count)]
        return _worker_diagnostics(plan, values, True, diagnostics.execution_time_s,
            diagnostics.initiation_interval_s, diagnostics.stage_service_s,
            diagnostics.critical_path, diagnostics.tasks)
    equivalent_sequence_plan = _equivalent_worker_sequence_plan(plan)
    if equivalent_sequence_plan is not None:
        compact_plan, physical_to_compact, entries_by_worker = (
            equivalent_sequence_plan)
        diagnostics = _evaluate_repeated_pipeline(compact_plan)
        return _expand_equivalent_worker_sequence_diagnostics(
            diagnostics, plan, physical_to_compact, entries_by_worker)
    if any(
            isinstance(task, (PipelineTaskSequence, PipelineTaskProgram))
            or task.repeat_count > 1
            for task in plan.tasks):
        return _evaluate_repeated_pipeline(plan, expand_workers=True)
    return _evaluate_explicit_pipeline(plan)


@runtime_lru_cache(maxsize=256, structural=True)
def _worker_output_slots(worker_count, assignments):
    """Bind physical output labels to representative lanes, including idle lanes."""
    names = tuple(map(str, range(worker_count)))
    if not assignments:
        return names, None
    leaders = {}
    for representative, workers in assignments:
        for worker in workers:
            if worker in leaders:
                raise ValueError(
                    "compressed pipeline worker classes overlap: "
                    f"worker={worker}")
            leaders[worker] = representative
    # A materialized prefix may contain additional workers with no suffix.
    first, labels = {}, []
    for w, name in enumerate(names):
        slot = leaders[w] if w in leaders else w
        if slot not in first:
            first[slot] = name
        labels.append(first[slot])
    return names, (tuple(first.items()), tuple(labels))


def _worker_diagnostics(plan, values, expand, execution_time_s, initiation_interval_s,
                        stage_service_s, critical_path, tasks):
    """Validate current representative times before expanding numbered workers."""
    assignments = tuple(
        (entry.worker, entry.physical_workers) for entry in plan.tasks
        if isinstance(entry, (PipelineTaskProgram, PipelineTaskProgramDemand)) and entry.physical_workers
    ) if expand else ()
    names, slots = _worker_output_slots(plan.worker_count, assignments)
    if slots is None:
        times = dict(zip(names, values, strict=True))
    else:
        first, labels = slots
        times = {name: values[slot] for slot, name in first}
        if any(type(value) is not float for value in times.values()):
            # Symbolic services and custom numeric conversions retain their
            # individual checks in exactly the original physical order.
            times = {name: times[label] for name, label in zip(names, labels, strict=True)}
    result = PipelineDiagnostics(execution_time_s, initiation_interval_s, times,
                                 stage_service_s, critical_path, tasks)
    if slots is not None and len(times) != len(names):
        # All labels come from range(worker_count). Only immutable,
        # normalized values from this solve can be shared. Resolve every
        # physical output in worker order, including disjoint occurrences.
        resolved = map(result.worker_makespan_s.__getitem__, labels)
        expanded = dict(zip(names, resolved, strict=True))
        object.__setattr__(result, "worker_makespan_s", MappingProxyType(expanded))
    return result


def _equivalent_worker_program_plan(plan):
    """Collapse equivalent, independent worker programs exactly."""

    if len(plan.tasks) != plan.worker_count:
        return None
    if any(not isinstance(entry, PipelineTaskProgram) for entry in plan.tasks):
        return None
    workers = tuple(entry.worker for entry in plan.tasks)
    if set(workers) != set(range(plan.worker_count)):
        return None
    def signature(entry):
        return (
            tuple(
                (tuple(id(task.stages) for task in pattern.tasks),
                 pattern.repeat_count)
                for pattern in entry.patterns),
            entry.order,
            entry.repeat_count,
            entry.tail_order,
            entry.worker_multiplicity,
        )

    groups = {}
    for entry in plan.tasks:
        key = signature(entry)
        if key in groups:
            groups[key].append(entry)
        else:
            groups[key] = [entry]
    if len(groups) == len(plan.tasks):
        return None
    compact_entries = []
    physical_to_compact = {}
    for compact_worker, entries in enumerate(groups.values()):
        representative = entries[0]
        template_patterns = tuple(
            dataclasses.replace(
                pattern,
                worker=compact_worker,
                tasks=tuple(dataclasses.replace(task, worker=compact_worker)
                            for task in pattern.tasks),
            )
            for pattern in representative.patterns)
        compact_entries.append(PipelineTaskProgram(
            name=representative.name,
            worker=compact_worker,
            patterns=template_patterns,
            order=representative.order,
            repeat_count=representative.repeat_count,
            tail_order=representative.tail_order,
            worker_multiplicity=len(entries),
        ))
        for entry in entries:
            physical_to_compact[entry.worker] = compact_worker
    return PipelinePlan(
        worker_count=plan.worker_count,
        resources=plan.resources,
        tasks=tuple(compact_entries),
        buffers=plan.buffers,
    ), physical_to_compact


def _pipeline_task_signature(task):
    """Return schedule-relevant task fields, excluding source labels."""

    return (
        tuple(
            (
                stage.name,
                stage.resource,
                stage.duration_s,
                stage.occupancy_s,
                _stage_predecessors(task, stage_index),
                _stage_start_predecessors(task, stage_index),
                _stage_prior_resources(task, stage_index),
            )
            for stage_index, stage in enumerate(task.stages)),
        task.repeat_count,
    )


def _pipeline_sequence_signature(sequence):
    """Return the worker-local recurrence identity of one source sequence."""

    return (
        tuple(_pipeline_task_signature(task) for task in sequence.tasks),
        sequence.repeat_count,
    )


def _equivalent_worker_sequence_plan(plan):
    """Collapse matching source sequence schedules while retaining their labels.

    A source program may be represented as several ``PipelineTaskSequence``
    entries instead of one ``PipelineTaskProgram``.  When every worker has an
    identical sequence recurrence, the state evolution is independent across
    workers.  Evaluate one representative per class, then reconstruct the
    original source-labelled diagnostics below.
    """

    if not plan.tasks:
        return None
    if any(not isinstance(entry, PipelineTaskSequence) for entry in plan.tasks):
        return None
    entries_by_worker = {
        worker: [] for worker in range(plan.worker_count)
    }
    for entry in plan.tasks:
        entries_by_worker[entry.worker].append(entry)
    if any(not entries for entries in entries_by_worker.values()):
        return None

    groups = {}
    for worker, entries in entries_by_worker.items():
        signature = tuple(
            _pipeline_sequence_signature(entry) for entry in entries)
        if signature in groups:
            groups[signature].append(worker)
        else:
            groups[signature] = [worker]
    if len(groups) == plan.worker_count:
        return None

    compact_entries = []
    physical_to_compact = {}
    for compact_worker, workers in enumerate(groups.values()):
        representative_entries = entries_by_worker[workers[0]]
        compact_entries.extend(
            dataclasses.replace(
                entry,
                worker=compact_worker,
                tasks=tuple(
                    dataclasses.replace(task, worker=compact_worker)
                    for task in entry.tasks),
            )
            for entry in representative_entries)
        for worker in workers:
            physical_to_compact[worker] = compact_worker
    return (
        PipelinePlan(
            worker_count=len(groups),
            resources=plan.resources,
            tasks=tuple(compact_entries),
            buffers=plan.buffers,
        ),
        physical_to_compact,
        entries_by_worker,
    )


def _expand_equivalent_worker_sequence_diagnostics(
        diagnostics, plan, physical_to_compact, entries_by_worker):
    """Restore exact source-labelled diagnostics after worker compaction."""

    def relabel_task_diagnostic(diagnostic, *, task_name, worker):
        """Copy only source identity from an already immutable diagnostic.

        The compact evaluator constructed and validated ``diagnostic``.  Its
        timestamp maps are immutable contract mappings, so preserving them is
        equivalent to the former ``dataclasses.replace`` revalidation while
        avoiding a fresh mapping copy for every physical worker label.
        """

        relabeled = object.__new__(PipelineTaskDiagnostic)
        object.__setattr__(relabeled, "task_name", task_name)
        object.__setattr__(relabeled, "worker", worker)
        object.__setattr__(
            relabeled, "stage_start_s", diagnostic.stage_start_s)
        object.__setattr__(relabeled, "stage_end_s", diagnostic.stage_end_s)
        object.__setattr__(relabeled, "repeat_count", diagnostic.repeat_count)
        return relabeled

    compact_diagnostics_by_worker = {
        worker: []
        for worker in range(len(set(physical_to_compact.values())))
    }
    for diagnostic in diagnostics.tasks:
        compact_diagnostics_by_worker[diagnostic.worker].append(diagnostic)

    compact_entries_by_worker = {
        worker: [] for worker in compact_diagnostics_by_worker
    }
    representative_worker_by_compact = {}
    for worker, compact_worker in physical_to_compact.items():
        if compact_worker not in representative_worker_by_compact:
            representative_worker_by_compact[compact_worker] = worker
    for compact_worker in compact_entries_by_worker:
        compact_entries_by_worker[compact_worker] = entries_by_worker[
            representative_worker_by_compact[compact_worker]]

    entry_index_by_identity = {
        id(entry): index
        for entries in entries_by_worker.values()
        for index, entry in enumerate(entries)
    }

    diagnostics_by_entry = {}
    for compact_worker, compact_entries in compact_entries_by_worker.items():
        compact_diagnostics = compact_diagnostics_by_worker[compact_worker]
        offset = 0
        for entry in compact_entries:
            count = len(entry.tasks)
            entry_diagnostics = tuple(
                compact_diagnostics[offset:offset + count])
            if len(entry_diagnostics) != count:
                raise RuntimeError(
                    "equivalent worker sequence diagnostics are incomplete")
            diagnostics_by_entry[(compact_worker, entry.name)] = (
                entry_diagnostics)
            offset += count
        if offset != len(compact_diagnostics):
            raise RuntimeError(
                "equivalent worker sequence diagnostics have extra entries")

    source_diagnostics = []
    worker_makespan_s = {}
    stage_service_s = {}
    terminal_end = -1.0
    terminal_entry = None
    terminal_task = None
    for entry in plan.tasks:
        compact_worker = physical_to_compact[entry.worker]
        representative_worker = representative_worker_by_compact[
            compact_worker]
        representative_entries = entries_by_worker[representative_worker]
        entry_index = entry_index_by_identity[id(entry)]
        representative_entry = representative_entries[entry_index]
        entry_diagnostics = diagnostics_by_entry[(
            compact_worker, representative_entry.name)]
        for task, representative_task, diagnostic in zip(
                entry.tasks, representative_entry.tasks, entry_diagnostics):
            expected_name = (
                f"{representative_entry.name}/{representative_task.name}")
            if diagnostic.task_name != expected_name:
                raise RuntimeError(
                    "equivalent worker sequence diagnostic order changed")
            source_diagnostics.append(relabel_task_diagnostic(
                diagnostic,
                task_name=f"{entry.name}/{task.name}",
                worker=entry.worker,
            ))
            for stage in task.stages:
                multiplier = task.repeat_count * entry.repeat_count
                stage_service_s[stage.name] = (
                    stage_service_s[stage.name]
                    + stage.duration_s * multiplier
                    if stage.name in stage_service_s
                    else stage.duration_s * multiplier)
        final_diagnostic = entry_diagnostics[-1]
        entry_end = max(final_diagnostic.stage_end_s.values())
        if entry_end > terminal_end:
            terminal_end = entry_end
            terminal_entry = entry
            terminal_task = entry.tasks[-1]

    for worker in range(plan.worker_count):
        compact_worker = physical_to_compact[worker]
        worker_makespan_s[str(worker)] = diagnostics.worker_makespan_s[
            str(compact_worker)]
    if terminal_entry is None or terminal_task is None:
        raise RuntimeError("equivalent worker sequence pipeline has no terminal")
    total_terminal_repeats = (
        terminal_task.repeat_count * terminal_entry.repeat_count)
    base_label = f"{terminal_entry.name}/{terminal_task.name}"
    repeat_label = (
        base_label if total_terminal_repeats == 1
        else f"{base_label}[repeat={total_terminal_repeats}]")
    return PipelineDiagnostics(
        execution_time_s=max(worker_makespan_s.values()),
        initiation_interval_s=diagnostics.initiation_interval_s,
        worker_makespan_s=worker_makespan_s,
        stage_service_s=stage_service_s,
        critical_path=tuple(
            f"{repeat_label}/{stage.name}"
            for stage in terminal_task.stages),
        tasks=tuple(source_diagnostics),
    )
