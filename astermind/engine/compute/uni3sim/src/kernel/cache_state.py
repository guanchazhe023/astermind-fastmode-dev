"""Ordered, device-local tensor residency between tile replays."""
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar


class DeviceLRU:
    """Whole-object replacement across submissions, tile accounting inside a submission.

    A partition is used only when the caller can identify its address domain.
    A tensor larger than a pool displaces older entries but cannot hit as a whole.
    """
    study = None

    def __init__(self, capacity, policy="B", *, partitions=1, mapped=False, record_prefix=False):
        if policy not in ("A", "B0", "B", "C", "D"):
            raise ValueError("cache policy must be A, B0, B, C or D")
        if type(capacity) is not int or type(partitions) is not int or not 0 < partitions <= capacity:
            raise ValueError("invalid cache geometry")
        self.policy = policy
        self.groups = partitions if mapped and policy in ("C", "D") else 1
        self.capacity = capacity // self.groups
        self.pools = [OrderedDict() for _ in range(self.groups)]
        self.used = [0] * self.groups
        self.hit_bytes = self.miss_bytes = self.cross_bytes = 0
        self.raster_l2_reads = self.raster_dram_reads = 0
        self.node = None
        # An independently prepared step can only be consumed if its initial
        # hits still hold in submission order. Stop recording once the new
        # working set has displaced every possible predecessor.
        if record_prefix and self.groups != 1:
            raise ValueError("parallel LRU verification requires a single cache pool")
        self._prefix = [] if record_prefix else None
        self._displaced = policy in ("A", "B0")

    def begin(self, node, *, flush=False):
        if flush or (self.policy == "B0" and self.node != node):
            for i, pool in enumerate(self.pools):
                pool.clear()
                self.used[i] = 0
            # A parallel step must still validate earlier reads. Its
            # post-flush state no longer depends on its predecessor.
            self._displaced = True
        self.node = node

    def touch(self, key, size, *, home=None, consumer=None, write=False):
        if type(size) is not int or size <= 0:
            raise ValueError("cache object needs a positive byte count")
        if self.groups == 1:
            home = consumer = 0
        elif any(type(i) is not int or not 0 <= i < self.groups for i in (home, consumer)):
            raise ValueError("partition replay requires a home and consumer for each access")
        pool = self.pools[home]
        hit = key in pool and pool[key] == size
        if key in pool:
            self.used[home] -= pool.pop(key)
        if self._prefix is not None and not self._displaced:
            self._prefix.append((key, size, write, hit))
            self._displaced = self.used[home] + size >= self.capacity
        if not write:
            if hit:
                self.hit_bytes += size
            else:
                self.miss_bytes += size
            if home != consumer:
                self.cross_bytes += size
        if self.policy != "A":
            while pool and self.used[home] + size > self.capacity:
                self.used[home] -= pool.popitem(last=False)[1]
            if size <= self.capacity:
                pool[key] = size
                self.used[home] += size
        return hit

    def after(self, previous):
        """Validate this step against its actual predecessor, without mutating either.

        The previously resident keys untouched by this step are always older
        than every new key. Once the cold working set reaches capacity none
        can remain. For smaller steps replay the entire access sequence to
        retain older keys. A changed read requires fresh timing in order.
        """
        if self._prefix is None or self.groups != 1:
            raise ValueError("expected a recorded single-pool step")
        result = DeviceLRU(self.capacity, self.policy)
        if previous is not None:
            if (previous.groups != 1 or previous.capacity != self.capacity
                    or previous.policy != self.policy):
                raise ValueError("device cache geometry or policy changed between steps")
            result.pools[0] = previous.pools[0].copy()
            result.used[0] = previous.used[0]
            for key, size, write, hit in self._prefix:
                if result.touch(key, size, write=write) != hit and not write:
                    return None
        if previous is None or self._displaced:
            result.pools[0] = self.pools[0].copy()
            result.used[0] = self.used[0]
        result.node = self.node
        for field in ("hit_bytes", "miss_bytes", "cross_bytes", "raster_l2_reads", "raster_dram_reads"):
            setattr(result, field, getattr(self, field) + (getattr(previous, field) if previous is not None else 0))
        return result

    def cross_service_s(self, bandwidth_bytes_s):
        if self.policy != "D" or not self.cross_bytes:
            return 0.
        if bandwidth_bytes_s <= 0:
            raise ValueError("cross-partition service needs positive bandwidth")
        return self.cross_bytes / bandwidth_bytes_s


_ACTIVE = ContextVar("device_cache", default=None)


@contextmanager
def cache_access(cache, node, inputs, outputs):
    cache.begin(node)
    cache.replayed = False
    cache.events = []
    token = _ACTIVE.set((cache, inputs, outputs))
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def gemm_replay(reads, sizes, output):
    """Replay A, B and the output, or A, its private conversion, B and the output.

    The optional middle operand is allocated and written by the first
    stage. It is deliberately private to this invocation, including when
    a prepared sequence is replayed for another layer.
    """
    current = _ACTIVE.get()
    if current is None or reads is None:
        return reads
    cache = current[0]
    cache.replayed = True
    cache.events.append((reads, sizes, output))
    return _serve_gemm(current, reads, sizes, output)


def _serve_gemm(current, reads, sizes, output):
    cache, inputs, outputs = current
    if len(inputs) != 2 or len(outputs) != 1:
        raise ValueError("dense replay requires two inputs and one output")
    if cache.study is not None:
        reads = cache.study.operand_reads(reads, sizes, output, aliased=inputs[0] == inputs[1])
    scratch = None
    if len(sizes) == 3:
        scratch = object()
        inputs = (inputs[0], scratch, inputs[1])
    adjusted = []
    for name, size, (l2, dram) in zip(inputs, sizes, reads, strict=True):
        if scratch is not None and name is scratch:
            cache.touch(scratch, int(size), write=True)
        hit = cache.touch(name, int(size))
        if cache.policy == "A":
            dram = l2
        elif hit:
            dram = max(0., dram - size)
        cache.raster_l2_reads += l2
        cache.raster_dram_reads += dram
        adjusted.append((l2, dram))
    cache.touch(outputs[0], int(output), write=True)
    return tuple(adjusted)


def active_cache():
    return _ACTIVE.get()


def split_k_ports(spec, inputs, outputs, partials, node, call, dependencies):
    """Bind a private output only to its same-node dependent reducer."""
    if spec.variant == "gemm":
        from astermind.engine.compute.uni3sim.src.kernel.memory_gpu_split_gemm import split_k_workspace_bytes
        if split_k_workspace_bytes(spec):
            partials[node, call] = object()
            return inputs, (partials[node, call],)
    elif spec.variant == "gemm_reduce":
        producers = [partials[node, parent] for parent in dependencies if (node, parent) in partials]
        if producers:
            partial, = producers
            return (partial,), outputs
    return inputs, outputs


@contextmanager
def request_stage(spec, partials, index, dependencies):
    """A multi-call KernelRequest uses the same ports as an expanded plan."""
    current = active_cache()
    if current is None:
        yield
        return
    cache, inputs, outputs = current
    inputs, outputs = split_k_ports(spec, inputs, outputs, partials, cache.node, index, dependencies)
    # Each physical call records its own accesses, even when a preceding
    # call had a full operand replay. Keep the request-level replay proof.
    prior = cache.replayed
    cache.replayed = False
    token = _ACTIVE.set((cache, inputs, outputs))
    try:
        yield
    finally:
        cache.replayed |= prior
        _ACTIVE.reset(token)


def dense_replay_key(current=None):
    """Identify the only initial reuse that is independent of eviction order.

    B is read after A and may be evicted by that read. If B is resident or
    ports alias, run the full builder with the current pool order instead.
    """
    cache, inputs, outputs = active_cache() if current is None else current
    if (cache.groups != 1 or len(inputs) != 2 or len(outputs) != 1
            or len(set((*inputs, *outputs))) != 3 or inputs[1] in cache.pools[0]):
        return None
    pool = cache.pools[0]
    policy = cache.policy if cache.study is None else cache.study.mode
    return policy, pool[inputs[0]] if inputs[0] in pool else None


def record_other_accesses(inp):
    """Account for pressure of unlabelled ports without inventing hits.

    Preserve the operator's own intra-kernel traffic. A unique output can feed
    a later dense read when the graph identity and the byte count agree.
    """
    current = active_cache()
    if current is not None:
        record_l2_accesses(current, (
            (path.access_kind == "write", int(node.bytes))
            for path in inp.memory_paths for node in path.nodes
            if node.resource_role == "l2_cache" and node.bytes > 0))


def record_l2_accesses(current, accesses):
    """Record an ordered sequence of (write, bytes) at this submission's ports."""
    cache, inputs, outputs = current
    if cache.replayed:
        return
    for write, size in accesses:
        names = outputs if write else inputs
        cache.events.append((write, size))
        key = names[0] if len(names) == 1 else object()
        cache.touch(key, size, write=write)


def repeat_accesses(events, current=None):
    """Apply a plan-local operand trace to the current submission's own ports."""
    cache, inputs, outputs = active_cache() if current is None else current
    for event in events:
        if len(event) == 3:
            if current is None:
                # A prepared input still has to record this call for the
                # enclosing plan. A completed plan-local trace is immutable.
                gemm_replay(*event)
            else:
                _serve_gemm(current, *event)
        else:
            write, size = event
            names = outputs if write else inputs
            cache.touch(names[0] if len(names) == 1 else object(), size, write=write)
