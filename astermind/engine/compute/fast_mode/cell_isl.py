"""Private inference bandwidth domain for one Fast Cell.

The host distributes route and capacity data only. The same ISLSim planner,
flow allocator and retry logic run in each Cell with a fresh usage ledger.
"""
from array import array
from copy import copy
from dataclasses import dataclass
from itertools import permutations
from types import SimpleNamespace
from weakref import ref

from astermind.engine.clock import Time, TICKS_PER_NS
from astermind.engine.comm.event_runtime import RuntimeCommunication
from astermind.engine.comm.flow_allocator import FlowAllocator
from astermind.engine.comm.frame_surrogate import NoRouteError
from astermind.engine.comm.operator import CommunicationOperator
from astermind.engine.comm.target_network import TargetRoutes
from astermind.engine.timeline import GlobalTimeline
from ..offline.summary import _CountOnly
from .idle_windows import IsolatedOperator
from .ordered_waves import OrderedWaves
from .relay import CellTransfers
from .native import TickServices, compile_ticks


@dataclass(frozen=True, slots=True)
class _TransferTape:
    """Only a certified dependency chain. Contains no routes or link times."""
    nodes: tuple
    successors: tuple
    compiled: object
    slots: frozenset
    count: int

    def rebind(self, graph, descriptors, samples):
        if (graph.nodes is not self.nodes or graph.successors is not self.successors
                or self.slots != descriptors.keys()):
            return None
        item = OrderedServices()
        item.graph, item.compiled, item.count = graph, self.compiled, self.count
        item.remote = {i: samples[fields].elapsed for i, (_, fields) in descriptors.items()}
        return item


class OrderedServices:
    """Evaluate the local DAG with frame-local ISL prices in integer ticks.

    Only for a dependency chain of transfers. Independent compute branches
    still join by max. An overlapping transfer needs the live allocator.
    """
    def __init__(self):
        self._last = None
        self._seed = None
        self.prices_indexed = False

    @classmethod
    def build(cls, graph, descriptors, samples):
        tape = cls.compile_tape(graph)
        if not tape or any(samples.get(d[1]) is None for d in descriptors.values()):
            return None
        return tape.rebind(graph, descriptors, samples)

    @staticmethod
    def compile_tape(graph):
        """Compile dependency structure without touching any network frame."""
        parents = [[] for _ in graph.nodes]
        for i, children in enumerate(graph.successors):
            for child in children:
                if child <= i:
                    return None
                parents[child].append(i)
        tape, regs, frontier = [], [], []
        slots = set()
        count = last = 0
        for i, (slot, _, link) in enumerate(graph.nodes):
            ancestor = max((frontier[j] for j in parents[i]), default=0)
            if link:
                if ancestor != last:
                    return None
                slots.add(slot)
                count += 1
                last = ancestor = i+1
            frontier.append(ancestor)
            deps = [regs[j] for j in parents[i]]
            while len(deps) > 2:
                tape.append((-1, deps.pop(), deps.pop()))
                deps.append(len(tape))
            tape.append((slot, *(deps + [0]*(2-len(deps)))))
            regs.append(len(tape))
        compiled = compile_ticks(tape)
        if not compiled or not count:
            return None
        return _TransferTape(graph.nodes, graph.successors, compiled, frozenset(slots), count)

    def solve(self, prices):
        # The same immutable service tuple can recur for many consecutive
        # decodes. The recipe belongs to a single graph and network frame.
        # Rebinding wire sizes or receiving a frame creates a fresh recipe.
        if self._last is not None and self._last[0] is prices:
            return self._last[1]
        if isinstance(prices, TickServices):
            return self._updated(prices)
        values = list(prices)
        for slot, duration in self.remote.items():
            if values[slot] is not None:
                return None
            values[slot] = duration
        if None in values:
            return None
        span = self.compiled.solve(values)
        if span is not None and type(prices) is tuple:
            self._last = prices, span
        return span

    def _updated(self, prices):
        # Never update a previous projection in place. Reuse only the
        # current frame's physical link costs and the original seed vector.
        try:
            if self._seed is None or self._seed[0] is not prices.base:
                base = list(prices.base)
                for slot, duration in self.remote.items():
                    if base[slot] is not None:
                        return None
                    base[slot] = duration
                self._seed = prices.base, array("q", base)
            values = self._seed[1][:]
            for indices, cost in prices.changes:
                for slot in indices:
                    if prices.base[slot] is None:
                        return None
                    values[slot] = cost
        except (OverflowError, TypeError):
            return None
        span = self.compiled.solve(values)
        if span is not None:
            self._last = prices, span
        return span

    def tape(self):
        return _TransferTape(self.graph.nodes, self.graph.successors, self.compiled,
                             frozenset(self.remote), self.count)

    def rebind(self, graph, descriptors, samples):
        return self.tape().rebind(graph, descriptors, samples)


def _device_pairs(routes, devices):
    """Share BFS discovery within one source without changing link pricing."""
    from astermind.engine.network_host import DeviceCommunicationRuntime
    from astermind.engine.state.device_network import DeviceNetworkState
    from astermind.engine.policies.routing import get_routing_policy, min_hops, satellite_hop_row

    if (len(devices) > 2 and type(routes) is TargetRoutes and routes.routing_policy == "min_hops"
            and type(routes.network) is DeviceCommunicationRuntime
            and not {"route", "_select_route"}.intersection(vars(routes))
            and get_routing_policy("min_hops") is min_hops):
        host = routes.network.host
        net, at = host.net, host.now
        topology = routes.network.topology
        if (type(net) is DeviceNetworkState and net.start_s <= at < net.end_s
                and "resolve_pair" not in vars(routes.network)
                and not {"select_route", "route_node_allowed"}.intersection(vars(net))
                and all(d in topology.devices and topology.devices[d].kind == "gpu"
                        for d in devices)):
            endpoints = {d: (topology.egress[d], topology.ingress[d]) for d in devices}
            if all(n in net.nodes and net.owner[n] not in net.ground_owners
                   for pair in endpoints.values() for n in pair):
                snapshot = net.path_route_snapshot(at)
                for src in devices:
                    others = [d for d in devices if d != src]
                    targets = tuple(endpoints[d][1] for d in others)
                    row = satellite_hop_row(net, snapshot, endpoints[src][0], targets)
                    for dst, route in zip(others, row, strict=True):
                        if route is not None:
                            try:
                                yield src, dst, routes.project_selected(route, 1)
                            except NoRouteError:
                                continue
                return
    for src, dst in permutations(devices, 2):
        try:
            yield src, dst, routes.route(src, dst, 1)
        except NoRouteError:
            continue


def project(routes, devices):
    """Include transit satellites, reverse edges and shared capacity gates."""
    frame = copy(routes.frame)
    paths, keys = {}, set()
    nodes = set(devices)
    for a, b, path in _device_pairs(routes, devices):
        paths[a, b] = path
        nodes.update(path["path"])
        for link, src, dst in path["resources"]:
            keys.add((link, src, dst))
            keys.add((link, dst, src))
    edges = {k: routes.edges[k] for k in keys if k in routes.edges}
    pools = {p for edge in edges.values() for p in edge["shared_pools"]}
    frame.node_states = {k: frame.node_states[k] for k in nodes}
    owners = {n.satellite_id for n in frame.node_states.values()}
    frame.intra_by_owner = {k:v for k,v in frame.intra_by_owner.items() if k in owners}
    frame.shared_capacity_pools_bps = {p: frame.shared_capacity_pools_bps[p] for p in pools
                                       if p in frame.shared_capacity_pools_bps}
    frame.established_topology_graph = ()
    frame.expand = None
    return frame, routes.routing_policy, paths, edges


class CellFrames:
    def __init__(self, comm, cells):
        self.comm = comm
        self.devices = {}
        self.sent = {}
        for key, cell in cells.items():
            placements = cell.batch_executor.placements.values()
            if len({p.satellite_id for p in placements}) > 1:
                self.devices[key] = tuple(dict.fromkeys(p.gpu_device_id for p in placements))

    def attach(self, key, options, replies):
        if key not in self.devices:
            return replies
        options["private_isl"] = True
        options["cell_horizon"] = self.comm.network.horizon
        routes = self.comm._refresh()
        previous = self.sent.get(key)
        if previous is None or previous() is not routes:
            replies = SimpleNamespace(frame=project(routes, self.devices[key]), replies=replies)
            self.sent[key] = ref(routes)
        return replies


class CellRoutes(TargetRoutes):
    def __init__(self, packet):
        frame, policy, self.paths, edges = packet
        super().__init__(SimpleNamespace(host=SimpleNamespace(spec=SimpleNamespace(routing_policy=policy))), frame)
        self.edges = edges
        for key in edges:
            self.adj[key[1]].append(key)

    def _select_route(self, source, target):
        try:
            return self.paths[source, target]
        except KeyError:
            raise NoRouteError("no_current_route") from None

    def route(self, source, target, size, *, first_hop=None):
        if source == target:
            return self._result((source,), (), size)
        path = self._select_route(source, target)
        if first_hop is not None and path["path"][1] != first_hop:
            raise ValueError("first hop disagrees with the selected route")
        return path


# ISLSim reports these diagnostics in addition to the effective service.
# Keep route, bandwidth, modulation, feasibility and unknown attributes exact.
_LINK_DIAGNOSTICS = frozenset({
    "received_power_w", "snr_db", "path_loss_db", "islsim_latency_ms",
    "uncapped_bandwidth_bps", "islsim_total_bw_gbps", "islsim_per_channel_bw_gbps",
})


@dataclass(frozen=True, slots=True)
class DelayProfile:
    """Shared by all measurements from one network state, local to this Cell."""
    generation: int
    delays: tuple

    def accepts(self, current, tolerance):
        return (self.generation == current.generation
                and all(base - base * tolerance <= now <= base + base * tolerance
                        for base, now in zip(self.delays, current.delays, strict=True)))


def _batch_supply(edges, tolerance):
    # Only the cache key is normalized. CellRoutes and ISLSim use live edges.
    fixed, delays = {}, {}
    for key, edge in edges.items():
        fields = {k: v for k, v in edge.items() if k != "index"}
        if (tolerance and fields.get("source_owner") != fields.get("target_owner")
                and "latency_ns" in fields):
            delays[key] = fields["latency_ns"]
            fields["latency_ns"] = None
            attrs = fields.get("attributes", {})
            if attrs.get("capacity_model") == "islsim":
                fields["attributes"] = {k: v for k, v in attrs.items() if k not in _LINK_DIAGNOSTICS}
        fixed[key] = fields
    return fixed, tuple(delays[k] for k in sorted(delays))


@dataclass(frozen=True, slots=True)
class InputService:
    """One complete input broadcast, before any device kernel was released."""
    ticks: int
    serial: int
    generation: int
    allocations: int

    def charge(self, frame, count=1):
        # Account for the original collective separately from DAG slots.
        # Every probe was drained. There is no flow or reservation to carry.
        frame.operators += count
        frame.input_hits += count
        c = frame.runtime
        c.serial += self.serial * count
        c.generation += self.generation * count
        c.stats["rate_allocations"] += self.allocations * count


def finish_ordered(frame, duration, count, tokens):
    """Charge the input prefix and the DAG atomically inside one frame."""
    inputs = getattr(frame, "input_prices", None)
    if inputs is None:
        return frame._finish(duration, count)
    service = inputs.get(tokens)
    if service is None or not frame.input_idle():
        return None
    span = frame._finish(duration + service.ticks, count)
    if span is not None:
        service.charge(frame)
    return span


class CellISL:
    # Task lifetimes are bounded by the worker's inclusive case horizon.
    # Keep a single deadline there instead of one closure per operator.
    horizon = None
    input_prices = None
    input_hits = 0

    def __init__(self, loop, policy, end, *, latency_tolerance=0.01):
        self.loop, self.end = loop, end
        self.latency_tolerance = latency_tolerance
        self.delay_profile = None
        self.runtime = RuntimeCommunication(self, loop, policy, shared_bandwidth=True)
        self.runtime.prepare_fast_frames()
        self.runtime.trace = _CountOnly()
        self.plans = CellTransfers()
        self.tapes = {}
        self.transfer_prices = {}
        self.version = 0
        self.reuse_version = 0
        self._supply = None
        self.operators = self.reuses = self.previous = self.last_batch = 0

    def input_idle(self):
        c = self.runtime
        return (not c.tasks and not c.active and not c.flows and not c.isl.usage
                and not c.closed and self.loop.next_at is None
                and type(c.allocator) is FlowAllocator and "rates" not in vars(c.allocator))

    def capture_input(self, tokens, operator):
        """Learn the exact ISLsim service of an idle rank-zero broadcast.

        Input distribution is upstream of all device operations on DP1.
        Learn only from a successful live submission using the complete
        participant set. Each network refresh discards every observation.
        """
        prices = self.input_prices
        if (prices is None or tokens in prices or len(prices) >= 64 or not self.input_idle()
                or operator != CommunicationOperator("broadcast", None, self.input_devices,
                       tokens * 8, "payload", cell_id=self.input_cell, task_id=operator.task_id)):
            return None
        c = self.runtime
        start = self.loop.now_s.ticks
        serial, generation = c.serial, c.generation
        allocations = c.stats["rate_allocations"]

        def delivered():
            end = self.loop.now_s.ticks
            if (self.input_prices is not prices or not self.input_idle() or end <= start
                    or (self.until is not None and end >= self.until.ticks)
                    or (self.end is not None and end >= self.end.ticks)):
                return
            prices[tokens] = InputService(end - start, c.serial - serial,
                c.generation - generation, c.stats["rate_allocations"] - allocations)

        return delivered

    def state_version(self):
        return self.version

    def frame_at(self, now):
        return self.router.frame

    def routes(self, frame):
        return self.router

    def refresh(self, packet):
        self.since = self.loop.now_s
        self.version += 1
        if self.input_prices is not None:
            self.input_prices = {}
        # Compare only this Cell's projected paths and service resources.
        # Epoch, absolute time and unrelated constellation edges are excluded.
        frame, policy, paths, edges = packet
        fixed, delays = _batch_supply(edges, self.latency_tolerance)
        supply = (policy, {pair: (p["path"], p["resources"]) for pair, p in paths.items()},
                  fixed,
                  frame.shared_capacity_pools_bps, frame.node_states, frame.intra_by_owner)
        if supply != self._supply:
            self.reuse_version += 1
            self._supply = supply
            self.delay_profile = DelayProfile(self.reuse_version, delays) if delays else None
        elif self.delay_profile is not None and self.delay_profile.delays != delays:
            # A real prediction crossing this update still cannot be published.
            self.reuse_version += 1
            self.delay_profile = DelayProfile(self.delay_profile.generation, delays)
        self.router = CellRoutes(packet)
        self.until = self.router.frame.valid_until_s
        # Frame delivery is fenced by the Engine. No second frame timer.
        self.router.frame.valid_until_s = None
        # Graph dependencies survive a frame. Every measured duration,
        # route and payload binding is scoped to the newly delivered frame.
        self.samples, self.layouts, self.ordered = {}, {}, {}
        self.transfer_prices.clear()
        self.point_paths = {}
        self.runtime.network_changed()

    def ordered_table(self, dag, nlocal):
        """Reuse measured transfer slots, never another path or batch time.

        Only a private DAG with a proof of strictly ordered transfers can
        enter here. Its complete physical transfer list includes the rank,
        pool, endpoints, sizes and call suffixes. Even an identical list
        gets a new recipe when the local DAG or its slot numbering changes.
        """
        graph, tape, key = dag.graph, dag.tape, dag.transfers
        item = self.ordered.get(id(graph))
        if item is not None and item.graph is not graph:
            return None
        if item is not None and item.prices_indexed:
            return item
        if (not tape or not key or tape.count != len(key)
                or tape.nodes is not graph.nodes or tape.successors is not graph.successors):
            return item
        if item is not None:
            if key not in self.transfer_prices and len(self.transfer_prices) < 64:
                slots = range(nlocal, nlocal + len(key))
                if len(item.remote) == len(key) and all(i in item.remote for i in slots):
                    self.transfer_prices[key] = tuple(item.remote[i] for i in slots)
            item.prices_indexed = True
            return item
        if id(graph) in self.ordered:
            return None
        prices = self.transfer_prices.get(key)
        if not prices:
            return None
        remote = dict(enumerate(prices, nlocal))
        if remote.keys() != tape.slots:
            return None
        recipe = OrderedServices()
        recipe.graph, recipe.compiled = graph, tape.compiled
        recipe.count, recipe.remote = tape.count, remote
        recipe.prices_indexed = True
        if len(self.ordered) >= 32:
            self.ordered.clear()
        self.ordered[id(graph)] = recipe
        return recipe

    def submit(self, op, done, failed, task_id):
        self.operators += 1
        self.runtime.submit(op, done, failed, task_id=task_id)

    def clear_finished(self):
        self.last_batch = self.operators - self.previous
        self.previous = self.operators
        c = self.runtime
        if not c.tasks:
            c.used_ids.clear()
            c.delivery_paths.clear()

    def measure(self, fields):
        # The planner's ordinary cross-satellite send_recv is one flow.
        # Prove this for each ordered pair in this physical frame against
        # a full probe. Only the byte count can change on subsequent calls.
        runtime = self.runtime
        size = fields[3]
        if (fields[0] != "send_recv" or len(fields[2]) != 2 or fields[4] != "payload"
                or type(size) is not int or size <= 0 or any(fields[5:9])
                or runtime.tasks or runtime.active or runtime.flows or runtime.isl.usage
                or type(runtime.allocator) is not FlowAllocator or "rates" in vars(runtime.allocator)):
            return self._probe(fields)
        key = fields[:3] + fields[4:]
        if key in self.point_paths:
            route = self.point_paths[key]
            if route is not None:
                result = self._point_service(route, size)
                if result is not None:
                    return result
            return self._probe(fields)
        sample = self._probe(fields)
        route = self.router.paths.get(fields[2])
        if (sample is None or route is None or sample.flows != 2 or sample.allocations != 2
                or sample.path != tuple(route["path"])
                or self._point_service(route, size) != sample):
            route = None
        if len(self.point_paths) >= 256:
            self.point_paths.clear()
        self.point_paths[key] = route
        return sample

    def _point_service(self, route, size):
        """Same ISLSim budget, FlowSim rate and three integer deadlines as a probe."""
        c = self.runtime
        budget = c.isl.budget(self.router, route, size, c.policy, c.capacities)
        demand = budget["demand"]
        if not demand or any(k not in c.capacities for k in demand):
            return None
        rate = c.allocator.rates({0: demand}, c.capacities)[0]
        if rate <= 0:
            return None
        transfer = Time.from_ns(max(float(size)/rate, 1e-6)).ticks
        # A residual wake-up must use the native settlement loop.
        if size - rate*(transfer/TICKS_PER_NS) > max(1e-9, size*1e-12):
            return None
        settle = Time.from_ns(budget["startup"]).ticks + transfer
        elapsed = settle + Time.from_ns(budget["tail"]).ticks
        return IsolatedOperator(0, 0, elapsed, settle, 2, 2, tuple(route["path"]), (), ())

    def _probe(self, fields):
        # An entire collective is simulated together, including competition
        # across all its simultaneous P2P flows. Never sample a live queue.
        loop = GlobalTimeline()
        # FlowAllocator owns the native library binding only. Each call
        # supplies fresh demands, capacities and result buffers.
        allocator = self.runtime.allocator
        probe = RuntimeCommunication(self, loop, self.runtime.policy,
            allocator=allocator if type(allocator) is FlowAllocator and "rates" not in vars(allocator) else None)
        probe.trace = _CountOnly()
        done = []
        probe.submit(CommunicationOperator(*fields, "probe"), lambda _: done.append(loop.now_s.ticks),
                     lambda _: None, task_id="probe")
        loop.run()
        if (not done or probe.tasks or probe.flows or probe.isl.usage
                or "probe" not in probe.delivery_paths):
            return None
        return IsolatedOperator(0, 0, done[0], probe.last_time.ticks, probe.serial,
                                probe.generation, probe.delivery_paths["probe"], (), ())

    def _measure_fields(self, fields):
        if len(fields) > 256:
            return False
        if len(self.samples) + len(fields) > 512:
            self.samples.clear()
        for f in fields:
            if f not in self.samples:
                self.samples[f] = self.measure(f)
            if self.samples[f] is None:
                return False
        return True

    def duration(self, schedule, executor, step_id, pool, execution, calls, *, tape=None):
        if self.runtime.tasks or self.runtime.active:
            return None
        graph, prices = schedule.program, schedule.services
        recipe = self.ordered.get(id(graph))
        if recipe is None:
            # OperatorGraph payload updates deliberately have independent
            # identities. Only the unchanged, proven chain can use its tape.
            template = tape or self.tapes.get(id(graph.nodes))
            if template is not None:
                from astermind.engine.comm.native_intra import native_enabled
                if native_enabled(executor.comm.policy, executor.cell_id):
                    return None
                desc = self.plans.descriptors(schedule, executor, step_id, pool, execution, calls)
                if desc and self._measure_fields({d[1] for d in desc.values()}):
                    recipe = template.rebind(graph, desc, self.samples)
                    if recipe is not None:
                        if len(self.ordered) >= 32:
                            self.ordered.clear()
                        self.ordered[id(graph)] = recipe
        if recipe is not None and recipe.graph is graph:
            # Avoid hashing thousands of services just to check the transfer
            # cache. A validated chain is sufficient for this idle frame.
            # _finish still checks the actual start and both time fences.
            value = recipe.solve(prices)
            if value is not None:
                return self._finish(value, recipe.count)
        binding = self.plans.prepare(schedule, executor, step_id, pool, execution, calls)
        if binding is None:
            return None
        tag, new = binding
        if new is not None or tag not in self.layouts:
            plan = self.plans.programs[tag][2]
            self.layouts[tag] = None
            fields = {desc[1] for desc in plan.descriptors[1:]}
            if not self._measure_fields(fields):
                return None
            waves = OrderedWaves(plan, None, self.samples)
            if waves.instructions:
                self.layouts[tag] = waves.span[1], len(waves.ops)
                wire = self.plans.wire.get(id(graph))
                # Confirm both the dependency proof and exact reference
                # span before sharing a tape across resized payloads.
                if (wire is not None and wire[0] is graph
                        and id(graph) not in self.ordered):
                    recipe = OrderedServices.build(graph, wire[1], self.samples)
                    if len(self.ordered) >= 32:
                        self.ordered.clear()
                    # Remember failed admission too. A long batch or missing
                    # native extension must not trigger compilation every step.
                    valid = recipe and recipe.solve(prices) == waves.span[1] and recipe.count == len(waves.ops)
                    self.ordered[id(graph)] = recipe if valid else None
                    if valid:
                        if len(self.tapes) >= 32:
                            self.tapes.clear()
                        self.tapes[id(graph.nodes)] = recipe.tape()
        item = self.layouts[tag]
        if item is None:
            return None
        return self._finish(*item)

    def _finish(self, duration, count):
        # A DAG with overlapping branches or a change of physical supply
        # goes through the live local allocator, even on a program hit.
        end = self.loop.now_s.ticks + duration
        if (self.until is not None and end >= self.until.ticks) or (
                self.end is not None and end >= self.end.ticks):
            return None
        self.operators += count
        self.reuses += 1
        return duration
