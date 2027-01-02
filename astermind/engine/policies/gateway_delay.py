"""One control-plane completion delay per gateway and network snapshot."""
from bisect import bisect_right
from collections import defaultdict, deque
from copy import copy
from math import isfinite

from astermind.engine.clock import Time
from astermind.engine.comm.path_budget import hop_processing_ns
from astermind.engine.state.network import NetworkUnavailable
from astermind.engine.state.route_cache import PathRouteCache


def _min_hop_delays(net, snapshot, incoming, target, cost):
    """Reverse BFS for all reporting satellites, preserving forward BFS tie order."""
    depth = {target: 0}
    delay = {target: 0.}
    queue = deque([target])
    while queue:
        node = queue.popleft()
        for src in incoming.get(node, ()):
            if src in depth or (
                    net.owner[src] in net.ground_owners and net.owner[src] != net.owner[target]):
                continue
            # All neighbors one hop closer have already been discovered.
            # Use forward adjacency order, not the order of the reversed edges.
            hop = next(edge for edge in snapshot.adjacency[src]
                       if depth.get(edge.target) == depth[node])
            depth[src] = depth[node] + 1
            delay[src] = cost(hop.key) + delay[hop.target]
            queue.append(src)
    return delay


class GatewayDelayTable:
    """Keep only scalar delays. Do not touch the serving router's path LRU."""

    def __init__(self, sim, sources, gateways):
        self.sim = sim
        self.endpoints = {}
        self.distance_sources = {}
        devices = tuple(dict.fromkeys(d for nodes in sources.values() for d in nodes.values()))
        for gateway in gateways:
            pairs = [sim.network.resolve_pair(src, gateway) for src in devices]
            self.endpoints[gateway] = (tuple(a for a, _ in pairs), pairs[0][1])
            # Coordinate-free scenarios use the configured forward route
            # distance. Resolve this fallback on the same private snapshot.
            self.distance_sources[gateway] = {
                c.id: sim.network.resolve_pair(gateway, c.ingress_device)
                for c in sim.config.cells
            }
        self.starts = []
        self.rows = []
        self.version = None
        self.builds = 0

    def _version(self):
        net = self.sim.host.net
        return net.revision, id(net.edges), id(net.link_frames), self.sim.host.spec.routing_policy

    def _private_network(self):
        net = copy(self.sim.host.net)
        net._path_route_cache = PathRouteCache()
        if hasattr(net, "fast_device_index"):
            net.fast_device_index = copy(net.fast_device_index)
            net.fast_device_index.current = None
        return net

    def prepare(self, interval, last):
        # Only construct frames containing a sample. Work on a private route
        # cache so precomputation never installs a future frame on the live host.
        self.version = self._version()
        net = self._private_network()
        at = Time(0)
        while at <= last and at < net.end_s:
            deadline = self._append(net, at)
            if not isfinite(deadline) or deadline > last:
                break
            step = (Time(deadline).ticks - 1) // interval.ticks + 1
            at = Time.from_ticks(step * interval.ticks)

    def at(self, at):
        if self.version != self._version():
            # An observed fault or live topology edit invalidates forecasts.
            self.starts.clear()
            self.rows.clear()
            self.version = self._version()
        i = bisect_right(self.starts, at) - 1
        if i >= 0 and at < self.rows[i][0]:
            return self.rows[i][1]
        self._append(self._private_network(), at)
        return self.rows[-1][1]

    def _append(self, net, at):
        snapshot = net.path_route_snapshot(at)
        policy = self.sim.config.communication
        routing = self.sim.host.spec.routing_policy
        incoming = defaultdict(list)
        if routing == "min_hops":
            for src, edges in snapshot.adjacency.items():
                for edge in edges:
                    incoming[edge.target].append(src)

        def cost(key):
            link, src, dst = key
            if net.owner[src] == net.owner[dst]:
                return 0.
            ground = net.owner[src] in net.ground_owners or net.owner[dst] in net.ground_owners
            attrs = snapshot.directional_attributes[key]
            override = policy.resource_profiles.get(link, {})
            processing = hop_processing_ns(policy, ground, {**attrs, **override})
            return snapshot.link_states[link]["propagation_delay_s"] * 1e9 + processing

        row = {}
        for gateway, (sources, target) in self.endpoints.items():
            if routing == "min_hops":
                delays = _min_hop_delays(net, snapshot, incoming, target, cost)
                maximum = (max(delays[s] for s in sources)
                           if all(s in delays for s in sources) else None)
            else:
                # Honor weighted and user-defined path selection as configured.
                try:
                    maximum = max(sum(cost(h) for h in net.select_route(s, target, at, routing).hops)
                                  for s in sources)
                except NetworkUnavailable:
                    maximum = None
            fallback = {}
            if maximum is not None and net.physical is None:
                for cid, (start, end) in self.distance_sources[gateway].items():
                    if net.position(start, at) is not None and net.position(end, at) is not None:
                        continue
                    try:
                        fallback[cid] = net.select_route(start, end, at, routing).distance_km
                    except NetworkUnavailable:
                        fallback[cid] = None
            row[gateway] = (None if maximum is None else Time.from_ns(maximum), fallback)
        self.starts.append(at)
        self.rows.append((snapshot.deadline, row))
        self.builds += 1
        return snapshot.deadline
