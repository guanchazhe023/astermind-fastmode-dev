"""Explicit role selectors. Layer ranges refer to the logical model, before fusion."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ShardingRule:
    role: str
    layers: tuple[int, int] | None = None
    split: str | None = None
    output: str | None = None

    def __post_init__(self):
        if type(self.role) is not str or not self.role or self.role.strip() != self.role:
            raise ValueError("sharding.role requires a nonempty semantic role")
        if self.layers is not None and (
                not isinstance(self.layers, tuple) or len(self.layers) != 2
                or any(type(i) is not int for i in self.layers)
                or not 0 <= self.layers[0] < self.layers[1]):
            raise ValueError("sharding.layers must be a nonempty half-open layer interval")
        if self.split not in (None, "input", "output", "replicated"):
            raise ValueError(f"invalid sharding.split for {self.role}: {self.split!r}")
        if self.output not in (None, "sharded", "replicated", "sequence"):
            raise ValueError(f"invalid sharding.output for {self.role}: {self.output!r}")
        if self.split is None and self.output is None:
            raise ValueError(f"sharding rule for {self.role} requires split or output")

    def matches(self, op):
        return self.role == op.role and (self.layers is None or (
            op.layer is not None and self.layers[0] <= op.layer < self.layers[1]))

    def manifest(self):
        fields = {"role": self.role}
        if self.layers is not None:
            fields["layers"] = list(self.layers)
        if self.split is not None:
            fields["split"] = self.split
        if self.output is not None:
            fields["output"] = self.output
        return fields


def parse_sharding(raw) -> tuple[ShardingRule, ...]:
    if not isinstance(raw, (list, tuple)):
        raise TypeError("sharding must be an array")
    rules = []
    for index, entry in enumerate(raw):
        if (not isinstance(entry, Mapping) or "role" not in entry
                or set(entry) - {"role", "layers", "split", "output"}
                or any(value is None for value in entry.values())):
            raise ValueError(f"invalid sharding[{index}] fields, required role and non-null policy")
        fields = dict(entry)
        if "layers" in fields and isinstance(fields["layers"], list):
            fields["layers"] = tuple(fields["layers"])
        rules.append(ShardingRule(**fields))
    return tuple(rules)


# Semantic ownership precedes kernel selection and any implementation fusion.
_FFN_ROLES = frozenset((
    "gate_up_proj", "activation", "down_proj", "router", "topk", "experts",
    "combine", "routed_expert_up_proj", "routed_expert_down_proj",
))


def owns_role(pool_role, op_role):
    from astermind.engine.compute.sysprism.src.serving.deployment.deployment_config import worker_role_operator_group
    group = worker_role_operator_group(pool_role)
    return group is None or (group == "ffn") == (op_role in _FFN_ROLES)


def ffn_ops(graph, producers):
    """Post-attention norm/residual execute with the FFN that reads them."""
    names = {op.name for op in graph.ops if owns_role("ffn", op.role)}
    readers = defaultdict(set)
    for op in graph.ops:
        for value in op.inputs:
            if value in producers and producers[value].layer == op.layer:
                # The final residual add shares the last block's layer
                # index. Its bypass reads the residual returned by the FFN,
                # just like the following block's input add at other layers.
                if op.role == producers[value].role == "residual":
                    continue
                readers[producers[value].name].add(op.name)
    # A residual bypass feeding a later FFN does not move the preceding
    # Attention normalization. Its same-block Attention reader owns it.
    for op in reversed(graph.ops):
        if op.role in ("norm", "residual") and readers[op.name] and readers[op.name] <= names:
            names.add(op.name)
    return names


def rules_for_role(rules, role, *, graph=None):
    """Route phase rules to actual AF operations, including mixed norm/residual roles.

    Pure roles can be resolved before the graph exists. For mixed roles the
    phase parser supplies the logical graph so each matching end gets the rule.
    Retain unknown selectors for diagnostics during partitioning.
    """
    from astermind.engine.compute.sysprism.src.serving.deployment.deployment_config import worker_role_operator_group
    group = worker_role_operator_group(role)
    if group is None or graph is None:
        return tuple(rule for rule in rules if owns_role(role, rule.role))
    ffn = ffn_ops(graph, {v.name: op for op in graph.ops for v in op.outputs})
    selected = []
    for rule in rules:
        matches = [op for op in graph.ops if rule.matches(op)]
        if (any((op.name in ffn) == (group == "ffn") for op in matches)
                or not matches and owns_role(role, rule.role)):
            selected.append(rule)
    return tuple(selected)
