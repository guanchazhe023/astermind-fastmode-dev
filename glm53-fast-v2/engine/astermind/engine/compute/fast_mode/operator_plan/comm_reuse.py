"""A cache is private to one Cell and one fixed, exclusive link configuration."""


class DecodeCommunication:
    def __init__(self, net, enabled):
        self.net = net
        self.enabled = enabled
        self.wires = {}

    def quote(self, phase, n, logits):
        # Both PP waves have the same eight simultaneous flows. A dynamic link
        # or background traffic must go through a new contention solve.
        if not self.enabled or phase != "D":
            return self.net.plan(n, logits), False
        key = (n, logits)
        if key in self.wires:
            return self.wires[key], True
        result = self.net.plan(n, logits)
        self.wires[key] = result
        return result, False
