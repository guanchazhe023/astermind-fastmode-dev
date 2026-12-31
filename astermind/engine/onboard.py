"""On-board host queues on the Engine clock. No changes to model or KV counts."""
from .clock import Time
from .timeline import nanoseconds


class OnboardQueues:
    """One FIFO lane per Cell and stage. Text and media may overlap."""

    def __init__(self):
        self.free = {}

    def reserve(self, cell, stage, now, duration_ns):
        if not duration_ns:
            return now
        key = cell, stage
        end = max(now, self.free.get(key, now)) + Time.from_ns(duration_ns)
        self.free[key] = end
        return end

    def preprocess(self, sim, request, cell, ready):
        work = request.replay.onboard
        now = sim.loop.now_s
        text = self.reserve(cell, "text", now, work.tokenize_ns)
        media = self.reserve(cell, "media", now, work.encode_media_ns)
        end = max(text, media)
        sim._update_request(
            request.id, "payload_received", upload_complete_ns=nanoseconds(now),
            upload_bytes=request.input_bytes, download_bytes=request.replay.output_bytes,
            tokenize_ns=work.tokenize_ns, encode_media_ns=work.encode_media_ns,
            preprocess_ns=nanoseconds(end - now), detokenize_ns=0, detokenize_wait_ns=0)
        if end == now:
            ready()
        else:
            sim.loop.schedule(end, 0, "onboard:input_ready", ready, owner_id=request.id)

    def detokenize(self, sim, request, output):
        now = sim.loop.now_s
        cost = output.token_count * request.replay.onboard.detokenize_ns_per_token
        end = self.reserve(output.cell_id, "detokenize", now, cost)
        state = sim.state[request.id]
        state["detokenize_ns"] += cost
        state["detokenize_wait_ns"] += nanoseconds(end - now) - cost

        def transmit():
            if sim._attempt_current(request.id, 0):
                state["last_detokenized_ns"] = nanoseconds(sim.loop.now_s)
                sim._transmit_output(request, output)

        sim.loop.schedule(end, 0, "onboard:detokenized", transmit, owner_id=request.id)
