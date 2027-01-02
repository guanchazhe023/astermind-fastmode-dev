"""Opt-in jiateng private request-worker integration."""

import json
import os
import struct
import subprocess
import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from hashlib import sha256
from pathlib import Path
from time import perf_counter as clock

from astermind.engine.clock import Time
from astermind.engine.compute.cell_compute import TimedPlan

from .burst import advance
from .scheduling import Scheduling, StorageScheduling
from .wire import Wire


class Client:
    def __init__(self, cfg):
        start = clock()
        self.lean = cfg["no_trace"]
        root = Path(__file__).resolve().parent
        env = dict(os.environ, PYTHONPATH="." + os.pathsep + str(root))
        self.process = subprocess.Popen(
            [
                sys.executable,
                "-B",
                str(root / "service.py"),
                cfg["mode"],
                str(cfg["block_size"]),
                str(cfg["block_count"]),
                str(cfg["pp"]),
                cfg.get("catalog") or "",
                "single" if cfg.get("local_single") else "",
                cfg.get("expert_scope", "batch" if cfg["mode"] == "project" else "stage"),
            ],
            cwd=cfg["dev"],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        try:
            self.info = self.receive()
            self.single = None
            if cfg.get("local_single"):
                from .single import Single

                self.single = Single(**self.info.pop("single"))
                self.info["local_single_through"] = self.single.last
        except BaseException:
            self.close()
            raise
        self.info["startup"] = clock() - start

    def receive(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("SysPrism process failed, see run log")
        return json.loads(line)

    def quote(self, rows, i):
        if getattr(self, "single", None) is not None:
            result = self.single.one(rows, i)
            if result is not None:
                return result
        self.process.stdin.write(json.dumps([rows, i]) + "\n")
        self.process.stdin.flush()
        return self.receive()

    def vector(self, h, seq, k, budget, wire):
        if getattr(self, "single", None) is not None:
            result = self.single.vector(h, seq, k, budget, wire)
            if result is not None:
                return result
        self.process.stdin.write(json.dumps([h, seq, k, budget, wire, self.lean]) + "\n")
        self.process.stdin.flush()
        value = self.receive()
        if self.lean:
            return [
                {"device_ps": ps, "inside": dt, "kind": "build" if built else "update",
                 "attn_path": path, "attn": attn, "moe": moe, "moe_path": source, "route": route}
                for ps, dt, built, path, attn, moe, source, route in value
            ]
        return value

    def close(self):
        p = self.process
        if p.poll() is None:
            try:
                p.stdin.close()
            except BrokenPipeError:
                pass
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.terminate()
                p.wait(timeout=5)
        if not p.stdin.closed:
            p.stdin.close()
        p.stdout.close()


# The inline engine runs one request at a time. Only the stateless-per-step
# device service is shared. KV pages, pending events and Wire never leave a Cell.
_POOL = ContextVar("device_pool", default=None)


_RESOURCES = ContextVar("replay_resources", default=None)


@contextmanager
def shared_service(shared=True):
    """Own the subprocess pipes and diagnostics, including inline LocalBackend."""
    with ExitStack() as cleanup:
        pool = _POOL.set({} if shared else None)
        token = _RESOURCES.set(cleanup)
        try:
            yield
        finally:
            _RESOURCES.reset(token)
            _POOL.reset(pool)


class Replay:
    def __init__(self, worker, cfg):
        self.worker = worker
        self.cfg = cfg
        self.observer = None
        self.count_outputs = cfg.get("count_outputs", False)
        if self.count_outputs and not worker.group_outputs:
            raise ValueError("engine did not enable counter-only token output")
        if cfg.get("residency", "native") != "native":
            from astermind.engine.compute.native_cell_storage import StorageControlPlane

            from .residency import Frontier

            if type(worker.backend.control) is not StorageControlPlane:
                raise ValueError("residency mode requires the native StorageControlPlane")
            self.observer = Frontier(worker.backend.control, check=cfg["residency"] == "check")
            worker.backend.control.residency = self.observer
        self.i = 0
        self.wire = Wire(worker, cfg)
        lifetime = _RESOURCES.get()
        if lifetime:
            lifetime.callback(self.wire.out.close)
        pool = _POOL.get()
        self.owned = pool is None
        self.cold = True
        if self.owned:
            self.client = Client(cfg)
            if lifetime:
                lifetime.callback(self.client.close)
        else:
            if cfg["mode"] == "pages":
                raise ValueError("cannot share approximate page prices")
            key = tuple(cfg[k] for k in ("dev", "mode", "pp", "block_size", "block_count"))
            key += (cfg.get("expert_scope", "batch" if cfg["mode"] == "project" else "stage"),)
            if key in pool:
                self.cold = False
            else:
                pool[key] = Client(cfg)
                if lifetime:
                    lifetime.callback(pool[key].close)
            self.client = pool[key]
        self.out = None if cfg["no_trace"] else open(cfg["prefix"] + ".rows", "w", buffering=1)  # noqa: SIM115 - closed by Replay.close
        self.released = False
        if lifetime:
            lifetime.callback(self.release)
        self.completed = 0
        self.last_completion = self.first_completion = None
        self.digest = sha256() if cfg["no_trace"] else None
        self.totals = Counter()
        self.counts = Counter()
        self.info = dict(self.client.info, first_client=self.cold, cell=worker.cell_id)
        self.backend = worker.backend
        self.limit = None
        self.last_decode = None
        self.interior_step = cfg.get("interior_step", False)
        self.scheduler = (StorageScheduling if worker.storage_enabled else Scheduling)(self, cfg["scheduler"])
        from astermind.engine.energy import active
        # The projected service has no per-kernel energy counters. Preserve
        # the native meter and observe each scheduled step when it is enabled.
        self.measure = self.backend.compute.predict if active.get() is not None else None
        if self.measure:
            self.scheduler.mode = "native"
        self.backend.compute.predict = self.predict
        self.raw_plan = self.backend.plan_cell_batch
        self.raw_finish = self.backend.complete_step
        self.raw_close = self.backend.close
        self.backend.close = self.close
        self.backend.plan_cell_batch = self.plan
        self.backend.complete_step = self.finish

    def plan(self, now):
        if self.scheduler.mode == "burst":
            now = advance(self, now)
        self.t = clock()
        self.scheduler.decision = "native"
        self.at = now.ticks
        step, plan = self.raw_plan(now)
        self.issued = clock()
        return step, plan

    def predict(self, step):
        self.scheduled = t = clock()
        seq = self.i
        rows = [
            [
                r.phase,
                r.scheduled_tokens,
                r.computed_tokens,
                r.data_parallel_rank,
                step.generated_tokens.get(r.request_id, 0),
            ]
            for r in step.schedule.requests
        ]
        n = sum(r[1] for r in rows)
        logits = len(rows)
        b = clock()
        meta = self.client.quote(rows, seq)
        end = clock()
        local, remote, hit, ring, flow = self.wire.quote(n, logits)
        ticks = (meta["device_ps"] + local + remote) * 10**6
        private = self.wire.frame
        if private is not None and private.until is not None and self.at + ticks >= private.until.ticks:
            raise RuntimeError("a batch would cross an unmodelled ISL change")
        self.current = dict(
            meta,
            rows=rows,
            ids=[r.request_id for r in step.schedule.requests],
            at=self.at,
            duration=ticks,
            local_ps=local,
            remote_ps=remote,
            wire_hit=hit,
            ring=ring,
            flow=flow,
            schedule=t - self.t,
            input=b - t,
            link=end - b,
            wire=clock() - end,
            kv_events=len(step.kv_cache_events),
            decision=self.scheduler.decision,
            grant=self.limit.ticks if self.limit is not None else None,
            step_id=step.schedule.step_id,
            top=self.worker._kv_bytes,
        )
        work = self.measure(step).energy if self.measure else None
        return TimedPlan({}, (), {}, {"whole_cell": True, "duration": Time.from_ticks(ticks)}, energy=work)

    def finish(self, step, end):
        feedback = clock()
        result = self.raw_finish(step, end)
        stopped = clock()
        if self.first_completion is None:
            self.first_completion = stopped
        self.current.update(
            dag=feedback - self.issued,
            finish=stopped - feedback,
            done=end.ticks,
            entry=self.t,
            elapsed=stopped - self.t,
        )
        if self.current["duration"] != end.ticks - self.at:
            raise RuntimeError("scheduler clock and batch price disagree")
        self.last_decode = (
            tuple(self.current["ids"])
            if all(p == "decode" and q == lg == 1 for p, q, h, d, lg in self.current["rows"])
            else None
        )
        self.i += 1
        self.record(self.current)
        self.last_completion = stopped
        self.completed += len(step.finished_request_ids)
        if self.completed == self.cfg["requests"]:
            self.save_totals(stopped)
        return result

    def save_totals(self, stopped):
        if self.first_completion is not None:
            path = Path(self.cfg["prefix"] + ".totals")
            path.write_text(
                json.dumps(
                    {
                        "steps": self.i,
                        "after_first_s": stopped - self.first_completion,
                        "price_digest": self.digest.hexdigest() if self.digest else None,
                        "totals": self.totals,
                        "counts": self.counts,
                        "decode": self.scheduler.stats,
                        "residency": self.observer.stats if self.observer else None,
                    },
                    indent=1,
                )
            )

    def minimal(self, candidates, local, remote, hit, start, before_wire, quoted, ready, done):
        """Record disjoint costs and every price, without one verbose log row per step."""
        n = len(candidates)
        self.counts["runs"] += 1
        self.counts["burst"] += n
        self.counts["wire_hits"] += n - int(not hit)
        for m in candidates:
            self.digest.update(struct.pack("<QQQ", m["device_ps"], local, remote))
            self.account_backend(m)
            kind = m["kind"]
            self.counts[kind] += 1
            if m.get("local_single"):
                self.counts["local_single"] += 1
            self.totals[kind + "_inside"] += m["inside"]
        self.totals["schedule"] += before_wire - start
        self.totals["wire"] += quoted - before_wire
        self.totals["link"] += ready - quoted
        self.totals["finish"] += done - ready
        self.totals["elapsed"] += done - start
        self.i += n

    def account_backend(self, m):
        # Count committed steps only. Do not charge speculative quotes twice.
        if m["kind"].startswith("shape"):
            path = m["kind"]
        elif m.get("chunk"):
            path = "chunk_" + m["kind"]
        elif m.get("local_single"):
            path = "decode_local"
        else:
            path = "decode_" + (m.get("attn_path") or m["kind"])
        self.counts["path_" + path] += 1
        self.totals["path_" + path] += m["inside"]
        if path in ("decode_formula", "decode_native", "decode_table"):
            if m.get("moe_path"):
                self.counts["moe_" + m["moe_path"]] += 1
            self.totals["decode_routing"] += m.get("route", 0)
            self.totals["decode_attention"] += m.get("attn", 0)
            self.totals["decode_moe"] += m.get("moe", 0)
        if path.startswith("shape") or path.startswith("chunk"):
            self.counts["pm_width_" + str(len(m["rows"]))] += 1

    def record(self, m):
        self.account_backend(m)
        if self.out is not None:
            print(json.dumps(m), file=self.out)
        elif self.digest:
            self.digest.update(struct.pack("<QQQ", m["device_ps"], m["local_ps"], m["remote_ps"]))
        if m.get("transferred"):
            self.counts["transferred"] += 1
        self.counts[m["decision"]] += 1
        self.counts[m["kind"]] += 1
        if m.get("local_single"):
            self.counts["local_single"] += 1
        self.counts["wire_hits"] += int(m["wire_hit"])
        self.counts["runs"] += int(m.get("position") == 0)
        if m["kind"] in ("shape", "shape_cold"):
            for field in ("shape_build", "bind", "kernels", "moe", "inside"):
                self.totals["pm_" + field] += m[field]
        self.totals["build_inside" if m["kind"] in ("build", "shape_fallback") else "update_inside"] += m["inside"]
        for k in ("elapsed", "wire", "link", "schedule", "finish", "dag"):
            self.totals[k] += m[k]

    def close(self):
        try:
            self.raw_close()
        finally:
            self.release()

    def release(self):
        if self.released:
            return
        self.released = True
        if self.cfg["requests"] is None:
            self.save_totals(self.last_completion)
        if self.out is not None:
            self.out.close()
        self.wire.out.close()
        if self.owned:
            self.client.close()
        if self.observer:
            Path(self.cfg["prefix"] + ".kv").write_text(json.dumps(self.observer.stats))


def install(worker, path):
    start = clock()
    cfg = json.loads(Path(path).read_text())
    if (
        not worker.sysprism
        or (cfg["pp"] > 1 and not hasattr(worker.transport, "private"))
        or getattr(worker.backend, "batch_reuse", None)
        or getattr(worker.backend, "decode_rows", None)
    ):
        raise ValueError("SysPrism replay requires private Fast mode, no whole-batch reuse/table")
    if cfg.get("cells", 1) > 1:
        if _POOL.get() is None:
            raise RuntimeError("need inline private Cell workers")
        cfg["prefix"] += "." + worker.cell_id
    if cfg.get("shares") is None:
        cfg["requests"] = None  # Live placement is unknown until the scheduler dispatches.
    elif cfg.get("cells", 1) > 1:
        cfg["requests"] = cfg["shares"].get(worker.cell_id, 0)
    ctrl = worker.backend.control
    scheduler = ctrl.scheduler
    cfg["block_size"] = scheduler.cache_config.block_size
    cfg["block_count"] = scheduler.kv_cache_manager.block_pool.num_gpu_blocks
    item = worker.kernel_replay = Replay(worker, cfg)
    item.info.update(
        worker_start=start,
        worker_ready=clock(),
        stream=worker._on_output is not None,
        group=worker.group_outputs,
        storage=worker.storage_enabled,
        geometry=getattr(
            ctrl, "_kv_group_geometry", [[cfg["block_size"], getattr(ctrl, "bytes_per_page", None)]]
        ),
        control=type(ctrl).__name__,
        native_size=cfg["block_size"],
        native_blocks=worker.backend.control.scheduler.kv_cache_manager.block_pool.num_gpu_blocks,
    )
    Path(cfg["prefix"] + ".worker").write_text(json.dumps(item.info))
