"""Backend bridge to HBFrame's scheduler-only SGLang worker."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

from astermind.engine.compute.sysprism.src.serving.backend.sglang import SGLangBackend
from astermind.engine.compute.sysprism.src.serving.schedule.schedule_step import BackendStep, ScheduleStep, ScheduledRequest


class HBFrameSGLangBackend(SGLangBackend):
    def __init__(self, config, *, worker_python, worker_path, worker_config):
        super().__init__(config, _HBFrameControlPlane(config, worker_python, worker_path, worker_config))

    @property
    def runtime_info(self):
        return self._control_plane.runtime_info

    def complete_step(self, step: BackendStep, virtual_time_s: float) -> float:
        self._control_plane.complete_step(step, virtual_time_s)
        # The opt-in scheduler has no calibrated Host update service time.
        return 0.0

    def hbframe_update_state(self, state):
        self._control_plane.update_state(state)

    def hbframe_complete_transfer(self, uid):
        self._control_plane.complete_transfer(uid)

    def take_hbframe_schedule(self):
        return self._control_plane.take_schedule()

    def take_hbframe_completion(self):
        return self._control_plane.take_completion()

    def hbframe_request_id(self, request_id: str) -> int:
        return self._control_plane.request_ids[request_id]


class _HBFrameControlPlane:
    def __init__(self, config, worker_python, worker_path, worker_config):
        if config.is_prefill_only or config.is_decode_only or config.scheduler_pipeline_depth != 1:
            raise ValueError("HBFrame SGLang requires colocated serving with one in-flight batch")
        if (worker_config["block_size"] != config.kv_block_size_tokens
                or worker_config["max_seqs"] != config.max_requests
                or worker_config["max_batched_tokens"] != config.max_batched_tokens):
            raise ValueError("HBFrame SGLang limits must match the backend configuration")

        self.config = config
        self.block_count = worker_config["num_blocks"]
        self.vocab_size = worker_config["model"]["vocab_size"]
        self.max_seq_len = worker_config["model"]["max_seq_len"]
        self.request_ids: dict[str, int] = {}
        self._requests = {}
        self._output_offsets = {}
        self._started = set()
        self._preempted = set()
        self._pending_preemption_ids = {}
        self._computed_frontiers = {}
        self._background = set()
        self._tiered = worker_config["tiers"] is not None
        self._state_initialized = not self._tiered
        self._schedule = self._completion = self._pending = None

        worker_config = {**worker_config,
            "source": str(Path(worker_config["source"]).resolve(strict=True)),
            "midlayer_bridge": True}
        worker_python = Path(worker_python).absolute()
        worker_path = Path(worker_path).resolve(strict=True)
        self._process = subprocess.Popen(
            [str(worker_python), "-I", "-u", str(worker_path)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            encoding="utf-8", env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        try:
            self.runtime_info = self._rpc("initialize", config=worker_config)
            if ("midlayer_bridge" not in self.runtime_info
                    or self.runtime_info["midlayer_bridge"] != 1
                    or self.runtime_info["sglang_version"] != "0.5.23"
                    or self.runtime_info["cuda_initialized"]):
                raise ValueError("HBFrame worker did not confirm the pinned CPU SGLang bridge")
        except BaseException:
            self.close()
            raise

    def _rpc(self, command, **fields):
        process = self._process
        if process.poll() is not None:
            raise RuntimeError(f"HBFrame SGLang worker exited with status {process.returncode}")
        process.stdin.write(json.dumps({"command": command, **fields}) + "\n")
        process.stdin.flush()
        line = process.stdout.readline()
        if not line:
            raise RuntimeError(f"HBFrame SGLang worker closed its RPC stream during {command}")
        reply = json.loads(line)
        if reply["ok"] is not True:
            raise RuntimeError(f"HBFrame SGLang {command} failed: {reply['error']}")
        return reply["result"]

    def update_state(self, state):
        if self._tiered:
            self._rpc("update_tier_state", state=state)
            self._state_initialized = True

    def complete_transfer(self, uid):
        if uid not in self._background:
            raise ValueError(f"HBFrame SGLang transfer was not pending: {uid}")
        self._rpc("complete_transfer", transfer_uid=uid)
        self._background.remove(uid)

    def take_schedule(self):
        result, self._schedule = self._schedule, None
        return result

    def take_completion(self):
        result, self._completion = self._completion, None
        return result

    def add_request(self, request):
        if request.request_id in self.request_ids:
            raise ValueError(f"duplicate SGLang request ID {request.request_id!r}")
        request.validate_token_identity(self.vocab_size, require_complete=False)
        if request.input_tokens + request.output_tokens > self.max_seq_len:
            raise ValueError(f"SGLang request {request.request_id!r} exceeds model context")
        worker_id = len(self.request_ids)
        prompt_ids = request.prompt_token_ids
        if prompt_ids is None:
            prompt_ids = (1,) * request.input_tokens
        cache_salt = (f"midlayer-incomplete-transcript:{worker_id}"
            if request.output_token_ids is None else None)
        row = {"id": worker_id, "prompt_token_ids": prompt_ids,
            "output_tokens": request.output_tokens, "cache_salt": cache_salt}
        if request.output_token_ids is not None:
            row["output_token_ids"] = request.output_token_ids
        self._rpc("add_requests", requests=[row])
        self.request_ids[request.request_id] = worker_id
        self._requests[worker_id] = request
        self._output_offsets[worker_id] = 0
        self._computed_frontiers[worker_id] = (0, 0)

    def has_work(self):
        return bool(self._requests or self._background)

    def plan_step(self, virtual_time_s):
        if self._pending is not None:
            raise RuntimeError("complete the pending SGLang batch before scheduling")
        if self._schedule is not None or self._completion is not None:
            raise RuntimeError("consume the preceding HBFrame SGLang receipts before scheduling")
        if not self.has_work():
            return None
        if not self._state_initialized:
            raise RuntimeError("initialize the HBFrame logical pool state before scheduling SGLang")

        result = self._rpc("schedule", now_ns=round(virtual_time_s * 1_000_000_000))
        if not self._tiered:
            for row in result["requests"]:
                row["execution_pool"] = "L1"
        self._schedule = {**result, "request_id_map": dict(self.request_ids)}
        self._background.update(transfer["transfer_uid"] for transfer in result["background_transfers"])
        for worker_id in result["preempted_request_ids"]:
            self._preempted.add(worker_id)
            self._pending_preemption_ids[worker_id] = self._requests[worker_id].request_id
        if not result["batch_pending"]:
            return None

        scheduled = []
        generated = {}
        finished = []
        embedding_ids = []
        explicit_embeddings = True
        for row in result["requests"]:
            count = row["scheduled_tokens"]
            if not count:
                continue
            worker_id = row["id"]
            request = self._requests[worker_id]
            request_id = request.request_id
            computed = row["num_computed_tokens"]
            end = computed + count
            previous_end, high_watermark = self._computed_frontiers[worker_id]
            # The pinned worker reports tier suspensions explicitly. A native
            # SGLang retraction also reveals itself when its token frontier
            # retreats. Subsequent replay chunks may still overlap old work.
            resumed = worker_id in self._preempted or computed < previous_end
            recomputed = max(0, min(end, high_watermark) - computed)
            self._computed_frontiers[worker_id] = (end, max(end, high_watermark))
            prefix_hit = row["prefix_cache_hit"] if worker_id not in self._started else 0
            self._started.add(worker_id)
            is_prefill = row["is_prefill"]
            scheduled.append(ScheduledRequest(
                request_id=request_id, phase="prefill" if is_prefill else "decode",
                input_tokens=count if is_prefill else 0, output_tokens=0 if is_prefill else count,
                computed_tokens=computed, recomputed_tokens=recomputed, resumed_from_preemption=resumed,
                content_prefix_hit_tokens=prefix_hit, raw_model_output_tokens=row["generated_tokens"],
                kv_block_ids=(tuple(row["raw_block_ids"]),),
                kv_block_size_tokens=self.config.kv_block_size_tokens, kv_block_count=self.block_count))
            generated[request_id] = row["generated_tokens"]
            if row["finishes"]:
                finished.append(request_id)
            self._preempted.discard(worker_id)
            # A suspension and resume separated only by an empty scheduling
            # decision are on the resume row. No compute step intervened.
            if worker_id in self._pending_preemption_ids:
                del self._pending_preemption_ids[worker_id]

            prompt_end = min(end, request.input_tokens)
            if computed < prompt_end:
                if request.prompt_token_ids is None:
                    explicit_embeddings = False
                    embedding_ids.extend([1] * (prompt_end - computed))
                else:
                    embedding_ids.extend(request.prompt_token_ids[computed:prompt_end])
            if end > request.input_tokens:
                start = max(0, computed - request.input_tokens)
                stop = end - request.input_tokens
                if stop > self._output_offsets[worker_id]:
                    raise RuntimeError("SGLang scheduled output tokens before they were emitted")
                if request.output_token_ids is None:
                    explicit_embeddings = False
                    embedding_ids.extend([1] * (stop - start))
                else:
                    embedding_ids.extend(request.output_token_ids[start:stop])

        batch_id = result["batch_id"]
        step = BackendStep(
            schedule=ScheduleStep(f"{self.config.pool_name}:sglang:{batch_id}",
                self.config.pool_name, tuple(scheduled), finished_request_ids=tuple(finished),
                preempted_request_ids=tuple(self._pending_preemption_ids.values())),
            generated_tokens=generated, embedding_token_ids=tuple(embedding_ids),
            embedding_token_source=("sglang_explicit_request_token_ids" if explicit_embeddings
                else "sglang_declared_synthetic_fixture_token_ids"))
        self._pending_preemption_ids.clear()
        self._pending = (step, batch_id)
        return step

    def complete_step(self, step, virtual_time_s):
        if self._pending is None or self._pending[0] is not step:
            raise ValueError("completion does not match the pending HBFrame SGLang batch")
        if self._completion is not None:
            raise RuntimeError("HBFrame SGLang completion was not consumed")
        result = self._rpc("complete", batch_id=self._pending[1],
            now_ns=round(virtual_time_s * 1_000_000_000))
        expected_emitted = {str(self.request_ids[rid]): count
            for rid, count in step.generated_tokens.items()}
        expected_finished = [self.request_ids[rid] for rid in step.finished_request_ids]
        if result["emitted_tokens"] != expected_emitted or result["finished_request_ids"] != expected_finished:
            raise RuntimeError("HBFrame SGLang completion differs from the scheduled token progress")
        emitted_ids = result["emitted_token_ids"]
        if emitted_ids.keys() != {rid for rid, count in expected_emitted.items() if count}:
            raise RuntimeError("HBFrame SGLang completion does not cover the emitted token IDs")
        for rid, token in emitted_ids.items():
            worker_id = int(rid)
            declared = self._requests[worker_id].output_token_ids
            offset = self._output_offsets[worker_id]
            if token != (1 if declared is None else declared[offset]):
                raise RuntimeError("HBFrame SGLang completion token identity differs from the workload")
            self._output_offsets[worker_id] = offset + 1
        for worker_id in expected_finished:
            del self._requests[worker_id]
            del self._output_offsets[worker_id]
            del self._computed_frontiers[worker_id]
            self._started.remove(worker_id)
        self._completion = {**result, "batch_id": self._pending[1],
            "request_id_map": dict(self.request_ids)}
        self._pending = None

    def close(self):
        process = self._process
        if process.stdin is not None:
            process.stdin.close()
        if process.stdout is not None:
            process.stdout.close()
        try:
            process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
