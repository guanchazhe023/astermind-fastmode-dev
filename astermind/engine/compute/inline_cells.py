"""One offline simulation owns its CPU-only SDK runtime until close()."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import tempfile
from threading import Lock

from src.serving.backend import vllm_scheduler_process as sdk


_owner = Lock()


def _setenv(stack, key, value):
    if key in os.environ:
        stack.callback(os.environ.__setitem__, key, os.environ[key])
    else:
        stack.callback(os.environ.pop, key, None)
    if value is not None:
        os.environ[key] = value
    else:
        os.environ.pop(key, None)


class InlineRuntime:
    def __init__(self, *, share_page_numbers=False):
        if not _owner.acquire(blocking=False):
            raise RuntimeError("only one in-process CPU simulation can be active")
        self.stack = ExitStack()
        self.stack.callback(_owner.release)
        self.page_numbers = [] if share_page_numbers else None
        self.baseline = None
        self.pd_destinations = {}
        from src.serving.backend.case_model_info import HardwareInputs
        self.hardware = HardwareInputs()
        self.tables = {}
        self.identities = {}
        self.watches = {}
        self.manifests = {}
        self.startup = ExitStack()
        self.stack.callback(self.startup.close)
        self.models = set()
        self.version = None
        self.latest_identity = None

    def create(self, create, config):
        token = sdk.inline_runtime.set(self)
        try:
            cell = create(config)
        finally:
            sdk.inline_runtime.reset(token)
        return cell

    def watch(self, root):
        # The SDK sources remain live while the independent schedulers are
        # created. Never reuse a verification if writes cannot be detected.
        if root not in self.watches:
            from src.serving.backend.case_release import watch_release
            monitor = watch_release(root, linked_files=True)
            self.watches[root] = monitor
            if monitor is not None:
                self.startup.callback(monitor.close)
        monitor = self.watches[root]
        if monitor is not None:
            monitor.check(root)
        return monitor is not None

    def finish_startup(self):
        # Verify the checkout again outside the construction context before
        # any work is admitted. No source or table cache crosses simulations.
        for source in self.identities:
            if source / "vllm" in self.manifests:
                sdk.vllm030_allocator_source_identity(source)
            else:
                sdk.vllm030_source_identity(source)
            self.watch(source / "vllm")
        self.startup.close()
        self.page_numbers = None
        self.watches.clear()
        self.identities.clear()
        self.manifests.clear()
        self.pd_destinations.clear()
        self.tables.clear()

    def environment(self, **values):
        for name, value in values.items():
            _setenv(self.stack, name, value)

    def guard(self, version):
        if self.version is not None and self.version != version:
            raise ValueError("All Cells in one interpreter must use the same vLLM version")
        if self.baseline is None:
            self.version = version
            self.baseline = sdk._install_cpu_device_guard(restore=self.stack)
        return self.baseline

    def _preload_model(self, source, directory):
        # Use the native registry's own class metadata and cache format.
        # An ordinary cold registry lookup would spawn an inspection helper.
        from vllm.model_executor.models.registry import ModelRegistry, _LazyRegisteredModel, _ModelInfo
        import importlib.util
        architectures = json.loads((Path(directory) / "config.json").read_bytes()).get("architectures")
        if not isinstance(architectures, list):
            return
        for arch in architectures:
            if arch in self.models:
                continue
            entry = ModelRegistry.models.get(arch)
            if not isinstance(entry, _LazyRegisteredModel):
                continue
            spec = importlib.util.find_spec(entry.module_name)
            if not spec or not spec.origin:
                continue
            path = Path(spec.origin).resolve()
            if not path.is_relative_to(source / "vllm"):
                continue
            info = _ModelInfo.from_model_cls(entry.load_model_cls())
            sdk._verify_no_accelerator_access(self.baseline)
            entry._save_modelinfo_to_cache(info, entry._get_modelinfo_module_hash(path))
            self.models.add(arch)
            break

    def prepare(self, startup, python, env):
        if Path(sys.executable).absolute() != python:
            raise ValueError("in_process must run with ORBITServe_VLLM030_PYTHON")
        if self.version not in (None, "0.30"):
            raise ValueError("All Cells in one interpreter must use the same vLLM version")
        if self.baseline is None:
            root = str(startup[1])
            if root not in sys.path:
                sys.path.insert(0, root)
                self.stack.callback(sys.path.remove, root)
            for key in ("CUDA_VISIBLE_DEVICES", "VLLM_TARGET_DEVICE", "VLLM_PLUGINS",
                        "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "VLLM_NO_USAGE_STATS"):
                _setenv(self.stack, key, env[key])
            cache = self.stack.enter_context(tempfile.TemporaryDirectory(prefix="astermind-sdk-"))
            _setenv(self.stack, "VLLM_CACHE_ROOT", cache)
            self.stack.callback(setattr, sys, "dont_write_bytecode", sys.dont_write_bytecode)
            sys.dont_write_bytecode = True
            sdk.vllm030_source_identity(startup[1])
            self.guard("0.30")
        with ExitStack() as settings:
            _setenv(settings, "VLLM_PP_LAYER_PARTITION", env.get("VLLM_PP_LAYER_PARTITION"))
            self._preload_model(startup[1], startup[0].model)
            backend, control, baseline = sdk._vllm030_pipe_worker(
                None, prepare=startup, guarded_baseline=self.baseline)
        if self.page_numbers is not None:
            pool = control.scheduler.kv_cache_manager.block_pool
            self._share_page_numbers(pool.blocks)
        if control.config.is_decode_only:
            self.pd_destinations[control.config.pool_name] = control
        control.runtime_info["bootstrap"] = "in-process SDK Python; guarded CpuPlatform"
        return backend, control, baseline

    def _share_page_numbers(self, blocks):
        """Intern integer IDs within this startup, never blocks or free lists.

        Native 0.30 creates a private dense list starting at zero per pool.
        Preserve the actual ID even for an unexpected layout. Reusing a Python
        integer does not couple request, queue, residency or reference state.
        """
        numbers = self.page_numbers
        for block, number in zip(blocks, numbers):
            if type(block.block_id) is int and block.block_id == number:
                block.block_id = number
        for i in range(len(numbers), len(blocks)):
            number = blocks[i].block_id
            if type(number) is not int or number != i:
                break
            numbers.append(number)

    def close(self):
        self.page_numbers = None
        self.pd_destinations.clear()
        self.tables.clear()
        self.stack.close()
