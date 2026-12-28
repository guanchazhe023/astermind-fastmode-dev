"""Case-local metadata handoff never shares a scheduler or an earlier case."""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase, skipUnless
from unittest.mock import patch

from astermind.common.bootstrap import activate
ROOT = activate()
from src.serving.backend import case_model_info as info


class FastStartupTests(TestCase):
    def test_fast_session_requests_hybrid_coordinates_only_for_hybrid_budget(self):
        from dataclasses import replace
        from astermind.engine.compute import factory
        from tests.unit.runtime.test_fast_programs import configuration
        from src.serving.backend import vllm_scheduler_process

        for hybrid in (False, True):
            cfg = replace(configuration("kimi-k3" if hybrid else "qwen3-8b", tp=1, pp=2),
                          compute_mode="fast_mode", enable_prefix_caching=True,
                          kv_block_size_tokens=40960 if hybrid else 16)
            requested = None if hybrid else factory.VLLMSchedulerConfig(
                model="dense", pipeline_parallel_size=2, scheduler_version="0.30.0")
            with self.subTest(hybrid=hybrid), patch.dict(os.environ, {
                    "ORBITServe_VLLM030_PYTHON": sys.executable, "ORBITServe_VLLM030_SOURCE": str(ROOT)
            }), patch.object(factory, "vllm030_byte_budget",
                             return_value=((1024, 1024), 90, (1, 1), ("BLHNC",), hybrid)), \
                    patch.object(vllm_scheduler_process, "VLLM030SchedulerProcess") as worker, \
                    patch.object(factory, "VLLMBackend") as backend:
                factory._fast_vllm030_with_byte_budget(cfg, "main", None, None, requested)
                self.assertIs(worker.call_args.kwargs["session_storage"], True)
                self.assertIs(worker.call_args.kwargs["export_k3_session_state"], hybrid)
                self.assertFalse(worker.call_args.args[0].enable_prefix_caching)
                self.assertIs(backend.call_args.args[1], worker.return_value)

    def test_hardware_yaml_parsed_once_per_case_but_instances_are_private(self):
        import yaml
        from src.kernel.hardware_spec import HWSpec
        path=ROOT/"configs/hardware/nvidia_h200.yaml"
        first, second = NS(hardware=info.HardwareInputs()), NS(hardware=info.HardwareInputs())
        with patch.object(yaml, "safe_load", wraps=yaml.safe_load) as parse:
            with ThreadPoolExecutor(max_workers=6) as pool:
                configs=list(pool.map(first.hardware.load, [path]*12))
            self.assertEqual(parse.call_count,1)
            self.assertIsNot(configs[0],second.hardware.load(path))
            self.assertEqual(parse.call_count,2)
        a,b=HWSpec(configs[0]),HWSpec(configs[1])
        self.assertEqual(a._source_config,HWSpec(path)._source_config)
        self.assertIsNot(a.resources,b.resources)
        a._source_config["features"]["kernel_memory_model"]="test-only"
        self.assertEqual(b._source_config,configs[0])
        self.assertNotEqual(a._source_config,b._source_config)

    def test_changed_hardware_same_path(self):
        inputs=info.HardwareInputs()
        with TemporaryDirectory() as folder:
            p=Path(folder)/"device.yaml"
            p.write_text("size: 1")
            self.assertEqual(inputs.load(p),{"size":1})
            p.write_text("size: 2")
            self.assertEqual(inputs.load(p),{"size":2})

    @skipUnless(sys.platform=="linux","Linux file change monitor")
    def test_watch_invalidates_all_readers_on_write_or_replace(self):
        from src.serving.backend.case_release import watch_release
        for operation in ("write","replace","create"):
            with self.subTest(operation=operation), TemporaryDirectory() as folder:
                root=Path(folder)
                (root/"pkg").mkdir()
                src=root/"pkg"/"code.py"
                src.write_text("old")
                alt=root/"new.py"
                alt.write_text("new")
                watch=watch_release(root)
                self.assertIsNotNone(watch)
                try:
                    watch.check(root)
                    with self.assertRaises(RuntimeError):
                        watch.check(root/"pkg")
                    if operation=="write":
                        src.write_text("new")
                        src.write_text("old")
                    elif operation=="replace":
                        alt.replace(src)
                    else:
                        (root/"pkg"/"other.py").touch()
                    for _ in range(2):
                        with self.assertRaisesRegex(RuntimeError,"source changed"):
                            watch.check(root)
                finally:
                    watch.close()

    @skipUnless(sys.platform=="linux","Linux file change monitor")
    def test_unwatchable_release_retains_full_validation(self):
        from src.serving.backend import case_release, vllm_scheduler_process as sdk
        with TemporaryDirectory() as folder:
            root=Path(folder)
            (root/"alias").symlink_to(root)
            self.assertIsNone(case_release.watch_release(root))
            with patch.object(sdk,"_PACKAGED_RELEASE",True), patch.object(sdk,"_case_release",None):
                sdk.begin_case_release(root)
                self.assertIsNone(sdk._case_release)
                with patch.object(sdk,"vllm030_source_identity"),patch.object(
                    sdk,"_package_python_manifest",return_value=(1,"bad")):
                    with self.assertRaisesRegex(RuntimeError,"pinned source"):
                        sdk.vllm030_allocator_source_identity(root)

    @skipUnless(sys.platform=="linux","Linux file change monitor")
    def test_confirm_revalidates_and_discards_guard_after_failure(self):
        from src.serving.backend import vllm_scheduler_process as sdk
        with TemporaryDirectory() as folder, patch.object(sdk,"_PACKAGED_RELEASE",True), \
                patch.object(sdk,"_case_release",None), patch.object(sdk,"vllm030_source_identity") as verify:
            root=Path(folder)
            sdk.begin_case_release(root)
            self.assertIsNotNone(sdk._case_release)
            verify.side_effect=RuntimeError("mismatch")
            with self.assertRaisesRegex(RuntimeError,"mismatch"):
                sdk.confirm_case_release(root)
            self.assertEqual(verify.call_count,2)
            self.assertIsNone(sdk._case_release)

    @skipUnless(sys.platform == "linux", "Linux release monitoring")
    def test_linked_extension_and_target_changes_invalidate_verification(self):
        from src.serving.backend.case_release import watch_release
        for change in ("retarget", "write", "replace"):
            with TemporaryDirectory() as temp, self.subTest(change=change):
                root = Path(temp) / "package"
                root.mkdir()
                so = Path(temp) / "library"
                other = Path(temp) / "other"
                so.write_bytes(b"a")
                other.write_bytes(b"b")
                link = root / "compiled.so"
                link.symlink_to(so)
                self.assertIsNone(watch_release(root))
                watch = watch_release(root, linked_files=True)
                self.assertIsNotNone(watch)
                try:
                    watch.check(root)
                    if change == "write":
                        so.write_bytes(b"c")
                    elif change == "retarget":
                        link.unlink()
                        link.symlink_to(other)
                    else:
                        other.replace(so)
                    with self.assertRaisesRegex(RuntimeError, "source changed"):
                        watch.check(root)
                finally:
                    watch.close()

    def test_source_verification_cache_requires_an_unchanged_watched_tree(self):
        from astermind.engine.compute.inline_cells import InlineRuntime
        from src.serving.backend import vllm_scheduler_process as sdk
        with TemporaryDirectory() as folder:
            path = Path(folder)
            src = path / "model.py"
            src.write_text("a")
            runtime = InlineRuntime()
            self.addCleanup(runtime.close)
            token = sdk.inline_runtime.set(runtime)
            try:
                first = sdk._package_python_manifest(path)
                if path in runtime.manifests:
                    self.assertIs(first, sdk._package_python_manifest(path))
                    src.write_text("b")
                    with self.assertRaisesRegex(RuntimeError, "source changed"):
                        sdk._package_python_manifest(path)
                else:
                    src.write_text("b")
                    self.assertNotEqual(first, sdk._package_python_manifest(path))
            finally:
                sdk.inline_runtime.reset(token)

    def test_compressed_trace_matches_native_rows_across_chunks(self):
        from astermind.engine.comm.event_runtime import TickTrace
        from astermind.engine.compute.offline.summary import _PackedTickTrace
        loop = NS(now_s=NS(ticks=0))
        plain, packed = TickTrace(loop), _PackedTickTrace(loop)
        for i in range(2050):
            loop.now_s.ticks = 12345678901234567890 + i
            row = dict(kind="service", id=i, resources=["a","b"], rate=1.25)
            plain.append(row)
            packed.append(row)
        self.assertEqual(len(packed.chunks),2)
        self.assertEqual(list(packed),list(plain))
        self.assertEqual(packed[-1],plain[-1])

