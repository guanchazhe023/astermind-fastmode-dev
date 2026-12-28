"""Per-case CPU imports with independent local schedulers."""
from unittest import TestCase
from unittest.mock import Mock, patch
from astermind.common.bootstrap import activate
activate()
from astermind.engine.compute.inline_cells import InlineRuntime
from astermind.engine.compute.latest_vllm_backend import LatestScheduler
from src.serving.backend import vllm_scheduler_process as sdk


class SchedulerStartupTests(TestCase):
    def setUp(self):
        self.runtime = InlineRuntime()
        self.addCleanup(self.runtime.close)
        token = sdk.inline_runtime.set(self.runtime)
        self.addCleanup(sdk.inline_runtime.reset, token)
        for obj, name, value in (
            (sdk, "_install_cpu_device_guard", frozenset()),
            (sdk, "_verify_no_accelerator_access", None),
            (LatestScheduler, "_identity", ("url", 1, "checked")),
        ):
            hook = patch.object(obj, name, return_value=value)
            hook.start()
            self.addCleanup(hook.stop)

    def test_one_identity_and_independent_schedulers(self):
        a, b = Mock(), Mock()
        with patch("astermind.engine.compute.native_cell_storage.StorageControlPlane", side_effect=[a, b]):
            first = LatestScheduler({}, None, storage_options={})
            second = LatestScheduler({}, None, storage_options={})
        LatestScheduler._identity.assert_called_once()
        sdk._install_cpu_device_guard.assert_called_once()
        first.plan_step(1)
        a.plan_step.assert_called_once_with(1)
        b.plan_step.assert_not_called()
        first.close()
        first.close()
        a.close.assert_called_once()
        b.close.assert_not_called()
        second.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            first.has_work()

    def test_failed_device_guard_closes_the_local_plane(self):
        with patch("astermind.engine.compute.native_cell_storage.StorageControlPlane") as ctor:
            sdk._verify_no_accelerator_access.side_effect = RuntimeError("device")
            with self.assertRaisesRegex(RuntimeError, "device"):
                LatestScheduler({}, None, storage_options={})
            ctor.return_value.close.assert_called_once()

    def test_incompatible_sdks_are_rejected_before_constructing_a_cell(self):
        self.runtime.guard("0.30")
        with self.assertRaisesRegex(ValueError, "same vLLM"):
            self.runtime.guard("0.31")
