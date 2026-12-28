"""Share only the immutable vLLM source manifest across local lane constructors."""

import os
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch


@contextmanager
def audit_startup(enabled):
    stats = {}
    if enabled:
        from src.serving.backend import vllm_scheduler_process as source

        package = (Path(os.environ["ORBITServe_VLLM030_SOURCE"]) / "vllm").resolve()
        original = source._package_python_manifest
        before = original(package)
        if before[1] != source._VLLM030_ALLOCATOR_PACKAGE_MANIFEST_SHA256:
            raise RuntimeError("unexpected vLLM Python manifest")
        stats.update(files=before[0], sha=before[1], requests=0)

        def one(root):
            if Path(root).resolve() != package:
                return original(root)
            stats["requests"] += 1
            return before

        with patch.object(source, "_package_python_manifest", one):
            yield stats
        if stats["requests"] == 0 or original(package) != before:
            raise RuntimeError(
                "startup did not use the audited package or package changed"
            )
        stats["verified_after_init"] = True
    else:
        yield stats
