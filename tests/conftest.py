"""Pytest configuration for xeno-arch: auto-skip only @pytest.mark.avx512 tests without AVX-512F."""
from __future__ import annotations

from pathlib import Path

import pytest


def _has_avx512f() -> bool:
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.exists():
        return False
    try:
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("flags"):
                return "avx512f" in line.split()
    except OSError:
        return False
    return False


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "avx512: requires CPU AVX-512F support (skipped cleanly when absent)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if _has_avx512f():
        return
    skip_marker = pytest.mark.skip(reason="Runner lacks AVX-512F; skipping native AVX-512 .so execution")
    for item in items:
        if "avx512" in item.keywords:
            item.add_marker(skip_marker)
