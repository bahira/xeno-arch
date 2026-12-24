"""xeno-arch: Novel silicon-native AI architectures built on the XENO ecosystem."""
from __future__ import annotations

try:
    from .ecosystem import ECOSYSTEM_STATUS, load_native_lib, verify_ecosystem_imports
except ImportError:
    ECOSYSTEM_STATUS = {}
    load_native_lib = None
    verify_ecosystem_imports = None

__version__ = "2.1.0"

__all__ = [
    "ECOSYSTEM_STATUS",
    "load_native_lib",
    "verify_ecosystem_imports",
    "__version__",
]
