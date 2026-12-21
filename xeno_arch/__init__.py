"""xeno-arch: Novel silicon-native AI architectures built on the XENO ecosystem."""

from .ecosystem import ECOSYSTEM_STATUS, load_native_lib, verify_ecosystem_imports

__all__ = [
    "ECOSYSTEM_STATUS",
    "load_native_lib",
    "verify_ecosystem_imports",
]
