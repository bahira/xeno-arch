"""Ecosystem bridge connecting real primitives across bahira/* sibling repos.

Imports verified modules from:
- bahira/kernel-forge      (exact rational Bernstein hulls & interval arithmetic)
- bahira/omega-inference   (certified SuperPage branch-and-bound top-k router)
- bahira/xeno-jepa         (block-SO(3) Rodrigues Lie transport & certified rollout)
- native/libxeno_arch.so   (XL kernels, Vaektor SE(3), XBT1 BF16, Lazarus GF(2) heal, AVX-512)
"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

ARCH_ROOT = Path(__file__).resolve().parent.parent
REPOS_ROOT = ARCH_ROOT.parent

_SIBLING_PATHS = [
    REPOS_ROOT / "kernel-forge",
    REPOS_ROOT / "omega-inference" / "src",
    REPOS_ROOT / "xeno-jepa",
    REPOS_ROOT / "xeno-lang",
]

for _p in _SIBLING_PATHS:
    _ps = str(_p)
    if _p.exists() and _ps not in sys.path:
        sys.path.insert(0, _ps)

# Real ecosystem imports
from kernelforge.bernstein import bernstein_coeffs, hull, shifted_power_coeffs  # noqa: E402
from kernelforge.interval import Iv, frac, gelu_iv, to_iv  # noqa: E402
from omega_inference.superpage import (  # noqa: E402
    SuperPage,
    build_superpages,
    certified_superpage_topk,
)
import importlib.util as _ilu

def _load_py_module(name: str, path: Path):
    spec = _ilu.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {path}")
    mod = _ilu.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

_jepa_rollout = _load_py_module(
    "_xeno_jepa_certified_rollout", REPOS_ROOT / "xeno-jepa" / "xeno_jepa" / "certified_rollout.py"
)
_jepa_lie = _load_py_module(
    "_xeno_jepa_lie_transport", REPOS_ROOT / "xeno-jepa" / "xeno_jepa" / "lie_transport.py"
)
certified_rollout_topk = _jepa_rollout.certified_rollout_topk
apply_block_so3 = _jepa_lie.apply_block_so3
build_block_so3 = _jepa_lie.build_block_so3
compose_so3_twists = _jepa_lie.compose_so3_twists
rodrigues_so3 = _jepa_lie.rodrigues_so3
verify_isometry = _jepa_lie.verify_isometry

ECOSYSTEM_STATUS: Dict[str, Any] = {
    "kernel_forge": True,
    "omega_inference": True,
    "xeno_jepa": True,
    "xeno_lang_xlc": (REPOS_ROOT / "xeno-lang" / "xlc.py").exists(),
    "vaektor_c": (REPOS_ROOT / "Vaektor" / "release" / "vaektor.c").exists(),
    "xeno_osfs_heal": (REPOS_ROOT / "xeno-osfs" / "core" / "xeno_crc32c_heal.h").exists(),
    "native_so": (ARCH_ROOT / "native" / "libxeno_arch.so").exists(),
    "wasm": (ARCH_ROOT / "native" / "xeno_arch.wasm").exists(),
}

_NATIVE_LIB: Optional[ctypes.CDLL] = None


def verify_ecosystem_imports() -> Dict[str, bool]:
    """Assert all real sibling repository imports are live and callable."""
    checks = {
        "bernstein_coeffs": callable(bernstein_coeffs),
        "shifted_power_coeffs": callable(shifted_power_coeffs),
        "hull": callable(hull),
        "Iv": Iv is not None,
        "frac": callable(frac),
        "SuperPage": SuperPage is not None,
        "build_superpages": callable(build_superpages),
        "certified_superpage_topk": callable(certified_superpage_topk),
        "rodrigues_so3": callable(rodrigues_so3),
        "apply_block_so3": callable(apply_block_so3),
        "verify_isometry": callable(verify_isometry),
        "certified_rollout_topk": callable(certified_rollout_topk),
    }
    for name, ok in checks.items():
        if not ok:
            raise RuntimeError(f"Ecosystem primitive missing or invalid: {name}")
    return checks


def load_native_lib(force_reload: bool = False) -> ctypes.CDLL:
    """Load native/libxeno_arch.so with full ctypes argtypes/restype bindings."""
    global _NATIVE_LIB
    if _NATIVE_LIB is not None and not force_reload:
        return _NATIVE_LIB

    so_path = Path(os.environ.get("XENO_ARCH_SO", str(ARCH_ROOT / "native" / "libxeno_arch.so")))
    if not so_path.exists():
        raise FileNotFoundError(
            f"Native library not found at {so_path}. Run build_native_and_wasm.sh first."
        )

    lib = ctypes.CDLL(str(so_path))

    # CRC32C & Lazarus GF(2) 4-byte burst heal (from bahira/xeno-osfs)
    lib.xeno_arch_crc32c.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t]
    lib.xeno_arch_crc32c.restype = ctypes.c_uint32

    lib.xeno_lazarus_heal_weights_4b.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint32,
    ]
    lib.xeno_lazarus_heal_weights_4b.restype = ctypes.c_int

    # Lossless BF16 XBT1 tile pack/unpack
    lib.xeno_xbt1_pack_bf16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.xeno_xbt1_pack_bf16.restype = ctypes.c_size_t

    lib.xeno_xbt1_unpack_bf16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.xeno_xbt1_unpack_bf16.restype = ctypes.c_int

    # Vaektor SE(3) step & primitives (from bahira/Vaektor)
    lib.xeno_vaektor_se3_exp.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.xeno_vaektor_se3_exp.restype = ctypes.c_int

    lib.xeno_vaektor_se3_log.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.xeno_vaektor_se3_log.restype = ctypes.c_int

    lib.xeno_vaektor_se3_step.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.xeno_vaektor_se3_step.restype = ctypes.c_int

    lib.xeno_vaektor_se3_compose.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.xeno_vaektor_se3_compose.restype = ctypes.c_int

    # XL kernels (kan, ternlog, block-SO(3))
    lib.xl_kan_cubic_eval_f32.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_float,
        ctypes.c_float,
    ]
    lib.xl_kan_cubic_eval_f32.restype = None

    lib.xl_ternlog_layer_u32.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
    ]
    lib.xl_ternlog_layer_u32.restype = None

    lib.xl_block_so3_rodrigues_f32.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.xl_block_so3_rodrigues_f32.restype = None

    # AVX-512 bit-sliced ternary logic evaluator
    lib.xeno_has_avx512f.argtypes = []
    lib.xeno_has_avx512f.restype = ctypes.c_int

    lib.xeno_avx512_ternlog_eval_words.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.c_uint32,
    ]
    lib.xeno_avx512_ternlog_eval_words.restype = None

    ECOSYSTEM_STATUS["native_so"] = True
    _NATIVE_LIB = lib
    return lib


__all__ = [
    "ARCH_ROOT",
    "REPOS_ROOT",
    "ECOSYSTEM_STATUS",
    "verify_ecosystem_imports",
    "load_native_lib",
    "bernstein_coeffs",
    "shifted_power_coeffs",
    "hull",
    "Iv",
    "frac",
    "gelu_iv",
    "to_iv",
    "SuperPage",
    "build_superpages",
    "certified_superpage_topk",
    "certified_rollout_topk",
    "rodrigues_so3",
    "build_block_so3",
    "apply_block_so3",
    "compose_so3_twists",
    "verify_isometry",
]
