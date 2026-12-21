"""XBT1 + Lazarus Self-Healing Weight Fabric.

Packs model float32 weights into lossless BF16 XBT1 tiles (LUT16 exponent plane +
sign/mantissa + rare exceptions + CRC32C) using native/libxeno_arch.so, injects real
4-byte burst memory corruptions, and recovers exact original bytes (memcmp == 0) via
real xeno_crc32c_heal_4bytes from bahira/xeno-osfs.
"""
from __future__ import annotations

import ctypes
from typing import Dict, Tuple

import numpy as np

from .ecosystem import load_native_lib


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 -> BF16 uint16 bit pattern."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    u32_r = u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return (u32_r >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32(bf16: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(bf16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def pack_params_xbt1(params: Dict[str, np.ndarray]) -> Tuple[Dict[str, bytes], Dict[str, int], Dict[str, Tuple[int, ...]]]:
    """Pack every tensor in params into an XBT1 lossless BF16 tile + CRC32C."""
    lib = load_native_lib()
    tiles: Dict[str, bytes] = {}
    tile_crcs: Dict[str, int] = {}
    shapes: Dict[str, Tuple[int, ...]] = {}

    for name, arr in params.items():
        shapes[name] = arr.shape
        bf16 = np.ascontiguousarray(f32_to_bf16_u16(arr.reshape(-1)))
        n = bf16.size
        cap = 64 + n * 2 + n * 5
        buf = np.empty(cap, dtype=np.uint8)
        written = lib.xeno_xbt1_pack_bf16(
            bf16.ctypes.data,
            n,
            buf.ctypes.data,
            cap,
        )
        if written == 0:
            raise RuntimeError(f"XBT1 pack failed for {name}")
        raw_tile = bytes(buf[:written])
        tiles[name] = raw_tile
        tile_crcs[name] = int(lib.xeno_arch_crc32c(0, raw_tile, len(raw_tile)))

    return tiles, tile_crcs, shapes


def unpack_params_xbt1(
    tiles: Dict[str, bytes], shapes: Dict[str, Tuple[int, ...]]
) -> Dict[str, np.ndarray]:
    """Unpack XBT1 tiles back to float64 arrays (strict CRC32C verified)."""
    lib = load_native_lib()
    out: Dict[str, np.ndarray] = {}
    for name, raw_tile in tiles.items():
        shape = shapes[name]
        n = int(np.prod(shape))
        dst = np.empty(n, dtype=np.uint16)
        rc = lib.xeno_xbt1_unpack_bf16(raw_tile, len(raw_tile), dst.ctypes.data, n)
        if rc != 0:
            raise ValueError(f"XBT1 unpack CRC mismatch for {name}: rc={rc}")
        out[name] = bf16_u16_to_f32(dst).astype(np.float64).reshape(shape)
    return out


def compute_compression_stats(params: Dict[str, np.ndarray], tiles: Dict[str, bytes]) -> Dict[str, float]:
    raw_f32 = sum(int(a.size) * 4 for a in params.values())
    raw_bf16 = sum(int(a.size) * 2 for a in params.values())
    packed = sum(len(t) for t in tiles.values())
    return {
        "raw_fp32_bytes": raw_f32,
        "raw_bf16_bytes": raw_bf16,
        "xbt1_bytes": packed,
        "ratio_vs_bf16": packed / max(1, raw_bf16),
        "ratio_vs_fp32": packed / max(1, raw_f32),
        "savings_vs_bf16_pct": 100.0 * (1.0 - packed / max(1, raw_bf16)),
        "savings_vs_fp32_pct": 100.0 * (1.0 - packed / max(1, raw_f32)),
    }


def inject_and_heal_4b(tile: bytes, expected_crc: int, offset: int, burst_mask: bytes = b"\xFF\xA5\x5A\xDE") -> Dict[str, object]:
    """Corrupt k=len(burst_mask) <= 4 contiguous bytes inside tile, then heal via Lazarus GF(2)."""
    lib = load_native_lib()
    k = len(burst_mask)
    assert 1 <= k <= 4
    arr = bytearray(tile)
    for i, m in enumerate(burst_mask):
        arr[offset + i] ^= m
    corrupted_bytes = bytes(arr)
    corrupted_crc = int(lib.xeno_arch_crc32c(0, corrupted_bytes, len(corrupted_bytes)))

    # Heal in-place using real xeno_crc32c_heal_4bytes
    heal_buf = ctypes.create_string_buffer(corrupted_bytes, len(corrupted_bytes))
    rc = lib.xeno_lazarus_heal_weights_4b(heal_buf, len(corrupted_bytes), offset, k, expected_crc)
    healed_bytes = heal_buf.raw
    healed_crc = int(lib.xeno_arch_crc32c(0, healed_bytes, len(healed_bytes)))
    return {
        "rc": int(rc),
        "memcmp_zero": healed_bytes == tile,
        "expected_crc": f"0x{expected_crc:08x}",
        "corrupted_crc": f"0x{corrupted_crc:08x}",
        "healed_crc": f"0x{healed_crc:08x}",
        "corrupted_bytes": corrupted_bytes,
        "healed_bytes": healed_bytes,
    }
