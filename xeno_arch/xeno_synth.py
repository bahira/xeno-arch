"""XENO-SYNTH: Unified Neuro-Symbolic Certified World-Model.

Integrates every core primitive of the XENO ecosystem under one Adaptive Cognitive Router:
  - Symbolic / Boolean induction -> TERNLOG-NET (AVX-512 VPTERNLOGD, 512 lanes/instr)
  - Continuous / Group dynamics  -> LIE-KAN-SSM (block-SO(3) Rodrigues + Bernstein KAN)
  - Episodic long-context recall -> OMEGA-ATTN (0-drift XP v4 SuperPage interval pruning)
  - System-2 multi-step planning -> OMEGA-ROLLOUT (0-false-prune branch-and-bound)
  - Memory & fault resilience    -> XBT1 BF16 lossless tiles + Lazarus GF(2) 4-byte heal
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from .lie_kan_ssm import CubicKAN1D, LieKanSSM
from .omega_attn import OmegaAttentionStore, plan_with_certified_rollout
from .resilience import compute_compression_stats, inject_and_heal_4b, pack_params_xbt1, unpack_params_xbt1
from .ternlog_net import TernlogNet, TernlogParitySSM


class XenoSynth:
    """Unified neuro-symbolic architecture routing each query to its certified specialist."""

    def __init__(
        self,
        lie_ssm: LieKanSSM,
        kan_cert: CubicKAN1D,
        ternlog_net: TernlogNet,
        parity_ssm: TernlogParitySSM,
    ):
        self.lie_ssm = lie_ssm
        self.kan_cert = kan_cert
        self.ternlog_net = ternlog_net
        self.parity_ssm = parity_ssm
        self.route_log: List[Dict[str, object]] = []

    def param_count(self) -> int:
        return (
            self.lie_ssm.param_count()
            + self.kan_cert.param_count()
            + self.ternlog_net.param_count()
            + 8
        )

    def predict_group(self, tokens: np.ndarray) -> np.ndarray:
        self.route_log.append({"route": "LIE-KAN-SSM", "n": int(len(tokens))})
        return self.lie_ssm.predict_batch(tokens)

    def predict_parity(self, seqs: np.ndarray) -> np.ndarray:
        self.route_log.append({"route": "TERNLOG-SSM", "n": int(len(seqs))})
        return self.parity_ssm.predict_batch(seqs)

    def predict_logic(self, x_bits: np.ndarray) -> np.ndarray:
        self.route_log.append({"route": "TERNLOG-NET", "n": int(len(x_bits))})
        return self.ternlog_net.forward_hard(x_bits)

    def retrieve_memory(self, store: OmegaAttentionStore, query: np.ndarray, k: int = 1):
        self.route_log.append({"route": "OMEGA-ATTN", "n_keys": store.n_keys})
        return store.certified_topk(query, k=k)

    def plan_actions(self, rewards: np.ndarray, lo: np.ndarray, hi: np.ndarray, k: int = 1):
        self.route_log.append({"route": "OMEGA-ROLLOUT", "n_cands": int(rewards.shape[0])})
        return plan_with_certified_rollout(rewards, lo, hi, k=k)

    def certify_ood(self, x: np.ndarray) -> np.ndarray:
        self.route_log.append({"route": "BERNSTEIN-KAN", "n": int(len(x))})
        return self.kan_cert.ood_uncertainty_score(x)

    def pack_and_verify_resilience(self) -> Dict[str, object]:
        all_params = {
            f"lie_{k}": v for k, v in self.lie_ssm.params.items()
        }
        all_params.update({f"kan_{k}": v for k, v in self.kan_cert.params.items()})
        tiles, crcs, shapes = pack_params_xbt1(all_params)
        stats = compute_compression_stats(all_params, tiles)

        # Heal a 4-byte burst inside the largest tile
        biggest = max(tiles.keys(), key=lambda k: len(tiles[k]))
        off = min(20, max(0, len(tiles[biggest]) - 4))
        heal_res = inject_and_heal_4b(tiles[biggest], crcs[biggest], off)
        tiles_healed = dict(tiles)
        tiles_healed[biggest] = heal_res["healed_bytes"]
        restored = unpack_params_xbt1(tiles_healed, shapes)
        # Verify exact equality with original unpacked BF16
        restored_clean = unpack_params_xbt1(tiles, shapes)
        exact_match = all(np.array_equal(restored[k], restored_clean[k]) for k in restored)
        return {
            "compression": stats,
            "lazarus_memcmp_zero": bool(heal_res["memcmp_zero"]),
            "lazarus_weights_exact": exact_match,
            "lazarus_rc": heal_res["rc"],
        }
