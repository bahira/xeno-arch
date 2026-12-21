"""Tests for XIB-v1 task determinism, zero train/test leakage, and statistical helpers."""
from __future__ import annotations

import numpy as np

from xib_v1.stats import bootstrap_ci, mcnemar_exact, roc_auc
from xib_v1.tasks import make_log_synth_dataset, make_parity_dataset, make_s3_dataset


def test_s3_zero_train_id_overlap():
    ds = make_s3_dataset(n_train=120, n_id=60, n_ood=32, ood_len=32)
    tr_keys = {tuple(s.tolist()) for s, _ in ds["train"]}
    id_keys = {tuple(s.tolist()) for s in ds["id_x"]}
    assert tr_keys.isdisjoint(id_keys)


def test_parity_zero_train_id_overlap():
    ds = make_parity_dataset(n_train=100, n_id=50, n_ood=32, ood_len=32)
    tr_keys = {tuple(s.tolist()) for s, _ in ds["train"]}
    id_keys = {tuple(s.tolist()) for s in ds["id_x"]}
    assert tr_keys.isdisjoint(id_keys)


def test_log_synth_strict_50_50_disjoint():
    ds = make_log_synth_dataset()
    tr = {tuple(r.tolist()) for r in ds["train_x"]}
    te = {tuple(r.tolist()) for r in ds["test_x"]}
    assert len(tr) == 32 and len(te) == 32
    assert tr.isdisjoint(te)


def test_stats_helpers():
    a = [True] * 5 + [False] * 25
    b = [True] * 5 + [True] * 25
    mc = mcnemar_exact(a, b)
    assert mc["b_wins"] == 25 and mc["a_wins"] == 0
    assert mc["p_value"] < 1e-6

    mean, lo, hi = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert lo <= mean <= hi

    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
