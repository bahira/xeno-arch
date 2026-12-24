"""Tests for tools/build_agentic_code_dataset.py (100% stdlib + pytest)."""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "tools" / "build_agentic_code_dataset.py"

FORBIDDEN_SECRET_RE = re.compile(
    r"(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{20,}|"
    r"AKIA[0-9A-Z]{16}|hf_[A-Za-z0-9]{20,}|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----)",
)


def _run_gen(out_path: Path, n_samples: int = 120, seed: int = 42, mine_repo: Path | None = None) -> dict:
    cmd = [
        sys.executable, str(SCRIPT),
        "--out-jsonl", str(out_path),
        "--n-samples", str(n_samples),
        "--seed", str(seed),
    ]
    if mine_repo is not None:
        cmd.extend(["--mine-repo", str(mine_repo)])
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def test_deterministic_and_valid_schema(tmp_path: Path) -> None:
    out1 = tmp_path / "run1.jsonl"
    out2 = tmp_path / "run2.jsonl"
    s1 = _run_gen(out1, n_samples=120, seed=42, mine_repo=ROOT)
    s2 = _run_gen(out2, n_samples=120, seed=42, mine_repo=ROOT)

    assert out1.read_text(encoding="utf-8") == out2.read_text(encoding="utf-8")
    assert s1["n_docs"] == 120
    assert s1["tool_calls_valid_json"] > 0
    assert s1["python_blocks_ast_valid"] > 0
    assert s1["categories"] == s2["categories"]
    assert set(s1["categories"].keys()) >= {
        "agentic_debug_patch",
        "code_synth_tests",
        "tool_call_negative_control",
    }

    rows = [json.loads(ln) for ln in out1.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 120

    total_calls = 0
    total_py = 0
    for rec in rows:
        text = rec["text"]
        assert "<|system|>" in text and "<|user|>" in text and "<|assistant|>" in text
        assert not FORBIDDEN_SECRET_RE.search(text)
        for m in re.finditer(r"<\|tool_call\|>(.*?)<\|/tool_call\|>", text, flags=re.DOTALL):
            obj = json.loads(m.group(1))
            assert isinstance(obj, dict)
            assert isinstance(obj.get("name"), str) and obj["name"]
            assert isinstance(obj.get("args"), dict)
            total_calls += 1
        for m in re.finditer(r"```python\n(.*?)```", text, flags=re.DOTALL):
            ast.parse(m.group(1))
            total_py += 1

    assert total_calls == s1["tool_calls_valid_json"]
    assert total_py == s1["python_blocks_ast_valid"]


def test_all_repo_mined_snippets_clean() -> None:
    import importlib.util
    import random

    spec = importlib.util.spec_from_file_location("build_agentic_code_dataset", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    snippets = mod.collect_repo_snippets(ROOT)
    assert len(snippets) > 0
    rng = random.Random(0)
    for sn in snippets:
        assert sn["rel"] not in {"tools/build_agentic_code_dataset.py", "tests/test_agentic_dataset.py"}
        assert "<|" not in sn["chunk"] and "|>" not in sn["chunk"]
        text = mod.gen_repo_mined(rng, [sn])
        assert mod.verify_tool_calls(text) == 1
        mod.verify_python_blocks(text)
        m = re.search(r"<\|tool_result\|>(.*?)<\|/tool_result\|>", text, flags=re.DOTALL)
        assert m is not None
        assert "<|" not in m.group(1) and "|>" not in m.group(1)
