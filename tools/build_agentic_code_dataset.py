#!/usr/bin/env python3
"""Deterministic synthetic Code + Agentic Tool-Use session dataset generator.

100% Python stdlib only. Produces clean multi-turn JSONL sessions separated by
explicit structural markers for training & evaluating XENO-Coder-Mini:
  <|system|> <|user|> <|thought|>
  <|tool_call|>{"name": ..., "args": {...}}<|/tool_call|>
  <|tool_result|>...<|/tool_result|>
  <|assistant|>

Every emitted Python fenced block is verified via ast.parse() at generation
time, and every <|tool_call|> payload is validated as strict JSON.
"""
from __future__ import annotations

import argparse
import ast
import json
import random
import re
from collections import Counter
from pathlib import Path

SECRET_RE = re.compile(
    r"(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{20,}|"
    r"AKIA[0-9A-Z]{16}|hf_[A-Za-z0-9]{20,}|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----)",
)

ASSIGN_SECRET_RE = re.compile(
    r"(?i)\b(api_key|secret|password|passwd|access_token|auth_token)\s*=\s*['\"][^'\"]{8,}['\"]"
)

ALLOWED_EXTS = {".py", ".c", ".h", ".cu", ".xl"}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "node_modules", "dist", "build"}


def redact_secrets(text: str) -> str:
    text = SECRET_RE.sub("[REDACTED_SECRET]", text)
    text = ASSIGN_SECRET_RE.sub(lambda m: f'{m.group(1)}="[REDACTED]"', text)
    return text


def fmt_call(name: str, args: dict) -> str:
    payload = json.dumps({"name": name, "args": args}, ensure_ascii=False, separators=(",", ":"))
    # Strict self-check
    parsed = json.loads(payload)
    assert parsed["name"] == name and isinstance(parsed["args"], dict)
    return f"<|tool_call|>{payload}<|/tool_call|>"


def verify_python_blocks(text: str) -> int:
    count = 0
    for m in re.finditer(r"```python\n(.*?)```", text, flags=re.DOTALL):
        ast.parse(m.group(1))
        count += 1
    return count


def verify_tool_calls(text: str) -> int:
    count = 0
    for m in re.finditer(r"<\|tool_call\|>(.*?)<\|/tool_call\|>", text, flags=re.DOTALL):
        obj = json.loads(m.group(1))
        assert isinstance(obj, dict) and "name" in obj and "args" in obj
        count += 1
    return count


# ---------- Category 1: Multi-turn agentic debugging & patch sessions ----------

DEBUG_SCENARIOS = [
    {
        "topic": "off-by-one binary search loop",
        "file": "src/search.py",
        "bug_desc": "binary_search loops forever when target is missing on 2-element arrays",
        "query": "def binary_search",
        "bad_line": "    lo, hi = 0, len(arr) - 1\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid\n        else:\n            hi = mid - 1\n    return -1",
        "fix_line": "    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = lo + (hi - lo) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1",
        "cause": "`lo = mid` fails to advance when `lo + 1 == hi` and `while lo < hi` skips the final element.",
        "test_cmd": "pytest -q tests/test_search.py",
        "fail_out": "FAILED tests/test_search.py::test_missing_two_elems - TimeoutError",
        "retry_note": "Also ensure empty input returns -1 without touching arr[0].",
        "pass_out": "6 passed in 0.04s",
    },
    {
        "topic": "CRC32C missing final xorout",
        "file": "native/crc32c.c",
        "bug_desc": "crc32c returns bitwise-inverted checksum vs Castagnoli test vector 0xe3069283",
        "query": "0x82F63B78",
        "bad_line": "    return crc;",
        "fix_line": "    return crc ^ 0xFFFFFFFFu;",
        "cause": "RFC 3720 / Castagnoli CRC32C requires final XOR with `0xFFFFFFFFu`.",
        "test_cmd": "gcc -O2 -Wall native/crc32c.c -o /tmp/t_crc && /tmp/t_crc",
        "fail_out": "FAIL: got=0x1cf96d7c expected=0xe3069283 for \"123456789\"",
        "retry_note": "Verify initial register is also 0xFFFFFFFFu.",
        "pass_out": "PASS: crc32c(\"123456789\") == 0xe3069283",
    },
    {
        "topic": "CUDA half-warp shuffle deadlock on sm_75",
        "file": "cuda/reduce_half.cu",
        "bug_desc": "kernel hangs on Tesla T4 (sm_75) Independent Thread Scheduling inside divergent branch",
        "query": "__shfl_down_sync",
        "bad_line": "    for (int off = 8; off > 0; off >>= 1)\n        val += __shfl_down_sync(0xFFFFFFFFu, val, off);",
        "fix_line": "    unsigned mask16 = ((threadIdx.x & 31) < 16) ? 0x0000FFFFu : 0xFFFF0000u;\n    for (int off = 8; off > 0; off >>= 1)\n        val += __shfl_down_sync(mask16, val, off);",
        "cause": "On Volta/Turing (`sm_75+`), using `0xFFFFFFFFu` inside a half-warp branch deadlocks waiting for lanes in the other half-warp.",
        "test_cmd": "nvcc -O3 -arch=sm_75 cuda/reduce_half.cu -o /tmp/t_red && /tmp/t_red",
        "fail_out": "CUDA error: launch timed out and was terminated",
        "retry_note": "Confirm both half-warps converge cleanly with mask16.",
        "pass_out": "PASS: half-warp reduce max_err=0.0",
    },
    {
        "topic": "KV-cache softmax numerical overflow",
        "file": "engine/attn.py",
        "bug_desc": "attention outputs NaN when dot products exceed 88.0 in FP32 or 11.0 in FP16",
        "query": "exp(",
        "bad_line": "    w = [math.exp(s) for s in scores]\n    z = sum(w)\n    return [v / z for v in w]",
        "fix_line": "    m = max(scores)\n    w = [math.exp(s - m) for s in scores]\n    z = sum(w)\n    return [v / z for v in w]",
        "cause": "Unshifted `exp(s)` overflows floating-point range; subtracting `max(scores)` is mathematically invariant and keeps exponents `<= 0`.",
        "test_cmd": "pytest -q tests/test_attn.py",
        "fail_out": "AssertionError: NaN detected in softmax output for scores=[100.0, 101.0]",
        "retry_note": "Check exact invariance on normal inputs [0.1, 0.2, 0.3].",
        "pass_out": "4 passed in 0.03s",
    },
    {
        "topic": "JSONL parser failing on blank trailing lines",
        "file": "tools/loader.py",
        "bug_desc": "read_jsonl raises JSONDecodeError on trailing newline or whitespace-only line",
        "query": "json.loads",
        "bad_line": "    return [json.loads(ln) for ln in path.read_text().splitlines()]",
        "fix_line": "    return [json.loads(ln) for ln in path.read_text(encoding='utf-8').splitlines() if ln.strip()]",
        "cause": "Empty lines are not valid JSON documents and must be filtered with `if ln.strip()`.",
        "test_cmd": "pytest -q tests/test_loader.py",
        "fail_out": "json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)",
        "retry_note": "Explicitly pass encoding='utf-8' for cross-platform safety.",
        "pass_out": "5 passed in 0.02s",
    },
    {
        "topic": "pruned rollout sentinel misclassified as optimal",
        "file": "cuda/mppi_rollout.cu",
        "bug_desc": "branch-and-bound MPPI selects a pruned partial trajectory with lower partial cost than full optimal",
        "query": "out_cost[",
        "bad_line": "    out_cost[traj_id] = cost;",
        "fix_line": "    out_cost[traj_id] = pruned ? 1.0e30f : cost;",
        "cause": "Pruned trajectories stopped early so their partial accumulated cost beats complete trajectories unless masked with `+inf`/sentinel.",
        "test_cmd": "nvcc -O3 -arch=sm_75 cuda/mppi_rollout.cu -o /tmp/t_mppi && /tmp/t_mppi",
        "fail_out": "FAIL: exact_opt=0 (selected pruned traj_id=17)",
        "retry_note": "Ensure negative-control unpruned sweep matches argmin exactly.",
        "pass_out": "PASS: exact_opt=1 pruned_pct=22.82 drift=1.01e-06",
    },
    {
        "topic": "mutable default argument leaking state across calls",
        "file": "agent/memory.py",
        "bug_desc": "record_event appends events from previous sessions into new session instances",
        "query": "def record_event",
        "bad_line": "def record_event(event, history=[]):\n    history.append(event)\n    return history",
        "fix_line": "def record_event(event, history=None):\n    if history is None:\n        history = []\n    history.append(event)\n    return history",
        "cause": "Default list `history=[]` is allocated once at function definition time and shared across all calls.",
        "test_cmd": "pytest -q tests/test_memory.py",
        "fail_out": "AssertionError: len(['a', 'b']) != 1",
        "retry_note": "Also check sibling helpers for dict/set mutable defaults.",
        "pass_out": "3 passed in 0.02s",
    },
    {
        "topic": "BF16/FP16 tamper bit-flip below 1 ULP",
        "file": "tests/test_freivalds.py",
        "bug_desc": "adding 1e-3 to a large FP16 logit rounds away to zero so tamper test passes falsely",
        "query": "tamper",
        "bad_line": "    bad[0] = bad[0] + 1e-3",
        "fix_line": "    bad.view(torch.int16)[0] ^= 1",
        "cause": "When `|x| >= 2.0` in FP16, `1e-3 < 0.5 ULP`, so addition is a no-op; XORing bit 0 guarantees an exact 1-bit flip.",
        "test_cmd": "pytest -q tests/test_freivalds.py",
        "fail_out": "AssertionError: tag_clean == tag_bad (tamper not detected)",
        "retry_note": "Works identically for FP16 and BF16 representations.",
        "pass_out": "PASS: tamper_rejected=True",
    },
]


def gen_agentic_debug(rng: random.Random) -> str:
    sc = rng.choice(DEBUG_SCENARIOS)
    req_style = rng.choice([
        f"Fix the bug in `{sc['file']}`: {sc['bug_desc']}.",
        f"Users report in `{sc['file']}` that {sc['bug_desc']}. Diagnose, patch, and verify.",
        f"CI failed for `{sc['topic']}` (`{sc['file']}`). Please locate the root cause and fix it.",
    ])
    line_no = rng.randint(18, 140)
    do_retry = rng.random() < 0.45
    parts = [
        "<|system|>You are XENO-Coder, a deterministic systems engineering agent. Verify every claim with tool output.<|user|>" + req_style,
        f"<|thought|>Search `{sc['file']}` for `{sc['query']}` and inspect the surrounding lines."
        + fmt_call("grep_search", {"path": sc["file"], "query": sc["query"]}),
        f"<|tool_result|>{sc['file']}:{line_no}: matched `{sc['query']}`<|/tool_result|>",
        f"<|thought|>Read lines {max(1, line_no - 5)}-{line_no + 15} of `{sc['file']}`."
        + fmt_call("view_file", {"path": sc["file"], "start": max(1, line_no - 5), "end": line_no + 15}),
        f"<|tool_result|>\n{sc['bad_line']}\n<|/tool_result|>",
    ]
    if do_retry:
        parts.extend([
            "<|thought|>Reproduce the failure first before editing."
            + fmt_call("run_command", {"cmd": sc["test_cmd"]}),
            f"<|tool_result|>exit=1\n{sc['fail_out']}<|/tool_result|>",
        ])
    parts.extend([
        f"<|thought|>Root cause: {sc['cause']} {sc['retry_note']} Apply minimal patch."
        + fmt_call("replace_file_content", {"path": sc["file"], "old": sc["bad_line"], "new": sc["fix_line"]}),
        f"<|tool_result|>OK: updated {sc['file']} (1 hunk)<|/tool_result|>",
        "<|thought|>Re-run verification command and inspect raw stdout."
        + fmt_call("run_command", {"cmd": sc["test_cmd"]}),
        f"<|tool_result|>exit=0\n{sc['pass_out']}<|/tool_result|>",
        f"<|assistant|>Fixed `{sc['topic']}` in `{sc['file']}`.\n- Root cause: {sc['cause']}\n- Verification: `{sc['test_cmd']}` -> `{sc['pass_out']}`.",
    ])
    return "\n".join(parts)


# ---------- Category 2: Algorithmic Python / CUDA / C++ synthesis + tests ----------

CODE_TASKS = [
    (
        "Write a Python binary search returning the index of target or -1, plus unit tests.",
        "python",
        """def binary_search(nums: list[int], target: int) -> int:
    lo, hi = 0, len(nums) - 1
    while lo <= hi:
        mid = lo + (hi - lo) // 2
        if nums[mid] == target:
            return mid
        if nums[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1

assert binary_search([], 1) == -1
assert binary_search([1, 3, 5, 7], 5) == 2
assert binary_search([1, 3, 5, 7], 4) == -1""",
        "Time `O(log n)`, space `O(1)`, safe midpoint formula without overflow.",
    ),
    (
        "Implement a Python CRC32C (Castagnoli 0x82F63B78) checksum and check the standard vector.",
        "python",
        """def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if (crc & 1) else 0)
    return crc ^ 0xFFFFFFFF

assert crc32c(b"123456789") == 0xE3069283""",
        "Exact Castagnoli polynomial `0x82F63B78` with init/xorout `0xFFFFFFFF`.",
    ),
    (
        "Implement canonical XENO-B243 5-trit-per-byte pack/unpack in Python with zero-error round-trip.",
        "python",
        """def b243_pack5(trits: tuple[int, int, int, int, int]) -> int:
    code = 0
    for t in trits:
        code = code * 3 + (t + 1)
    return (code * 256 + 242) // 243

def b243_unpack5(byte: int) -> tuple[int, int, int, int, int]:
    q = byte
    out = []
    for _ in range(5):
        out.append(((q * 3) >> 8) - 1)
        q = (q * 3) & 255
    return tuple(out)  # type: ignore[return-value]

for a in (-1, 0, 1):
    for b in (-1, 0, 1):
        for c in (-1, 0, 1):
            for d in (-1, 0, 1):
                for e in (-1, 0, 1):
                    t = (a, b, c, d, e)
                    assert b243_unpack5(b243_pack5(t)) == t""",
        "Verifies all `243/243` canonical codes (`1.60` bits/weight) bit-exact.",
    ),
    (
        "Write a Python Freivalds F_{2^61-1} polynomial commitment helper and verify 1-bit tamper detection.",
        "python",
        """M61 = (1 << 61) - 1

def freivalds61(words: list[int], seed: int = 0x58454E4F5631) -> int:
    r = (seed ^ 0x9E3779B97F4A7C15) % M61 or 1315423911
    h = 0
    pr = 1
    for w in words:
        h = (h + ((w & 0xFFFFFFFF) + 1) * pr) % M61
        pr = (pr * r) % M61
    return h

clean = [10, 20, 30, 40]
tampered = [10, 20, 31, 40]
assert freivalds61(clean) != freivalds61(tampered)""",
        "Collision probability bounded by `n / (2^61 - 1)`.",
    ),
    (
        "Implement topological sort (Kahn's algorithm) in Python and detect cycles.",
        "python",
        """from collections import deque

def topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]:
    adj: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1
    q = deque(i for i in range(n) if indeg[i] == 0)
    order: list[int] = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(order) != n:
        raise ValueError("cycle detected")
    return order

assert topo_sort(3, [(0, 1), (1, 2)]) == [0, 1, 2]""",
        "Complexity `O(V + E)` with explicit cycle detection.",
    ),
    (
        "Write a minimal LRU cache in Python using OrderedDict.",
        "python",
        """from collections import OrderedDict

class LRUCache:
    def __init__(self, capacity: int):
        self.cap = capacity
        self.data: OrderedDict[int, int] = OrderedDict()

    def get(self, key: int) -> int:
        if key not in self.data:
            return -1
        self.data.move_to_end(key)
        return self.data[key]

    def put(self, key: int, val: int) -> None:
        if key in self.data:
            self.data.move_to_end(key)
        self.data[key] = val
        if len(self.data) > self.cap:
            self.data.popitem(last=False)

c = LRUCache(2)
c.put(1, 10); c.put(2, 20); assert c.get(1) == 10
c.put(3, 30); assert c.get(2) == -1""",
        "Both `get` and `put` run in amortized `O(1)` time.",
    ),
    (
        "Implement Dijkstra shortest paths on a weighted directed graph in Python.",
        "python",
        """import heapq

def dijkstra(n: int, adj: list[list[tuple[int, float]]], src: int) -> list[float]:
    dist = [float("inf")] * n
    dist[src] = 0.0
    pq: list[tuple[float, int]] = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist

assert dijkstra(3, [[(1, 2.0), (2, 5.0)], [(2, 1.0)], []], 0) == [0.0, 2.0, 3.0]""",
        "Complexity `O((V + E) log V)` for non-negative edge weights.",
    ),
    (
        "Write a Disjoint Set Union (Union-Find) with path compression and union by rank.",
        "python",
        """class DSU:
    def __init__(self, n: int):
        self.p = list(range(n))
        self.r = [0] * n

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.r[ra] < self.r[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        if self.r[ra] == self.r[rb]:
            self.r[ra] += 1
        return True

d = DSU(4)
assert d.union(0, 1) and d.union(1, 2) and not d.union(0, 2)""",
        "Amortized inverse Ackermann `O(alpha(n))` per operation.",
    ),
    (
        "Write a CUDA warp-level float32 sum reduction using __shfl_down_sync.",
        "cuda",
        """__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}""",
        "5 butterfly steps, zero shared memory, full-warp mask `0xFFFFFFFFu`.",
    ),
    (
        "Write a C/CUDA BF16 round-to-nearest-even conversion helper.",
        "cpp",
        """static inline uint16_t f32_to_bf16_rn(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return (uint16_t)(u >> 16);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}""",
        "Matches IEEE round-to-nearest-even tie-breaking without UB aliasing.",
    ),
    (
        "Write a Python streaming JSONL record validator and counter.",
        "python",
        """import json
from pathlib import Path

def count_valid_jsonl(path: Path) -> tuple[int, int]:
    ok = bad = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                ok += 1
            else:
                bad += 1
        except json.JSONDecodeError:
            bad += 1
    return ok, bad""",
        "Skips blank lines, rejects malformed JSON and non-object rows.",
    ),
    (
        "Write a CUDA B9 Lean 4 certified quintic GELU kernel (zero exp/erf).",
        "cuda",
        """__global__ void k_b9_lean4_gelu(float *__restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        float t = 0.200055340257f * v + 0.5f;
        t = (t < 0.0f) ? 0.0f : ((t > 1.0f) ? 1.0f : t);
        float s = t * t * t * (10.0f + t * (-15.0f + 6.0f * t));
        x[i] = v * s - 0.01104961f;
    }
}""",
        "Zero transcendentals, compiles to `10` registers on `sm_75`/`sm_90`.",
    ),
]


def gen_code_synth(rng: random.Random) -> str:
    prompt, lang, code, note = rng.choice(CODE_TASKS)
    return "\n".join([
        f"<|system|>You are XENO-Coder. Produce minimal, verified code and complexity bounds.<|user|>{prompt}",
        f"<|thought|>Write a clean `{lang}` implementation with edge-case checks and verify syntax/complexity.",
        f"<|assistant|>```{lang}\n{code}\n```\n\nInvariant: {note}",
    ])


# ---------- Category 3: Structured tool-calling, git/shell & negative controls ----------

def gen_tool_negative_control(rng: random.Random) -> str:
    kind = rng.choice(["crc_tamper", "git_status", "pytest_fail", "missing_gpu"])
    if kind == "crc_tamper":
        bad_crc = f"{rng.randint(0x10000000, 0xEFFFFFFF):08x}"
        good_crc = f"{rng.randint(0x10000000, 0xEFFFFFFF):08x}"
        return "\n".join([
            "<|system|>You are XENO-Coder. Never fabricate PASS results.<|user|>Validate `/content/xeno_mini.xeno` with a flipped byte and report status.",
            "<|thought|>Run the engine integrity checker against the tampered container."
            + fmt_call("run_command", {"cmd": "/tmp/xeno_infer_engine /content/xeno_mini.xeno --tokens 1 --steps 2"}),
            f"<|tool_result|>exit=2\nINTEGRITY FAIL: crc={bad_crc}/{good_crc}<|/tool_result|>",
            "<|assistant|>REJECTED (`exit=2`): `CRC32C` mismatch detected (`"
            f"{bad_crc}` != `{good_crc}`). Refusing to run inference on corrupted weights.",
        ])
    if kind == "git_status":
        branch = rng.choice(["main", "feat/xvm-ring", "fix/b243-align"])
        sha = f"{rng.randint(0x1000000, 0xFFFFFFF):07x}"
        return "\n".join([
            "<|system|>You are XENO-Coder. Report exact git state.<|user|>Check repo status and latest commit before pushing.",
            "<|thought|>Inspect working tree and HEAD commit."
            + fmt_call("run_command", {"cmd": "git status -s && git log -n 1 --oneline"}),
            f"<|tool_result|>exit=0\n{sha} ({branch}) chore: clean working tree<|/tool_result|>",
            f"<|assistant|>Working tree clean on `{branch}` at `{sha}`. Safe to proceed.",
        ])
    if kind == "pytest_fail":
        fn = rng.choice(["test_roundtrip", "test_parity", "test_tamper_reject"])
        return "\n".join([
            f"<|system|>You are XENO-Coder. Never claim green when a test fails.<|user|>Run the test suite and tell me if `{fn}` passed.",
            "<|thought|>Execute pytest and inspect exit code."
            + fmt_call("run_command", {"cmd": f"pytest -q tests -k {fn}"}),
            f"<|tool_result|>exit=1\nFAILED tests/test_core.py::{fn} - AssertionError: mismatch=1<|/tool_result|>",
            f"<|assistant|>FAIL (`exit=1`): `{fn}` reported `AssertionError: mismatch=1`. Do not ship until resolved.",
        ])
    return "\n".join([
        "<|system|>You are XENO-Coder. Ground hardware claims in tool output.<|user|>Check if an NVIDIA GPU is available before running nvcc benchmarks.",
        "<|thought|>Query nvidia-smi to check CUDA device presence."
        + fmt_call("run_command", {"cmd": "nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader"}),
        "<|tool_result|>exit=127\nnvidia-smi: command not found<|/tool_result|>",
        "<|assistant|>No local GPU detected (`exit=127`). Use CI `nvcc` compilation check or Colab T4 runtime for GPU timing.",
    ])


# ---------- Category 4: Safe repo mining ----------

def collect_repo_snippets(repo_path: Path, max_files: int = 80) -> list[dict]:
    snippets: list[dict] = []
    if not repo_path.is_dir():
        return snippets
    for p in sorted(repo_path.rglob("*")):
        if len(snippets) >= max_files:
            break
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if not p.is_file() or p.suffix.lower() not in ALLOWED_EXTS:
            continue
        if p.name in {"build_agentic_code_dataset.py", "test_agentic_dataset.py"}:
            continue
        try:
            if p.stat().st_size > 65536 or p.stat().st_size < 40:
                continue
            raw = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if "<|" in raw or "|>" in raw:
            continue
        clean = redact_secrets(raw)
        lines = clean.splitlines()
        if len(lines) < 4:
            continue
        rel = str(p.relative_to(repo_path))
        lang = {".py": "python", ".c": "c", ".h": "c", ".cu": "cuda", ".xl": "text"}.get(p.suffix.lower(), "text")
        chunk_start = 0
        chunk = "\n".join(lines[chunk_start : chunk_start + 24])
        # Avoid fenced python chunks that might be partial/unparseable AST
        if lang == "python":
            try:
                ast.parse(chunk)
            except SyntaxError:
                lang = "text"
        snippets.append({
            "rel": rel,
            "lang": lang,
            "n_lines": len(lines),
            "start": chunk_start + 1,
            "end": min(len(lines), chunk_start + 24),
            "chunk": chunk,
        })
    return snippets


def gen_repo_mined(rng: random.Random, snippets: list[dict]) -> str:
    sn = rng.choice(snippets)
    return "\n".join([
        f"<|system|>You are XENO-Coder. Summarize code strictly from inspected files.<|user|>Inspect `{sn['rel']}` and report its opening structure and line count.",
        "<|thought|>Read the top lines of the file."
        + fmt_call("view_file", {"path": sn["rel"], "start": sn["start"], "end": sn["end"]}),
        f"<|tool_result|>\n```{sn['lang']}\n{sn['chunk']}\n```\n<|/tool_result|>",
        f"<|assistant|>Inspected `{sn['rel']}` (lines {sn['start']}-{sn['end']} of {sn['n_lines']}). File type: `{sn['lang']}`.",
    ])


def main() -> int:
    ap = argparse.ArgumentParser(description="Build synthetic Code + Agentic Tool-Use JSONL dataset")
    ap.add_argument("--out-jsonl", type=Path, required=True)
    ap.add_argument("--n-samples", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mine-repo", type=Path, default=None)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    snippets = collect_repo_snippets(args.mine_repo) if args.mine_repo else []

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    cats: Counter[str] = Counter()
    total_chars = 0
    tool_calls_valid = 0
    py_blocks_valid = 0

    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for idx in range(args.n_samples):
            roll = rng.random()
            if snippets and roll < 0.15:
                cat = "repo_mined"
                text = gen_repo_mined(rng, snippets)
            elif roll < 0.45:
                cat = "agentic_debug_patch"
                text = gen_agentic_debug(rng)
            elif roll < 0.80:
                cat = "code_synth_tests"
                text = gen_code_synth(rng)
            else:
                cat = "tool_call_negative_control"
                text = gen_tool_negative_control(rng)

            text = redact_secrets(text)
            assert not SECRET_RE.search(text), "Secret pattern leaked into synthetic dataset"
            tool_calls_valid += verify_tool_calls(text)
            py_blocks_valid += verify_python_blocks(text)
            cats[cat] += 1
            total_chars += len(text)
            rec = {"id": idx, "category": cat, "text": text}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "out_jsonl": str(args.out_jsonl),
        "n_docs": args.n_samples,
        "seed": args.seed,
        "total_chars": total_chars,
        "repo_snippets_mined": len(snippets),
        "tool_calls_valid_json": tool_calls_valid,
        "python_blocks_ast_valid": py_blocks_valid,
        "categories": dict(sorted(cats.items())),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
