"""Public-Only Execution & Behavioral Clustering Engine for HumanEval / MBPP.

Data Separation Contract:
  - PublicProblem contains ONLY (task_id, prompt, entry_point, public_asserts).
  - HiddenOracle contains (task_id, test_code, entry_point, canonical_solution) and is never
    passed into generation, test-synthesis, clustering, or repair routines.
  - Candidate execution runs in a child Python interpreter (`python -I`, 2s RLIMIT_CPU,
    temporary working directory) without an OS-level filesystem sandbox.
"""

from __future__ import annotations

import ast
import dataclasses
import doctest
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple


@dataclasses.dataclass(frozen=True)
class PublicProblem:
    task_id: str
    prompt: str
    entry_point: str
    public_asserts: Tuple[str, ...]  # Extracted strictly from public prompt docstring!


@dataclasses.dataclass(frozen=True)
class HiddenOracle:
    task_id: str
    test_code: str
    entry_point: str
    canonical_solution: str


@dataclasses.dataclass
class PublicEvalResult:
    syntax_ok: bool
    passed: int
    total: int
    all_passed: bool
    first_failure: Optional[str] = None


@dataclasses.dataclass
class BehaviorSignature:
    syntax_ok: bool
    public_passed: int
    public_total: int
    public_all_passed: bool
    first_public_failure: Optional[str]
    # Per synthesized expression: (ok: bool, canonical_repr: str)
    probe_outputs: Tuple[Tuple[bool, str], ...]


def _is_concrete_expr(src: str, entry_point: str) -> bool:
    """True iff `src` parses and contains NO free/unbound variable names (only literals + entry_point)."""
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError:
        return False
    allowed = {entry_point, "True", "False", "None", "float", "int", "str", "set", "tuple", "list", "dict"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in allowed:
            return False
    return True


def extract_public_asserts(prompt: str, entry_point: str) -> List[str]:
    """Extract concrete executable Python assertions strictly from the PUBLIC docstring in `prompt`."""
    asserts: List[str] = []
    seen = set()

    def _add(stmt: str):
        stmt = stmt.strip()
        if not stmt or stmt in seen:
            return
        try:
            ast.parse(stmt)
        except SyntaxError:
            return
        seen.add(stmt)
        asserts.append(stmt)

    def _norm_rhs(rhs: str) -> str:
        r = rhs.strip().rstrip(".,;")
        if r == "true":
            return "True"
        if r == "false":
            return "False"
        return r

    # Extract clean docstring text via AST so closing """ never contaminates doctest `want`!
    doc_text = prompt
    try:
        mod = ast.parse(prompt.rstrip() + "\n    pass\n")
        for node in mod.body:
            if isinstance(node, ast.FunctionDef) and node.name == entry_point:
                ds = ast.get_docstring(node, clean=True)
                if ds:
                    doc_text = ds
                break
    except SyntaxError:
        pass

    # 1. Standard >>> doctest lines
    try:
        parser = doctest.DocTestParser()
        for ex in parser.get_examples(doc_text):
            src = ex.source.strip()
            want = _norm_rhs(ex.want)
            if not src or not want or "\n" in src:
                continue
            if entry_point not in src:
                continue
            if not (_is_concrete_expr(src, entry_point) and _is_concrete_expr(want, entry_point)):
                continue
            if re.fullmatch(r"-?\d+\.\d+([eE][+-]?\d+)?", want):
                _add(f"assert abs(({src}) - ({want})) < 1e-6")
            else:
                _add(f"assert ({src}) == ({want})")
    except Exception:
        pass

    # 2. Inline docstring patterns like: func(args) == expected, func(args) => expected, func(args) -> expected
    ep_esc = re.escape(entry_point)
    for raw_line in doc_text.splitlines():
        line = raw_line.strip().lstrip("*-># ").strip()
        if entry_point not in line or line.startswith("def ") or line.startswith(">>>"):
            continue
        m = re.search(rf"({ep_esc}\([^=\n]*?\))\s*(?:==|=>|->|returns)\s*([^\n;#]+)", line)
        if not m:
            continue
        call_expr = m.group(1).strip()
        rhs = _norm_rhs(m.group(2))
        if rhs.count("(") > rhs.count(")"):
            rhs += ")"
        if rhs.count(")") > rhs.count("("):
            rhs = rhs.rstrip(")")
        if not (_is_concrete_expr(call_expr, entry_point) and _is_concrete_expr(rhs, entry_point)):
            continue
        if re.fullmatch(r"-?\d+\.\d+([eE][+-]?\d+)?", rhs):
            _add(f"assert abs(({call_expr}) - ({rhs})) < 1e-6")
        else:
            _add(f"assert ({call_expr}) == ({rhs})")

    return asserts


def load_humaneval(parquet_path: str) -> Tuple[List[PublicProblem], Dict[str, HiddenOracle]]:
    """Load unmodified HumanEval (164 problems) with strict public/hidden separation."""
    import pyarrow.parquet as pq

    tbl = pq.read_table(parquet_path)
    public_list: List[PublicProblem] = []
    hidden_map: Dict[str, HiddenOracle] = {}
    for i in range(tbl.num_rows):
        tid = tbl["task_id"][i].as_py()
        prompt = tbl["prompt"][i].as_py()
        ep = tbl["entry_point"][i].as_py()
        test_code = tbl["test"][i].as_py()
        canon = tbl["canonical_solution"][i].as_py()
        pub_asserts = tuple(extract_public_asserts(prompt, ep))
        public_list.append(PublicProblem(tid, prompt, ep, pub_asserts))
        hidden_map[tid] = HiddenOracle(tid, test_code, ep, canon)
    return public_list, hidden_map


def extract_python_code(raw_text: str, prompt: str, entry_point: str) -> str:
    """Cleanly extract full runnable Python source from an LLM completion."""
    text = raw_text.strip()
    # Strip <think>...</think> blocks if any. If truncated inside <think>, return safe stub
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    elif "<think>" in text:
        return prompt + "\n    pass\n"
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    # Prefer fenced python block if present
    fences = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if fences:
        # Pick the fence that defines entry_point if any, else the longest fence
        chosen = None
        for blk in fences:
            if f"def {entry_point}" in blk:
                chosen = blk
                break
        text = chosen if chosen is not None else max(fences, key=len)
    elif "```" in text:
        parts = text.split("```")
        # If opening fence without closing fence, take inside fence (strip optional language tag)
        after = parts[1] if len(parts) > 1 else parts[0]
        after = re.sub(r"^(?:python|py)\s*\n", "", after)
        text = after if after.strip() else parts[0]

    # Case A: model output includes `def <entry_point>` -> prepend imports from prompt so nothing is missing
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", text, flags=re.MULTILINE):
        # Extract imports / helper definitions before `def entry_point` in prompt
        m = re.search(rf"^def\s+{re.escape(entry_point)}\b", prompt, flags=re.MULTILINE)
        header = prompt[: m.start()] if m else ""
        candidate = header + "\n" + text
        try:
            ast.parse(candidate)
            return candidate
        except SyntaxError:
            # Try raw text alone
            return text

    # Case B: model output is function body continuation (may or may not be indented)
    lines = text.splitlines()
    # Drop leading blank lines
    while lines and not lines[0].strip():
        lines.pop(0)
    if not lines:
        return prompt + "\n    pass\n"
    # If first non-empty line is unindented, indent all lines by 4 spaces
    if not lines[0].startswith((" ", "\t")):
        body = "\n".join(("    " + ln if ln.strip() else "") for ln in lines)
    else:
        body = "\n".join(lines)
    candidate = prompt.rstrip() + "\n" + body + "\n"
    return candidate


def check_syntax(code: str) -> Tuple[bool, Optional[str]]:
    try:
        ast.parse(code)
        return True, None
    except SyntaxError as e:
        return False, f"SyntaxError: {e.msg} (line {e.lineno})"


_WORKER_SCRIPT = r'''
import json, resource, sys, traceback

# CPU time limit inside child Python interpreter (does not enforce a filesystem boundary)
try:
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
except Exception:
    pass

payload = json.loads(sys.stdin.read())
mode = payload["mode"]
code = payload["code"]

ns = {}
try:
    exec(compile(code, "<candidate>", "exec"), ns)
except Exception as e:
    print(json.dumps({"compile_ok": False, "error": f"{type(e).__name__}: {e}"}))
    sys.exit(0)

if mode == "hidden_humaneval":
    test_code = payload["test_code"]
    ep = payload["entry_point"]
    if ep not in ns:
        print(json.dumps({"compile_ok": True, "passed": False, "error": f"Missing entry_point {ep}"}))
        sys.exit(0)
    try:
        exec(compile(test_code, "<hidden_test>", "exec"), ns)
        ns["check"](ns[ep])
        print(json.dumps({"compile_ok": True, "passed": True, "error": None}))
    except Exception as e:
        print(json.dumps({"compile_ok": True, "passed": False, "error": f"{type(e).__name__}: {e}"}))
    sys.exit(0)

elif mode == "behavior_probe":
    pub_asserts = payload["public_asserts"]
    probe_exprs = payload["probe_exprs"]
    pub_passed = 0
    first_fail = None
    for stmt in pub_asserts:
        try:
            exec(compile(stmt, "<pub_assert>", "exec"), ns)
            pub_passed += 1
        except AssertionError:
            if first_fail is None:
                # Try to inspect actual LHS value if `assert (LHS) == (RHS)`
                actual_str = ""
                try:
                    import ast as _ast
                    tree = _ast.parse(stmt).body[0]
                    if isinstance(tree, _ast.Assert) and isinstance(tree.test, _ast.Compare):
                        val = eval(compile(_ast.Expression(tree.test.left), "<lhs>", "eval"), ns)
                        actual_str = f" (got {repr(val)[:120]})"
                except Exception:
                    pass
                first_fail = f"Failed `{stmt}`{actual_str}"
        except Exception as e:
            if first_fail is None:
                first_fail = f"Failed `{stmt}` with {type(e).__name__}: {e}"

    def _canon(v):
        if isinstance(v, float):
            if v != v:
                return "NaN"
            return f"{v:.6g}"
        if isinstance(v, (list, tuple)):
            t = type(v).__name__
            inner = ",".join(_canon(x) for x in v[:40])
            return f"{t}({inner})"
        if isinstance(v, dict):
            items = sorted((_canon(k), _canon(val)) for k, val in list(v.items())[:40])
            return "dict(" + ",".join(f"{k}:{val}" for k, val in items) + ")"
        if isinstance(v, set):
            items = sorted(_canon(x) for x in list(v)[:40])
            return "set(" + ",".join(items) + ")"
        return repr(v)[:160]

    outputs = []
    for expr in probe_exprs:
        try:
            val = eval(compile(expr, "<probe>", "eval"), ns)
            outputs.append([True, _canon(val)])
        except Exception as e:
            outputs.append([False, f"EXC:{type(e).__name__}"])

    print(json.dumps({
        "compile_ok": True,
        "pub_passed": pub_passed,
        "pub_total": len(pub_asserts),
        "first_fail": first_fail,
        "outputs": outputs,
    }))
    sys.exit(0)
'''


def _run_sandbox_payload(payload: Dict[str, Any], timeout: float = 2.0) -> Optional[Dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="sceb_sbx_") as tmpd:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _WORKER_SCRIPT],
                input=json.dumps(payload),
                text=True,
                capture_output=True,
                timeout=timeout,
                cwd=tmpd,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return None
            # Take last JSON line in case user code printed to stdout
            last_line = proc.stdout.strip().splitlines()[-1]
            return json.loads(last_line)
        except subprocess.TimeoutExpired:
            return {"compile_ok": True, "timeout": True, "error": "TimeoutExpired"}
        except Exception:
            return None


def probe_candidate(
    code: str,
    public_asserts: Tuple[str, ...],
    probe_exprs: List[str],
    timeout: float = 2.0,
) -> BehaviorSignature:
    """Evaluate a candidate STRICTLY on public docstring asserts + synthesized probe inputs."""
    syn_ok, syn_err = check_syntax(code)
    if not syn_ok:
        return BehaviorSignature(
            syntax_ok=False,
            public_passed=0,
            public_total=len(public_asserts),
            public_all_passed=False,
            first_public_failure=syn_err,
            probe_outputs=tuple((False, "SYNTAX_ERR") for _ in probe_exprs),
        )
    res = _run_sandbox_payload(
        {
            "mode": "behavior_probe",
            "code": code,
            "public_asserts": list(public_asserts),
            "probe_exprs": list(probe_exprs),
        },
        timeout=timeout,
    )
    if res is None or res.get("timeout"):
        err = "TimeoutExpired" if (res and res.get("timeout")) else "SandboxCrash"
        return BehaviorSignature(
            syntax_ok=True,
            public_passed=0,
            public_total=len(public_asserts),
            public_all_passed=False,
            first_public_failure=err,
            probe_outputs=tuple((False, err) for _ in probe_exprs),
        )
    if not res.get("compile_ok", False):
        err = res.get("error", "ExecError")
        return BehaviorSignature(
            syntax_ok=False,
            public_passed=0,
            public_total=len(public_asserts),
            public_all_passed=False,
            first_public_failure=err,
            probe_outputs=tuple((False, err) for _ in probe_exprs),
        )
    pp = int(res["pub_passed"])
    pt = int(res["pub_total"])
    outs = tuple((bool(o[0]), str(o[1])) for o in res["outputs"])
    return BehaviorSignature(
        syntax_ok=True,
        public_passed=pp,
        public_total=pt,
        public_all_passed=(pp == pt),
        first_public_failure=res.get("first_fail"),
        probe_outputs=outs,
    )


def probe_candidates_parallel(
    codes: List[str],
    public_asserts: Tuple[str, ...],
    probe_exprs: List[str],
    timeout: float = 2.0,
    max_workers: int = 6,
) -> List[BehaviorSignature]:
    """Run isolated subprocess probes across a batch of candidates in parallel."""
    if not codes:
        return []
    if len(codes) == 1:
        return [probe_candidate(codes[0], public_asserts, probe_exprs, timeout=timeout)]
    with ThreadPoolExecutor(max_workers=min(max_workers, len(codes))) as ex:
        futs = [ex.submit(probe_candidate, c, public_asserts, probe_exprs, timeout) for c in codes]
        return [f.result() for f in futs]


def evaluate_hidden_oracle(code: str, oracle: HiddenOracle, timeout: float = 2.5) -> Tuple[bool, Optional[str]]:
    """Final sealed evaluation against the HIDDEN canonical HumanEval test suite ONLY."""
    syn_ok, syn_err = check_syntax(code)
    if not syn_ok:
        return False, syn_err
    res = _run_sandbox_payload(
        {
            "mode": "hidden_humaneval",
            "code": code,
            "test_code": oracle.test_code,
            "entry_point": oracle.entry_point,
        },
        timeout=timeout,
    )
    if res is None:
        return False, "SandboxCrash"
    if res.get("timeout"):
        return False, "TimeoutExpired"
    if not res.get("compile_ok", False):
        return False, res.get("error", "CompileError")
    return bool(res.get("passed", False)), res.get("error")


if __name__ == "__main__":
    # Mandatory self-test: 164/164 canonical HumanEval solutions MUST pass hidden oracle,
    # and dummy `pass` MUST fail 164/164!
    parquet = os.path.join(os.path.dirname(__file__), "data", "humaneval_test.parquet")
    pubs, oracles = load_humaneval(parquet)
    print(f"Loaded {len(pubs)} HumanEval problems.")
    with_pub = sum(1 for p in pubs if len(p.public_asserts) > 0)
    tot_pub = sum(len(p.public_asserts) for p in pubs)
    print(f"Public doctests extracted (public docstring only): {with_pub}/{len(pubs)} problems have asserts ({tot_pub} total asserts).")

    canon_hidden_pass = 0
    canon_pub_pass = 0
    dummy_hidden_pass = 0
    pub_mismatches = []
    for p in pubs:
        oc = oracles[p.task_id]
        full_canon = p.prompt + oc.canonical_solution
        ok, err = evaluate_hidden_oracle(full_canon, oc)
        if ok:
            canon_hidden_pass += 1
        else:
            print(f"  WARN canonical hidden fail {p.task_id}: {err}")
        sig = probe_candidate(full_canon, p.public_asserts, [])
        if sig.public_all_passed:
            canon_pub_pass += 1
        else:
            pub_mismatches.append((p.task_id, sig.first_public_failure))
        ok_d, _ = evaluate_hidden_oracle(p.prompt + "\n    return None\n", oc)
        if ok_d:
            dummy_hidden_pass += 1
    print(f"[SANITY CHECK] Canonical hidden pass: {canon_hidden_pass}/{len(pubs)} | Canonical public doctest pass: {canon_pub_pass}/{len(pubs)} | Dummy pass: {dummy_hidden_pass}/{len(pubs)}")
    if pub_mismatches:
        print(f"  Public doctest parser edge cases ({len(pub_mismatches)}):")
        for tid, err in pub_mismatches[:10]:
            print(f"    {tid}: {err}")
