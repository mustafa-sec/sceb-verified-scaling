"""Paired Zero-Leakage GSM8K Test-Time Scaling Harness (Math-SCEB v2):
  - Greedy Fast CoT (enable_thinking=False, N=1)
  - PAL Python (N=1)
  - Self-Consistency Maj@4 / Maj@8
  - SymPy-Filtered Maj@4 / Maj@8
  - Always-Thinking Greedy (enable_thinking=True, N=1)
  - Math-SCEB v2 (Zero-Token Entropy Gate + SymPy Mid-Trajectory Step Verification &
    Prefix-Fork Repair + Programmatic Python Cross-Verification + Thinking Escalation)
  - Strict Ablations (No-EntGate, RandomGate matched exit rate, No-PAL, No-SymPyRepair)
  - Exact Paired McNemar p-values!

PUBLIC-ONLY SELECTION: Selection and unsupervised quantile calibration never read ground-truth
answers. The offline harness evaluates candidates against `sealed_gt` during rollout collection
and stores `sealed_correct` alongside public features in local cache for deterministic replay.
GENERATED-TOKEN ACCOUNTING: Every generated token (CoT, <think>, forced </think>, PAL Python,
prefix-fork suffix) is counted via exact tokenizer token_ids lengths (excluding input/prefill).
"""

from __future__ import annotations

import argparse
import ast
import collections
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq
import sympy as sp

from mlx_engine import GenSample, MLXEngine
from run_humaneval_sceb import compute_auroc, mcnemar_exact_p


def load_gsm8k(parquet_path: str, limit: int = 100) -> List[Dict[str, Any]]:
    tbl = pq.read_table(parquet_path)
    out = []
    for i in range(min(limit, tbl.num_rows)):
        q = tbl["question"][i].as_py()
        ans_raw = tbl["answer"][i].as_py()
        m = re.search(r"####\s*([-+]?[\d,\.]+)", ans_raw)
        gt = float(m.group(1).replace(",", "")) if m else float("nan")
        out.append({"idx": i, "question": q, "sealed_gt": gt})
    return out


def extract_final_number(text: str) -> Optional[float]:
    clean = text.split("</think>")[-1].strip() if "</think>" in text else re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if "<think>" in text and "</think>" not in text:
        return None
    m = re.findall(r"FINAL_ANSWER\s*:\s*\$?\s*([-+]?[\d,]+(?:\.\d+)?)", clean, flags=re.IGNORECASE)
    if m:
        try:
            return float(m[-1].replace(",", ""))
        except ValueError:
            pass
    m2 = re.findall(r"####\s*\$?\s*([-+]?[\d,]+(?:\.\d+)?)", clean)
    if m2:
        try:
            return float(m2[-1].replace(",", ""))
        except ValueError:
            pass
    m3 = re.findall(r"\\boxed\{([^}]+)\}", clean)
    if m3:
        num = re.search(r"([-+]?[\d,]+(?:\.\d+)?)", m3[-1])
        if num:
            try:
                return float(num.group(1).replace(",", ""))
            except ValueError:
                pass
    nums = re.findall(r"([-+]?\d[\d,]*(?:\.\d+)?)", clean)
    if nums:
        try:
            return float(nums[-1].replace(",", ""))
        except ValueError:
            pass
    return None


def answers_match(pred: Optional[float], gt: float) -> bool:
    if pred is None or math.isnan(pred) or math.isnan(gt):
        return False
    return abs(pred - gt) <= 1e-3 * max(1.0, abs(gt))


def _canon_num(v: Optional[float]) -> Optional[str]:
    if v is None or math.isnan(v) or math.isinf(v):
        return None
    if abs(v - round(v)) < 1e-5:
        return str(int(round(v)))
    return f"{v:.4f}".rstrip("0").rstrip(".")


def _safe_eval_arith(expr_str: str) -> Optional[float]:
    """Safely evaluate a pure numeric arithmetic expression using Python AST + SymPy."""
    s = expr_str.strip().replace(",", "").replace("$", "").replace("×", "*").replace("÷", "/")
    s = re.sub(r"(\d+)\s*%", r"(\1/100)", s)
    if not s or len(s) > 80:
        return None
    if not re.fullmatch(r"[\d\.\+\-\*/\(\)\s\^]+", s):
        return None
    s = s.replace("^", "**")
    try:
        node = ast.parse(s, mode="eval")
        for sub in ast.walk(node):
            if not isinstance(
                sub,
                (
                    ast.Expression,
                    ast.BinOp,
                    ast.UnaryOp,
                    ast.Constant,
                    ast.Add,
                    ast.Sub,
                    ast.Mult,
                    ast.Div,
                    ast.FloorDiv,
                    ast.Mod,
                    ast.Pow,
                    ast.UAdd,
                    ast.USub,
                ),
            ):
                return None
            if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Pow):
                return None
        val = float(sp.N(sp.sympify(s)))
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    except Exception:
        return None


def verify_math_steps(text: str) -> Dict[str, Any]:
    """Programmatically verify ALL explicit arithmetic equations in a CoT trace via SymPy."""
    clean = text.split("</think>")[-1] if "</think>" in text else re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    pat = re.compile(
        r"(?:<<)?\s*([\d\.,\$\s\+\-\*/×÷\(\)]+[\+\-\*/×÷][\d\.,\$\s\+\-\*/×÷\(\)]+?)\s*=\s*\$?\s*([-+]?[\d,]+(?:\.\d+)?)\s*(?:>>)?",
    )
    checked = 0
    errors = 0
    first_err = None
    first_err_pos = -1
    first_err_fix = None
    for m in pat.finditer(clean):
        lhs_s, rhs_s = m.group(1).strip(), m.group(2).strip()
        lhs_v = _safe_eval_arith(lhs_s)
        rhs_v = _safe_eval_arith(rhs_s)
        if lhs_v is None or rhs_v is None:
            continue
        checked += 1
        if abs(lhs_v - rhs_v) > 1e-2 * max(1.0, abs(lhs_v)):
            errors += 1
            if first_err is None:
                c_lhs = _canon_num(lhs_v)
                first_err = f"{lhs_s} = {c_lhs}, NOT {rhs_s}"
                first_err_pos = m.start()
                first_err_fix = f"{lhs_s} = {c_lhs}"
    return {
        "n_checked": checked,
        "n_errors": errors,
        "first_err": first_err,
        "first_err_pos": first_err_pos,
        "first_err_fix": first_err_fix,
    }


def run_pal_python(code_raw: str, timeout: float = 1.8) -> Optional[float]:
    """Execute a compact model-generated Python math script in an isolated subprocess."""
    clean = code_raw.split("</think>")[-1].strip() if "</think>" in code_raw else re.sub(r"<think>.*?</think>", "", code_raw, flags=re.DOTALL).strip()
    if "<think>" in code_raw and "</think>" not in code_raw:
        return None
    fences = re.findall(r"```(?:python|py)?\s*\n(.*?)```", clean, flags=re.DOTALL)
    code = fences[0] if fences else clean
    try:
        ast.parse(code)
    except SyntaxError:
        return None
    with tempfile.TemporaryDirectory(prefix="sceb_math_") as tmpd:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", code],
                text=True,
                capture_output=True,
                timeout=timeout,
                cwd=tmpd,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return None
            last = proc.stdout.strip().splitlines()[-1].strip()
            m = re.search(r"([-+]?\d[\d,]*(?:\.\d+)?)", last)
            return float(m.group(1).replace(",", "")) if m else None
        except Exception:
            return None


MATH_SYS = (
    "You are a precise math solver. Solve the word problem concisely step by step, "
    "showing every arithmetic equation as `expr = result`, and end with ONE final line: `FINAL_ANSWER: <number>`."
)

MATH_THINK_SYS = (
    "You are a precise math solver. Think concisely, check all arithmetic carefully, "
    "and end with ONE final line: `FINAL_ANSWER: <number>`."
)

PAL_SYS = (
    "You are an expert Python math programmer. Write a minimal, bug-free Python snippet "
    "inside ```python ... ``` that computes the exact numeric answer and prints ONLY that number with `print(ans)`."
)

MATH_PREFIX_FORK_SYS = (
    "You are a precise math solver. Continue seamlessly from the corrected partial derivation "
    "and end with ONE final line: `FINAL_ANSWER: <number>`."
)


def make_math_prompt(eng: MLXEngine, q: str, enable_thinking: bool = False) -> str:
    return eng.format_chat(MATH_THINK_SYS if enable_thinking else MATH_SYS, f"Problem:\n{q}\n", enable_thinking=enable_thinking)


def make_pal_prompt(eng: MLXEngine, q: str) -> str:
    return eng.format_chat(
        PAL_SYS,
        f"Write a short Python program that solves this math problem and prints ONLY the final number:\n\n{q}\n",
        enable_thinking=False,
    )


def make_prefix_fork_prompt(eng: MLXEngine, q: str, valid_prefix: str, corrected_step: str) -> str:
    """Mid-Trajectory Prefix-Forking (Lean Theorem 3): supply the verified prefix in a fresh prompt,
    inject the SymPy-corrected arithmetic step, and generate only the remaining suffix
    (no separate full-regeneration control is executed by this harness)."""
    base = make_math_prompt(eng, q, enable_thinking=False)
    prefix = valid_prefix.rstrip()
    if prefix:
        return base + prefix + "\nCorrection: " + corrected_step + "\nContinuing from this corrected step:\n"
    return eng.format_chat(
        MATH_PREFIX_FORK_SYS,
        f"Problem:\n{q}\n\nNote exact calculation: {corrected_step}.\nFinish the solution concisely and end with `FINAL_ANSWER: <number>`.",
        enable_thinking=False,
    )


def eval_random_math_gate(
    records: List[Dict[str, Any]],
    think_map: Dict[str, Any],
    target_exit_rate: float,
    n_trials: int = 1000,
) -> Tuple[float, float, float]:
    rng = np.random.default_rng(42)
    n = len(records)
    n_exit = int(round(target_exit_rate * n))
    accs, toks = [], []
    for _ in range(n_trials):
        ex = set(rng.choice(n, size=n_exit, replace=False).tolist())
        ok = 0
        ts = 0
        for i, r in enumerate(records):
            g = r["greedy"]
            if i in ex:
                ok += int(g["sealed_correct"])
                ts += g["n_tokens"]
            else:
                th = think_map[str(r["idx"])]
                chosen = th if th["ans_key"] is not None else g
                ok += int(chosen["sealed_correct"])
                ts += g["n_tokens"] + th["n_tokens"]
        accs.append(ok / n)
        toks.append(ts / n)
    return float(np.mean(accs)), float(np.mean(toks)), float(np.std(accs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3-1.7B-4bit")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out-tag", default="gsm100")
    args = ap.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    probs = load_gsm8k(os.path.join(base_dir, "data", "gsm8k_test.parquet"), limit=args.limit)
    model_slug = args.model.split("/")[-1].lower().replace(".", "_")
    cache_dir = os.path.join(base_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"gsm8k_{model_slug}_rollouts.jsonl")
    think_cache_path = os.path.join(cache_dir, f"gsm8k_{model_slug}_think.json")
    fork_cache_path = os.path.join(cache_dir, f"gsm8k_{model_slug}_prefix_forks.json")

    eng = MLXEngine(args.model, batch_size=args.batch)

    existing: Dict[int, Dict[str, Any]] = {}
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            for ln in f:
                if ln.strip():
                    rec = json.loads(ln)
                    existing[int(rec["idx"])] = rec
        print(f"[CACHE] Loaded {len(existing)} GSM8K problems from {cache_path}")

    def _pack(gs: GenSample, gt: float):
        ans = extract_final_number(gs.text)
        sv = verify_math_steps(gs.text)
        return {
            "text": gs.text,
            "n_tokens": gs.n_tokens,
            "nll_mean": round(gs.nll_mean, 5),
            "nll_max": round(gs.nll_max, 5),
            "nll_p95": round(gs.nll_p95, 5),
            "ans": ans,
            "ans_key": _canon_num(ans),
            "sympy_checked": sv["n_checked"],
            "sympy_errors": sv["n_errors"],
            "first_err": sv["first_err"],
            "first_err_pos": sv["first_err_pos"],
            "first_err_fix": sv["first_err_fix"],
            "sealed_correct": answers_match(ans, gt),
        }

    todo = [p for p in probs if p["idx"] not in existing]
    if todo:
        t0 = time.time()
        print(f"[COLLECT GSM8K] {len(todo)} problems (1 greedy + {args.n_samples} CoT + 1 PAL Python)...", flush=True)
        m_prompts = [make_math_prompt(eng, p["question"], enable_thinking=False) for p in todo]
        g_res = eng.generate_batch(m_prompts, max_tokens=288, temp=0.0, seed=42)
        pal_prompts = [make_pal_prompt(eng, p["question"]) for p in todo]
        pal_res = eng.generate_batch(pal_prompts, max_tokens=192, temp=0.0, seed=43)

        # Pack chunks of probs_per_batch * n_samples == batch_size for 100% Apple Silicon GPU saturation!
        probs_per_chunk = max(1, args.batch // max(1, args.n_samples))
        with open(cache_path, "a") as fout:
            for c_start in range(0, len(todo), probs_per_chunk):
                chunk_p = todo[c_start : c_start + probs_per_chunk]
                chunk_prompts = []
                for j in range(len(chunk_p)):
                    chunk_prompts.extend([m_prompts[c_start + j]] * args.n_samples)
                chunk_samps = eng.generate_batch(
                    chunk_prompts, max_tokens=288, temp=0.7, top_p=0.95, seed=2000 + c_start
                )
                for j, p in enumerate(chunk_p):
                    i = c_start + j
                    samps = chunk_samps[j * args.n_samples : (j + 1) * args.n_samples]
                    pal_ans = run_pal_python(pal_res[i].text)
                    rec = {
                        "idx": p["idx"],
                        "question": p["question"],
                        "sealed_gt": p["sealed_gt"],
                        "greedy": _pack(g_res[i], p["sealed_gt"]),
                        "samples": [_pack(s, p["sealed_gt"]) for s in samps],
                        "pal": {
                            "n_tokens": pal_res[i].n_tokens,
                            "nll_mean": round(pal_res[i].nll_mean, 5),
                            "ans": pal_ans,
                            "ans_key": _canon_num(pal_ans),
                            "sealed_correct": answers_match(pal_ans, p["sealed_gt"]),
                        },
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    existing[p["idx"]] = rec
                done_n = min(len(todo), c_start + len(chunk_p))
                if done_n % 10 == 0 or done_n == len(todo):
                    g_acc = np.mean([r["greedy"]["sealed_correct"] for r in existing.values()])
                    pal_acc = np.mean([r["pal"]["sealed_correct"] for r in existing.values()])
                    print(
                        f"  [GSM8K {done_n:3d}/{len(todo)} t={time.time()-t0:5.1f}s] Greedy={100*g_acc:.1f}% | PAL-Python={100*pal_acc:.1f}%",
                        flush=True,
                    )

    records = [existing[p["idx"]] for p in probs]

    # Collect Strong Modern Baseline: Budget-Forced Always-Thinking (B=256+160)
    think_map: Dict[str, Any] = json.load(open(think_cache_path)) if os.path.exists(think_cache_path) else {}
    th_todo = [r for r in records if str(r["idx"]) not in think_map]
    if th_todo:
        t0 = time.time()
        print(f"[GSM8K BF-ALWAYS-THINKING 256+160] Generating for {len(th_todo)} problems...", flush=True)
        for start in range(0, len(th_todo), 32):
            chunk = th_todo[start : start + 32]
            tprompts = [make_math_prompt(eng, r["question"], enable_thinking=True) for r in chunk]
            tgens = eng.generate_budget_forced(tprompts, think_budget=256, answer_budget=160, temp=0.0, seed=303 + start)
            for r, gs in zip(chunk, tgens):
                ev = _pack(gs, r["sealed_gt"])
                ev["truncated_think"] = ("<think>" in gs.text) and ("</think>" not in gs.text)
                think_map[str(r["idx"])] = ev
            with open(think_cache_path, "w") as f:
                json.dump(think_map, f)
            done_c = [think_map[str(r["idx"])]["sealed_correct"] for r in records if str(r["idx"]) in think_map]
            done_t = [think_map[str(r["idx"])]["n_tokens"] for r in records if str(r["idx"]) in think_map]
            print(
                f"  [BF-THINK {min(len(th_todo), start+len(chunk)):3d}/{len(th_todo)} t={time.time()-t0:5.1f}s] "
                f"Acc={100*np.mean(done_c):.1f}% | MeanToks={np.mean(done_t):.1f}",
                flush=True,
            )

    # Live SymPy-Triggered Mid-Trajectory Prefix-Fork Repair (Empirical Verification of Lean Theorem 3!)
    fork_cache: Dict[str, Any] = json.load(open(fork_cache_path)) if os.path.exists(fork_cache_path) else {}
    fork_todo = [r for r in records if r["greedy"]["sympy_errors"] > 0 and str(r["idx"]) not in fork_cache]
    if fork_todo:
        t0 = time.time()
        print(f"[SYMPY PREFIX-FORK] Repairing {len(fork_todo)} SymPy-flagged arithmetic errors...", flush=True)
        fprompts = []
        prefix_toks_saved = []
        for r in fork_todo:
            g = r["greedy"]
            pos = max(0, int(g.get("first_err_pos", 0)))
            prefix = g["text"][:pos]
            fix = g.get("first_err_fix") or g.get("first_err") or "recheck arithmetic"
            fprompts.append(make_prefix_fork_prompt(eng, r["question"], prefix, fix))
            prefix_toks_saved.append(len(eng.tok.encode(prefix)) if prefix else 0)
        fgens = eng.generate_batch(fprompts, max_tokens=224, temp=0.0, seed=5555)
        for r, gs, p_saved in zip(fork_todo, fgens, prefix_toks_saved):
            ev = _pack(gs, r["sealed_gt"])
            ev["prefix_toks_preserved"] = int(p_saved)
            fork_cache[str(r["idx"])] = ev
        with open(fork_cache_path, "w") as f:
            json.dump(fork_cache, f)
        print(f"  Prefix-Fork done in {time.time()-t0:.1f}s", flush=True)

    # ---- Calibration Diagnostics ----
    fail_y = [0 if r["greedy"]["sealed_correct"] else 1 for r in records]
    auroc_m = compute_auroc(fail_y, [r["greedy"]["nll_mean"] for r in records])
    auroc_max = compute_auroc(fail_y, [r["greedy"]["nll_max"] for r in records])
    auroc_c = compute_auroc(
        fail_y, [(5.0 if (r["greedy"]["sympy_errors"] > 0 or r["greedy"]["ans_key"] is None) else 0.0) + r["greedy"]["nll_mean"] for r in records]
    )
    print(f"\n================ GSM8K DIAGNOSTICS (N={len(records)} problems) ================")
    print(f"Zero-Token Uncertainty AUROC: nll_mean={auroc_m:.3f} | nll_max={auroc_max:.3f} | sympy_err+nll={auroc_c:.3f}")
    sym_caught = [r for r in records if r["greedy"]["sympy_errors"] > 0]
    sym_wrong = [r for r in sym_caught if not r["greedy"]["sealed_correct"]]
    print(f"Greedy SymPy errors caught: {len(sym_caught)}/{len(records)} (of which {len(sym_wrong)} were actually wrong!)")
    if sym_caught:
        pf_after = sum(1 for r in sym_caught if str(r["idx"]) in fork_cache and fork_cache[str(r["idx"])]["sealed_correct"])
        pf_already = sum(
            1
            for r in sym_caught
            if str(r["idx"]) in fork_cache and r["greedy"]["sealed_correct"] and fork_cache[str(r["idx"])]["sealed_correct"]
        )
        pf_wrong_fixed = sum(
            1
            for r in sym_caught
            if str(r["idx"]) in fork_cache and (not r["greedy"]["sealed_correct"]) and fork_cache[str(r["idx"])]["sealed_correct"]
        )
        pf_stayed_wrong = sum(
            1
            for r in sym_caught
            if str(r["idx"]) in fork_cache and (not r["greedy"]["sealed_correct"]) and (not fork_cache[str(r["idx"])]["sealed_correct"])
        )
        pf_saved = [fork_cache[str(r["idx"])].get("prefix_toks_preserved", 0) for r in sym_caught if str(r["idx"]) in fork_cache]
        pf_suffix = [fork_cache[str(r["idx"])]["n_tokens"] for r in sym_caught if str(r["idx"]) in fork_cache]
        pf_share = 100.0 * sum(pf_saved) / max(1, sum(pf_saved) + sum(pf_suffix))
        print(
            f"SymPy Prefix-Fork (Theorem 3): correct_after={pf_after}/{len(sym_caught)} "
            f"(already_correct={pf_already}, wrong_fixed={pf_wrong_fixed}/{len(sym_wrong)}, stayed_wrong={pf_stayed_wrong}) | "
            f"mean prefix={np.mean(pf_saved):.1f}t | mean suffix={np.mean(pf_suffix):.1f}t | "
            f"preserved prefix share={pf_share:.1f}% (no separate full-regeneration control)"
        )

    def _vote(pool: List[Dict[str, Any]], sympy_filter: bool = False, extra_pal: Optional[Dict[str, Any]] = None, extra_think: Optional[Dict[str, Any]] = None) -> bool:
        cands = pool
        if sympy_filter:
            clean = [c for c in pool if c["sympy_errors"] == 0 and c["ans_key"] is not None]
            if clean:
                cands = clean
        weights: Dict[str, float] = collections.defaultdict(float)
        key_correct: Dict[str, bool] = {}
        for c in cands:
            k = c["ans_key"]
            if k is None:
                continue
            weights[k] += 1.0
            key_correct[k] = c["sealed_correct"]
        if extra_pal is not None and extra_pal["ans_key"] is not None:
            k = extra_pal["ans_key"]
            weights[k] += 2.2
            key_correct[k] = extra_pal["sealed_correct"]
        if extra_think is not None and extra_think["ans_key"] is not None:
            k = extra_think["ans_key"]
            weights[k] += 2.6
            key_correct[k] = extra_think["sealed_correct"]
        if not weights:
            return pool[0]["sealed_correct"]
        best_k = max(weights.keys(), key=lambda k: weights[k])
        return bool(key_correct[best_k])

    rows: List[Tuple[str, List[bool], List[int], str]] = []
    rows.append(("Greedy Fast CoT (N=1)", [r["greedy"]["sealed_correct"] for r in records], [r["greedy"]["n_tokens"] for r in records], ""))
    rows.append(("PAL Python (N=1)", [r["pal"]["sealed_correct"] for r in records], [r["pal"]["n_tokens"] for r in records], ""))
    for N in [4, 8]:
        if N <= args.n_samples + 1:
            p_mv, t_mv, p_sm, t_sm = [], [], [], []
            for r in records:
                pool = [r["greedy"]] + r["samples"][: N - 1]
                tot_t = sum(c["n_tokens"] for c in pool)
                p_mv.append(_vote(pool, sympy_filter=False))
                t_mv.append(tot_t)
                p_sm.append(_vote(pool, sympy_filter=True))
                t_sm.append(tot_t)
            rows.append((f"Self-Consistency Maj@{N}", p_mv, t_mv, ""))
            rows.append((f"SymPy-Filtered Maj@{N}", p_sm, t_sm, ""))

    th_ps = [bool(think_map[str(r["idx"])]["sealed_correct"]) for r in records]
    th_ts = [int(think_map[str(r["idx"])]["n_tokens"]) for r in records]
    th_trunc = sum(1 for r in records if think_map[str(r["idx"])].get("truncated_think"))
    rows.append(("BF-Always-Think (256+160)", th_ps, th_ts, f"trunc={th_trunc}"))

    # Calibrate unsupervised nll_mean quantiles over clean fast drafts of the unlabeled evaluation cohort (no hidden labels read)
    clean_nlls = [r["greedy"]["nll_mean"] for r in records if r["greedy"]["sympy_errors"] == 0 and r["greedy"]["ans_key"] is not None]
    for tag, q_frac, mode, k_esc in [
        ("Math-SCEB-Fast    (q75,PAL)", 0.75, "pal_only", 0),
        ("Math-SCEB-Gate75  (q75,PAL+Th)", 0.75, "pal_then_think", 0),
        ("Math-SCEB-Gate60  (q60,PAL+Th)", 0.60, "pal_then_think", 0),
        ("Math-SCEB-Full    (q50,PAL+Th)", 0.50, "pal_then_think", 0),
        ("Math-SCEB-Opt40   (q40,PAL+Th)", 0.40, "pal_then_think", 0),
        ("Math-SCEB-Think70 (q70,Thk)", 0.70, "think_only", 0),
        ("Math-SCEB-NoThink (q60,k=2+P)", 0.60, "pal_plus_cot", 2),
        # Ablations
        ("Abl: No-EntGate   (always P+T)", 0.00, "pal_then_think", 0),
        ("Abl: No-PAL       (q60,k=4)", 0.60, "cot_only", 4),
    ]:
        tm = float(np.quantile(clean_nlls, q_frac)) if (q_frac > 0 and clean_nlls) else -1.0
        ps, ts = [], []
        n_exit, n_agree, n_think = 0, 0, 0
        for r in records:
            g = r["greedy"]
            spent = g["n_tokens"]
            pool = [g]
            # 1. SymPy mid-trajectory arithmetic error -> immediate Prefix-Fork Repair!
            if g["sympy_errors"] > 0 and str(r["idx"]) in fork_cache:
                rp = fork_cache[str(r["idx"])]
                pool.append(rp)
                spent += rp["n_tokens"]
                best = rp if (rp["sympy_errors"] == 0 and rp["ans_key"] is not None) else g
            else:
                best = g

            # 2. Zero-Token Entropy Gate (FIXED: strictly `<= tm`, no broken `nll_p95 < 0`!)
            if q_frac > 0 and best["sympy_errors"] == 0 and best["ans_key"] is not None and best["nll_mean"] <= tm:
                n_exit += 1
                ps.append(bool(best["sealed_correct"]))
                ts.append(spent)
                continue

            # 3. Escalate ONLY on uncertain / SymPy-error problems!
            if mode == "think_only":
                n_think += 1
                th = think_map[str(r["idx"])]
                spent += th["n_tokens"]
                chosen = th if th["ans_key"] is not None else best
                ps.append(bool(chosen["sealed_correct"]))
                ts.append(spent)
                continue

            if mode == "cot_only":
                extra = r["samples"][:k_esc]
                pool.extend(extra)
                spent += sum(c["n_tokens"] for c in extra)
                ps.append(_vote(pool, sympy_filter=True))
                ts.append(spent)
                continue

            # Cross-verify via ultra-cheap Programmatic PAL Python execution (~85 toks!)
            pal_obj = r["pal"]
            spent += pal_obj["n_tokens"]
            # Unanimous agreement between CoT and exact Python execution -> INSTANT EARLY STOP (0 Thinking tokens!)
            if best["ans_key"] is not None and pal_obj["ans_key"] == best["ans_key"]:
                n_agree += 1
                ps.append(bool(best["sealed_correct"]))
                ts.append(spent)
                continue

            if mode == "pal_only":
                chosen = pal_obj if pal_obj["ans_key"] is not None else best
                ps.append(bool(chosen["sealed_correct"]))
                ts.append(spent)
            elif mode == "pal_plus_cot":
                extra = r["samples"][:k_esc]
                pool.extend(extra)
                spent += sum(c["n_tokens"] for c in extra)
                ps.append(_vote(pool, sympy_filter=True, extra_pal=pal_obj))
                ts.append(spent)
            elif mode == "pal_then_think":
                # CoT and Python DISAGREED -> escalate ONLY these disagreements to Thinking Arbiter!
                n_think += 1
                th = think_map[str(r["idx"])]
                spent += th["n_tokens"]
                ps.append(_vote(pool, sympy_filter=True, extra_pal=pal_obj, extra_think=th))
                ts.append(spent)

        rows.append((tag, ps, ts, f"exit={n_exit} agree={n_agree} thk={n_think}"))

    # Random Gate Ablation matched to Math-SCEB-Think70's exit rate
    th70_note = next(n for name, _, _, n in rows if name.startswith("Math-SCEB-Think70"))
    ex70 = int(re.search(r"exit=(\d+)", th70_note).group(1))
    r_acc, r_tok, r_std = eval_random_math_gate(records, think_map, ex70 / len(records), n_trials=1000)

    print("\n================ GSM8K MATCHED-TOKEN PARETO TABLE (EXACT GENERATED TOKENS) ================")
    print(f"{'Method':32s} | {'Acc':>8s} | {'Solved':>7s} | {'MeanToks':>9s} | {'vsGrdy':>7s} | {'vsThnk':>7s} | {'Notes'}")
    print("-" * 108)
    g_tok = float(np.mean(rows[0][2]))
    th_tok = float(np.mean(th_ts))
    out_rows = []
    for name, ps, ts, notes in rows:
        acc = float(np.mean(ps))
        mt = float(np.mean(ts))
        print(f"{name:32s} | {100*acc:7.2f}% | {sum(ps):3d}/{len(records):<3d} | {mt:9.1f} | {mt/max(1.0,g_tok):6.2f}x | {mt/max(1.0,th_tok):6.2f}x | {notes}")
        out_rows.append({"name": name, "acc": acc, "solved": int(sum(ps)), "mean_toks": mt, "tok_mult_greedy": mt / max(1.0, g_tok), "tok_mult_think": mt / max(1.0, th_tok), "notes": notes})
    print(f"{f'Abl: RandomGate ({int(round(100*ex70/len(records)))}% exit)':32s} | {100*r_acc:7.2f}% | {int(round(r_acc*len(records))):3d}/{len(records):<3d} | {r_tok:9.1f} | {r_tok/max(1.0,g_tok):6.2f}x | {r_tok/max(1.0,th_tok):6.2f}x | std={100*r_std:.2f}%")
    out_rows.append({"name": f"Abl: RandomGate ({int(round(100*ex70/len(records)))}% exit)", "acc": r_acc, "solved": int(round(r_acc * len(records))), "mean_toks": r_tok, "tok_mult_greedy": r_tok / max(1.0, g_tok), "tok_mult_think": r_tok / max(1.0, th_tok), "notes": f"std={100*r_std:.2f}%"})

    # McNemar exact tests
    by_name = {name: (ps, float(np.mean(ts))) for name, ps, ts, _ in rows}
    print("\n================ GSM8K EXACT PAIRED MCNEMAR TESTS ================")
    mcnemar_out = []
    for a_n, b_n in [
        ("Math-SCEB-Gate60  (q60,PAL+Th)", "Greedy Fast CoT (N=1)"),
        ("Math-SCEB-Gate60  (q60,PAL+Th)", "Self-Consistency Maj@8"),
        ("Math-SCEB-Gate60  (q60,PAL+Th)", "BF-Always-Think (256+160)"),
        ("Math-SCEB-Opt40   (q40,PAL+Th)", "Greedy Fast CoT (N=1)"),
        ("Math-SCEB-Opt40   (q40,PAL+Th)", "Self-Consistency Maj@8"),
        ("Math-SCEB-Opt40   (q40,PAL+Th)", "BF-Always-Think (256+160)"),
        ("Math-SCEB-Full    (q50,PAL+Th)", "Self-Consistency Maj@8"),
        ("Math-SCEB-Full    (q50,PAL+Th)", "BF-Always-Think (256+160)"),
    ]:
        if a_n in by_name and b_n in by_name:
            ao, bo, pv = mcnemar_exact_p(by_name[a_n][0], by_name[b_n][0])
            sav = by_name[b_n][1] / max(1.0, by_name[a_n][1])
            print(f"  {a_n:30s} vs {b_n:28s}: wins={ao:2d}, losses={bo:2d}, p={pv:.4f} | token savings={sav:.2f}x")
            mcnemar_out.append({"a": a_n, "b": b_n, "a_only": ao, "b_only": bo, "p_exact": pv, "tok_savings_vs_b": sav})

    res_dir = os.path.join(base_dir, "results")
    os.makedirs(res_dir, exist_ok=True)
    out_json = os.path.join(res_dir, f"gsm8k_{model_slug}_{args.out_tag}.json")
    with open(out_json, "w") as f:
        json.dump(
            {
                "model": args.model,
                "n_problems": len(records),
                "auroc": {"nll_mean": auroc_m, "nll_max": auroc_max, "sympy_plus_nll": auroc_c},
                "rows": out_rows,
                "mcnemar": mcnemar_out,
            },
            f,
            indent=2,
        )
    print(f"\nSaved GSM8K results -> {out_json}")


if __name__ == "__main__":
    main()
