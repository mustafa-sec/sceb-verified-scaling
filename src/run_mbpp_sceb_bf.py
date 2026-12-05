"""Public-Only-Selection MBPP-Sanitized Paired Test-Time Scaling Harness (SCEB-BF):
  - Exposes ONLY (prompt, test_list[0]) as public specification + 1 public example.
  - Evaluates ALL assertions (test_list[0:] including sealed test_list[1:]) inside HiddenOracle.
    Final pass requires passing every assertion in test_list. Selection and unsupervised quantile
    calibration never read hidden grades, though offline rollout caches store hidden pass bits
    alongside public features for deterministic replay.
  - Benchmarks: Greedy Fast (N=1), BoN-PubLogP (N=2,4,8), BoN-PubMV (N=4,8), Refine Fast (K=2),
    BF-Always-Think (256+224), SCEB-BF (PubOnly, Lite q85, Fast q75, Balanced q65), and
    Controlled Ablations (No-EntGate, AnchoredRep, No-FastRep, No-PubCheck, RandomGate 1000 trials).
  - Saves both summary JSON and raw per-problem paired outcomes JSON for independent Python 3.9.6 verification.
"""

from __future__ import annotations

import argparse
import ast
import collections
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq

from mlx_engine import (
    GenSample,
    MLXEngine,
    make_adversarial_inputs_prompt,
    make_code_prompt,
    make_repair_prompt,
    parse_probe_expressions,
)
from run_humaneval_sceb import (
    _cluster_by_behavior,
    _eval_bon_logprob,
    _eval_bon_mv,
    _pick_best_logprob,
    compute_auroc,
    mcnemar_exact_p,
)
from run_humaneval_sceb_bf import _better, bootstrap_ci_diff, eval_random_gate_bf
from sandbox import (
    HiddenOracle,
    PublicProblem,
    _run_sandbox_payload,
    check_syntax,
    extract_python_code,
    probe_candidate,
    probe_candidates_parallel,
)


def _infer_entry_point(test_stmt: str, canonical_code: str) -> str:
    """Infer target function name from public example assert `test_list[0]` via AST,
    with a canonical-solution regex fallback (unused across all 120 selected MBPP items)."""
    try:
        tree = ast.parse(test_stmt)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                name = node.func.id
                if name not in {"set", "list", "tuple", "dict", "abs", "round", "int", "float", "str", "bool", "len", "sorted", "math", "all", "any"}:
                    return name
    except SyntaxError:
        pass
    m = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", canonical_code)
    return m.group(1) if m else "solution"


def load_mbpp_sanitized(parquet_path: str, limit: int = 120) -> Tuple[List[PublicProblem], Dict[str, HiddenOracle], Dict[str, List[str]]]:
    """Load unmodified MBPP-Sanitized test split with strict public/hidden separation."""
    tbl = pq.read_table(parquet_path)
    pubs: List[PublicProblem] = []
    oracles: Dict[str, HiddenOracle] = {}
    imports_map: Dict[str, List[str]] = {}
    for i in range(min(limit, tbl.num_rows)):
        tid = f"MBPP/{tbl['task_id'][i].as_py()}"
        desc = str(tbl["prompt"][i].as_py()).strip()
        canon = str(tbl["code"][i].as_py()).strip()
        t_imports = list(tbl["test_imports"][i].as_py() or [])
        t_list = [str(s).strip() for s in (tbl["test_list"][i].as_py() or []) if str(s).strip()]
        if len(t_list) < 2:
            continue
        ep = _infer_entry_point(t_list[0], canon)
        imp_prefix = ("\n".join(t_imports) + "\n\n") if t_imports else ""
        # Public prompt exposes ONLY description + 1 public example assert test_list[0]!
        pub_prompt = (
            f"{imp_prefix}# Task: {desc}\n"
            f"# Public example test (your function MUST match this name and signature):\n"
            f"#   {t_list[0]}\n"
        )
        # Public assert includes imports + ONLY test_list[0]
        pub_asserts = tuple(t_imports + [t_list[0]])
        # Hidden test script runs imports + ALL assertions in test_list (including sealed test_list[1:])
        hidden_script = "\n".join(t_imports + t_list) + "\n"
        pubs.append(PublicProblem(tid, pub_prompt, ep, pub_asserts))
        oracles[tid] = HiddenOracle(tid, hidden_script, ep, canon)
        imports_map[tid] = t_imports
    return pubs, oracles, imports_map


def eval_mbpp_hidden(code: str, oracle: HiddenOracle, timeout: float = 2.0) -> Tuple[bool, Optional[str]]:
    syn_ok, syn_err = check_syntax(code)
    if not syn_ok:
        return False, syn_err
    # Reuse sandbox worker in behavior_probe mode over ALL test_list statements!
    stmts = [ln.strip() for ln in oracle.test_code.splitlines() if ln.strip()]
    res = _run_sandbox_payload(
        {"mode": "behavior_probe", "code": code, "public_asserts": stmts, "probe_exprs": []},
        timeout=timeout,
    )
    if res is None:
        return False, "TimeoutExpired"
    if not res.get("compile_ok", False):
        return False, res.get("error", "CompileError")
    passed = int(res.get("pub_passed", 0))
    total = int(res.get("pub_total", len(stmts)))
    return (passed == total and total > 0), res.get("first_fail")


def extract_mbpp_code(raw_text: str, entry_point: str, test_imports: List[str]) -> str:
    text = raw_text.strip()
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    elif "<think>" in text:
        return "pass\n"
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    fences = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if fences:
        chosen = None
        for blk in fences:
            if f"def {entry_point}" in blk:
                chosen = blk
                break
        text = chosen if chosen is not None else max(fences, key=len)
    elif "```" in text:
        parts = text.split("```")
        after = parts[1] if len(parts) > 1 else parts[0]
        after = re.sub(r"^(?:python|py)\s*\n", "", after)
        text = after if after.strip() else parts[0]
    imp_hdr = ("\n".join(test_imports) + "\n") if test_imports else ""
    return imp_hdr + text.strip() + "\n"


def _eval_cand_mbpp(
    gs: GenSample,
    p: PublicProblem,
    adv_exprs: List[str],
    oc: HiddenOracle,
    t_imports: List[str],
) -> Dict[str, Any]:
    code = extract_mbpp_code(gs.text, p.entry_point, t_imports)
    sig = probe_candidate(code, p.public_asserts, adv_exprs, timeout=1.8)
    hok, _ = eval_mbpp_hidden(code, oc, timeout=2.0)
    return {
        "code": code,
        "n_tokens": gs.n_tokens,
        "nll_mean": round(gs.nll_mean, 5),
        "nll_max": round(gs.nll_max, 5),
        "syntax_ok": sig.syntax_ok,
        "pub_passed": sig.public_passed,
        "pub_total": sig.public_total,
        "pub_all": sig.public_all_passed,
        "first_pub_fail": sig.first_public_failure,
        "adv_outputs": [[ok, val] for ok, val in sig.probe_outputs],
        "sealed_hidden_pass": bool(hok),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3-1.7B-4bit")
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--n-samples", type=int, default=7)
    ap.add_argument("--max-code-tokens", type=int, default=224)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out-tag", default="san120_bf")
    args = ap.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    parquet = os.path.join(base_dir, "data", "mbpp_sanitized_test.parquet")
    pubs, oracles, imports_map = load_mbpp_sanitized(parquet, limit=args.limit)

    # Zero-leakage sanity verification before any generation!
    with ThreadPoolExecutor(max_workers=6) as ex:
        canon_ok = sum(1 for ok, _ in ex.map(lambda p: eval_mbpp_hidden(oracles[p.task_id].canonical_solution, oracles[p.task_id]), pubs) if ok)
        dummy_ok = sum(1 for ok, _ in ex.map(lambda p: eval_mbpp_hidden(f"def {p.entry_point}(*a, **k): return None\n", oracles[p.task_id]), pubs) if ok)
    print(f"[MBPP SANITY] Loaded N={len(pubs)} problems | Canonical pass={canon_ok}/{len(pubs)} | Dummy pass={dummy_ok}/{len(pubs)}", flush=True)

    model_slug = args.model.split("/")[-1].lower().replace(".", "_")
    cache_dir = os.path.join(base_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    rollout_cache = os.path.join(cache_dir, f"mbpp_{model_slug}_rollouts.jsonl")
    fast_rep_cache = os.path.join(cache_dir, f"mbpp_{model_slug}_fast_repairs.json")
    bf256_cache = os.path.join(cache_dir, f"mbpp_{model_slug}_bf_think256.json")
    anch_cache = os.path.join(cache_dir, f"mbpp_{model_slug}_bf_anchored256.json")

    eng = MLXEngine(args.model, batch_size=args.batch)

    # 1. Collect paired rollout bank (1 greedy + n_samples diverse + adv_inputs)
    existing: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(rollout_cache):
        with open(rollout_cache) as f:
            for ln in f:
                if ln.strip():
                    rec = json.loads(ln)
                    existing[rec["task_id"]] = rec
        print(f"[CACHE] Loaded {len(existing)} MBPP problems", flush=True)

    todo = [p for p in pubs if p.task_id not in existing]
    if todo:
        t0 = time.time()
        print(f"[COLLECT MBPP] Generating paired bank for {len(todo)} problems (1 greedy + {args.n_samples} samp + adv)...", flush=True)
        code_prompts = [make_code_prompt(eng, p, enable_thinking=False) for p in todo]
        greedy_res = eng.generate_batch(code_prompts, max_tokens=args.max_code_tokens, temp=0.0, seed=42)
        print(f"  [1/3] Greedy done: {sum(g.n_tokens for g in greedy_res)} toks in {time.time()-t0:.1f}s", flush=True)
        t1 = time.time()
        adv_prompts = [make_adversarial_inputs_prompt(eng, p) for p in todo]
        adv_res = eng.generate_batch(adv_prompts, max_tokens=144, temp=0.0, seed=43)
        print(f"  [2/3] Adv inputs done: {sum(g.n_tokens for g in adv_res)} toks in {time.time()-t1:.1f}s", flush=True)

        t2 = time.time()
        probs_per_chunk = max(1, args.batch // max(1, args.n_samples))
        with open(rollout_cache, "a") as fout:
            for c_start in range(0, len(todo), probs_per_chunk):
                chunk_p = todo[c_start : c_start + probs_per_chunk]
                chunk_prompts: List[str] = []
                for j in range(len(chunk_p)):
                    chunk_prompts.extend([code_prompts[c_start + j]] * args.n_samples)
                chunk_samps = eng.generate_batch(chunk_prompts, max_tokens=args.max_code_tokens, temp=0.7, top_p=0.95, seed=3000 + c_start)
                for j, p in enumerate(chunk_p):
                    idx = c_start + j
                    samps = chunk_samps[j * args.n_samples : (j + 1) * args.n_samples]
                    g = greedy_res[idx]
                    imps = imports_map[p.task_id]
                    g_code = extract_mbpp_code(g.text, p.entry_point, imps)
                    s_codes = [extract_mbpp_code(s.text, p.entry_point, imps) for s in samps]
                    adv_exprs = parse_probe_expressions(adv_res[idx].text, p.entry_point, max_exprs=8)
                    all_codes = [g_code] + s_codes
                    sigs = probe_candidates_parallel(all_codes, p.public_asserts, adv_exprs, timeout=1.8, max_workers=6)
                    oc = oracles[p.task_id]
                    with ThreadPoolExecutor(max_workers=6) as ex:
                        hids = list(ex.map(lambda c: eval_mbpp_hidden(c, oc, timeout=2.0), all_codes))

                    def _pk(gs: GenSample, code: str, sig, hid):
                        return {
                            "code": code,
                            "n_tokens": gs.n_tokens,
                            "nll_mean": round(gs.nll_mean, 5),
                            "nll_max": round(gs.nll_max, 5),
                            "syntax_ok": sig.syntax_ok,
                            "pub_passed": sig.public_passed,
                            "pub_total": sig.public_total,
                            "pub_all": sig.public_all_passed,
                            "first_pub_fail": sig.first_public_failure,
                            "adv_outputs": [[ok, val] for ok, val in sig.probe_outputs],
                            "sealed_hidden_pass": bool(hid[0]),
                        }

                    rec = {
                        "task_id": p.task_id,
                        "entry_point": p.entry_point,
                        "n_pub_asserts": len(p.public_asserts),
                        "adv_exprs": adv_exprs,
                        "adv_tokens": adv_res[idx].n_tokens,
                        "greedy": _pk(g, g_code, sigs[0], hids[0]),
                        "samples": [_pk(samps[k], s_codes[k], sigs[1 + k], hids[1 + k]) for k in range(args.n_samples)],
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    existing[p.task_id] = rec
                    if (idx + 1) % 12 == 0 or (idx + 1) == len(todo):
                        g_ok = sum(1 for r in existing.values() if r["greedy"]["sealed_hidden_pass"])
                        any_ok = sum(1 for r in existing.values() if r["greedy"]["sealed_hidden_pass"] or any(s["sealed_hidden_pass"] for s in r["samples"]))
                        print(f"  [3/3] {idx+1:3d}/{len(todo)} ({time.time()-t2:5.1f}s) | Greedy={g_ok}/{len(existing)} ({100*g_ok/len(existing):.1f}%) | Oracle Pass@8={any_ok}/{len(existing)} ({100*any_ok/len(existing):.1f}%)", flush=True)

    records = [existing[p.task_id] for p in pubs]
    rec_map = {r["task_id"]: r for r in records}
    pub_map = {p.task_id: p for p in pubs}

    # 2. Tier-1 Fast 1-Shot Counterexample Repairs ONLY on fast-greedy PubFails
    fast_rep: Dict[str, Any] = json.load(open(fast_rep_cache)) if os.path.exists(fast_rep_cache) else {}
    fr_todo = [p for p in pubs if p.task_id not in fast_rep and not (rec_map[p.task_id]["greedy"]["syntax_ok"] and rec_map[p.task_id]["greedy"]["pub_all"])]
    if fr_todo:
        t0 = time.time()
        print(f"[MBPP FAST REPAIR] 1-shot fast repair on {len(fr_todo)} PubFails...", flush=True)
        rprompts = [make_repair_prompt(eng, p, rec_map[p.task_id]["greedy"]["code"], rec_map[p.task_id]["greedy"]["first_pub_fail"] or "Syntax/runtime error", enable_thinking=False) for p in fr_todo]
        rgens = eng.generate_batch(rprompts, max_tokens=args.max_code_tokens, temp=0.0, seed=7000)
        for p, gs in zip(fr_todo, rgens):
            fast_rep[p.task_id] = _eval_cand_mbpp(gs, p, rec_map[p.task_id]["adv_exprs"], oracles[p.task_id], imports_map[p.task_id])
        with open(fast_rep_cache, "w") as f:
            json.dump(fast_rep, f)
        print(f"  Fast repair done in {time.time()-t0:.1f}s | fixed={sum(1 for p in fr_todo if fast_rep[p.task_id]['sealed_hidden_pass'])}/{len(fr_todo)}", flush=True)

    # 3. Clean-Slate Budget-Forced Always-Thinking (B=256+224) across ALL problems
    bf_think: Dict[str, Any] = json.load(open(bf256_cache)) if os.path.exists(bf256_cache) else {}
    bf_todo = [p for p in pubs if p.task_id not in bf_think]
    if bf_todo:
        t0 = time.time()
        print(f"[MBPP BF-THINK 256+224] Collecting for {len(bf_todo)} problems...", flush=True)
        for start in range(0, len(bf_todo), 32):
            chunk = bf_todo[start : start + 32]
            prompts = [make_code_prompt(eng, p, enable_thinking=True) for p in chunk]
            gens = eng.generate_budget_forced(prompts, think_budget=256, answer_budget=224, temp=0.0, seed=101 + start)
            for p, gs in zip(chunk, gens):
                bf_think[p.task_id] = _eval_cand_mbpp(gs, p, rec_map[p.task_id]["adv_exprs"], oracles[p.task_id], imports_map[p.task_id])
            with open(bf256_cache, "w") as f:
                json.dump(bf_think, f)
            dp = [bf_think[p.task_id]["sealed_hidden_pass"] for p in pubs if p.task_id in bf_think]
            dt = [bf_think[p.task_id]["n_tokens"] for p in pubs if p.task_id in bf_think]
            print(f"  [BF-THINK {min(len(bf_todo), start+len(chunk)):3d}/{len(bf_todo)} t={time.time()-t0:5.1f}s] Pass@1={sum(dp)}/{len(dp)} ({100*np.mean(dp):.1f}%) | MeanToks={np.mean(dt):.1f}", flush=True)

    # 4. Controlled Ablation: Buggy-Code-Anchored BF-Think Repair (B=256+224) on fast-greedy PubFails
    anch: Dict[str, Any] = json.load(open(anch_cache)) if os.path.exists(anch_cache) else {}
    an_todo = [p for p in pubs if p.task_id not in anch and not (rec_map[p.task_id]["greedy"]["syntax_ok"] and rec_map[p.task_id]["greedy"]["pub_all"])]
    if an_todo:
        t0 = time.time()
        print(f"[MBPP ANCHORED BF-REPAIR 256+224] Running on {len(an_todo)} PubFails...", flush=True)
        for start in range(0, len(an_todo), 32):
            chunk = an_todo[start : start + 32]
            prompts = [make_repair_prompt(eng, p, rec_map[p.task_id]["greedy"]["code"], rec_map[p.task_id]["greedy"]["first_pub_fail"] or "Syntax/runtime error", enable_thinking=True) for p in chunk]
            gens = eng.generate_budget_forced(prompts, think_budget=256, answer_budget=224, temp=0.0, seed=202 + start)
            for p, gs in zip(chunk, gens):
                anch[p.task_id] = _eval_cand_mbpp(gs, p, rec_map[p.task_id]["adv_exprs"], oracles[p.task_id], imports_map[p.task_id])
            with open(anch_cache, "w") as f:
                json.dump(anch, f)
        print(f"  Anchored BF-Repair done in {time.time()-t0:.1f}s | fixed={sum(1 for p in an_todo if anch[p.task_id]['sealed_hidden_pass'])}/{len(an_todo)}", flush=True)

    # ---- Calibration & Cognitive Anchoring Diagnostics ----
    fail_y = [0 if r["greedy"]["sealed_hidden_pass"] else 1 for r in records]
    auroc_mean = compute_auroc(fail_y, [r["greedy"]["nll_mean"] for r in records])
    auroc_comb = compute_auroc(fail_y, [(10.0 if not (r["greedy"]["syntax_ok"] and r["greedy"]["pub_all"]) else 0.0) + r["greedy"]["nll_mean"] for r in records])
    pub_fails = [r for r in records if not (r["greedy"]["syntax_ok"] and r["greedy"]["pub_all"])]
    pub_fails_wrong = [r for r in pub_fails if not r["greedy"]["sealed_hidden_pass"]]
    already_pass_ids = [r["task_id"] for r in pub_fails if r["greedy"]["sealed_hidden_pass"]]
    fast_pass = sum(1 for r in pub_fails if r["task_id"] in fast_rep and fast_rep[r["task_id"]]["sealed_hidden_pass"])
    anch_pass = sum(1 for r in pub_fails if anch[r["task_id"]]["sealed_hidden_pass"])
    clean_pass = sum(1 for r in pub_fails if bf_think[r["task_id"]]["sealed_hidden_pass"])
    fast_true_fix = sum(1 for r in pub_fails_wrong if r["task_id"] in fast_rep and fast_rep[r["task_id"]]["sealed_hidden_pass"])
    anch_true_fix = sum(1 for r in pub_fails_wrong if anch[r["task_id"]]["sealed_hidden_pass"])
    clean_true_fix = sum(1 for r in pub_fails_wrong if bf_think[r["task_id"]]["sealed_hidden_pass"])
    ao_ca, bo_ca, p_ca = mcnemar_exact_p(
        [bf_think[r["task_id"]]["sealed_hidden_pass"] for r in pub_fails],
        [anch[r["task_id"]]["sealed_hidden_pass"] for r in pub_fails],
    )
    fast_mt = float(np.mean([fast_rep[r["task_id"]]["n_tokens"] for r in pub_fails if r["task_id"] in fast_rep])) if pub_fails else 0.0
    anch_mt = float(np.mean([anch[r["task_id"]]["n_tokens"] for r in pub_fails])) if pub_fails else 0.0
    clean_mt = float(np.mean([bf_think[r["task_id"]]["n_tokens"] for r in pub_fails])) if pub_fails else 0.0
    print("\n================ MBPP-SANITIZED DIAGNOSTICS ================")
    print(f"Benchmark: MBPP-Sanitized (N={len(records)}) | Model: {args.model}")
    print(f"Zero-Token AUROC: nll_mean={auroc_mean:.3f} | pub_fail+nll_mean={auroc_comb:.3f}")
    print(f"Fast-Greedy PubFails Caught: {len(pub_fails)}/{len(records)} (of which {len(pub_fails_wrong)} failed hidden tests)")
    print(f"Cognitive Anchoring Comparison on {len(pub_fails)} PubFails (same BF-256+224 cap):")
    print(f"  Fast 1-shot Repair (mean {fast_mt:.2f}t):            post-attempt {fast_pass:2d}/{len(pub_fails)} ({100*fast_pass/max(1,len(pub_fails)):.1f}%) | true fixes {fast_true_fix:2d}/{len(pub_fails_wrong)}")
    print(f"  Anchored BF-Think Repair (mean {anch_mt:.2f}t):      post-attempt {anch_pass:2d}/{len(pub_fails)} ({100*anch_pass/max(1,len(pub_fails)):.1f}%) | true fixes {anch_true_fix:2d}/{len(pub_fails_wrong)}")
    print(f"  Clean-Slate BF-Think (mean {clean_mt:.2f}t):         post-attempt {clean_pass:2d}/{len(pub_fails)} ({100*clean_pass/max(1,len(pub_fails)):.1f}%) | true fixes {clean_true_fix:2d}/{len(pub_fails_wrong)} [McNemar: +{ao_ca}/-{bo_ca}, p={p_ca:.4f}]")

    # Unsupervised quantiles over PubOK fast drafts of the unlabeled evaluation cohort (no hidden labels read)
    pub_ok_nlls = [r["greedy"]["nll_mean"] for r in records if r["greedy"]["syntax_ok"] and r["greedy"]["pub_all"]]
    q65 = float(np.quantile(pub_ok_nlls, 0.65))
    q75 = float(np.quantile(pub_ok_nlls, 0.75))
    q85 = float(np.quantile(pub_ok_nlls, 0.85))

    def _run_sceb(name: str, tau: float, use_ent=True, use_pub=True, use_fr=True, clean=True) -> Dict[str, Any]:
        ps, ts = [], []
        st = collections.Counter()
        for r in records:
            tid = r["task_id"]; g = r["greedy"]; spent = g["n_tokens"]; best = g
            g_pub_ok = bool(g["syntax_ok"] and g["pub_all"]) if use_pub else bool(g["syntax_ok"])
            if use_ent and g_pub_ok and g["nll_mean"] <= tau:
                st["early_exit"] += 1
                ps.append(bool(g["sealed_hidden_pass"])); ts.append(int(spent)); continue
            if use_pub and not g_pub_ok and use_fr and tid in fast_rep:
                rp = fast_rep[tid]; spent += rp["n_tokens"]
                if _better(rp, best) >= 0: best = rp
                if rp["syntax_ok"] and rp["pub_all"]:
                    st["tier1_fast_rep_exit"] += 1
                    ps.append(bool(rp["sealed_hidden_pass"])); ts.append(int(spent)); continue
            st["tier2_bf_think"] += 1
            th = anch[tid] if ((not clean) and (not g_pub_ok) and (tid in anch)) else bf_think[tid]
            spent += th["n_tokens"]
            cmp = _better(th, best)
            chosen = th if cmp >= 0 else best
            ps.append(bool(chosen["sealed_hidden_pass"])); ts.append(int(spent))
        return {"name": name, "pass1": float(np.mean(ps)), "mean_toks": float(np.mean(ts)), "passes": ps, "toks": ts, "stats": dict(st)}

    all_rows: List[Dict[str, Any]] = []
    for N in [1, 2, 4, 8]:
        all_rows.append(_eval_bon_logprob(records, N))
    for N in [4, 8]:
        all_rows.append(_eval_bon_mv(records, N))
    # Refine (K=2)
    ref_p, ref_t = [], []
    for r in records:
        pool = [r["greedy"]] + ([fast_rep[r["task_id"]]] if r["task_id"] in fast_rep else [])
        ch = _pick_best_logprob(pool)
        ref_p.append(bool(ch["sealed_hidden_pass"])); ref_t.append(int(sum(c["n_tokens"] for c in pool)))
    all_rows.append({"name": "Refine (K=2)", "pass1": float(np.mean(ref_p)), "mean_toks": float(np.mean(ref_t)), "passes": ref_p, "toks": ref_t, "stats": {}})
    bf_p = [bool(bf_think[r["task_id"]]["sealed_hidden_pass"]) for r in records]
    bf_t = [int(bf_think[r["task_id"]]["n_tokens"]) for r in records]
    all_rows.append({"name": "BF-Always-Think (256+224)", "pass1": float(np.mean(bf_p)), "mean_toks": float(np.mean(bf_t)), "passes": bf_p, "toks": bf_t, "stats": {}})

    for cfg in [
        ("SCEB-BF PubOnly  (PubFail only)", 1e9, True, True, True, True),
        ("SCEB-BF Lite     (q85)", q85, True, True, True, True),
        ("SCEB-BF Fast     (q75)", q75, True, True, True, True),
        ("SCEB-BF Balanced (q65)", q65, True, True, True, True),
        ("Abl: No-EntGate  (always esc)", -1.0, False, True, True, True),
        ("Abl: AnchoredRep (q65,buggy)", q65, True, True, True, False),
        ("Abl: No-FastRep  (q65,no T1)", q65, True, True, False, True),
        ("Abl: No-PubCheck (q65,NLL only)", q65, True, False, False, True),
    ]:
        all_rows.append(_run_sceb(*cfg))

    bal_row = next(r for r in all_rows if r["name"].startswith("SCEB-BF Balanced"))
    ex_rate = bal_row["stats"].get("early_exit", 0) / max(1, len(records))
    all_rows.append(eval_random_gate_bf(records, bf_think, ex_rate, n_trials=1000))

    print("\n================ MBPP-SANITIZED EXACT MATCHED-TOKEN PARETO TABLE ================")
    print(f"{'Method':32s} | {'Pass@1':>8s} | {'Solved':>7s} | {'MeanToks':>9s} | {'vsGrdy':>7s} | {'vsBFTh':>7s} | {'Notes'}")
    print("-" * 110)
    g_tok = all_rows[0]["mean_toks"]
    bf_tok = float(np.mean(bf_t))
    for row in all_rows:
        sol = sum(1 for x in row["passes"] if x) if row["passes"] else int(round(row["pass1"] * len(records)))
        st = row.get("stats", {})
        notes = f"exit={st.get('early_exit',0)} t1Ex={st.get('tier1_fast_rep_exit',0)} t2Th={st.get('tier2_bf_think',0)}" if ("early_exit" in st or "tier2_bf_think" in st) else (f"std={100*st['std_pass1']:.2f}%" if "std_pass1" in st else "")
        print(f"{row['name']:32s} | {100*row['pass1']:7.2f}% | {sol:3d}/{len(records):<3d} | {row['mean_toks']:9.1f} | {row['mean_toks']/max(1.0,g_tok):6.2f}x | {row['mean_toks']/max(1.0,bf_tok):6.2f}x | {notes}")

    by_name = {r["name"]: r for r in all_rows if r["passes"]}
    print("\n================ MBPP EXACT MCNEMAR & 95% BOOTSTRAP CIs ================")
    stat_rows = []
    for a_n, b_n in [
        ("SCEB-BF PubOnly  (PubFail only)", "BoN-PubLogP (N=1)"),
        ("SCEB-BF PubOnly  (PubFail only)", "BoN-PubMV (N=8)"),
        ("SCEB-BF PubOnly  (PubFail only)", "BF-Always-Think (256+224)"),
        ("SCEB-BF Lite     (q85)", "BoN-PubMV (N=8)"),
        ("SCEB-BF Lite     (q85)", "BF-Always-Think (256+224)"),
        ("SCEB-BF Balanced (q65)", "BoN-PubLogP (N=1)"),
        ("SCEB-BF Balanced (q65)", "BoN-PubMV (N=8)"),
        ("SCEB-BF Balanced (q65)", "BF-Always-Think (256+224)"),
        ("SCEB-BF Balanced (q65)", "Abl: AnchoredRep (q65,buggy)"),
    ]:
        ra, rb = by_name[a_n], by_name[b_n]
        ao, bo, pv = mcnemar_exact_p(ra["passes"], rb["passes"])
        ci = bootstrap_ci_diff(ra["passes"], rb["passes"], ra["toks"], rb["toks"])
        print(f"  {a_n:30s} vs {b_n:28s}: +{ao:2d}/-{bo:2d} (p={pv:.4f}) | dAcc={ci['acc_diff_pp']:+5.2f}pp {ci['acc_diff_ci95_pp']} | Sav={ci['tok_savings_x']:.2f}x {ci['tok_savings_ci95_x']}")
        stat_rows.append({"a": a_n, "b": b_n, "a_only": ao, "b_only": bo, "p_exact": pv, **ci})

    res_dir = os.path.join(base_dir, "results")
    os.makedirs(res_dir, exist_ok=True)
    out_json = os.path.join(res_dir, f"mbpp_{model_slug}_{args.out_tag}.json")
    with open(out_json, "w") as f:
        json.dump(
            {
                "benchmark": f"MBPP-Sanitized-{len(records)}",
                "model": args.model,
                "n_problems": len(records),
                "auroc": {"nll_mean": auroc_mean, "pub_plus_nll": auroc_comb},
                "cognitive_anchoring_on_pubfails": {
                    "n_pub_fail": len(pub_fails),
                    "n_pub_fail_hidden_wrong": len(pub_fails_wrong),
                    "n_pub_fail_already_hidden_pass": len(already_pass_ids),
                    "already_hidden_pass_task_ids": already_pass_ids,
                    "fast_1shot_post_attempt_pass": fast_pass,
                    "anchored_bf256_post_attempt_pass": anch_pass,
                    "clean_slate_bf256_post_attempt_pass": clean_pass,
                    "fast_1shot_wrong_to_correct": fast_true_fix,
                    "anchored_bf256_wrong_to_correct": anch_true_fix,
                    "clean_slate_bf256_wrong_to_correct": clean_true_fix,
                    "mcnemar_clean_vs_anchored": {"clean_only": ao_ca, "anch_only": bo_ca, "p_exact": p_ca},
                },
                "quantiles_pub_ok": {"q65": q65, "q75": q75, "q85": q85},
                "rows": [
                    {
                        "name": r["name"],
                        "pass1": r["pass1"],
                        "solved": sum(1 for x in r["passes"] if x) if r["passes"] else int(round(r["pass1"] * len(records))),
                        "mean_toks": r["mean_toks"],
                        "tok_mult_greedy": r["mean_toks"] / max(1.0, g_tok),
                        "tok_mult_bf_think": r["mean_toks"] / max(1.0, bf_tok),
                        "stats": r.get("stats", {}),
                    }
                    for r in all_rows
                ],
                "stats_tests": stat_rows,
            },
            f,
            indent=2,
        )
    paired_json = os.path.join(res_dir, f"paired_outcomes_mbpp{len(records)}_{model_slug}.json")
    with open(paired_json, "w") as f:
        json.dump(
            {
                "benchmark": f"MBPP-Sanitized-{len(records)}",
                "model": args.model,
                "task_ids": [r["task_id"] for r in records],
                "greedy_nll_mean": [r["greedy"]["nll_mean"] for r in records],
                "greedy_nll_max": [r["greedy"]["nll_max"] for r in records],
                "greedy_pub_ok": [int(r["greedy"]["syntax_ok"] and r["greedy"]["pub_all"]) for r in records],
                "pubfail_anchoring": {
                    "task_ids": [r["task_id"] for r in pub_fails],
                    "greedy_hidden_pass": [int(r["greedy"]["sealed_hidden_pass"]) for r in pub_fails],
                    "fast_1shot_pass": [int(r["task_id"] in fast_rep and fast_rep[r["task_id"]]["sealed_hidden_pass"]) for r in pub_fails],
                    "anchored_bf256_pass": [int(anch[r["task_id"]]["sealed_hidden_pass"]) for r in pub_fails],
                    "clean_slate_bf256_pass": [int(bf_think[r["task_id"]]["sealed_hidden_pass"]) for r in pub_fails],
                    "fast_1shot_tokens": [int(fast_rep[r["task_id"]]["n_tokens"]) if r["task_id"] in fast_rep else 0 for r in pub_fails],
                    "anchored_bf256_tokens": [int(anch[r["task_id"]]["n_tokens"]) for r in pub_fails],
                    "clean_slate_bf256_tokens": [int(bf_think[r["task_id"]]["n_tokens"]) for r in pub_fails],
                },
                "methods": {
                    r["name"]: {"passes": [int(x) for x in r["passes"]], "tokens": [int(t) for t in r["toks"]]}
                    for r in all_rows
                    if r["passes"]
                },
            },
            f,
        )
    print(f"\nSaved MBPP summary -> {out_json}\nSaved MBPP paired outcomes -> {paired_json}")


if __name__ == "__main__":
    main()
