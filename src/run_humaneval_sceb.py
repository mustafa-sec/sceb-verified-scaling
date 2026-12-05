"""Full Paired HumanEval Test-Time Scaling Harness:
Greedy vs BoN-LogProb vs BoN-MV vs BoN-CodeT vs Refine-K vs SCEB (Ours) + Ablations.

PROTOCOL NOTES:
  1. Public-only selection: ranking, clustering, and unsupervised quantile calibration never
     read hidden grades. During offline rollout collection, candidates are graded against
     HiddenOracle and cached alongside public features for deterministic replay.
  2. Exact generated-token accounting: every generated token (code, test-synth, diff-oracle,
     repair) is counted using exact tokenizer token_ids lengths (excluding input/prefill).
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from mlx_engine import (
    GenSample,
    MLXEngine,
    make_adversarial_inputs_prompt,
    make_code_prompt,
    make_codet_asserts_prompt,
    make_diff_oracle_prompt,
    make_repair_prompt,
    parse_codet_asserts,
    parse_diff_verdict,
    parse_probe_expressions,
)
from sandbox import (
    BehaviorSignature,
    HiddenOracle,
    PublicProblem,
    evaluate_hidden_oracle,
    extract_python_code,
    load_humaneval,
    probe_candidate,
    probe_candidates_parallel,
)


def compute_auroc(labels_pos_fail: List[int], scores: List[float]) -> float:
    """Exact rank-based AUROC (labels: 1 = greedy failed [hard], 0 = greedy passed [easy])."""
    pos = [s for y, s in zip(labels_pos_fail, scores) if y == 1]
    neg = [s for y, s in zip(labels_pos_fail, scores) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def mcnemar_exact_p(a_pass: List[bool], b_pass: List[bool]) -> Tuple[int, int, float]:
    """Return (a_only, b_only, two-sided exact binomial McNemar p-value)."""
    a_only = sum(1 for a, b in zip(a_pass, b_pass) if a and not b)
    b_only = sum(1 for a, b in zip(a_pass, b_pass) if b and not a)
    n = a_only + b_only
    if n == 0:
        return 0, 0, 1.0
    k = min(a_only, b_only)
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0
    return a_only, b_only, min(1.0, p)


def collect_rollout_bank(
    eng: MLXEngine,
    pubs: List[PublicProblem],
    oracles: Dict[str, HiddenOracle],
    cache_path: str,
    n_samples: int = 16,
    max_code_tokens: int = 320,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Generate & cache paired greedy + N_samples + adversarial inputs + CodeT asserts."""
    existing: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            for ln in f:
                if ln.strip():
                    rec = json.loads(ln)
                    existing[rec["task_id"]] = rec
        print(f"[CACHE] Loaded {len(existing)} existing problems from {cache_path}")

    todo = [p for p in pubs if p.task_id not in existing]
    if todo:
        t0 = time.time()
        print(f"[COLLECT] Generating paired bank for {len(todo)} problems (1 greedy + {n_samples} samp + adv_inputs + codet_asserts)...")

        # 1. Greedy N=1 (temp=0.0) across all todo problems in one batched pass!
        code_prompts = [make_code_prompt(eng, p) for p in todo]
        t_g = time.time()
        greedy_res = eng.generate_batch(code_prompts, max_tokens=max_code_tokens, temp=0.0, seed=seed)
        g_toks = sum(r.n_tokens for r in greedy_res)
        print(f"  [1/4] Greedy done: {len(todo)} gens, {g_toks} toks in {time.time()-t_g:.1f}s ({g_toks/max(0.1,time.time()-t_g):.1f} tok/s)")

        # 2. Adversarial edge-case input synthesis (pure inputs, ~50-80 toks)
        t_a = time.time()
        adv_prompts = [make_adversarial_inputs_prompt(eng, p) for p in todo]
        adv_res = eng.generate_batch(adv_prompts, max_tokens=160, temp=0.0, seed=seed + 1)
        a_toks = sum(r.n_tokens for r in adv_res)
        print(f"  [2/4] Adv inputs done: {a_toks} toks in {time.time()-t_a:.1f}s ({a_toks/max(0.1,time.time()-t_a):.1f} tok/s)")

        # 3. CodeT assert synthesis (for genuine SOTA CodeT baseline!)
        t_c = time.time()
        codet_prompts = [make_codet_asserts_prompt(eng, p) for p in todo]
        codet_res = eng.generate_batch(codet_prompts, max_tokens=200, temp=0.0, seed=seed + 2)
        c_toks = sum(r.n_tokens for r in codet_res)
        print(f"  [3/4] CodeT asserts done: {c_toks} toks in {time.time()-t_c:.1f}s ({c_toks/max(0.1,time.time()-t_c):.1f} tok/s)")

        # 4. N_samples diverse rollouts (temp=0.7, top_p=0.95), packed across problems to saturate batch_size!
        t_s = time.time()
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        probs_per_chunk = max(1, eng.batch_size // max(1, n_samples))
        with open(cache_path, "a") as fout:
            for c_start in range(0, len(todo), probs_per_chunk):
                chunk_p = todo[c_start : c_start + probs_per_chunk]
                chunk_prompts: List[str] = []
                for j in range(len(chunk_p)):
                    chunk_prompts.extend([code_prompts[c_start + j]] * n_samples)
                chunk_samps = eng.generate_batch(
                    chunk_prompts,
                    max_tokens=max_code_tokens,
                    temp=0.7,
                    top_p=0.95,
                    seed=seed + 1000 + c_start,
                )
                for j, p in enumerate(chunk_p):
                    idx = c_start + j
                    samps = chunk_samps[j * n_samples : (j + 1) * n_samples]
                    g = greedy_res[idx]
                    g_code = extract_python_code(g.text, p.prompt, p.entry_point)
                    s_codes = [extract_python_code(s.text, p.prompt, p.entry_point) for s in samps]
                    adv_exprs = parse_probe_expressions(adv_res[idx].text, p.entry_point, max_exprs=8)
                    ct_asserts = parse_codet_asserts(codet_res[idx].text, p.entry_point, max_exprs=8) if hasattr(parse_codet_asserts, "__kwdefaults__") and "max_exprs" in (parse_codet_asserts.__kwdefaults__ or {}) else parse_codet_asserts(codet_res[idx].text, p.entry_point, max_asserts=8)

                    all_codes = [g_code] + s_codes
                    sigs_adv = probe_candidates_parallel(all_codes, p.public_asserts, adv_exprs, timeout=1.8, max_workers=6)
                    ct_bool_exprs = [a[len("assert ") :].strip() for a in ct_asserts]
                    sigs_ct = (
                        probe_candidates_parallel(all_codes, (), ct_bool_exprs, timeout=1.8, max_workers=6)
                        if ct_bool_exprs
                        else [None] * len(all_codes)
                    )

                    oc = oracles[p.task_id]
                    with ThreadPoolExecutor(max_workers=6) as ex:
                        hidden_res = list(ex.map(lambda c: evaluate_hidden_oracle(c, oc, timeout=2.0), all_codes))

                    def _pack_cand(gs: GenSample, code: str, sig: BehaviorSignature, ct_sig: Optional[BehaviorSignature], hid: Tuple[bool, Optional[str]]):
                        ct_vec = []
                        if ct_sig is not None:
                            ct_vec = [(ok and out == "True") for ok, out in ct_sig.probe_outputs]
                        return {
                            "code": code,
                            "n_tokens": gs.n_tokens,
                            "nll_mean": round(gs.nll_mean, 5),
                            "nll_max": round(gs.nll_max, 5),
                            "nll_p95": round(gs.nll_p95, 5),
                            "syntax_ok": sig.syntax_ok,
                            "pub_passed": sig.public_passed,
                            "pub_total": sig.public_total,
                            "pub_all": sig.public_all_passed,
                            "first_pub_fail": sig.first_public_failure,
                            "adv_outputs": [[ok, val] for ok, val in sig.probe_outputs],
                            "codet_pass_vec": ct_vec,
                            "sealed_hidden_pass": bool(hid[0]),
                        }

                    rec = {
                        "task_id": p.task_id,
                        "entry_point": p.entry_point,
                        "n_pub_asserts": len(p.public_asserts),
                        "adv_exprs": adv_exprs,
                        "adv_tokens": adv_res[idx].n_tokens,
                        "codet_asserts": ct_asserts,
                        "codet_tokens": codet_res[idx].n_tokens,
                        "greedy": _pack_cand(g, g_code, sigs_adv[0], sigs_ct[0], hidden_res[0]),
                        "samples": [
                            _pack_cand(samps[k], s_codes[k], sigs_adv[1 + k], sigs_ct[1 + k], hidden_res[1 + k])
                            for k in range(n_samples)
                        ],
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    existing[p.task_id] = rec
                    if (idx + 1) % 8 == 0 or (idx + 1) == len(todo):
                        el = time.time() - t_s
                        g_ok = sum(1 for r in existing.values() if r["greedy"]["sealed_hidden_pass"])
                        any_ok = sum(
                            1
                            for r in existing.values()
                            if r["greedy"]["sealed_hidden_pass"] or any(s["sealed_hidden_pass"] for s in r["samples"])
                        )
                        print(
                            f"  [4/4] {idx+1:3d}/{len(todo)} ({el:5.1f}s) | Greedy Pass@1={g_ok}/{len(existing)} ({100*g_ok/len(existing):.1f}%) | Oracle Pass@{n_samples+1}={any_ok}/{len(existing)} ({100*any_ok/len(existing):.1f}%)",
                            flush=True,
                        )
        print(f"[COLLECT DONE] Total wall time: {time.time()-t0:.1f}s")

    return [existing[p.task_id] for p in pubs]


def _pick_best_logprob(cands: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Filter by syntax + max public asserts passed, then lowest nll_mean."""
    return min(
        cands,
        key=lambda c: (0 if c["syntax_ok"] else 1, -c["pub_passed"], c["nll_mean"]),
    )


def _cluster_by_behavior(cands: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Cluster candidates into exact behavioral equivalence classes on adv_outputs."""
    # First restrict to best syntax + public doctest tier
    valid = [c for c in cands if c["syntax_ok"]]
    if not valid:
        return [cands]
    max_pub = max(c["pub_passed"] for c in valid)
    tier = [c for c in valid if c["pub_passed"] == max_pub]
    groups: Dict[Tuple[Tuple[bool, str], ...], List[Dict[str, Any]]] = collections.defaultdict(list)
    for c in tier:
        sig = tuple((bool(o[0]), str(o[1])) for o in c["adv_outputs"])
        groups[sig].append(c)
    # Sort clusters by (size desc, non-exception outputs desc, best nll_mean asc)
    def _cl_key(cl: List[Dict[str, Any]]):
        ok_cnt = sum(1 for o in cl[0]["adv_outputs"] if o[0])
        best_nll = min(c["nll_mean"] for c in cl)
        return (-len(cl), -ok_cnt, best_nll)

    return sorted(groups.values(), key=_cl_key)


def _eval_bon_logprob(records: List[Dict[str, Any]], N: int) -> Dict[str, Any]:
    passes, toks = [], []
    for r in records:
        pool = [r["greedy"]] + r["samples"][: max(0, N - 1)]
        chosen = _pick_best_logprob(pool)
        passes.append(bool(chosen["sealed_hidden_pass"]))
        toks.append(sum(c["n_tokens"] for c in pool))
    return {"name": f"BoN-PubLogP (N={N})", "pass1": float(np.mean(passes)), "mean_toks": float(np.mean(toks)), "passes": passes, "toks": toks}


def _eval_bon_mv(records: List[Dict[str, Any]], N: int) -> Dict[str, Any]:
    passes, toks = [], []
    for r in records:
        pool = [r["greedy"]] + r["samples"][: max(0, N - 1)]
        clusters = _cluster_by_behavior(pool)
        chosen = min(clusters[0], key=lambda c: c["nll_mean"])
        passes.append(bool(chosen["sealed_hidden_pass"]))
        extra_t = r["adv_tokens"] if N > 1 else 0
        toks.append(sum(c["n_tokens"] for c in pool) + extra_t)
    return {"name": f"BoN-PubMV (N={N})", "pass1": float(np.mean(passes)), "mean_toks": float(np.mean(toks)), "passes": passes, "toks": toks}


def _eval_bon_codet(records: List[Dict[str, Any]], N: int) -> Dict[str, Any]:
    """Genuine CodeT dual-execution consensus: score(cluster) = |cluster| * |passing_codet_asserts|."""
    passes, toks = [], []
    for r in records:
        pool = [r["greedy"]] + r["samples"][: max(0, N - 1)]
        valid = [c for c in pool if c["syntax_ok"]]
        if not valid:
            chosen = pool[0]
        else:
            max_pub = max(c["pub_passed"] for c in valid)
            tier = [c for c in valid if c["pub_passed"] == max_pub]
            # Group by codet_pass_vec (consensus clusters on passing test subset)
            groups: Dict[Tuple[bool, ...], List[Dict[str, Any]]] = collections.defaultdict(list)
            for c in tier:
                groups[tuple(c["codet_pass_vec"])].append(c)
            best_score = -1.0
            best_cl = tier
            for vec, cl in groups.items():
                n_pass_t = sum(1 for x in vec if x)
                # Standard CodeT score: |cluster| * |passing_tests| (+ small tiebreak)
                sc = len(cl) * (n_pass_t + 0.1)
                if sc > best_score:
                    best_score = sc
                    best_cl = cl
            chosen = min(best_cl, key=lambda c: c["nll_mean"])
        passes.append(bool(chosen["sealed_hidden_pass"]))
        toks.append(sum(c["n_tokens"] for c in pool) + r["codet_tokens"])
    return {"name": f"BoN-CodeT (N={N})", "pass1": float(np.mean(passes)), "mean_toks": float(np.mean(toks)), "passes": passes, "toks": toks}


def run_refine_baseline(
    eng: MLXEngine,
    pubs: List[PublicProblem],
    oracles: Dict[str, HiddenOracle],
    records: List[Dict[str, Any]],
    max_rounds: int = 3,
    cache_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Iterative Public-Doctest Self-Repair baseline (Refine-K, up to max_rounds repairs)."""
    pub_map = {p.task_id: p for p in pubs}
    cached: Dict[str, Any] = {}
    if cache_path and os.path.exists(cache_path):
        with open(cache_path) as f:
            cached = json.load(f)

    # Track per-problem repair trajectories up to max_rounds
    # Each step: if current fails syntax or public asserts -> generate 1 repair (temp=0.0 -> 0.3 -> 0.5)
    for r in records:
        tid = r["task_id"]
        if tid in cached and len(cached[tid]["steps"]) >= max_rounds:
            continue
        p = pub_map[tid]
        oc = oracles[tid]
        cur = r["greedy"]
        steps = []
        if cur["syntax_ok"] and cur["pub_all"]:
            cached[tid] = {"steps": []}
            continue
        cur_code = cur["code"]
        cur_fail = cur["first_pub_fail"] or "Syntax/runtime failure"
        cur_pub = cur["pub_passed"]
        for rd in range(max_rounds):
            prompt = make_repair_prompt(eng, p, cur_code, cur_fail)
            temp = 0.0 if rd == 0 else (0.35 if rd == 1 else 0.6)
            gs = eng.generate_batch([prompt], max_tokens=320, temp=temp, seed=7000 + rd)[0]
            ncode = extract_python_code(gs.text, p.prompt, p.entry_point)
            sig = probe_candidate(ncode, p.public_asserts, r["adv_exprs"], timeout=1.8)
            hok, _ = evaluate_hidden_oracle(ncode, oc, timeout=2.0)
            step_rec = {
                "code": ncode,
                "n_tokens": gs.n_tokens,
                "nll_mean": round(gs.nll_mean, 5),
                "nll_p95": round(gs.nll_p95, 5),
                "syntax_ok": sig.syntax_ok,
                "pub_passed": sig.public_passed,
                "pub_total": sig.public_total,
                "pub_all": sig.public_all_passed,
                "first_pub_fail": sig.first_public_failure,
                "adv_outputs": [[ok, val] for ok, val in sig.probe_outputs],
                "sealed_hidden_pass": bool(hok),
            }
            steps.append(step_rec)
            if sig.syntax_ok and sig.public_passed >= cur_pub:
                cur_code = ncode
                cur_pub = sig.public_passed
                cur_fail = sig.first_public_failure or cur_fail
            if sig.syntax_ok and sig.public_all_passed:
                break
        cached[tid] = {"steps": steps}

    if cache_path:
        with open(cache_path, "w") as f:
            json.dump(cached, f)

    # Evaluate at K_total = 1 + r_cap for r_cap in [1, 2, max_rounds]
    out_models = {}
    for r_cap in sorted(set([1, 2, max_rounds])):
        passes, toks = [], []
        for r in records:
            tid = r["task_id"]
            st = cached[tid]["steps"][:r_cap]
            pool = [r["greedy"]] + st
            chosen = _pick_best_logprob(pool)
            passes.append(bool(chosen["sealed_hidden_pass"]))
            toks.append(sum(c["n_tokens"] for c in pool))
        out_models[r_cap] = {
            "name": f"Refine (K={1+r_cap})",
            "pass1": float(np.mean(passes)),
            "mean_toks": float(np.mean(toks)),
            "passes": passes,
            "toks": toks,
        }
    return {"cached_repairs": cached, "results": out_models}


def run_sceb(
    eng: MLXEngine,
    pubs: List[PublicProblem],
    records: List[Dict[str, Any]],
    cached_repairs: Dict[str, Any],
    diff_cache: Dict[str, Any],
    name: str,
    tau_mean: float,
    tau_p95: float,
    k_escalate: int,
    use_entropy_gate: bool = True,
    use_repair: bool = True,
    use_diff_oracle: bool = True,
    require_pub_for_exit: bool = False,
) -> Dict[str, Any]:
    """Execute SCEB (Speculative-Counterexample Execution-Pruned Branching) with exact generated-token accounting."""
    pub_map = {p.task_id: p for p in pubs}
    passes: List[bool] = []
    toks: List[int] = []
    stats = collections.Counter()

    for r in records:
        tid = r["task_id"]
        p = pub_map[tid]
        g = r["greedy"]
        spent = g["n_tokens"]
        pool: List[Dict[str, Any]] = [g]

        # Step 1: Immediate Public-Doctest Failure -> Targeted Counterexample Repair (0 wasted blind rollouts!)
        g_pub_ok = g["syntax_ok"] and g["pub_all"]
        repaired_ok = False
        if use_repair and not g_pub_ok:
            stats["public_fail_triggered_repair"] += 1
            reps = cached_repairs.get(tid, {}).get("steps", [])[:2]
            for rp in reps:
                pool.append(rp)
                spent += rp["n_tokens"]
                if rp["syntax_ok"] and rp["pub_all"]:
                    repaired_ok = True
                    stats["repair_fixed_public"] += 1
                    break

        best_so_far = _pick_best_logprob(pool)
        # Step 2: Zero-Token Entropy-Gated Early Exit (Optimal Stopping!)
        has_pub = r["n_pub_asserts"] > 0
        confident = (best_so_far["nll_mean"] < tau_mean) and (best_so_far["nll_p95"] < tau_p95)
        if require_pub_for_exit and not has_pub:
            confident = False

        can_exit_early = (
            use_entropy_gate
            and best_so_far["syntax_ok"]
            and best_so_far["pub_all"]
            and confident
            and (not (not g_pub_ok and not repaired_ok))
        )

        if can_exit_early:
            stats["early_exit"] += 1
            passes.append(bool(best_so_far["sealed_hidden_pass"]))
            toks.append(spent)
            continue

        # Step 3: Escalate ONLY on Hard/Uncertain Problems!
        stats["escalated"] += 1
        extra = r["samples"][:k_escalate]
        pool.extend(extra)
        spent += sum(c["n_tokens"] for c in extra)
        spent += r["adv_tokens"]  # Honest accounting of pure adversarial input synthesis!

        # Behavioral Equivalence Clustering across all public-passing candidates!
        clusters = _cluster_by_behavior(pool)
        if len(clusters) == 1:
            # Unanimous behavioral agreement across ALL adversarial edge cases! (0 oracle tokens!)
            stats["unanimous_cluster"] += 1
            chosen = min(clusters[0], key=lambda c: c["nll_mean"])
            passes.append(bool(chosen["sealed_hidden_pass"]))
            toks.append(spent)
            continue

        # Step 4: Differential Counterexample Disambiguation between Top-2 Behavioral Equivalence Classes!
        cl_a, cl_b = clusters[0], clusters[1]
        rep_a = min(cl_a, key=lambda c: c["nll_mean"])
        rep_b = min(cl_b, key=lambda c: c["nll_mean"])

        if not use_diff_oracle or not r["adv_exprs"]:
            chosen = rep_a
            passes.append(bool(chosen["sealed_hidden_pass"]))
            toks.append(spent)
            continue

        # Find shortest discriminating adversarial input x* where A(x*) != B(x*)!
        diff_indices = [
            j
            for j in range(min(len(r["adv_exprs"]), len(rep_a["adv_outputs"]), len(rep_b["adv_outputs"])))
            if tuple(rep_a["adv_outputs"][j]) != tuple(rep_b["adv_outputs"][j])
        ]
        if not diff_indices:
            chosen = rep_a
            passes.append(bool(chosen["sealed_hidden_pass"]))
            toks.append(spent)
            continue

        # Prefer inputs where both ran cleanly (no exception) and shortest expression for easiest exact trace!
        diff_indices.sort(
            key=lambda j: (
                0 if (rep_a["adv_outputs"][j][0] and rep_b["adv_outputs"][j][0]) else 1,
                len(r["adv_exprs"][j]),
            )
        )
        j_star = diff_indices[0]
        expr_star = r["adv_exprs"][j_star]
        oa = (bool(rep_a["adv_outputs"][j_star][0]), str(rep_a["adv_outputs"][j_star][1]))
        ob = (bool(rep_b["adv_outputs"][j_star][0]), str(rep_b["adv_outputs"][j_star][1]))

        dkey = f"{tid}||{expr_star}||{oa}||{ob}"
        if dkey not in diff_cache:
            dprompt = make_diff_oracle_prompt(eng, p, expr_star, oa, ob)
            dgs = eng.generate_batch([dprompt], max_tokens=160, temp=0.0, seed=9001)[0]
            verdict = parse_diff_verdict(dgs.text)
            diff_cache[dkey] = {"verdict": verdict, "n_tokens": dgs.n_tokens, "text": dgs.text[:240]}

        dres = diff_cache[dkey]
        spent += dres["n_tokens"]
        verdict = dres["verdict"]
        stats[f"diff_verdict_{verdict}"] += 1

        if verdict == "B":
            chosen = rep_b
            # Track mode-collapse overturns (sealed diagnostics ONLY for reporting!)
            if rep_b["sealed_hidden_pass"] and not rep_a["sealed_hidden_pass"]:
                stats["diff_overturn_win"] += 1
            elif rep_a["sealed_hidden_pass"] and not rep_b["sealed_hidden_pass"]:
                stats["diff_overturn_loss"] += 1
        elif verdict == "NEITHER" and len(clusters) >= 3:
            chosen = min(clusters[2], key=lambda c: c["nll_mean"])
        else:
            chosen = rep_a

        passes.append(bool(chosen["sealed_hidden_pass"]))
        toks.append(spent)

    return {
        "name": name,
        "pass1": float(np.mean(passes)),
        "mean_toks": float(np.mean(toks)),
        "passes": passes,
        "toks": toks,
        "stats": dict(stats),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3-1.7B-4bit")
    ap.add_argument("--limit", type=int, default=40, help="Number of HumanEval problems (40=pilot, 164=full)")
    ap.add_argument("--n-samples", type=int, default=16)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out-tag", default="pilot40")
    args = ap.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    parquet = os.path.join(base_dir, "data", "humaneval_test.parquet")
    pubs_all, oracles = load_humaneval(parquet)
    pubs = pubs_all[: args.limit]

    model_slug = args.model.split("/")[-1].lower().replace(".", "_")
    cache_dir = os.path.join(base_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    rollout_cache = os.path.join(cache_dir, f"humaneval_{model_slug}_rollouts.jsonl")
    repair_cache = os.path.join(cache_dir, f"humaneval_{model_slug}_repairs.json")
    diff_cache_path = os.path.join(cache_dir, f"humaneval_{model_slug}_diff_oracle.json")

    eng = MLXEngine(args.model, batch_size=args.batch)
    records = collect_rollout_bank(eng, pubs, oracles, rollout_cache, n_samples=args.n_samples)

    # 1. Zero-Token Uncertainty Calibration Audit (AUROC of NLL predicting greedy failure!)
    fail_labels = [0 if r["greedy"]["sealed_hidden_pass"] else 1 for r in records]
    auroc_mean = compute_auroc(fail_labels, [r["greedy"]["nll_mean"] for r in records])
    auroc_p95 = compute_auroc(fail_labels, [r["greedy"]["nll_p95"] for r in records])
    auroc_max = compute_auroc(fail_labels, [r["greedy"]["nll_max"] for r in records])
    # Combined signal: pub_fail (+10) + nll_mean
    auroc_comb = compute_auroc(
        fail_labels,
        [(10.0 if not (r["greedy"]["syntax_ok"] and r["greedy"]["pub_all"]) else 0.0) + r["greedy"]["nll_mean"] for r in records],
    )
    greedy_pass = sum(1 for y in fail_labels if y == 0)
    oracle_pass = sum(
        1 for r in records if r["greedy"]["sealed_hidden_pass"] or any(s["sealed_hidden_pass"] for s in r["samples"])
    )
    # Count mode collapse on N=16: oracle passes, yet Majority Vote fails!
    bon16_mv = _eval_bon_mv(records, 16)
    mode_collapse_cnt = sum(
        1
        for idx, r in enumerate(records)
        if (r["greedy"]["sealed_hidden_pass"] or any(s["sealed_hidden_pass"] for s in r["samples"]))
        and not bon16_mv["passes"][idx]
    )
    print("\n================ CALIBRATION & MODE-COLLAPSE DIAGNOSTICS ================")
    print(f"Benchmark: HumanEval (N={len(records)} problems) | Model: {args.model}")
    print(f"Greedy Pass@1: {greedy_pass}/{len(records)} ({100*greedy_pass/len(records):.2f}%) | Oracle Pass@{args.n_samples+1}: {oracle_pass}/{len(records)} ({100*oracle_pass/len(records):.2f}%)")
    print(f"Zero-Token Uncertainty AUROC (predicting greedy failure):")
    print(f"  nll_mean={auroc_mean:.3f} | nll_p95={auroc_p95:.3f} | nll_max={auroc_max:.3f} | pub_fail+nll_mean={auroc_comb:.3f}")
    print(f"Mode Collapse Failures on BoN-16 MV (correct in pool, yet MV picks wrong!): {mode_collapse_cnt}/{oracle_pass} solvable problems")

    # 2. Run Refine-K baseline (and cache live repairs)
    ref_out = run_refine_baseline(eng, pubs, oracles, records, max_rounds=3, cache_path=repair_cache)
    cached_repairs = ref_out["cached_repairs"]

    diff_cache: Dict[str, Any] = {}
    if os.path.exists(diff_cache_path):
        with open(diff_cache_path) as f:
            diff_cache = json.load(f)

    # 3. Baselines
    all_rows: List[Dict[str, Any]] = []
    all_rows.append(_eval_bon_logprob(records, 1))
    for N in [2, 4, 8, 16]:
        if N <= args.n_samples + 1:
            all_rows.append(_eval_bon_logprob(records, N))
    for N in [4, 8, 16]:
        if N <= args.n_samples + 1:
            all_rows.append(_eval_bon_mv(records, N))
    for N in [4, 8, 16]:
        if N <= args.n_samples + 1:
            all_rows.append(_eval_bon_codet(records, N))
    for k_cap in sorted(ref_out["results"].keys()):
        all_rows.append(ref_out["results"][k_cap])

    # 4. OUR NOVEL ALGORITHM: SCEB Pareto Frontier (4 Operating Points) + 3 Strict Ablations!
    # Thresholds calibrated from unsupervised quantiles of nll_mean / nll_p95 over the unlabeled evaluation cohort (no hidden labels read)
    g_nll_means = [r["greedy"]["nll_mean"] for r in records]
    g_nll_p95s = [r["greedy"]["nll_p95"] for r in records]
    q50_m, q65_m, q75_m = float(np.quantile(g_nll_means, 0.50)), float(np.quantile(g_nll_means, 0.65)), float(np.quantile(g_nll_means, 0.75))
    q50_p, q65_p, q75_p = float(np.quantile(g_nll_p95s, 0.50)), float(np.quantile(g_nll_p95s, 0.65)), float(np.quantile(g_nll_p95s, 0.75))
    print(f"Unsupervised NLL quantiles (ZERO oracle leakage): q50=({q50_m:.3f},{q50_p:.3f}) q65=({q65_m:.3f},{q65_p:.3f}) q75=({q75_m:.3f},{q75_p:.3f})")

    sceb_configs = [
        ("SCEB-UltraFast (q75,k=3)", q75_m, q75_p, 3, True, True, True, False),
        ("SCEB-Fast      (q65,k=5)", q65_m, q65_p, 5, True, True, True, False),
        ("SCEB-Balanced  (q50,k=7)", q50_m, q50_p, 7, True, True, True, False),
        ("SCEB-Max       (q50,k=15)", q50_m, q50_p, 15, True, True, True, False),
        ("SCEB-PubGate   (q65,k=7,pub)", q65_m, q65_p, 7, True, True, True, True),
        # Ablations at matched k=7
        ("Abl: SCEB no-EntGate (k=7)", 0.0, 0.0, 7, False, True, True, False),
        ("Abl: SCEB no-DiffOr  (q50,k=7)", q50_m, q50_p, 7, True, True, False, False),
        ("Abl: SCEB no-Repair  (q50,k=7)", q50_m, q50_p, 7, True, False, True, False),
    ]
    for cfg in sceb_configs:
        res = run_sceb(eng, pubs, records, cached_repairs, diff_cache, *cfg)
        all_rows.append(res)

    with open(diff_cache_path, "w") as f:
        json.dump(diff_cache, f)

    # 5. Print EXACT Matched-Token Pareto Table!
    print("\n================ EXACT MATCHED-TOKEN PARETO TABLE (EXACT GENERATED TOKENS) ================")
    print(f"{'Method':32s} | {'Pass@1':>8s} | {'Solved':>7s} | {'MeanToks':>9s} | {'vs Greedy':>9s} | {'Notes'}")
    print("-" * 100)
    g_mean_toks = all_rows[0]["mean_toks"]
    for row in all_rows:
        sol = sum(1 for x in row["passes"] if x)
        mult = row["mean_toks"] / max(1.0, g_mean_toks)
        notes = ""
        if "stats" in row:
            st = row["stats"]
            notes = f"exit={st.get('early_exit',0)} esc={st.get('escalated',0)} unan={st.get('unanimous_cluster',0)} repFix={st.get('repair_fixed_public',0)} diffW/L={st.get('diff_overturn_win',0)}/{st.get('diff_overturn_loss',0)}"
        print(f"{row['name']:32s} | {100*row['pass1']:7.2f}% | {sol:3d}/{len(records):<3d} | {row['mean_toks']:9.1f} | {mult:8.2f}x | {notes}")

    # Save full JSON report
    res_dir = os.path.join(base_dir, "results")
    os.makedirs(res_dir, exist_ok=True)
    out_json = os.path.join(res_dir, f"humaneval_{model_slug}_{args.out_tag}.json")
    summary = {
        "model": args.model,
        "n_problems": len(records),
        "auroc": {"nll_mean": auroc_mean, "nll_p95": auroc_p95, "nll_max": auroc_max, "pub_plus_nll": auroc_comb},
        "greedy_pass": greedy_pass,
        "oracle_pass": oracle_pass,
        "mode_collapse_bon16_mv": mode_collapse_cnt,
        "rows": [
            {
                "name": r["name"],
                "pass1": r["pass1"],
                "solved": sum(1 for x in r["passes"] if x),
                "mean_toks": r["mean_toks"],
                "tok_mult_vs_greedy": r["mean_toks"] / max(1.0, g_mean_toks),
                "stats": r.get("stats", {}),
            }
            for r in all_rows
        ],
    }
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved full JSON results -> {out_json}")


if __name__ == "__main__":
    main()
