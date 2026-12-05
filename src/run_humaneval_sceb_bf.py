"""SCEB-BF: Speculative-Counterexample Execution-Pruned Branching + Clean-Slate Budget-Forced Reasoning.

Full Paired Zero-Leakage HumanEval Benchmark (works identically on --limit 40 pilot and --limit 164 full!):
  - Baselines: Greedy Fast, BoN-PubLogP (N=2..16), BoN-PubMV (N=4..16), BoN-CodeT (N=4..16),
    Refine Fast (K=2..4), Always-Thinking Unconstrained (1024), Budget-Forced Always-Thinking (B=256+224),
    Budget-Forced Always-Thinking + Retry.
  - Ours: SCEB-BF Pareto Frontier (Lite, Balanced, StrictPub, DiffOracle, Max).
  - Controlled Ablations: No-Entropy-Gate, Matched-Exit Random-Gate (1000 trials),
    Anchored-Thinking-Repair (Cognitive Fixation Discovery!), No-Fast-Repair, No-Public-Check.
  - Statistics: Exact two-sided McNemar p-values + 10,000-resample paired bootstrap 95% CIs.

PUBLIC-ONLY SELECTION: Selection and unsupervised quantile calibration never read hidden grades.
During offline rollout collection, candidates are graded against HiddenOracle and stored with
public features in local cache for deterministic replay.
GENERATED-TOKEN ACCOUNTING: Every generated token (fast code, fast repair, <think>, forced </think>,
answer code, adv inputs, CodeT asserts, differential oracle) is counted via exact tokenizer lengths
(excluding input/prefill prompt tokens).
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from mlx_engine import (
    GenSample,
    MLXEngine,
    make_code_prompt,
    make_diff_oracle_prompt,
    make_repair_prompt,
    parse_diff_verdict,
)
from run_humaneval_sceb import (
    _eval_bon_codet,
    _eval_bon_logprob,
    _eval_bon_mv,
    _pick_best_logprob,
    collect_rollout_bank,
    compute_auroc,
    mcnemar_exact_p,
    run_refine_baseline,
)
from sandbox import (
    HiddenOracle,
    PublicProblem,
    evaluate_hidden_oracle,
    extract_python_code,
    load_humaneval,
    probe_candidate,
)


def _load_json(path: str) -> Dict[str, Any]:
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def _save_json(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f)


def _eval_cand(gs: GenSample, p: PublicProblem, adv_exprs: List[str], oc: HiddenOracle) -> Dict[str, Any]:
    code = extract_python_code(gs.text, p.prompt, p.entry_point)
    sig = probe_candidate(code, p.public_asserts, adv_exprs, timeout=1.8)
    hok, _ = evaluate_hidden_oracle(code, oc, timeout=2.0)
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


def collect_bf_thinking(
    eng: MLXEngine,
    pubs: List[PublicProblem],
    oracles: Dict[str, HiddenOracle],
    records: List[Dict[str, Any]],
    cache_path: str,
    think_budget: int = 256,
    answer_budget: int = 224,
    seed: int = 101,
) -> Dict[str, Any]:
    """Collect & cache Clean-Slate Budget-Forced Thinking (B=256+224) across all problems."""
    cache = _load_json(cache_path)
    rec_map = {r["task_id"]: r for r in records}
    todo = [p for p in pubs if p.task_id not in cache]
    if todo:
        t0 = time.time()
        print(f"[BF-THINK {think_budget}+{answer_budget}] Collecting for {len(todo)} problems...", flush=True)
        # Process in chunks of 32 so progress flushes & saves incrementally!
        for start in range(0, len(todo), 32):
            chunk = todo[start : start + 32]
            prompts = [make_code_prompt(eng, p, enable_thinking=True) for p in chunk]
            gens = eng.generate_budget_forced(
                prompts, think_budget=think_budget, answer_budget=answer_budget, temp=0.0, seed=seed + start
            )
            for p, gs in zip(chunk, gens):
                cache[p.task_id] = _eval_cand(gs, p, rec_map[p.task_id]["adv_exprs"], oracles[p.task_id])
            _save_json(cache_path, cache)
            done_p = [cache[p.task_id]["sealed_hidden_pass"] for p in pubs if p.task_id in cache]
            done_t = [cache[p.task_id]["n_tokens"] for p in pubs if p.task_id in cache]
            print(
                f"  [BF-THINK {min(len(todo), start+len(chunk)):3d}/{len(todo)} t={time.time()-t0:5.1f}s] "
                f"Pass@1={sum(done_p)}/{len(done_p)} ({100*np.mean(done_p):.1f}%) | MeanToks={np.mean(done_t):.1f}",
                flush=True,
            )
    return cache


def collect_bf_retry(
    eng: MLXEngine,
    pubs: List[PublicProblem],
    oracles: Dict[str, HiddenOracle],
    records: List[Dict[str, Any]],
    bf_base: Dict[str, Any],
    cache_path: str,
    think_budget: int = 384,
    answer_budget: int = 224,
    seed: int = 404,
) -> Dict[str, Any]:
    """Collect 2nd Clean-Slate BF-Thinking retry ONLY when first BF-Thinking still fails public doctests."""
    cache = _load_json(cache_path)
    rec_map = {r["task_id"]: r for r in records}
    todo = [
        p
        for p in pubs
        if p.task_id not in cache
        and not (bf_base[p.task_id]["syntax_ok"] and bf_base[p.task_id]["pub_all"])
    ]
    if todo:
        t0 = time.time()
        print(f"[BF-RETRY {think_budget}+{answer_budget}] Retrying {len(todo)} BF-Think public failures...", flush=True)
        for start in range(0, len(todo), 32):
            chunk = todo[start : start + 32]
            prompts = [make_code_prompt(eng, p, enable_thinking=True) for p in chunk]
            gens = eng.generate_budget_forced(
                prompts, think_budget=think_budget, answer_budget=answer_budget, temp=0.6, top_p=0.95, seed=seed + start
            )
            for p, gs in zip(chunk, gens):
                cache[p.task_id] = _eval_cand(gs, p, rec_map[p.task_id]["adv_exprs"], oracles[p.task_id])
            _save_json(cache_path, cache)
        ok = sum(1 for p in todo if cache[p.task_id]["sealed_hidden_pass"])
        print(f"  BF-Retry done in {time.time()-t0:.1f}s | fixed={ok}/{len(todo)}", flush=True)
    return cache


def collect_anchored_bf_repairs(
    eng: MLXEngine,
    pubs: List[PublicProblem],
    oracles: Dict[str, HiddenOracle],
    records: List[Dict[str, Any]],
    cache_path: str,
    think_budget: int = 256,
    answer_budget: int = 224,
    seed: int = 202,
) -> Dict[str, Any]:
    """Ablation: Buggy-Code-Anchored Budget-Forced Thinking Repair on fast-greedy public failures."""
    cache = _load_json(cache_path)
    rec_map = {r["task_id"]: r for r in records}
    todo = [
        p
        for p in pubs
        if p.task_id not in cache
        and not (rec_map[p.task_id]["greedy"]["syntax_ok"] and rec_map[p.task_id]["greedy"]["pub_all"])
    ]
    if todo:
        t0 = time.time()
        print(f"[ABL ANCHORED-BF-REPAIR {think_budget}+{answer_budget}] Running on {len(todo)} fast-greedy PubFails...", flush=True)
        for start in range(0, len(todo), 32):
            chunk = todo[start : start + 32]
            prompts = [
                make_repair_prompt(
                    eng,
                    p,
                    rec_map[p.task_id]["greedy"]["code"],
                    rec_map[p.task_id]["greedy"]["first_pub_fail"] or "Syntax/runtime error",
                    enable_thinking=True,
                )
                for p in chunk
            ]
            gens = eng.generate_budget_forced(
                prompts, think_budget=think_budget, answer_budget=answer_budget, temp=0.0, seed=seed + start
            )
            for p, gs in zip(chunk, gens):
                cache[p.task_id] = _eval_cand(gs, p, rec_map[p.task_id]["adv_exprs"], oracles[p.task_id])
            _save_json(cache_path, cache)
        ok = sum(1 for p in todo if cache[p.task_id]["sealed_hidden_pass"])
        print(f"  Anchored BF-Repair done in {time.time()-t0:.1f}s | fixed={ok}/{len(todo)}", flush=True)
    return cache


def _better(a: Dict[str, Any], b: Dict[str, Any]) -> int:
    """Compare two candidates strictly on public-only (syntax_ok, pub_passed). Returns >0 if a better, <0 if b better, 0 if tie."""
    ka = (1 if a["syntax_ok"] else 0, int(a["pub_passed"]))
    kb = (1 if b["syntax_ok"] else 0, int(b["pub_passed"]))
    if ka > kb:
        return 1
    if ka < kb:
        return -1
    return 0


def run_sceb_bf(
    eng: MLXEngine,
    pubs: List[PublicProblem],
    records: List[Dict[str, Any]],
    fast_repairs: Dict[str, Any],
    bf_think: Dict[str, Any],
    bf_retry: Dict[str, Any],
    anchored_repairs: Dict[str, Any],
    diff_cache: Dict[str, Any],
    name: str,
    tau_mean: float,
    use_entropy_gate: bool = True,
    use_pub_check: bool = True,
    require_pub_for_exit: bool = False,
    use_fast_repair: bool = True,
    clean_slate_thinking: bool = True,
    use_diff_oracle: bool = False,
    use_retry: bool = False,
) -> Dict[str, Any]:
    """Run SCEB-BF operating point or controlled ablation with exact generated-token accounting."""
    pub_map = {p.task_id: p for p in pubs}
    passes: List[bool] = []
    toks: List[int] = []
    stats = collections.Counter()

    for r in records:
        tid = r["task_id"]
        p = pub_map[tid]
        g = r["greedy"]
        spent = g["n_tokens"]
        best = g

        g_pub_ok = bool(g["syntax_ok"] and g["pub_all"]) if use_pub_check else bool(g["syntax_ok"])

        # ---- STEP 1: Fast-Exit Gate (Easy Verified Problems -> Exit at ~65-75 toks!) ----
        confident = g["nll_mean"] <= tau_mean
        if require_pub_for_exit and r["n_pub_asserts"] == 0:
            confident = False
        if use_entropy_gate and g_pub_ok and confident:
            stats["early_exit"] += 1
            passes.append(bool(g["sealed_hidden_pass"]))
            toks.append(spent)
            continue

        # ---- STEP 2: Tier-1 Fast Counterexample Repair (ONLY on PubFail) ----
        if use_pub_check and not g_pub_ok and use_fast_repair:
            stats["tier1_fast_rep_called"] += 1
            steps = fast_repairs.get(tid, {}).get("steps", [])
            if steps:
                rp = steps[0]
                spent += rp["n_tokens"]
                if _better(rp, best) >= 0:
                    best = rp
                if rp["syntax_ok"] and rp["pub_all"]:
                    stats["tier1_fast_rep_exit"] += 1
                    passes.append(bool(rp["sealed_hidden_pass"]))
                    toks.append(spent)
                    continue

        # ---- STEP 3: Tier-2 Budget-Forced Thinking Escalation (Clean-Slate vs Anchored Ablation!) ----
        stats["tier2_bf_think"] += 1
        if (not clean_slate_thinking) and (not g_pub_ok) and (tid in anchored_repairs):
            th = anchored_repairs[tid]
        else:
            th = bf_think[tid]
        spent += th["n_tokens"]

        cmp = _better(th, best)
        if cmp > 0:
            chosen = th
        elif cmp < 0:
            chosen = best
        else:
            # Tied on (syntax_ok, pub_passed)
            if use_diff_oracle and r["adv_exprs"]:
                spent += r["adv_tokens"]
                diff_idx = [
                    j
                    for j in range(min(len(r["adv_exprs"]), len(best["adv_outputs"]), len(th["adv_outputs"])))
                    if tuple(best["adv_outputs"][j]) != tuple(th["adv_outputs"][j])
                ]
                if not diff_idx:
                    stats["unanimous_agree"] += 1
                    chosen = th
                else:
                    diff_idx.sort(
                        key=lambda j: (
                            0 if (best["adv_outputs"][j][0] and th["adv_outputs"][j][0]) else 1,
                            len(r["adv_exprs"][j]),
                        )
                    )
                    j_star = diff_idx[0]
                    expr_star = r["adv_exprs"][j_star]
                    oa = (bool(best["adv_outputs"][j_star][0]), str(best["adv_outputs"][j_star][1]))
                    ob = (bool(th["adv_outputs"][j_star][0]), str(th["adv_outputs"][j_star][1]))
                    dkey = f"BF160||{tid}||{expr_star}||{oa}||{ob}"
                    if dkey not in diff_cache:
                        dprompt = make_diff_oracle_prompt(eng, p, expr_star, oa, ob, enable_thinking=True)
                        dgs = eng.generate_budget_forced([dprompt], think_budget=160, answer_budget=48, temp=0.0, seed=9301)[0]
                        diff_cache[dkey] = {"verdict": parse_diff_verdict(dgs.text), "n_tokens": dgs.n_tokens}
                    dres = diff_cache[dkey]
                    spent += dres["n_tokens"]
                    v = dres["verdict"]
                    stats[f"diff_{v}"] += 1
                    if v == "A":
                        chosen = best
                        if best["sealed_hidden_pass"] and not th["sealed_hidden_pass"]:
                            stats["diff_win"] += 1
                        elif th["sealed_hidden_pass"] and not best["sealed_hidden_pass"]:
                            stats["diff_loss"] += 1
                    else:
                        chosen = th
            else:
                # Default: on high-entropy / escalated problems, prefer Budget-Forced Thinking!
                chosen = th

        # ---- STEP 4 (Optional Max Frontier): Tier-3 Retry ONLY if STILL failing public doctests! ----
        if use_retry and use_pub_check and not (chosen["syntax_ok"] and chosen["pub_all"]) and tid in bf_retry:
            stats["tier3_retry"] += 1
            rt = bf_retry[tid]
            spent += rt["n_tokens"]
            if _better(rt, chosen) > 0 or (_better(rt, chosen) == 0 and rt["syntax_ok"]):
                chosen = rt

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


def eval_random_gate_bf(
    records: List[Dict[str, Any]],
    bf_think: Dict[str, Any],
    target_exit_rate: float,
    n_trials: int = 1000,
) -> Dict[str, Any]:
    """Matched-Exit-Rate Random Gate Ablation (proves zero-token pub+nll gate causally drives Pareto gain)."""
    rng = np.random.default_rng(42)
    n = len(records)
    n_exit = int(round(target_exit_rate * n))
    accs, mean_toks = [], []
    for _ in range(n_trials):
        ex = set(rng.choice(n, size=n_exit, replace=False).tolist())
        ok = 0
        ts = 0
        for i, r in enumerate(records):
            g = r["greedy"]
            if i in ex:
                ok += int(g["sealed_hidden_pass"])
                ts += g["n_tokens"]
            else:
                th = bf_think[r["task_id"]]
                chosen = th if _better(th, g) >= 0 else g
                ok += int(chosen["sealed_hidden_pass"])
                ts += g["n_tokens"] + th["n_tokens"]
        accs.append(ok / n)
        mean_toks.append(ts / n)
    return {
        "name": f"Abl: RandomGate ({int(round(100*target_exit_rate))}% exit)",
        "pass1": float(np.mean(accs)),
        "mean_toks": float(np.mean(mean_toks)),
        "passes": [],
        "toks": [],
        "stats": {"std_pass1": round(float(np.std(accs)), 4), "trials": n_trials},
    }


def bootstrap_ci_diff(a_pass: List[bool], b_pass: List[bool], a_tok: List[int], b_tok: List[int], n_boot: int = 10000) -> Dict[str, Any]:
    rng = np.random.default_rng(12345)
    ap = np.asarray(a_pass, dtype=float)
    bp = np.asarray(b_pass, dtype=float)
    at = np.asarray(a_tok, dtype=float)
    bt = np.asarray(b_tok, dtype=float)
    n = len(ap)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = ap[idx].mean(axis=1) - bp[idx].mean(axis=1)
    ratios = bt[idx].mean(axis=1) / np.maximum(1.0, at[idx].mean(axis=1))
    return {
        "acc_diff_pp": round(100.0 * float(ap.mean() - bp.mean()), 2),
        "acc_diff_ci95_pp": [round(100.0 * float(np.quantile(diffs, 0.025)), 2), round(100.0 * float(np.quantile(diffs, 0.975)), 2)],
        "tok_savings_x": round(float(bt.mean() / max(1.0, at.mean())), 2),
        "tok_savings_ci95_x": [round(float(np.quantile(ratios, 0.025)), 2), round(float(np.quantile(ratios, 0.975)), 2)],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3-1.7B-4bit")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--stride", type=int, default=1, help="Deterministic problem stride (e.g. 2 -> even-indexed 82 problems)")
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--max-code-tokens", type=int, default=224)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--skip-retry", action="store_true", help="Skip Tier-3 BF-Retry384 for faster verification runs")
    ap.add_argument("--out-tag", default="pilot40_bf")
    args = ap.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    pubs_all, oracles = load_humaneval(os.path.join(base_dir, "data", "humaneval_test.parquet"))
    pubs = pubs_all[: args.limit : args.stride]

    model_slug = args.model.split("/")[-1].lower().replace(".", "_")
    cache_dir = os.path.join(base_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    rollout_cache = os.path.join(cache_dir, f"humaneval_{model_slug}_rollouts.jsonl")
    fast_repair_cache = os.path.join(cache_dir, f"humaneval_{model_slug}_repairs.json")
    bf256_cache = os.path.join(cache_dir, f"humaneval_{model_slug}_bf_think256.json")
    bf_retry_cache = os.path.join(cache_dir, f"humaneval_{model_slug}_bf_retry384.json")
    anchored_cache = os.path.join(cache_dir, f"humaneval_{model_slug}_bf_anchored256.json")
    diff_cache_path = os.path.join(cache_dir, f"humaneval_{model_slug}_bf_diff160.json")
    unconst_think_cache = os.path.join(cache_dir, f"humaneval_{model_slug}_think_greedy.json")

    eng = MLXEngine(args.model, batch_size=args.batch)

    # 1. Base paired rollouts (reuses existing cache seamlessly!)
    records = collect_rollout_bank(
        eng, pubs, oracles, rollout_cache, n_samples=args.n_samples, max_code_tokens=args.max_code_tokens
    )
    min_avail_samples = min(len(r["samples"]) for r in records)

    # 2. Fast Refine-K baseline
    ref_out = run_refine_baseline(eng, pubs, oracles, records, max_rounds=2, cache_path=fast_repair_cache)
    fast_repairs = ref_out["cached_repairs"]

    # 3. Clean-Slate Budget-Forced Always-Thinking (B=256+224) on ALL problems
    bf_think = collect_bf_thinking(eng, pubs, oracles, records, bf256_cache, think_budget=256, answer_budget=224)

    # 4. Budget-Forced Retry (B=384+224, temp=0.6) ONLY when BF-Think fails public doctests
    bf_retry = (
        {}
        if args.skip_retry
        else collect_bf_retry(eng, pubs, oracles, records, bf_think, bf_retry_cache, think_budget=384, answer_budget=224)
    )

    # 5. Controlled Ablation: Buggy-Code-Anchored BF Thinking Repair on fast-greedy PubFails
    anchored_repairs = collect_anchored_bf_repairs(eng, pubs, oracles, records, anchored_cache, think_budget=256, answer_budget=224)

    diff_cache = _load_json(diff_cache_path)

    # ---- Calibration & Cognitive-Anchoring Diagnostics ----
    fail_y = [0 if r["greedy"]["sealed_hidden_pass"] else 1 for r in records]
    auroc_mean = compute_auroc(fail_y, [r["greedy"]["nll_mean"] for r in records])
    auroc_max = compute_auroc(fail_y, [r["greedy"]["nll_max"] for r in records])
    auroc_comb = compute_auroc(
        fail_y,
        [(10.0 if not (r["greedy"]["syntax_ok"] and r["greedy"]["pub_all"]) else 0.0) + r["greedy"]["nll_mean"] for r in records],
    )
    pub_fails = [r for r in records if not (r["greedy"]["syntax_ok"] and r["greedy"]["pub_all"])]
    pub_fails_wrong = [r for r in pub_fails if not r["greedy"]["sealed_hidden_pass"]]
    already_pass_ids = [r["task_id"] for r in pub_fails if r["greedy"]["sealed_hidden_pass"]]
    clean_pass = sum(1 for r in pub_fails if bf_think[r["task_id"]]["sealed_hidden_pass"])
    anch_pass = sum(1 for r in pub_fails if anchored_repairs[r["task_id"]]["sealed_hidden_pass"])
    fast_pass = sum(1 for r in pub_fails if fast_repairs.get(r["task_id"], {}).get("steps", []) and fast_repairs[r["task_id"]]["steps"][0]["sealed_hidden_pass"])
    clean_true_fix = sum(1 for r in pub_fails_wrong if bf_think[r["task_id"]]["sealed_hidden_pass"])
    anch_true_fix = sum(1 for r in pub_fails_wrong if anchored_repairs[r["task_id"]]["sealed_hidden_pass"])
    fast_true_fix = sum(1 for r in pub_fails_wrong if fast_repairs.get(r["task_id"], {}).get("steps", []) and fast_repairs[r["task_id"]]["steps"][0]["sealed_hidden_pass"])
    clean_mt = float(np.mean([bf_think[r["task_id"]]["n_tokens"] for r in pub_fails])) if pub_fails else 0.0
    anch_mt = float(np.mean([anchored_repairs[r["task_id"]]["n_tokens"] for r in pub_fails])) if pub_fails else 0.0
    fast_mt = float(np.mean([fast_repairs[r["task_id"]]["steps"][0]["n_tokens"] for r in pub_fails if fast_repairs.get(r["task_id"], {}).get("steps")])) if pub_fails else 0.0
    ao_ca, bo_ca, p_ca = mcnemar_exact_p(
        [bf_think[r["task_id"]]["sealed_hidden_pass"] for r in pub_fails],
        [anchored_repairs[r["task_id"]]["sealed_hidden_pass"] for r in pub_fails],
    )
    print("\n================ CALIBRATION & COGNITIVE-ANCHORING DIAGNOSTICS ================")
    print(f"Benchmark: HumanEval (N={len(records)} problems) | Model: {args.model}")
    print(f"Zero-Token Failure Prediction AUROC: nll_mean={auroc_mean:.3f} | nll_max={auroc_max:.3f} | pub_fail+nll_mean={auroc_comb:.3f}")
    print(f"Fast-Greedy Public Failures Caught: {len(pub_fails)}/{len(records)} (of which {len(pub_fails_wrong)} initially failed hidden tests)")
    print(f"Cognitive Anchoring Comparison on {len(pub_fails)} PubFails ({len(pub_fails_wrong)} initially hidden-wrong, same BF-256+224 cap):")
    print(f"  Fast 1-shot Repair (mean {fast_mt:.2f}t):            post-attempt {fast_pass:2d}/{len(pub_fails)} ({100*fast_pass/max(1,len(pub_fails)):.1f}%) | true fixes {fast_true_fix:2d}/{len(pub_fails_wrong)} ({100*fast_true_fix/max(1,len(pub_fails_wrong)):.1f}%)")
    print(f"  Anchored BF-Think Repair (mean {anch_mt:.2f}t):      post-attempt {anch_pass:2d}/{len(pub_fails)} ({100*anch_pass/max(1,len(pub_fails)):.1f}%) | true fixes {anch_true_fix:2d}/{len(pub_fails_wrong)} ({100*anch_true_fix/max(1,len(pub_fails_wrong)):.1f}%)")
    print(f"  Clean-Slate BF-Think (mean {clean_mt:.2f}t):         post-attempt {clean_pass:2d}/{len(pub_fails)} ({100*clean_pass/max(1,len(pub_fails)):.1f}%) | true fixes {clean_true_fix:2d}/{len(pub_fails_wrong)} ({100*clean_true_fix/max(1,len(pub_fails_wrong)):.1f}%) [McNemar: +{ao_ca}/-{bo_ca}, p={p_ca:.5f}]")

    # Unsupervised quantiles over PubOK==True fast drafts of the unlabeled evaluation cohort (no hidden labels read)
    pub_ok_nlls = [r["greedy"]["nll_mean"] for r in records if r["greedy"]["syntax_ok"] and r["greedy"]["pub_all"]]
    q55 = float(np.quantile(pub_ok_nlls, 0.55))
    q65 = float(np.quantile(pub_ok_nlls, 0.65))
    q75 = float(np.quantile(pub_ok_nlls, 0.75))
    q85 = float(np.quantile(pub_ok_nlls, 0.85))
    q95 = float(np.quantile(pub_ok_nlls, 0.95))
    print(f"Unsupervised PubOK NLL quantiles (ZERO oracle leakage): q55={q55:.4f} q65={q65:.4f} q75={q75:.4f} q85={q85:.4f} q95={q95:.4f}")

    # ---- Assemble Baselines ----
    all_rows: List[Dict[str, Any]] = []
    all_rows.append(_eval_bon_logprob(records, 1))
    for N in [2, 4, 8, 16]:
        if N <= min_avail_samples + 1:
            all_rows.append(_eval_bon_logprob(records, N))
    for N in [4, 8, 16]:
        if N <= min_avail_samples + 1:
            all_rows.append(_eval_bon_mv(records, N))
    for N in [4, 8, 16]:
        if N <= min_avail_samples + 1:
            all_rows.append(_eval_bon_codet(records, N))
    for k_cap in sorted(ref_out["results"].keys()):
        all_rows.append(ref_out["results"][k_cap])

    # Include Unconstrained Always-Thinking if fully cached for these problems
    ut_cache = _load_json(unconst_think_cache)
    if all(r["task_id"] in ut_cache for r in records):
        ut_p = [bool(ut_cache[r["task_id"]]["greedy_think"]["sealed_hidden_pass"]) for r in records]
        ut_t = [int(ut_cache[r["task_id"]]["greedy_think"]["n_tokens"]) for r in records]
        ut_tr = sum(1 for r in records if ut_cache[r["task_id"]]["greedy_think"].get("truncated_think"))
        all_rows.append({"name": "Always-Think Unconst (1024)", "pass1": float(np.mean(ut_p)), "mean_toks": float(np.mean(ut_t)), "passes": ut_p, "toks": ut_t, "stats": {"trunc": ut_tr}})

    # Strong Modern Reasoning Baseline 1: Budget-Forced Always-Thinking (B=256+224)
    bf_p = [bool(bf_think[r["task_id"]]["sealed_hidden_pass"]) for r in records]
    bf_t = [int(bf_think[r["task_id"]]["n_tokens"]) for r in records]
    all_rows.append({"name": "BF-Always-Think (256+224)", "pass1": float(np.mean(bf_p)), "mean_toks": float(np.mean(bf_t)), "passes": bf_p, "toks": bf_t, "stats": {}})

    # Strong Modern Reasoning Baseline 2: Budget-Forced Always-Thinking + Retry384 on PubFail
    bfr_p, bfr_t = [], []
    for r in records:
        tid = r["task_id"]
        c0 = bf_think[tid]
        t_tot = c0["n_tokens"]
        chosen = c0
        if not (c0["syntax_ok"] and c0["pub_all"]) and tid in bf_retry:
            rt = bf_retry[tid]
            t_tot += rt["n_tokens"]
            if _better(rt, chosen) > 0 or (_better(rt, chosen) == 0 and rt["syntax_ok"]):
                chosen = rt
        bfr_p.append(bool(chosen["sealed_hidden_pass"]))
        bfr_t.append(t_tot)
    all_rows.append({"name": "BF-Always-Think + Retry384", "pass1": float(np.mean(bfr_p)), "mean_toks": float(np.mean(bfr_t)), "passes": bfr_p, "toks": bfr_t, "stats": {}})

    # ---- OUR SCEB-BF PARETO FRONTIER ----
    sceb_cfgs = [
        ("SCEB-BF PubOnly  (PubFail only)", 1e9, True, True, False, True, True, False, False),
        ("SCEB-BF Ultra    (q95)", q95, True, True, False, True, True, False, False),
        ("SCEB-BF Lite     (q85)", q85, True, True, False, True, True, False, False),
        ("SCEB-BF Fast     (q75)", q75, True, True, False, True, True, False, False),
        ("SCEB-BF Balanced (q65)", q65, True, True, False, True, True, False, False),
        ("SCEB-BF StrictP  (q65,Pub>0)", q65, True, True, True, True, True, False, False),
        ("SCEB-BF DiffOr   (q65,Diff160)", q65, True, True, False, True, True, True, False),
        ("SCEB-BF Max      (q65,Retry)", q65, True, True, True, True, True, False, True),
        # ---- STRICT CONTROLLED ABLATIONS (matched to Balanced q65!) ----
        ("Abl: No-EntGate  (always esc)", -1.0, False, True, False, True, True, False, False),
        ("Abl: AnchoredRep (q65,buggy)", q65, True, True, False, True, False, False, False),
        ("Abl: No-FastRep  (q65,no T1)", q65, True, True, False, False, True, False, False),
        ("Abl: No-PubCheck (q65,NLL only)", q65, True, False, False, False, True, False, False),
    ]
    for cfg in sceb_cfgs:
        all_rows.append(
            run_sceb_bf(eng, pubs, records, fast_repairs, bf_think, bf_retry, anchored_repairs, diff_cache, *cfg)
        )
    _save_json(diff_cache_path, diff_cache)

    # Matched-Exit-Rate Random Gate Ablation matched to SCEB-BF Fast (q75) & Balanced (q65)
    bal_row = next(r for r in all_rows if r["name"].startswith("SCEB-BF Balanced"))
    ex_rate = bal_row["stats"].get("early_exit", 0) / max(1, len(records))
    all_rows.append(eval_random_gate_bf(records, bf_think, ex_rate, n_trials=1000))

    # ---- Print Publication-Grade Matched-Token Pareto Table ----
    print("\n================ SCEB-BF EXACT MATCHED-TOKEN PARETO TABLE (EXACT GENERATED TOKENS) ================")
    print(f"{'Method':32s} | {'Pass@1':>8s} | {'Solved':>7s} | {'MeanToks':>9s} | {'vsGrdy':>7s} | {'vsBFTh':>7s} | {'Notes'}")
    print("-" * 116)
    g_tok = all_rows[0]["mean_toks"]
    bf_tok = float(np.mean(bf_t))
    for row in all_rows:
        sol = sum(1 for x in row["passes"] if x) if row["passes"] else int(round(row["pass1"] * len(records)))
        mg = row["mean_toks"] / max(1.0, g_tok)
        mb = row["mean_toks"] / max(1.0, bf_tok)
        st = row.get("stats", {})
        notes = ""
        if "early_exit" in st or "tier2_bf_think" in st:
            notes = (
                f"exit={st.get('early_exit',0)} t1Ex={st.get('tier1_fast_rep_exit',0)} "
                f"t2Th={st.get('tier2_bf_think',0)} t3Rt={st.get('tier3_retry',0)} "
                f"dW/L={st.get('diff_win',0)}/{st.get('diff_loss',0)}"
            )
        elif "trunc" in st:
            notes = f"trunc={st['trunc']}"
        elif "std_pass1" in st:
            notes = f"std={100*st['std_pass1']:.2f}% ({st['trials']} trials)"
        print(f"{row['name']:32s} | {100*row['pass1']:7.2f}% | {sol:3d}/{len(records):<3d} | {row['mean_toks']:9.1f} | {mg:6.2f}x | {mb:6.2f}x | {notes}")

    # ---- Exact Paired McNemar + Bootstrap 95% CIs ----
    by_name = {r["name"]: r for r in all_rows if r["passes"]}
    codet_top = "BoN-CodeT (N=16)" if "BoN-CodeT (N=16)" in by_name else "BoN-CodeT (N=8)"
    bon_top = "BoN-PubLogP (N=16)" if "BoN-PubLogP (N=16)" in by_name else "BoN-PubLogP (N=8)"
    print("\n================ EXACT MCNEMAR p-VALUES & 95% BOOTSTRAP CIs ================")
    stat_rows = []
    for a_n, b_n in [
        ("SCEB-BF Ultra    (q95)", "BoN-PubLogP (N=1)"),
        ("SCEB-BF Ultra    (q95)", codet_top),
        ("SCEB-BF Ultra    (q95)", "BF-Always-Think (256+224)"),
        ("SCEB-BF Lite     (q85)", "BoN-PubLogP (N=1)"),
        ("SCEB-BF Lite     (q85)", codet_top),
        ("SCEB-BF Lite     (q85)", "BF-Always-Think (256+224)"),
        ("SCEB-BF Fast     (q75)", "BoN-PubLogP (N=1)"),
        ("SCEB-BF Fast     (q75)", codet_top),
        ("SCEB-BF Fast     (q75)", "BF-Always-Think (256+224)"),
        ("SCEB-BF Balanced (q65)", "BoN-PubLogP (N=1)"),
        ("SCEB-BF Balanced (q65)", codet_top),
        ("SCEB-BF Balanced (q65)", bon_top),
        ("SCEB-BF Balanced (q65)", "BF-Always-Think (256+224)"),
        ("SCEB-BF Balanced (q65)", "Abl: AnchoredRep (q65,buggy)"),
        ("SCEB-BF Max      (q65,Retry)", "BoN-PubLogP (N=1)"),
        ("SCEB-BF Max      (q65,Retry)", codet_top),
        ("SCEB-BF Max      (q65,Retry)", "BF-Always-Think (256+224)"),
        ("SCEB-BF Max      (q65,Retry)", "BF-Always-Think + Retry384"),
    ]:
        if a_n in by_name and b_n in by_name:
            ra, rb = by_name[a_n], by_name[b_n]
            ao, bo, pv = mcnemar_exact_p(ra["passes"], rb["passes"])
            ci = bootstrap_ci_diff(ra["passes"], rb["passes"], ra["toks"], rb["toks"])
            print(
                f"  {a_n:28s} vs {b_n:28s}: +{ao:2d}/-{bo:2d} (p={pv:.4f}) | "
                f"ΔAcc={ci['acc_diff_pp']:+5.2f}pp {ci['acc_diff_ci95_pp']} | "
                f"TokSav={ci['tok_savings_x']:.2f}x {ci['tok_savings_ci95_x']}"
            )
            stat_rows.append({"a": a_n, "b": b_n, "a_only": ao, "b_only": bo, "p_exact": pv, **ci})

    res_dir = os.path.join(base_dir, "results")
    os.makedirs(res_dir, exist_ok=True)
    out_json = os.path.join(res_dir, f"humaneval_{model_slug}_{args.out_tag}.json")
    with open(out_json, "w") as f:
        json.dump(
            {
                "model": args.model,
                "n_problems": len(records),
                "auroc": {"nll_mean": auroc_mean, "nll_max": auroc_max, "pub_plus_nll": auroc_comb},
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
                "quantiles_pub_ok": {"q55": q55, "q65": q65, "q75": q75, "q85": q85, "q95": q95},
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
    print(f"\nSaved full SCEB-BF JSON results -> {out_json}")
    paired_json = os.path.join(res_dir, f"paired_outcomes_humaneval{len(records)}_{model_slug}.json")
    with open(paired_json, "w") as f:
        json.dump(
            {
                "benchmark": f"HumanEval-{len(records)}" + (f" (stride={args.stride})" if args.stride > 1 else ""),
                "model": args.model,
                "task_ids": [r["task_id"] for r in records],
                "greedy_nll_mean": [r["greedy"]["nll_mean"] for r in records],
                "greedy_nll_max": [r["greedy"]["nll_max"] for r in records],
                "greedy_pub_ok": [int(r["greedy"]["syntax_ok"] and r["greedy"]["pub_all"]) for r in records],
                "pubfail_anchoring": {
                    "task_ids": [r["task_id"] for r in pub_fails],
                    "greedy_hidden_pass": [int(r["greedy"]["sealed_hidden_pass"]) for r in pub_fails],
                    "fast_1shot_pub_ok": [
                        int(bool(fast_repairs.get(r["task_id"], {}).get("steps") and fast_repairs[r["task_id"]]["steps"][0]["syntax_ok"] and fast_repairs[r["task_id"]]["steps"][0]["pub_all"]))
                        for r in pub_fails
                    ],
                    "fast_1shot_pass": [
                        int(bool(fast_repairs.get(r["task_id"], {}).get("steps") and fast_repairs[r["task_id"]]["steps"][0]["sealed_hidden_pass"]))
                        for r in pub_fails
                    ],
                    "anchored_bf256_pass": [int(anchored_repairs[r["task_id"]]["sealed_hidden_pass"]) for r in pub_fails],
                    "clean_slate_bf256_pass": [int(bf_think[r["task_id"]]["sealed_hidden_pass"]) for r in pub_fails],
                    "fast_1shot_tokens": [
                        int(fast_repairs[r["task_id"]]["steps"][0]["n_tokens"]) if fast_repairs.get(r["task_id"], {}).get("steps") else 0
                        for r in pub_fails
                    ],
                    "anchored_bf256_tokens": [int(anchored_repairs[r["task_id"]]["n_tokens"]) for r in pub_fails],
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
    print(f"Saved paired outcomes JSON -> {paired_json}")


if __name__ == "__main__":
    main()
