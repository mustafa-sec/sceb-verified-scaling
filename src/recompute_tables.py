"""Independent Python 3.9.6+ stdlib-only verifier for all SCEB-BF benchmark tables,
rank AUROCs, exact two-sided McNemar p-values, anchoring/prefix-fork decompositions,
and 10,000-draw paired bootstrap 95% confidence intervals.

Zero external packages required (uses only json, math, os, statistics, sys, typing).
Implements NumPy-compatible SeedSequence + PCG64 + Lemire bounded uint32 sampling in pure
stdlib Python so every 10,000-draw bootstrap CI matches the archived summary JSONs and
published paper/README tables bit-for-bit.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
from typing import Any, Dict, List, Optional, Tuple


_MASK32 = (1 << 32) - 1
_MASK64 = (1 << 64) - 1
_MASK128 = (1 << 128) - 1
_PCG64_MULT = 2549297995355413924 * (1 << 64) + 4865540595714422341


def compute_auroc(labels_pos_fail: List[int], scores: List[float]) -> float:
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


def mcnemar_exact_p(a_pass: List[int], b_pass: List[int]) -> Tuple[int, int, float]:
    a_only = sum(1 for a, b in zip(a_pass, b_pass) if a and not b)
    b_only = sum(1 for a, b in zip(a_pass, b_pass) if b and not a)
    n = a_only + b_only
    if n == 0:
        return 0, 0, 1.0
    k = min(a_only, b_only)
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0
    return a_only, b_only, min(1.0, p)


def _seed_sequence_u64(seed: int, n_words: int = 4) -> List[int]:
    """Pure-stdlib implementation of NumPy SeedSequence.generate_state(n_words, uint64)."""
    entropy: List[int] = []
    x = seed
    while True:
        entropy.append(x & _MASK32)
        x >>= 32
        if x == 0:
            break
    hash_const = 0x43B0D7E5

    def hashmix(val: int) -> int:
        nonlocal hash_const
        val ^= hash_const
        hash_const = (hash_const * 0x931E8875) & _MASK32
        val = (val * hash_const) & _MASK32
        val ^= val >> 16
        return val

    def mix(a: int, b: int) -> int:
        res = ((0xCA01F9DD * a) - (0x4973F715 * b)) & _MASK32
        res ^= res >> 16
        return res

    pool = [hashmix(entropy[i] if i < len(entropy) else 0) for i in range(4)]
    for i_src in range(4):
        for i_dst in range(4):
            if i_src != i_dst:
                pool[i_dst] = mix(pool[i_dst], hashmix(pool[i_src]))

    hc = 0x8B51F9DD
    out32: List[int] = []
    for i in range(n_words * 2):
        dv = pool[i % 4] ^ hc
        hc = (hc * 0x58F38DED) & _MASK32
        dv = (dv * hc) & _MASK32
        dv ^= dv >> 16
        out32.append(dv)
    return [out32[2 * i] | (out32[2 * i + 1] << 32) for i in range(n_words)]


def pcg64_bootstrap_counts(n: int, n_boot: int = 10000, seed: int = 12345) -> List[List[int]]:
    """Generate per-resample index frequency vectors matching
    np.random.default_rng(seed).integers(0, n, size=(n_boot, n)) bit-for-bit."""
    w = _seed_sequence_u64(seed, 4)
    initstate = (w[0] << 64) | w[1]
    initseq = (w[2] << 64) | w[3]
    inc = ((initseq << 1) | 1) & _MASK128
    mult = _PCG64_MULT
    state = (inc + initstate) & _MASK128
    state = (state * mult + inc) & _MASK128
    thresh = ((-n) & _MASK32) % n
    has_u32 = False
    buf_u32 = 0
    rows: List[List[int]] = []
    mask32 = _MASK32
    mask64 = _MASK64
    mask128 = _MASK128
    for _ in range(n_boot):
        row = [0] * n
        for _j in range(n):
            while True:
                if has_u32:
                    has_u32 = False
                    u32 = buf_u32
                else:
                    state = (state * mult + inc) & mask128
                    x = ((state >> 64) ^ state) & mask64
                    rot = state >> 122
                    u64 = ((x >> rot) | (x << ((-rot) & 63))) & mask64
                    buf_u32 = u64 >> 32
                    has_u32 = True
                    u32 = u64 & mask32
                m = u32 * n
                if (m & mask32) >= thresh:
                    break
            row[m >> 32] += 1
        rows.append(row)
    return rows


def _quantile_linear(sorted_vals: List[float], q: float) -> float:
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def bootstrap_ci_from_counts(
    boot_counts: List[List[int]],
    a_pass: List[int],
    b_pass: List[int],
    a_tok: List[int],
    b_tok: List[int],
) -> Dict[str, Any]:
    n = len(a_pass)
    nz_dp = [(i, a - b) for i, (a, b) in enumerate(zip(a_pass, b_pass)) if a != b]
    inv_n = 100.0 / n
    min_ta = float(n)
    diffs: List[float] = []
    ratios: List[float] = []
    for cnt in boot_counts:
        ds = 0
        for i, d in nz_dp:
            ds += cnt[i] * d
        ta = 0
        tb = 0
        for i, c in enumerate(cnt):
            if c:
                ta += c * a_tok[i]
                tb += c * b_tok[i]
        diffs.append(ds * inv_n)
        ratios.append(tb / (float(ta) if ta > n else min_ta))
    diffs.sort()
    ratios.sort()
    return {
        "acc_diff_pp": round(100.0 * (sum(a_pass) - sum(b_pass)) / n, 2),
        "acc_diff_ci95_pp": [round(_quantile_linear(diffs, 0.025), 2), round(_quantile_linear(diffs, 0.975), 2)],
        "tok_savings_x": round(sum(b_tok) / max(1.0, float(sum(a_tok))), 2),
        "tok_savings_ci95_x": [round(_quantile_linear(ratios, 0.025), 2), round(_quantile_linear(ratios, 0.975), 2)],
    }


def verify_paired_vs_summary(
    paired_path: str,
    summary_path: str,
    key_pairs: List[Tuple[str, str]],
    published_cis: Dict[Tuple[str, str], Dict[str, List[float]]],
    label: str,
    pilot_summary_path: Optional[str] = None,
) -> None:
    with open(paired_path, "r", encoding="utf-8") as f:
        paired = json.load(f)
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    methods = paired["methods"]
    sum_rows = {r["name"]: r for r in summary["rows"]}
    n_items = len(next(iter(methods.values()))["passes"])

    print(f"\n=== RECOMPUTING {label} ({paired['model']}, N={n_items}) ===")
    checked = 0
    for name, dat in methods.items():
        ps = dat["passes"]
        ts = dat["tokens"]
        n = len(ps)
        acc = sum(ps) / n
        mt = sum(ts) / n
        if name in sum_rows:
            sr = sum_rows[name]
            ref_acc = sr["pass1"] if "pass1" in sr else sr["acc"]
            ref_mt = sr["mean_toks"]
            assert abs(acc - ref_acc) < 1e-6, f"Accuracy mismatch on {name}: {acc} vs {ref_acc}"
            assert abs(mt - ref_mt) < 1e-4, f"Token mismatch on {name}: {mt} vs {ref_mt}"
            checked += 1
        print(f"  {name:34s} | Acc={100*acc:6.2f}% ({sum(ps):3d}/{n:<3d}, tot={sum(ts):6d}) | MeanToks={mt:7.1f}")
    for r in summary["rows"]:
        if "RandomGate" in r["name"]:
            r_acc = r["pass1"] if "pass1" in r else r["acc"]
            print(
                f"  {r['name']:34s} | Acc={100*r_acc:6.2f}% (~{r['solved']:3d}/{n_items:<3d}, "
                f"rounded MC expectation over 1,000 trials) | MeanToks={r['mean_toks']:7.1f}"
            )
    print(f"  [OK] Verified {checked} deterministic methods match archived summary JSON to <1e-6 accuracy / <1e-4 tokens.")

    # Verify ALL AUROCs present in archived summary JSON
    g_key = "BoN-PubLogP (N=1)" if "BoN-PubLogP (N=1)" in methods else "Greedy Fast CoT (N=1)"
    fail_y = [0 if p else 1 for p in methods[g_key]["passes"]]
    auroc_summary = summary.get("auroc", {})
    auroc_parts: List[str] = []
    if "greedy_nll_mean" in paired and "nll_mean" in auroc_summary:
        a_nll = compute_auroc(fail_y, paired["greedy_nll_mean"])
        assert abs(a_nll - auroc_summary["nll_mean"]) < 1e-6, f"AUROC nll_mean mismatch: {a_nll} vs {auroc_summary['nll_mean']}"
        auroc_parts.append(f"nll_mean={a_nll:.3f}")
    if "greedy_nll_max" in paired and "nll_max" in auroc_summary:
        a_max = compute_auroc(fail_y, paired["greedy_nll_max"])
        assert abs(a_max - auroc_summary["nll_max"]) < 1e-6, f"AUROC nll_max mismatch: {a_max} vs {auroc_summary['nll_max']}"
        auroc_parts.append(f"nll_max={a_max:.3f}")
    if "greedy_pub_ok" in paired and "pub_plus_nll" in auroc_summary:
        a_comb = compute_auroc(
            fail_y,
            [(10.0 if not ok else 0.0) + s for ok, s in zip(paired["greedy_pub_ok"], paired["greedy_nll_mean"])],
        )
        assert abs(a_comb - auroc_summary["pub_plus_nll"]) < 1e-6, "AUROC pub_plus_nll mismatch"
        auroc_parts.append(f"pub_fail+nll_mean={a_comb:.3f}")
    if "greedy_sympy_flag" in paired and "sympy_plus_nll" in auroc_summary:
        a_sym = compute_auroc(
            fail_y,
            [(5.0 if flg else 0.0) + s for flg, s in zip(paired["greedy_sympy_flag"], paired["greedy_nll_mean"])],
        )
        assert abs(a_sym - auroc_summary["sympy_plus_nll"]) < 1e-6, "AUROC sympy_plus_nll mismatch"
        auroc_parts.append(f"sympy_err+nll_mean={a_sym:.3f}")
    assert len(auroc_parts) == len(auroc_summary), f"Unchecked AUROC keys in {label}: {auroc_summary.keys()}"
    print(f"  [OK] Recomputed ALL {len(auroc_parts)} AUROCs: " + ", ".join(auroc_parts))

    # Also check HumanEval/0..39 pilot AUROCs from first 40 items when provided
    if pilot_summary_path and os.path.exists(pilot_summary_path):
        with open(pilot_summary_path, "r", encoding="utf-8") as f:
            pilot = json.load(f)
        p_fail = fail_y[:40]
        p_nll = compute_auroc(p_fail, paired["greedy_nll_mean"][:40])
        p_max = compute_auroc(p_fail, paired["greedy_nll_max"][:40])
        p_comb = compute_auroc(
            p_fail,
            [(10.0 if not ok else 0.0) + s for ok, s in zip(paired["greedy_pub_ok"][:40], paired["greedy_nll_mean"][:40])],
        )
        assert abs(p_nll - pilot["auroc"]["nll_mean"]) < 1e-6
        assert abs(p_max - pilot["auroc"]["nll_max"]) < 1e-6
        assert abs(p_comb - pilot["auroc"]["pub_plus_nll"]) < 1e-6
        print(
            f"  [OK] Recomputed HumanEval/0..39 Pilot AUROCs: "
            f"nll_mean={p_nll:.3f}, nll_max={p_max:.3f}, pub_fail+nll_mean={p_comb:.3f}"
        )

    # Verify Cognitive Anchoring breakdown (both all PubFails and initially hidden-wrong subset)
    if "pubfail_anchoring" in paired:
        pa = paired["pubfail_anchoring"]
        n_pf = len(pa["task_ids"])
        ao, bo, pv = mcnemar_exact_p(pa["clean_slate_bf256_pass"], pa["anchored_bf256_pass"])
        ca_sum = summary["cognitive_anchoring_on_pubfails"]
        ref_ca = ca_sum["mcnemar_clean_vs_anchored"]
        assert ao == ref_ca["clean_only"] and bo == ref_ca["anch_only"] and abs(pv - ref_ca["p_exact"]) < 1e-9

        tid_to_idx = {t: i for i, t in enumerate(paired["task_ids"])}
        g_passes = methods[g_key]["passes"]
        g_pf_pass = [g_passes[tid_to_idx[t]] for t in pa["task_ids"]]
        if "greedy_hidden_pass" in pa:
            assert pa["greedy_hidden_pass"] == g_pf_pass
        already_pass_ids = [t for t, gp in zip(pa["task_ids"], g_pf_pass) if gp == 1]
        n_wrong = n_pf - len(already_pass_ids)
        cln_post = sum(pa["clean_slate_bf256_pass"])
        anc_post = sum(pa["anchored_bf256_pass"])
        fst_post = sum(pa["fast_1shot_pass"])
        cln_true = sum(v for v, gp in zip(pa["clean_slate_bf256_pass"], g_pf_pass) if gp == 0)
        anc_true = sum(v for v, gp in zip(pa["anchored_bf256_pass"], g_pf_pass) if gp == 0)
        fst_true = sum(v for v, gp in zip(pa["fast_1shot_pass"], g_pf_pass) if gp == 0)
        # Assert explicit post-attempt and wrong-to-correct fields in archived summary JSON
        assert ca_sum["n_pub_fail"] == n_pf
        assert ca_sum["n_pub_fail_hidden_wrong"] == n_wrong
        assert ca_sum["n_pub_fail_already_hidden_pass"] == len(already_pass_ids)
        assert ca_sum["already_hidden_pass_task_ids"] == already_pass_ids
        assert ca_sum["fast_1shot_post_attempt_pass"] == fst_post
        assert ca_sum["anchored_bf256_post_attempt_pass"] == anc_post
        assert ca_sum["clean_slate_bf256_post_attempt_pass"] == cln_post
        assert ca_sum["fast_1shot_wrong_to_correct"] == fst_true
        assert ca_sum["anchored_bf256_wrong_to_correct"] == anc_true
        assert ca_sum["clean_slate_bf256_wrong_to_correct"] == cln_true
        print(
            f"  [OK] Cognitive Anchoring on N={n_pf} PubFails ({n_wrong} initially hidden-wrong, "
            f"{len(already_pass_ids)} already hidden-pass {already_pass_ids}):\n"
            f"       Post-attempt pass (N={n_pf}): Fast1Shot={fst_post}/{n_pf}, "
            f"Anchored={anc_post}/{n_pf}, CleanSlate={cln_post}/{n_pf} "
            f"(+{ao}/-{bo}, exact p={pv:.5f})\n"
            f"       True fixes (N={n_wrong} hidden-wrong): Fast1Shot={fst_true}/{n_wrong} ({100*fst_true/n_wrong:.1f}%), "
            f"Anchored={anc_true}/{n_wrong} ({100*anc_true/n_wrong:.1f}%), "
            f"CleanSlate={cln_true}/{n_wrong} ({100*cln_true/n_wrong:.1f}%)"
        )
        if "clean_slate_bf256_tokens" in pa:
            mc = statistics.mean(pa["clean_slate_bf256_tokens"])
            ma = statistics.mean(pa["anchored_bf256_tokens"])
            mf = statistics.mean(pa["fast_1shot_tokens"])
            msg = f"       Observed attempt mean tokens (N={n_pf}): CleanSlate={mc:.2f}, Anchored={ma:.2f}, Fast1Shot={mf:.2f}"
            if "fast_1shot_pub_ok" in pa:
                n_t1_fail = sum(1 for ok in pa["fast_1shot_pub_ok"] if not ok)
                tok_t1_fail = sum(t for t, ok in zip(pa["fast_1shot_tokens"], pa["fast_1shot_pub_ok"]) if not ok)
                msg += f" | Failed Tier-1 fast repairs: {n_t1_fail} attempts ({tok_t1_fail} toks)"
            print(msg)

    # Verify GSM8K SymPy Prefix-Forking breakdown (honest already-correct vs initially-wrong counts)
    if "sympy_prefix_fork" in paired:
        spf = paired["sympy_prefix_fork"]
        mp = statistics.mean(spf["prefix_preserved"]) if spf["prefix_preserved"] else 0.0
        ms = statistics.mean(spf["fork_suffix_tokens"]) if spf["fork_suffix_tokens"] else 0.0
        share = 100.0 * sum(spf["prefix_preserved"]) / max(1, sum(spf["prefix_preserved"]) + sum(spf["fork_suffix_tokens"]))
        gb = spf["greedy_correct_before"]
        fa = spf["fork_correct_after"]
        n_after = sum(fa)
        n_already = sum(1 for a, b in zip(gb, fa) if a and b)
        n_wrong_init = sum(1 for a in gb if not a)
        n_fixed_wrong = sum(1 for a, b in zip(gb, fa) if (not a) and b)
        n_stayed_wrong = sum(1 for a, b in zip(gb, fa) if (not a) and (not b))
        assert n_after == spf["n_correct_after_fork"] == 8
        assert n_already == spf["n_already_correct"] == 7
        assert n_wrong_init == spf["n_initially_wrong"] == 6
        assert n_fixed_wrong == spf["n_fixed_from_wrong"] == 1
        assert n_stayed_wrong == spf["n_stayed_wrong"] == 5
        print(
            f"  [OK] SymPy Prefix-Fork (Theorem 3, N={spf['n_caught']} flagged): "
            f"{n_after}/{spf['n_caught']} correct after fork ({n_already} already correct before/after, "
            f"{n_fixed_wrong}/{n_wrong_init} initially wrong fixed, {n_stayed_wrong} stayed wrong) | "
            f"prefix={mp:.1f}t, suffix={ms:.1f}t, preserved prefix share={share:.1f}% (no separate full-regen control)"
        )

    # Exact 10,000-draw PCG64 bootstrap (seed 12345) verifying ALL archived stats_tests + published CIs
    boot_counts = pcg64_bootstrap_counts(n_items, n_boot=10000, seed=12345)

    # 1. Assert exact bit-for-bit parity against every archived stats_tests entry in summary JSON
    archived_stats = summary.get("stats_tests", [])
    if archived_stats:
        for st in archived_stats:
            a_n, b_n = st["a"], st["b"]
            ao, bo, pv = mcnemar_exact_p(methods[a_n]["passes"], methods[b_n]["passes"])
            ci = bootstrap_ci_from_counts(
                boot_counts, methods[a_n]["passes"], methods[b_n]["passes"], methods[a_n]["tokens"], methods[b_n]["tokens"]
            )
            assert ao == st["a_only"] and bo == st["b_only"], f"McNemar mismatch {a_n} vs {b_n}"
            assert abs(pv - st["p_exact"]) < 1e-12, f"p_exact mismatch {a_n} vs {b_n}"
            assert ci["acc_diff_pp"] == st["acc_diff_pp"], f"acc_diff mismatch {a_n} vs {b_n}"
            assert ci["acc_diff_ci95_pp"] == st["acc_diff_ci95_pp"], (
                f"acc_diff_ci95 mismatch {a_n} vs {b_n}: {ci['acc_diff_ci95_pp']} vs {st['acc_diff_ci95_pp']}"
            )
            assert ci["tok_savings_x"] == st["tok_savings_x"], f"tok_savings mismatch {a_n} vs {b_n}"
            assert ci["tok_savings_ci95_x"] == st["tok_savings_ci95_x"], (
                f"tok_savings_ci95 mismatch {a_n} vs {b_n}: {ci['tok_savings_ci95_x']} vs {st['tok_savings_ci95_x']}"
            )
        print(f"  [OK] Verified exact 10,000-draw PCG64 parity on ALL {len(archived_stats)} archived stats_tests entries (0 mismatches).")

    # 1b. Assert exact parity against every archived mcnemar entry in summary JSON (e.g. all 8 GSM8K entries)
    archived_mcnemar = summary.get("mcnemar", [])
    if archived_mcnemar:
        for mc in archived_mcnemar:
            a_n, b_n = mc["a"], mc["b"]
            ao, bo, pv = mcnemar_exact_p(methods[a_n]["passes"], methods[b_n]["passes"])
            sav = sum(methods[b_n]["tokens"]) / max(1.0, float(sum(methods[a_n]["tokens"])))
            assert ao == mc["a_only"] and bo == mc["b_only"], f"Archived McNemar count mismatch {a_n} vs {b_n}"
            assert abs(pv - mc["p_exact"]) < 1e-12, f"Archived McNemar p_exact mismatch {a_n} vs {b_n}: {pv} vs {mc['p_exact']}"
            assert abs(sav - mc["tok_savings_vs_b"]) < 1e-9, (
                f"Archived tok_savings_vs_b mismatch {a_n} vs {b_n}: {sav} vs {mc['tok_savings_vs_b']}"
            )
        print(f"  [OK] Verified exact McNemar and token-savings parity on ALL {len(archived_mcnemar)} archived mcnemar entries (0 mismatches).")

    # 2. Print key comparisons and assert exact parity with published README/paper CIs
    print("  Paired Exact McNemar & 10,000-Draw PCG64 Bootstrap 95% CIs (seed=12345):")
    for a_n, b_n in key_pairs:
        if a_n in methods and b_n in methods:
            ao, bo, pv = mcnemar_exact_p(methods[a_n]["passes"], methods[b_n]["passes"])
            ci = bootstrap_ci_from_counts(
                boot_counts, methods[a_n]["passes"], methods[b_n]["passes"], methods[a_n]["tokens"], methods[b_n]["tokens"]
            )
            if (a_n, b_n) in published_cis:
                exp = published_cis[(a_n, b_n)]
                if "acc_diff_ci95_pp" in exp:
                    assert ci["acc_diff_ci95_pp"] == exp["acc_diff_ci95_pp"], (
                        f"Published dAcc CI mismatch on {a_n} vs {b_n}: {ci['acc_diff_ci95_pp']} vs {exp['acc_diff_ci95_pp']}"
                    )
                if "tok_savings_ci95_x" in exp:
                    assert ci["tok_savings_ci95_x"] == exp["tok_savings_ci95_x"], (
                        f"Published Sav CI mismatch on {a_n} vs {b_n}: {ci['tok_savings_ci95_x']} vs {exp['tok_savings_ci95_x']}"
                    )
            print(
                f"    {a_n:30s} vs {b_n:26s}: +{ao:2d}/-{bo:2d} (p={pv:.4f}) | "
                f"dAcc={ci['acc_diff_pp']:+5.2f}pp {ci['acc_diff_ci95_pp']} | "
                f"Sav={ci['tok_savings_x']:.2f}x {ci['tok_savings_ci95_x']}"
            )
    if published_cis:
        print(f"  [OK] Asserted exact parity on all {len(published_cis)} published paper/README 95% CIs.")


def main() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res_dir = os.path.join(repo_root, "results")

    verify_paired_vs_summary(
        os.path.join(res_dir, "paired_outcomes_humaneval164_qwen3_1_7b.json"),
        os.path.join(res_dir, "humaneval_qwen3-1_7b-4bit_full164_bf.json"),
        [
            ("SCEB-BF PubOnly  (PubFail only)", "BoN-CodeT (N=8)"),
            ("SCEB-BF Lite     (q85)", "BoN-PubLogP (N=1)"),
            ("SCEB-BF Lite     (q85)", "BoN-CodeT (N=8)"),
            ("SCEB-BF Lite     (q85)", "BF-Always-Think (256+224)"),
            ("SCEB-BF Balanced (q65)", "BoN-PubLogP (N=8)"),
            ("SCEB-BF Balanced (q65)", "BF-Always-Think (256+224)"),
            ("SCEB-BF Balanced (q65)", "Abl: AnchoredRep (q65,buggy)"),
            ("SCEB-BF Max      (q65,Retry)", "BoN-CodeT (N=8)"),
            ("SCEB-BF Max      (q65,Retry)", "BF-Always-Think (256+224)"),
            ("SCEB-BF Max      (q65,Retry)", "BF-Always-Think + Retry384"),
        ],
        {
            ("SCEB-BF PubOnly  (PubFail only)", "BoN-CodeT (N=8)"): {"tok_savings_ci95_x": [3.46, 4.74]},
            ("SCEB-BF Lite     (q85)", "BoN-CodeT (N=8)"): {"tok_savings_ci95_x": [2.89, 3.76]},
            ("SCEB-BF Lite     (q85)", "BF-Always-Think (256+224)"): {"tok_savings_ci95_x": [1.33, 1.79]},
            ("SCEB-BF Balanced (q65)", "Abl: AnchoredRep (q65,buggy)"): {"acc_diff_ci95_pp": [3.05, 10.98]},
        },
        "HumanEval-164 (Qwen3-1.7B-4bit)",
        pilot_summary_path=os.path.join(res_dir, "humaneval_qwen3-1_7b-4bit_pilot40_bf.json"),
    )

    verify_paired_vs_summary(
        os.path.join(res_dir, "paired_outcomes_gsm8k100_qwen3_1_7b.json"),
        os.path.join(res_dir, "gsm8k_qwen3-1_7b-4bit_gsm100_bf.json"),
        [
            ("Math-SCEB-Gate60  (q60,PAL+Th)", "Self-Consistency Maj@8"),
            ("Math-SCEB-Gate60  (q60,PAL+Th)", "BF-Always-Think (256+160)"),
            ("Math-SCEB-Opt40   (q40,PAL+Th)", "Greedy Fast CoT (N=1)"),
            ("Math-SCEB-Opt40   (q40,PAL+Th)", "Self-Consistency Maj@8"),
            ("Math-SCEB-Opt40   (q40,PAL+Th)", "BF-Always-Think (256+160)"),
        ],
        {
            ("Math-SCEB-Gate60  (q60,PAL+Th)", "Self-Consistency Maj@8"): {"tok_savings_ci95_x": [3.28, 4.29]},
            ("Math-SCEB-Opt40   (q40,PAL+Th)", "Self-Consistency Maj@8"): {"tok_savings_ci95_x": [2.82, 3.5]},
        },
        "GSM8K-100 (Qwen3-1.7B-4bit)",
    )

    verify_paired_vs_summary(
        os.path.join(res_dir, "paired_outcomes_mbpp120_qwen3-1_7b-4bit.json"),
        os.path.join(res_dir, "mbpp_qwen3-1_7b-4bit_san120_bf.json"),
        [
            ("SCEB-BF PubOnly  (PubFail only)", "BoN-PubMV (N=8)"),
            ("SCEB-BF Lite     (q85)", "BoN-PubLogP (N=1)"),
            ("SCEB-BF Lite     (q85)", "BoN-PubMV (N=8)"),
            ("SCEB-BF Balanced (q65)", "BF-Always-Think (256+224)"),
            ("SCEB-BF Balanced (q65)", "Abl: AnchoredRep (q65,buggy)"),
        ],
        {
            ("SCEB-BF PubOnly  (PubFail only)", "BoN-PubMV (N=8)"): {"tok_savings_ci95_x": [2.42, 3.39]},
        },
        "MBPP-Sanitized-120 (Qwen3-1.7B-4bit)",
    )

    # Pooled Coding Cognitive Anchoring check across both independent coding benchmarks
    he_d = json.load(open(os.path.join(res_dir, "paired_outcomes_humaneval164_qwen3_1_7b.json"), "r", encoding="utf-8"))
    mb_d = json.load(open(os.path.join(res_dir, "paired_outcomes_mbpp120_qwen3-1_7b-4bit.json"), "r", encoding="utf-8"))
    ca_c = he_d["pubfail_anchoring"]["clean_slate_bf256_pass"] + mb_d["pubfail_anchoring"]["clean_slate_bf256_pass"]
    ca_a = he_d["pubfail_anchoring"]["anchored_bf256_pass"] + mb_d["pubfail_anchoring"]["anchored_bf256_pass"]
    ca_g = he_d["pubfail_anchoring"]["greedy_hidden_pass"] + mb_d["pubfail_anchoring"]["greedy_hidden_pass"]
    ao, bo, pv = mcnemar_exact_p(ca_c, ca_a)
    wrong_c = [v for v, g in zip(ca_c, ca_g) if g == 0]
    wrong_a = [v for v, g in zip(ca_a, ca_g) if g == 0]
    ao_w, bo_w, pv_w = mcnemar_exact_p(wrong_c, wrong_a)
    assert ao == ao_w == 16 and bo == bo_w == 3 and abs(pv - pv_w) < 1e-12
    e2e_c = he_d["methods"]["SCEB-BF Balanced (q65)"]["passes"] + mb_d["methods"]["SCEB-BF Balanced (q65)"]["passes"]
    e2e_a = he_d["methods"]["Abl: AnchoredRep (q65,buggy)"]["passes"] + mb_d["methods"]["Abl: AnchoredRep (q65,buggy)"]["passes"]
    ao2, bo2, pv2 = mcnemar_exact_p(e2e_c, e2e_a)
    assert ao2 == 16 and bo2 == 2
    print(
        f"\n=== POOLED CODING META-ANALYSIS (HumanEval-164 + MBPP-Sanitized-120, N={len(e2e_c)} problems) ===\n"
        f"  PubFails post-attempt (N={len(ca_c)}): Clean-Slate={sum(ca_c)}/{len(ca_c)} ({100*sum(ca_c)/len(ca_c):.1f}%) vs "
        f"Anchored={sum(ca_a)}/{len(ca_a)} ({100*sum(ca_a)/len(ca_a):.1f}%) | +{ao}/-{bo}, exact p={pv:.4f}\n"
        f"  Initially hidden-wrong true fixes (N={len(wrong_c)}): Clean-Slate={sum(wrong_c)}/{len(wrong_c)} "
        f"({100*sum(wrong_c)/len(wrong_c):.1f}%) vs Anchored={sum(wrong_a)}/{len(wrong_a)} "
        f"({100*sum(wrong_a)/len(wrong_a):.1f}%) | +{ao_w}/-{bo_w}, exact p={pv_w:.4f}\n"
        f"  End-to-End Balanced vs Anchored: {sum(e2e_c)}/{len(e2e_c)} ({100*sum(e2e_c)/len(e2e_c):.2f}%) vs "
        f"{sum(e2e_a)}/{len(e2e_a)} ({100*sum(e2e_a)/len(e2e_a):.2f}%) | +{ao2}/-{bo2}, exact p={pv2:.4f}"
    )

    print(
        "\n=== VERIFIER COVERAGE SUMMARY ===\n"
        "  Recomputed and asserted from per-problem paired arrays in results/:\n"
        "    - 56 full-cohort deterministic method rows (24 HumanEval-164, 16 GSM8K-100, 16 MBPP-120)\n"
        "    - 11 rank AUROCs (3 HumanEval-164, 3 HumanEval/0..39 pilot40, 3 GSM8K-100, 2 MBPP-120)\n"
        "    - 18 HumanEval-164 archived stats_tests, 9 MBPP-120 archived stats_tests, 8 GSM8K-100 archived mcnemar records\n"
        "    - 7 published paper/README 95% bootstrap CIs (10,000-draw PCG64, seed 12345), plus anchoring and prefix-fork breakdowns\n"
        "  Authenticated by SHA256SUMS.txt (no standalone per-problem paired array packaged):\n"
        "    - 12 archived summary stats_tests in results/humaneval_qwen3-1_7b-4bit_pilot40_bf.json (overlapping 40-problem pilot)"
    )

    print("\nALL_TABLES_AND_STATS_RECOMPUTED_AND_VERIFIED_OK")


if __name__ == "__main__":
    main()
