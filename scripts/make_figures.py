"""Generate publication-grade vector PDF figures (paper/figures/*.pdf) and
1600x900 (16:9, 200 DPI) editorial X summary graphic directly from archived raw JSONs.

Uses pure Matplotlib ASCII + mathtext (zero Unicode glyphs that could render as missing boxes).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Clean, high-contrast publication palette
C_SCEB = "#1D4ED8"      # Deep sapphire blue (SCEB-BF frontier)
C_SCEB_FILL = "#DBEAFE"
C_CODET = "#D97706"     # Amber (CodeT)
C_BON = "#64748B"       # Slate (BoN / Maj@N)
C_THINK = "#7C3AED"     # Violet (BF-Always-Think)
C_ANCH = "#DC2626"      # Crimson (Anchored / failure ablations)
C_GREEN = "#059669"     # Emerald (Clean-slate / positive wins)
C_INK = "#0F172A"
C_GRID = "#E2E8F0"
C_BG = "#FFFFFF"
C_CANVAS = "#F8FAFC"


def _set_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": C_INK,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#CBD5E1",
        "legend.fontsize": 8.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _row_map(summary: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {r["name"]: r for r in summary["rows"]}


def _acc_pct(row: Dict[str, Any]) -> float:
    return 100.0 * (row["pass1"] if "pass1" in row else row["acc"])


def _pubfail_breakdown(he_paired: Dict[str, Any]) -> Dict[str, Any]:
    """Compute exact post-attempt pass counts (N=42), true fixes among initially hidden-wrong
    drafts (N=40), and observed mean generated tokens per arm from archived paired JSON."""
    pa = he_paired["pubfail_anchoring"]
    n_pf = len(pa["task_ids"])
    gp = pa["greedy_hidden_pass"]
    n_wrong = sum(1 for x in gp if x == 0)
    return {
        "n_pf": n_pf,
        "n_wrong": n_wrong,
        "n_already": n_pf - n_wrong,
        "anch_pass": sum(pa["anchored_bf256_pass"]),
        "fast_pass": sum(pa["fast_1shot_pass"]),
        "clean_pass": sum(pa["clean_slate_bf256_pass"]),
        "anch_fix": sum(v for v, g in zip(pa["anchored_bf256_pass"], gp) if g == 0),
        "fast_fix": sum(v for v, g in zip(pa["fast_1shot_pass"], gp) if g == 0),
        "clean_fix": sum(v for v, g in zip(pa["clean_slate_bf256_pass"], gp) if g == 0),
        "anch_mt": statistics.mean(pa["anchored_bf256_tokens"]),
        "fast_mt": statistics.mean(pa["fast_1shot_tokens"]),
        "clean_mt": statistics.mean(pa["clean_slate_bf256_tokens"]),
    }


def make_fig1_humaneval_pareto(he164: Dict[str, Any], out_pdf: str) -> None:
    """Figure 1: HumanEval-164 Exact Matched Generated-Token Pareto Frontier."""
    _set_pub_style()
    rm = _row_map(he164)

    fig, ax = plt.subplots(figsize=(6.8, 4.3), dpi=300)
    ax.set_facecolor(C_BG)
    ax.grid(True, linestyle="--", linewidth=0.6, color=C_GRID, zorder=0)

    # BoN-PubLogP curve
    bon_names = ["BoN-PubLogP (N=1)", "BoN-PubLogP (N=2)", "BoN-PubLogP (N=4)", "BoN-PubLogP (N=8)"]
    bx = [rm[n]["mean_toks"] for n in bon_names]
    by = [_acc_pct(rm[n]) for n in bon_names]
    ax.plot(bx, by, marker="o", markersize=5.5, color=C_BON, linewidth=1.6, linestyle="--", label="BoN-PubLogP (N=1,2,4,8)", zorder=3)

    # BoN-CodeT points
    ct_names = ["BoN-CodeT (N=4)", "BoN-CodeT (N=8)"]
    cx = [rm[n]["mean_toks"] for n in ct_names]
    cy = [_acc_pct(rm[n]) for n in ct_names]
    ax.plot(cx, cy, marker="s", markersize=6.0, color=C_CODET, linewidth=1.7, linestyle="-.", label="BoN-CodeT (N=4,8)", zorder=4)

    # Refine Fast
    rx = [rm["Refine (K=2)"]["mean_toks"], rm["Refine (K=3)"]["mean_toks"]]
    ry = [_acc_pct(rm["Refine (K=2)"]), _acc_pct(rm["Refine (K=3)"])]
    ax.scatter(rx, ry, marker="^", s=46, color="#0EA5E9", label="Refine Fast (K=2,3)", zorder=4)

    # BF-Always-Think + Retry
    tx = [rm["BF-Always-Think (256+224)"]["mean_toks"], rm["BF-Always-Think + Retry384"]["mean_toks"]]
    ty = [_acc_pct(rm["BF-Always-Think (256+224)"]), _acc_pct(rm["BF-Always-Think + Retry384"])]
    ax.plot(tx, ty, marker="D", markersize=6.2, color=C_THINK, linewidth=1.7, linestyle=":", label="BF-Always-Think (+Retry384)", zorder=4)

    # SCEB-BF Pareto Frontier
    sceb_names = [
        "SCEB-BF PubOnly  (PubFail only)",
        "SCEB-BF Lite     (q85)",
        "SCEB-BF Balanced (q65)",
        "SCEB-BF DiffOr   (q65,Diff160)",
        "SCEB-BF StrictP  (q65,Pub>0)",
        "SCEB-BF Max      (q65,Retry)",
    ]
    sx = [rm[n]["mean_toks"] for n in sceb_names]
    sy = [_acc_pct(rm[n]) for n in sceb_names]
    ax.plot(sx, sy, marker="*", markersize=10.5, color=C_SCEB, linewidth=2.4, label="SCEB-BF (Ours)", zorder=6)

    # Key ablations (subtle reference markers)
    ax.scatter(
        [rm["Abl: AnchoredRep (q65,buggy)"]["mean_toks"]],
        [_acc_pct(rm["Abl: AnchoredRep (q65,buggy)"])],
        marker="X", s=68, color=C_ANCH, label="Abl: AnchoredRep (q65)", zorder=5,
    )
    ax.scatter(
        [rm["Abl: RandomGate (49% exit)"]["mean_toks"]],
        [_acc_pct(rm["Abl: RandomGate (49% exit)"])],
        marker="v", s=54, color="#94A3B8", edgecolor="#334155", linewidth=0.7, label="Abl: RandomGate (49% exit)", zorder=5,
    )

    # Non-thinking Oracle Pass@9 reference line (108/164 = 65.85%)
    ax.axhline(65.85, color="#475569", linestyle=":", linewidth=1.1, zorder=1)
    ax.text(845, 66.12, "Non-thinking Oracle Pass@9 (65.9%)", ha="right", va="bottom", fontsize=7.8, color="#475569", style="italic")

    # Clean non-overlapping annotations explicitly naming comparators
    ax.annotate(
        "PubOnly: 63.4%\n(204t, 4.02x vs CodeT-8)",
        xy=(sx[0], sy[0]), xytext=(70, 67.1),
        fontsize=7.8, fontweight="bold", color=C_SCEB,
        arrowprops=dict(arrowstyle="->", color=C_SCEB, lw=0.9),
    )
    ax.annotate(
        "Max: 68.3%\n(468t, 1.75x vs CodeT-8)",
        xy=(sx[-1], sy[-1]), xytext=(530, 68.2),
        fontsize=7.8, fontweight="bold", color=C_SCEB,
        arrowprops=dict(arrowstyle="->", color=C_SCEB, lw=0.9),
    )
    ax.annotate(
        "CodeT-8\n61.6% (819t)",
        xy=(cx[-1], cy[-1]), xytext=(695, 57.8),
        fontsize=7.8, color="#B45309",
        arrowprops=dict(arrowstyle="->", color=C_CODET, lw=0.9),
    )
    ax.annotate(
        "BF-Always-Think\n58.5% (384t)",
        xy=(tx[0], ty[0]), xytext=(108, 53.3),
        fontsize=7.8, color=C_THINK,
        arrowprops=dict(arrowstyle="->", color=C_THINK, lw=0.9),
    )
    ax.annotate(
        "AnchoredRep\n58.5% (-6.7pp, p=0.001)",
        xy=(rm["Abl: AnchoredRep (q65,buggy)"]["mean_toks"], _acc_pct(rm["Abl: AnchoredRep (q65,buggy)"])),
        xytext=(70, 60.6),
        fontsize=7.5, color=C_ANCH,
        arrowprops=dict(arrowstyle="->", color=C_ANCH, lw=0.9),
    )

    ax.set_xlabel("Exact Mean Generated Tokens per Problem (excluding input/prefill)")
    ax.set_ylabel("HumanEval-164 Pass@1 (%)")
    ax.set_title("HumanEval-164 Exact Matched Generated-Token Frontier (Qwen3-1.7B-4bit)")
    ax.set_xlim(55, 865)
    ax.set_ylim(52.5, 70.6)
    ax.legend(loc="lower right", ncol=2, framealpha=0.95)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def make_fig2_anchoring_and_ablations(he164: Dict[str, Any], he_paired: Dict[str, Any], out_pdf: str) -> None:
    """Figure 2: Two-panel mechanistic decomposition (A: Clean-Slate vs Anchored Prompt Configs and B: Controlled Ablations)."""
    _set_pub_style()
    rm = _row_map(he164)
    bd = _pubfail_breakdown(he_paired)
    n_pf = bd["n_pf"]
    n_wrong = bd["n_wrong"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.85), dpi=300, gridspec_kw={"width_ratios": [1.08, 1.32]})

    # Panel A: Clean-Slate vs Anchored Prompt Configurations on 42 PubFails (40 initially hidden-wrong)
    labels_a = [
        f"Anchored\nBF-Think\n({bd['anch_mt']:.2f}t)",
        f"Fast 1-Shot\nRepair\n({bd['fast_mt']:.2f}t)",
        f"Clean-Slate\nBF-Think\n({bd['clean_mt']:.2f}t)",
    ]
    vals_a = [
        100.0 * bd["anch_pass"] / n_pf,
        100.0 * bd["fast_pass"] / n_pf,
        100.0 * bd["clean_pass"] / n_pf,
    ]
    cnts_a = [bd["anch_pass"], bd["fast_pass"], bd["clean_pass"]]
    fixes_a = [bd["anch_fix"], bd["fast_fix"], bd["clean_fix"]]
    cols_a = [C_ANCH, "#0EA5E9", C_GREEN]
    bars1 = ax1.bar(labels_a, vals_a, color=cols_a, width=0.54, edgecolor="#1E293B", linewidth=0.7, zorder=3)
    ax1.grid(True, axis="y", linestyle="--", linewidth=0.6, color=C_GRID, zorder=0)
    for b, v, c, fx in zip(bars1, vals_a, cnts_a, fixes_a):
        ax1.text(
            b.get_x() + b.get_width() / 2.0,
            v + 1.1,
            f"{v:.1f}% ({c}/{n_pf})\nfix: {fx}/{n_wrong}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
        )
    ax1.set_xlim(-0.56, 2.56)
    ax1.set_ylim(0, 62.0)
    ax1.set_ylabel("Post-Attempt Hidden Pass (%)")
    ax1.set_title("(a) Prompt Configs on PubFails (N=42)", fontsize=9.8)
    ratio_fix = bd["clean_fix"] / max(1, bd["anch_fix"])
    ax1.text(
        0.5,
        0.96,
        f"True fixes (40 wrong): {bd['clean_fix']}/{n_wrong} vs {bd['anch_fix']}/{n_wrong} ({ratio_fix:.2f}x)\n"
        "McNemar +11/-1, p=0.00635 (2/42 already passed)",
        transform=ax1.transAxes,
        ha="center",
        va="top",
        fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ECFDF5", edgecolor=C_GREEN, lw=0.8),
    )
    ax1.tick_params(axis="x", labelsize=7.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: End-to-End Controlled Ablations at Matched Balanced (q65)
    abl_specs = [
        ("SCEB-BF Balanced\n(Full, 306t)", "SCEB-BF Balanced (q65)", C_SCEB),
        ("No-FastRep\n(288t)", "Abl: No-FastRep  (q65,no T1)", "#3B82F6"),
        ("RandomGate\n(49% ex, 283t)", "Abl: RandomGate (49% exit)", "#94A3B8"),
        ("No-PubCheck\n(NLL only, 228t)", "Abl: No-PubCheck (q65,NLL only)", C_CODET),
        ("AnchoredRep\n(buggy, 309t)", "Abl: AnchoredRep (q65,buggy)", C_ANCH),
    ]
    y_pos = np.arange(len(abl_specs))
    vals_b = [_acc_pct(rm[k]) for _, k, _ in abl_specs]
    cols_b = [c for _, _, c in abl_specs]
    bars2 = ax2.barh(y_pos, vals_b, color=cols_b, height=0.58, edgecolor="#1E293B", linewidth=0.7, zorder=3)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for lbl, _, _ in abl_specs], fontsize=7.9)
    ax2.invert_yaxis()
    ax2.grid(True, axis="x", linestyle="--", linewidth=0.6, color=C_GRID, zorder=0)
    ax2.set_xlim(52.0, 70.0)
    base_v = vals_b[0]
    for b, v in zip(bars2, vals_b):
        delta = v - base_v
        tag = f"{v:.2f}%" if abs(delta) < 1e-6 else f"{v:.2f}% ({delta:+.2f}pp)"
        ax2.text(v + 0.25, b.get_y() + b.get_height() / 2.0, tag, va="center", ha="left", fontsize=7.6, fontweight="bold")
    ax2.set_xlabel("HumanEval-164 Pass@1 (%)")
    ax2.set_title("(b) End-to-End Controlled Ablations (N=164)", fontsize=9.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def make_fig3_gsm8k_and_crossmodel(gsm: Dict[str, Any], second: Optional[Dict[str, Any]], out_pdf: str) -> None:
    """Figure 3: GSM8K-100 and MBPP-Sanitized-120 Exact Matched Generated-Token Scaling."""
    _set_pub_style()
    rm_g = _row_map(gsm)

    if second is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.65), dpi=300)
    else:
        fig, ax1 = plt.subplots(figsize=(5.6, 3.8), dpi=300)
        ax2 = None

    # Panel A: GSM8K-100
    ax1.set_facecolor(C_BG)
    ax1.grid(True, linestyle="--", linewidth=0.6, color=C_GRID, zorder=0)
    sc_names = ["Greedy Fast CoT (N=1)", "Self-Consistency Maj@4", "Self-Consistency Maj@8"]
    ax1.plot([rm_g[n]["mean_toks"] for n in sc_names], [_acc_pct(rm_g[n]) for n in sc_names],
             marker="o", markersize=5.8, color=C_BON, linewidth=1.6, linestyle="--", label="Self-Consistency (N=1,4,8)", zorder=3)
    ax1.scatter([rm_g["BF-Always-Think (256+160)"]["mean_toks"]], [_acc_pct(rm_g["BF-Always-Think (256+160)"])],
                marker="D", s=54, color=C_THINK, label="BF-Always-Think (256+160)", zorder=4)
    ms_names = ["Math-SCEB-Think70 (q70,Thk)", "Math-SCEB-Gate60  (q60,PAL+Th)", "Math-SCEB-Opt40   (q40,PAL+Th)"]
    mx = [rm_g[n]["mean_toks"] for n in ms_names]
    my = [_acc_pct(rm_g[n]) for n in ms_names]
    ax1.plot(mx, my, marker="*", markersize=10.0, color=C_SCEB, linewidth=2.3, label="Math-SCEB-BF (Ours)", zorder=6)
    ax1.scatter([rm_g["Abl: RandomGate (63% exit)"]["mean_toks"]], [_acc_pct(rm_g["Abl: RandomGate (63% exit)"])],
                marker="v", s=50, color="#94A3B8", edgecolor="#334155", linewidth=0.7, label="Abl: RandomGate (63% ex)", zorder=4)
    ax1.annotate("Opt40: 75.0%\n(354t, 3.12x vs Maj@8)", xy=(mx[-1], my[-1]), xytext=(475, 74.6),
                 fontsize=7.4, fontweight="bold", color=C_SCEB, arrowprops=dict(arrowstyle="->", color=C_SCEB, lw=0.9))
    ax1.annotate("Maj@8: 71.0%\n(1105t)", xy=(rm_g["Self-Consistency Maj@8"]["mean_toks"], _acc_pct(rm_g["Self-Consistency Maj@8"])),
                 xytext=(830, 67.2), fontsize=7.4, color="#475569", arrowprops=dict(arrowstyle="->", color=C_BON, lw=0.9))
    ax1.set_xlabel("Exact Mean Generated Tokens")
    ax1.set_ylabel("GSM8K-100 Accuracy (%)")
    ax1.set_title("(a) GSM8K-100 Math Scaling" if ax2 is not None else "GSM8K-100 Exact Matched Generated-Token Scaling", fontsize=9.8)
    ax1.set_xlim(90, 1170)
    ax1.set_ylim(63.0, 77.5)
    ax1.legend(loc="lower right", fontsize=7.2, framealpha=0.95)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: MBPP-Sanitized-120
    if ax2 is not None and second is not None:
        rm_4 = _row_map(second)
        ax2.set_facecolor(C_BG)
        ax2.grid(True, linestyle="--", linewidth=0.6, color=C_GRID, zorder=0)
        b4 = [n for n in ["BoN-PubLogP (N=1)", "BoN-PubLogP (N=2)", "BoN-PubLogP (N=4)", "BoN-PubLogP (N=8)"] if n in rm_4]
        ax2.plot([rm_4[n]["mean_toks"] for n in b4], [_acc_pct(rm_4[n]) for n in b4],
                 marker="o", markersize=5.5, color=C_BON, linewidth=1.6, linestyle="--", label="BoN-PubLogP (N=1..8)", zorder=3)
        mv4 = [n for n in ["BoN-PubMV (N=4)", "BoN-PubMV (N=8)"] if n in rm_4]
        if mv4:
            ax2.plot([rm_4[n]["mean_toks"] for n in mv4], [_acc_pct(rm_4[n]) for n in mv4],
                     marker="s", markersize=5.5, color=C_CODET, linewidth=1.6, linestyle="-.", label="BoN-PubMV (N=4,8)", zorder=4)
        ax2.scatter([rm_4["BF-Always-Think (256+224)"]["mean_toks"]], [_acc_pct(rm_4["BF-Always-Think (256+224)"])],
                    marker="D", s=54, color=C_THINK, label="BF-Always-Think", zorder=4)
        s4 = [n for n in ["SCEB-BF PubOnly  (PubFail only)", "SCEB-BF Lite     (q85)", "SCEB-BF Fast     (q75)", "SCEB-BF Balanced (q65)"] if n in rm_4]
        ax2.plot([rm_4[n]["mean_toks"] for n in s4], [_acc_pct(rm_4[n]) for n in s4],
                 marker="*", markersize=10.0, color=C_SCEB, linewidth=2.3, label="SCEB-BF (Ours)", zorder=6)
        if "Abl: No-FastRep  (q65,no T1)" in rm_4:
            ax2.scatter([rm_4["Abl: No-FastRep  (q65,no T1)"]["mean_toks"]], [_acc_pct(rm_4["Abl: No-FastRep  (q65,no T1)"])],
                        marker="^", s=58, color=C_GREEN, edgecolor="#064E3B", linewidth=0.7, label="Abl: No-FastRep (81/120)", zorder=5)
        if "Abl: AnchoredRep (q65,buggy)" in rm_4:
            ax2.scatter([rm_4["Abl: AnchoredRep (q65,buggy)"]["mean_toks"]], [_acc_pct(rm_4["Abl: AnchoredRep (q65,buggy)"])],
                        marker="X", s=62, color=C_ANCH, label="Abl: AnchoredRep", zorder=5)
        ax2.set_xlabel("Exact Mean Generated Tokens")
        bname = second.get("benchmark", "Verification")
        ax2.set_ylabel(f"{bname} Pass@1 (%)")
        ax2.set_title(f"(b) {bname} Scaling", fontsize=9.8)
        ax2.set_ylim(56.0, 69.5)
        ax2.legend(loc="lower right", fontsize=6.9, framealpha=0.95)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def make_x_card(
    he164: Dict[str, Any],
    he_paired: Dict[str, Any],
    gsm: Dict[str, Any],
    second: Optional[Dict[str, Any]],
    out_png: str,
) -> None:
    """Programmatic 1600x900 (16:9, 200 DPI) Editorial X Summary Graphic (pure Matplotlib mathtext, zero Unicode traps)."""
    _set_pub_style()
    rm = _row_map(he164)
    rm_g = _row_map(gsm)
    bd = _pubfail_breakdown(he_paired)

    # Exact 1600x900 px = figsize=(8.0, 4.5) at dpi=200
    fig = plt.figure(figsize=(8.0, 4.5), dpi=200, facecolor=C_CANVAS)

    # Top title banner
    fig.text(
        0.028, 0.952,
        "SCEB-BF: Execution-Guided Entropy-Pruned Test-Time Scaling",
        fontsize=13.2, fontweight="bold", color=C_INK, va="top",
    )
    sub = "HumanEval-164 + MBPP-120 + GSM8K-100  |  Exact Generated Tokens (Excl. Prefill)  |  Public-Only Selection  |  Lean 4.36.0"
    fig.text(0.028, 0.896, sub, fontsize=7.6, color="#475569", va="top")

    # 3 balanced panels with generous bottom/top margins for multi-line labels and zero overlap
    axA = fig.add_axes([0.066, 0.195, 0.348, 0.595], facecolor=C_BG)
    axB = fig.add_axes([0.484, 0.195, 0.228, 0.595], facecolor=C_BG)
    axC = fig.add_axes([0.778, 0.195, 0.200, 0.595], facecolor=C_BG)

    # ---- Panel A: HumanEval-164 Pareto Frontier ----
    axA.grid(True, linestyle="--", linewidth=0.55, color=C_GRID, zorder=0)
    bon_n = ["BoN-PubLogP (N=1)", "BoN-PubLogP (N=2)", "BoN-PubLogP (N=4)", "BoN-PubLogP (N=8)"]
    axA.plot([rm[n]["mean_toks"] for n in bon_n], [_acc_pct(rm[n]) for n in bon_n],
             "o--", color=C_BON, ms=4.3, lw=1.35, label="BoN-PubLogP (N=1..8)", zorder=3)
    ct_n = ["BoN-CodeT (N=4)", "BoN-CodeT (N=8)"]
    axA.plot([rm[n]["mean_toks"] for n in ct_n], [_acc_pct(rm[n]) for n in ct_n],
             "s-.", color=C_CODET, ms=4.8, lw=1.45, label="CodeT (N=4,8)", zorder=4)
    th_n = ["BF-Always-Think (256+224)", "BF-Always-Think + Retry384"]
    axA.plot([rm[n]["mean_toks"] for n in th_n], [_acc_pct(rm[n]) for n in th_n],
             "D:", color=C_THINK, ms=4.8, lw=1.45, label="BF-Always-Think", zorder=4)
    sc_n = ["SCEB-BF PubOnly  (PubFail only)", "SCEB-BF Lite     (q85)", "SCEB-BF Balanced (q65)",
            "SCEB-BF StrictP  (q65,Pub>0)", "SCEB-BF Max      (q65,Retry)"]
    sx = [rm[n]["mean_toks"] for n in sc_n]
    sy = [_acc_pct(rm[n]) for n in sc_n]
    axA.plot(sx, sy, "*-", color=C_SCEB, ms=8.2, lw=2.1, label="SCEB-BF (Ours)", zorder=6)

    axA.annotate("PubOnly: 63.4%\n4.02x vs CodeT-8", xy=(sx[0], sy[0]), xytext=(68, 67.3),
                 fontsize=6.8, fontweight="bold", color=C_SCEB, arrowprops=dict(arrowstyle="->", color=C_SCEB, lw=0.8))
    axA.annotate("Max: 68.3% (468t)\n1.75x vs CodeT-8", xy=(sx[-1], sy[-1]), xytext=(525, 68.1),
                 fontsize=6.8, fontweight="bold", color=C_SCEB, arrowprops=dict(arrowstyle="->", color=C_SCEB, lw=0.8))
    axA.annotate("CodeT-8\n61.6% (819t)", xy=(rm["BoN-CodeT (N=8)"]["mean_toks"], _acc_pct(rm["BoN-CodeT (N=8)"])),
                 xytext=(615, 57.5), fontsize=6.7, color="#B45309", arrowprops=dict(arrowstyle="->", color=C_CODET, lw=0.8))
    axA.annotate("BF-Think\n58.5% (384t)", xy=(rm["BF-Always-Think (256+224)"]["mean_toks"], _acc_pct(rm["BF-Always-Think (256+224)"])),
                 xytext=(215, 53.6), fontsize=6.7, color=C_THINK, arrowprops=dict(arrowstyle="->", color=C_THINK, lw=0.8))
    axA.set_title("(A) HumanEval-164 Frontier", fontsize=8.6, pad=7)
    axA.set_xlabel("Mean Generated Tokens", fontsize=7.8)
    axA.set_ylabel("Pass@1 (%)", fontsize=7.8)
    axA.set_xlim(50, 860)
    axA.set_ylim(52.8, 70.6)
    axA.tick_params(labelsize=7.2)
    axA.legend(loc="lower right", fontsize=6.4, framealpha=0.95)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)

    # ---- Panel B: Prompt-Configuration Comparison on 42 HumanEval PubFails ----
    axB.grid(True, axis="y", linestyle="--", linewidth=0.55, color=C_GRID, zorder=0)
    n_pf = bd["n_pf"]
    n_wrong = bd["n_wrong"]
    v_anch = 100.0 * bd["anch_pass"] / n_pf
    v_fast = 100.0 * bd["fast_pass"] / n_pf
    v_cln = 100.0 * bd["clean_pass"] / n_pf
    x_lbls = [
        f"Anchored\nBF-Think\n({bd['anch_mt']:.2f}t)",
        f"Fast 1-Shot\n({bd['fast_mt']:.2f}t)",
        f"Clean-Slate\nBF-Think\n({bd['clean_mt']:.2f}t)",
    ]
    bars = axB.bar(
        x_lbls,
        [v_anch, v_fast, v_cln],
        color=[C_ANCH, "#0EA5E9", C_GREEN],
        width=0.52, edgecolor="#1E293B", linewidth=0.65, zorder=3,
    )
    for b, v, cnt, fx in zip(
        bars,
        [v_anch, v_fast, v_cln],
        [bd["anch_pass"], bd["fast_pass"], bd["clean_pass"]],
        [bd["anch_fix"], bd["fast_fix"], bd["clean_fix"]],
    ):
        axB.text(
            b.get_x() + b.get_width() / 2.0,
            v + 1.0,
            f"{v:.1f}% ({cnt}/{n_pf})\nfix: {fx}/{n_wrong}",
            ha="center",
            va="bottom",
            fontsize=6.1,
            fontweight="bold",
        )
    ratio_fix = bd["clean_fix"] / max(1, bd["anch_fix"])
    axB.text(
        0.5, 0.96,
        f"True fixes: {bd['clean_fix']}/{n_wrong} vs {bd['anch_fix']}/{n_wrong} ({ratio_fix:.2f}x)\n"
        "McNemar +11/-1, p=0.00635\n"
        "End-to-End: +6.7pp (p=0.0010)",
        transform=axB.transAxes, ha="center", va="top", fontsize=6.0, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor=C_GREEN, lw=0.7),
    )
    axB.set_title("(B) Prompt Configs (HE N=42)", fontsize=8.6, pad=7)
    axB.set_ylabel("Post-Attempt Pass (%)", fontsize=7.8)
    axB.set_xlim(-0.58, 2.58)
    axB.set_ylim(0, 64.0)
    axB.tick_params(axis="y", labelsize=7.0)
    axB.tick_params(axis="x", labelsize=6.3)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)

    # ---- Panel C: GSM8K-100 Math Reasoning ----
    axC.grid(True, linestyle="--", linewidth=0.55, color=C_GRID, zorder=0)
    g_sc = ["Greedy Fast CoT (N=1)", "Self-Consistency Maj@4", "Self-Consistency Maj@8"]
    axC.plot([rm_g[n]["mean_toks"] for n in g_sc], [_acc_pct(rm_g[n]) for n in g_sc],
             "o--", color=C_BON, ms=4.3, lw=1.35, label="Maj@N (1,4,8)", zorder=3)
    axC.scatter([rm_g["BF-Always-Think (256+160)"]["mean_toks"]], [_acc_pct(rm_g["BF-Always-Think (256+160)"])],
                marker="D", s=34, color=C_THINK, label="BF-Think (355t)", zorder=4)
    g_ms = ["Math-SCEB-Think70 (q70,Thk)", "Math-SCEB-Gate60  (q60,PAL+Th)", "Math-SCEB-Opt40   (q40,PAL+Th)"]
    gx = [rm_g[n]["mean_toks"] for n in g_ms]
    gy = [_acc_pct(rm_g[n]) for n in g_ms]
    axC.plot(gx, gy, "*-", color=C_SCEB, ms=7.8, lw=2.0, label="Math-SCEB", zorder=6)
    axC.annotate("Opt40: 75%\n3.12x vs Maj@8", xy=(gx[-1], gy[-1]), xytext=(490, 74.6),
                 fontsize=6.5, fontweight="bold", color=C_SCEB, arrowprops=dict(arrowstyle="->", color=C_SCEB, lw=0.8))
    axC.annotate("Maj@8\n71% (1105t)", xy=(rm_g["Self-Consistency Maj@8"]["mean_toks"], _acc_pct(rm_g["Self-Consistency Maj@8"])),
                 xytext=(690, 67.4), fontsize=6.4, color="#475569", arrowprops=dict(arrowstyle="->", color=C_BON, lw=0.8))
    axC.set_title("(C) GSM8K-100 Scaling", fontsize=8.6, pad=7)
    axC.set_xlabel("Mean Generated Tokens", fontsize=7.8)
    axC.set_ylabel("Accuracy (%)", fontsize=7.8)
    axC.set_xlim(80, 1180)
    axC.set_ylim(63.2, 77.6)
    axC.tick_params(labelsize=7.0)
    axC.legend(loc="lower right", fontsize=6.1, framealpha=0.95)
    axC.spines["top"].set_visible(False)
    axC.spines["right"].set_visible(False)

    # Bottom editorial footer bar (honest MBPP p-value + pooled p-value + author & repo, centered with margin)
    footer = "Mustafa Ahmed (ORCID 0009-0006-7874-8328)  |  github.com/mustafa-sec/sceb-verified-scaling"
    if second is not None:
        footer = (
            "MBPP-120: 11/40 vs 8/40 (p=0.453), Pooled E2E p=0.0013  |  "
            "Mustafa Ahmed (ORCID 0009-0006-7874-8328)  |  github.com/mustafa-sec/sceb-verified-scaling"
        )
    fig.text(0.50, 0.024, footer, fontsize=6.4, color="#334155", va="bottom", ha="center")

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=200, facecolor=C_CANVAS)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--fig-dir", default=None)
    ap.add_argument("--x-card", default=None)
    args = ap.parse_args()

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res_dir = args.results_dir or os.path.join(repo_root, "results")
    fig_dir = args.fig_dir or os.path.join(repo_root, "paper", "figures")
    os.makedirs(fig_dir, exist_ok=True)

    he164 = json.load(open(os.path.join(res_dir, "humaneval_qwen3-1_7b-4bit_full164_bf.json"), encoding="utf-8"))
    he_paired = json.load(open(os.path.join(res_dir, "paired_outcomes_humaneval164_qwen3_1_7b.json"), encoding="utf-8"))
    gsm = json.load(open(os.path.join(res_dir, "gsm8k_qwen3-1_7b-4bit_gsm100_bf.json"), encoding="utf-8"))
    mbpp_path = os.path.join(res_dir, "mbpp_qwen3-1_7b-4bit_san120_bf.json")
    second = json.load(open(mbpp_path, encoding="utf-8")) if os.path.exists(mbpp_path) else None

    make_fig1_humaneval_pareto(he164, os.path.join(fig_dir, "fig1_humaneval_pareto.pdf"))
    make_fig2_anchoring_and_ablations(he164, he_paired, os.path.join(fig_dir, "fig2_cognitive_anchoring_ablations.pdf"))
    make_fig3_gsm8k_and_crossmodel(gsm, second, os.path.join(fig_dir, "fig3_gsm8k_and_crossmodel.pdf"))
    if args.x_card:
        make_x_card(he164, he_paired, gsm, second, args.x_card)
    print("FIGURES_GENERATED_OK")


if __name__ == "__main__":
    main()
