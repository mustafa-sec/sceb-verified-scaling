/-
  SCEBTheory.lean - Pure Lean 4.36.0 (Init-only, zero Mathlib, zero sorry,
  standard Lean axioms only: propext, Classical.choice, Quot.sound, zero custom axioms)
  Exact Mathematical Theory of Speculative-Counterexample Execution-Pruned Branching (SCEB-BF)
  and Adaptive Confidence-Gated Test-Time Scaling.

  All probabilities and utilities are expressed in exact scaled natural arithmetic
  (denominator D > 0) so every dominance and regret bound is kernel-verified with zero
  floating-point approximation and zero custom axioms.
-/

namespace SCEBTheory

/-! ## Theorem 1: Adaptive Confidence-Gated Allocation Strictly Dominates Uniform Best-of-N -/

/-- Total token cost of Uniform Best-of-N across wE easy and wH hard problems (per-sample cost C). -/
def uniformTokens (wE wH N C : Nat) : Nat := (wE + wH) * N * C

/-- Total token cost of Adaptive SCEB exiting easy problems at 1 sample + gate overhead g
    and allocating M samples to hard problems. -/
def scebTokens (wE wH M C g : Nat) : Nat := wE * (C + g) + wH * (M * C + g)

/-- Theorem 1a (Exact Token Savings at Equal Hard-Problem Budget M = N):
    Whenever gate overhead g is strictly cheaper than (N - 1) wasted generations on easy problems
    (specifically (wE + wH) * g < wE * (N - 1) * C), SCEB uses strictly fewer total tokens than
    Uniform Best-of-N while giving every hard problem the exact same compute M = N. -/
theorem sceb_strictly_fewer_tokens_at_equal_hard_budget
    (wE wH N C g : Nat)
    (hN : N >= 1)
    (hGate : (wE + wH) * g < wE * (N - 1) * C) :
    scebTokens wE wH N C g < uniformTokens wE wH N C := by
  unfold scebTokens uniformTokens
  have h1 : (wE + wH) * N * C = wE * N * C + wH * N * C := by
    rw [Nat.add_mul, Nat.add_mul]
  have h2 : wE * N * C = wE * C + wE * (N - 1) * C := by
    have hN' : N = 1 + (N - 1) := by omega
    conv => lhs; rw [hN']
    rw [Nat.mul_add, Nat.add_mul, Nat.mul_one]
  have h3 : wE * (C + g) + wH * (N * C + g) =
            wE * C + wH * N * C + (wE + wH) * g := by
    rw [Nat.mul_add, Nat.mul_add, Nat.add_mul, ← Nat.mul_assoc wH N C]
    omega
  rw [h1, h2, h3]
  omega

/-- Theorem 1b (Exact 3x+ Compute Compression Regime):
    With zero-token logit-entropy gating (g = 0), when easy problems make up at least 3/4 of the
    benchmark (wE >= 3 * wH, wH > 0) and N >= 12, Uniform Best-of-N uses strictly more than
    3x the tokens of SCEB at identical hard-problem compute (M = N). -/
theorem sceb_exceeds_3x_efficiency_in_realistic_regime
    (wE wH N C : Nat)
    (hC : C > 0) (hwH : wH > 0) (hEasy : wE >= 3 * wH) (hN : N >= 12) :
    3 * scebTokens wE wH N C 0 < uniformTokens wE wH N C := by
  unfold scebTokens uniformTokens
  simp only [Nat.add_zero]
  have hL : 3 * (wE * C + wH * (N * C)) = (3 * wE + 3 * wH * N) * C := by
    rw [Nat.mul_add, ← Nat.mul_assoc 3 wE C, ← Nat.mul_assoc 3 wH (N * C),
        ← Nat.mul_assoc (3 * wH) N C, Nat.add_mul]
  have hR : (wE + wH) * N * C = (wE * N + wH * N) * C := by
    rw [Nat.add_mul]
  rw [hL, hR]
  apply Nat.mul_lt_mul_of_pos_right _ hC
  have hstep1 : wE * (N - 3) >= (3 * wH) * (N - 3) := Nat.mul_le_mul_right (N - 3) hEasy
  have hstep2 : (3 * wH) * (N - 3) = 3 * (wH * N) - 9 * wH := by
    rw [Nat.mul_sub_left_distrib, Nat.mul_assoc 3 wH N]
    have : 3 * wH * 3 = 9 * wH := by omega
    rw [this]
  have hstep3 : wE * N = 3 * wE + wE * (N - 3) := by
    have hN' : N = 3 + (N - 3) := by omega
    conv => lhs; rw [hN']
    rw [Nat.mul_add]
    have : wE * 3 = 3 * wE := Nat.mul_comm wE 3
    rw [this]
  have hstep4 : 3 * wH * N = 3 * (wH * N) := Nat.mul_assoc 3 wH N
  have hstep5 : wH * N >= wH * 12 := Nat.mul_le_mul_left wH hN
  have hstep6 : wH * 12 = 12 * wH := Nat.mul_comm wH 12
  omega

/-- Theorem 1c (Exact Matched-Token Pareto Dominance):
    At matched total token budget (zero-token entropy gate g = 0), reallocating the saved
    easy-problem tokens gives every hard problem M_hard >= N samples.
    Let gainH = fH(M_hard) - fH(N) be the hard-problem accuracy gain (scaled by D) and
    lossE = fE(N) - fE(1) be the easy-problem false-accept loss (scaled by D).
    Whenever wE * lossE < wH * gainH, SCEB achieves strictly higher overall accuracy than
    Uniform Best-of-N at the same or lower token budget. -/
theorem sceb_strict_pareto_dominance_matched_tokens
    (wE wH fE1 fEN fHN fHM : Nat)
    (hEasyLoss : fE1 <= fEN)
    (hHardGain : fHN <= fHM)
    (hNet : wE * (fEN - fE1) < wH * (fHM - fHN)) :
    wE * fEN + wH * fHN < wE * fE1 + wH * fHM := by
  have hE : wE * fEN = wE * fE1 + wE * (fEN - fE1) := by
    rw [← Nat.mul_add, Nat.add_sub_of_le hEasyLoss]
  have hH : wH * fHM = wH * fHN + wH * (fHM - fHN) := by
    rw [← Nat.mul_add, Nat.add_sub_of_le hHardGain]
  omega

/-! ## Theorem 2: Behavioral Equivalence Deduplication + Differential Disambiguation Beats Majority Vote -/

/-- Under mode collapse where a broken equivalence class receives at least as many samples as
    the correct class (nBug >= nGood >= 1), Majority Voting fails with accuracy 0, whereas
    behavioral equivalence deduplication collapses both classes to 1 representative each
    and a differential trace oracle with accuracy aDiff > 0 strictly beats Majority Voting. -/
def majorityVoteCorrect (nGood nBug : Nat) : Nat :=
  if nGood > nBug then 1 else 0

theorem differential_disambiguation_beats_mode_collapsed_mv
    (nGood nBug aDiff D : Nat)
    (_hSampled : nGood >= 1)
    (hModeCollapse : nBug >= nGood)
    (hOraclePos : aDiff > 0)
    (_hD : D > 0) :
    D * majorityVoteCorrect nGood nBug < aDiff := by
  unfold majorityVoteCorrect
  have hNotGt : ¬ (nGood > nBug) := by omega
  simp [hNotGt, hOraclePos]

/-- Exact token efficiency of Differential Disambiguation vs Extra Blind Sampling:
    Checking 1 discriminating counterexample (cost cDiff) on 2 behavioral representatives
    uses strictly fewer tokens than generating m >= 1 extra full candidates (cost m * cGen)
    whenever cDiff < m * cGen. -/
theorem differential_oracle_cheaper_than_extra_rollouts
    (k m cGen cDiff : Nat)
    (hCheaper : cDiff < m * cGen) :
    k * cGen + cDiff < (k + m) * cGen := by
  rw [Nat.add_mul]
  omega

/-! ## Theorem 3: Exact Prefix-Forking Token Savings for Step-Level Verified Reasoning -/

/-- Forking k branches from verified prefix length P (suffix length S) saves exactly (k - 1) * P
    tokens compared to generating k independent full trajectories of length P + S. -/
def independentRolloutTokens (k P S : Nat) : Nat := k * (P + S)
def prefixForkTokens (k P S : Nat) : Nat := P + k * S

theorem prefix_fork_exact_savings (k P S : Nat) (hk : k >= 1) :
    prefixForkTokens k P S + (k - 1) * P = independentRolloutTokens k P S := by
  unfold prefixForkTokens independentRolloutTokens
  rw [Nat.mul_add]
  have hkP : P + (k - 1) * P = k * P := by
    have h1 : k = 1 + (k - 1) := by omega
    conv => rhs; rw [h1]
    rw [Nat.add_mul, Nat.one_mul]
  omega

theorem prefix_fork_strict_savings (k P S : Nat) (hk : k >= 2) (hP : P > 0) :
    prefixForkTokens k P S < independentRolloutTokens k P S := by
  have hEq := prefix_fork_exact_savings k P S (by omega)
  have hPos : (k - 1) * P > 0 := Nat.mul_pos (by omega) hP
  omega

/-! ## Theorem 4: Exact Discrete Bayes-Optimal Stopping Condition -/

/-- Given current solve probability pCur (scaled by D), next-step solve probability pNext >= pCur,
    value of solving V > 0, and marginal token cost dC (scaled by D):
    Continuing is strictly Bayes-better than stopping iff (pNext - pCur) * V > dC. -/
theorem bayes_optimal_stopping_iff
    (pCur pNext V dC : Nat)
    (hMono : pCur <= pNext) :
    (pNext * V > pCur * V + dC) ↔ ((pNext - pCur) * V > dC) := by
  have hSub : pNext * V = pCur * V + (pNext - pCur) * V := by
    rw [← Nat.add_mul, Nat.add_sub_of_le hMono]
  rw [hSub]
  omega

/-! ## Theorem 5: Two-Tier Speculative Execution-Pruned Budget-Forced Thinking (SCEB-BF) -/

/-- Total tokens of Unconditional Budget-Forced Thinking (every problem spends Tbf tokens). -/
def unconditionalBFThinkTokens (wE wR wH Tbf : Nat) : Nat := (wE + wR + wH) * Tbf

/-- Total tokens of Two-Tier SCEB-BF including failed Tier-1 fast-repair overhead:
    - All (wE + wR + wH) problems run a cheap fast speculative draft (cost Tf).
    - wE easy verified problems exit immediately at Tf.
    - wR surface public-failure problems are fixed by 1-shot fast counterexample repair (cost Tr) and exit.
    - wH hard/uncertain problems escalate to Clean-Slate Budget-Forced Thinking (cost Tbf),
      conservatively charged Tr for unsuccessful Tier-1 fast-repair attempts prior to escalation
      (upper-bounding any deployment where wF <= wH escalated problems pay Tr before escalating). -/
def scebBFTokens (wE wR wH Tf Tr Tbf : Nat) : Nat :=
  (wE + wR + wH) * Tf + (wR + wH) * Tr + wH * Tbf

/-- Theorem 5a (Exact Dominance Over Unconditional Budget-Forced Thinking Including Failed Tier-1 Repairs):
    Whenever the saved thinking tokens on easy exits (wE * Tbf) plus Tier-1 fast-repair exits
    (wR * (Tbf - Tr)) strictly exceed the fast-draft overhead ((wE + wR + wH) * Tf) plus the
    failed Tier-1 fast-repair cost (wH * Tr), Two-Tier SCEB-BF uses strictly fewer tokens than
    Unconditional Budget-Forced Thinking while granting every hard problem wH the full
    Budget-Forced Thinking budget Tbf. -/
theorem sceb_bf_strictly_cheaper_than_unconditional_thinking
    (wE wR wH Tf Tr Tbf : Nat)
    (hTr : Tr <= Tbf)
    (hSave : (wE + wR + wH) * Tf + wH * Tr < wE * Tbf + wR * (Tbf - Tr)) :
    scebBFTokens wE wR wH Tf Tr Tbf < unconditionalBFThinkTokens wE wR wH Tbf := by
  unfold scebBFTokens unconditionalBFThinkTokens
  have hDist : (wE + wR + wH) * Tbf = wE * Tbf + wR * Tbf + wH * Tbf := by
    rw [Nat.add_mul, Nat.add_mul]
  have hTrDist : (wR + wH) * Tr = wR * Tr + wH * Tr := by
    rw [Nat.add_mul]
  have hR : wR * Tbf = wR * Tr + wR * (Tbf - Tr) := by
    rw [← Nat.mul_add, Nat.add_sub_of_le hTr]
  rw [hDist, hTrDist, hR]
  omega

/-- Theorem 5b (Clean-Slate Escalation vs Anchored Repair at Equal Thinking Budget):
    Assuming clean-slate accuracy strictly exceeds anchored repair accuracy (aAnch < aClean)
    under equal thinking budget Tbf on wH > 0 escalated problems, switching from anchored
    repair to clean-slate escalation strictly increases overall accuracy at identical token cost. -/
theorem clean_slate_strictly_dominates_anchored_equal_tokens
    (wBase aBase wH aAnch aClean : Nat)
    (hwH : wH > 0)
    (hBetter : aAnch < aClean) :
    wBase * aBase + wH * aAnch < wBase * aBase + wH * aClean := by
  have hMul : wH * aAnch < wH * aClean := Nat.mul_lt_mul_of_pos_left hBetter hwH
  omega

end SCEBTheory
