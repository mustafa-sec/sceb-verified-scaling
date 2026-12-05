"""Batched Apple Silicon MLX Inference Engine with Exact Token Accounting & Zero-Token NLL/Entropy Stats."""

from __future__ import annotations

import ast
import dataclasses
import math
import os
import re
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
from mlx_lm import batch_generate, load
from mlx_lm.sample_utils import make_sampler

from sandbox import PublicProblem, extract_python_code


@dataclasses.dataclass
class GenSample:
    text: str
    n_tokens: int
    nll_mean: float   # mean(-log p(y_t)) across generated tokens (0 extra tokens!)
    nll_max: float    # max(-log p(y_t)) peak uncertainty token
    nll_p95: float    # 95th percentile token NLL (robust peak uncertainty)
    nll_sum: float    # total sequence NLL


def _compute_nll_stats(logprobs: List[float]) -> Tuple[float, float, float, float]:
    if not logprobs:
        return 0.0, 0.0, 0.0, 0.0
    nlls = [max(0.0, -float(lp)) for lp in logprobs]
    s = sorted(nlls)
    n = len(s)
    mean_v = sum(s) / n
    max_v = s[-1]
    p95_v = s[min(n - 1, int(0.95 * (n - 1)))]
    return mean_v, max_v, p95_v, sum(s)


class MLXEngine:
    def __init__(self, model_name: str = "mlx-community/Qwen3-1.7B-4bit", batch_size: int = 16):
        self.model_name = model_name
        self.batch_size = batch_size
        self.model, self.tok = load(model_name)
        # Warmup once so JIT compile doesn't distort timings
        warm = self.format_chat("You are a helper.", "Say ok.")
        _ = batch_generate(
            self.model,
            self.tok,
            [self.tok.encode(warm)],
            max_tokens=8,
            sampler=make_sampler(temp=0.0),
            return_token_ids=True,
            return_logprobs=True,
        )

    def format_chat(self, system: str, user: str, enable_thinking: bool = False) -> str:
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": user})
        return self.tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )

    def generate_batch(
        self,
        prompts_str: List[str],
        max_tokens: int = 320,
        temp: float = 0.0,
        top_p: float = 0.95,
        seed: Optional[int] = None,
    ) -> List[GenSample]:
        """Generate a list of prompts in chunks of self.batch_size with EXACT token counts & logprobs."""
        if not prompts_str:
            return []
        if seed is not None:
            mx.random.seed(seed)
        sampler = make_sampler(temp=temp, top_p=top_p if temp > 0 else 1.0)
        results: List[GenSample] = []
        encoded = [self.tok.encode(p) for p in prompts_str]
        for start in range(0, len(encoded), self.batch_size):
            chunk = encoded[start : start + self.batch_size]
            out = batch_generate(
                self.model,
                self.tok,
                chunk,
                max_tokens=max_tokens,
                sampler=sampler,
                completion_batch_size=self.batch_size,
                prefill_batch_size=min(8, self.batch_size),
                return_token_ids=True,
                return_logprobs=True,
            )
            for txt, tids, lps in zip(out.texts, out.token_ids, out.logprobs):
                n_tok = len(tids)
                nm, nmx, np95, nsum = _compute_nll_stats(lps)
                results.append(GenSample(txt, n_tok, nm, nmx, np95, nsum))
            mx.clear_cache()
        return results

    def generate_budget_forced(
        self,
        prompts_str: List[str],
        think_budget: int = 256,
        answer_budget: int = 224,
        temp: float = 0.0,
        top_p: float = 0.95,
        seed: Optional[int] = None,
        close_str: str = "\n</think>\n\n",
    ) -> List[GenSample]:
        """Budget-Forced Thinking Generation: cap <think> at `think_budget` tokens, then force-inject
        `</think>` and decode the final answer/code cleanly with exact generated-token accounting
        (including thinking, answer, and injected closing delimiter tokens, excluding input/prefill)."""
        if not prompts_str:
            return []
        s1 = self.generate_batch(prompts_str, max_tokens=think_budget, temp=temp, top_p=top_p, seed=seed)
        need_idx: List[int] = []
        cont_prompts: List[str] = []
        injected_flags: List[bool] = []
        close_tok_len = len(self.tok.encode(close_str, add_special_tokens=False))
        for i, (pr, g) in enumerate(zip(prompts_str, s1)):
            if "</think>" not in g.text:
                need_idx.append(i)
                cont_prompts.append(pr + g.text.rstrip() + close_str)
                injected_flags.append(True)
            else:
                after = g.text.split("</think>")[-1].strip()
                # If model closed </think> near the budget edge without finishing code/answer, let it finish!
                if len(after) < 16 or (after.count("```") == 1):
                    need_idx.append(i)
                    cont_prompts.append(pr + g.text)
                    injected_flags.append(False)

        s2 = (
            self.generate_batch(
                cont_prompts,
                max_tokens=answer_budget,
                temp=temp,
                top_p=top_p,
                seed=(seed + 17) if seed is not None else None,
            )
            if cont_prompts
            else []
        )
        s2_map = {idx: (g, inj) for idx, g, inj in zip(need_idx, s2, injected_flags)}

        out: List[GenSample] = []
        for i, g1 in enumerate(s1):
            if i in s2_map:
                g2, inj = s2_map[i]
                full_txt = (g1.text.rstrip() + close_str + g2.text) if inj else (g1.text + g2.text)
                tot_tok = g1.n_tokens + g2.n_tokens + (close_tok_len if inj else 0)
                # Combine NLL stats weighted by token counts
                tot_nll = g1.nll_sum + g2.nll_sum
                denom = max(1, g1.n_tokens + g2.n_tokens)
                out.append(
                    GenSample(
                        text=full_txt,
                        n_tokens=tot_tok,
                        nll_mean=tot_nll / denom,
                        nll_max=max(g1.nll_max, g2.nll_max),
                        nll_p95=max(g1.nll_p95, g2.nll_p95),
                        nll_sum=tot_nll,
                    )
                )
            else:
                out.append(g1)
        return out


# ---- Public-Only Prompt Templates (ONLY PublicProblem visible) ----

CODE_SYS = (
    "You are an expert Python programmer. Output ONLY the completed Python function "
    "inside a single ```python code block with no explanation or extra text."
)

ADV_INPUT_SYS = (
    "You are a software testing expert. Output ONLY valid Python call expressions "
    "(one per line, no assert, no expected output, no comments, no markdown)."
)

CODET_ASSERT_SYS = (
    "You are a software testing expert. Output ONLY valid Python assert statements "
    "testing edge cases (one `assert ...` per line, no comments, no markdown)."
)

DIFF_ORACLE_SYS = (
    "You are a precise Python specification verifier. Trace the given single concrete input "
    "strictly according to the docstring and conclude with `VERDICT: A`, `VERDICT: B`, or `VERDICT: NEITHER`."
)

REPAIR_SYS = (
    "You are an expert Python debugger. Fix the bug revealed by the failing test case. "
    "Output ONLY the corrected Python function inside a single ```python code block with no explanation."
)


def make_code_prompt(eng: MLXEngine, prob: PublicProblem, enable_thinking: bool = False) -> str:
    sys_msg = (
        "You are an expert Python programmer. Think briefly and carefully about edge cases, then output "
        "the completed Python function inside a single ```python code block."
        if enable_thinking
        else CODE_SYS
    )
    return eng.format_chat(
        sys_msg,
        f"Complete the following Python function cleanly and handle all edge cases:\n\n```python\n{prob.prompt}```\n",
        enable_thinking=enable_thinking,
    )


def make_adversarial_inputs_prompt(eng: MLXEngine, prob: PublicProblem) -> str:
    return eng.format_chat(
        ADV_INPUT_SYS,
        f"Write 8 diverse, tricky edge-case Python call expressions `{prob.entry_point}(...)` "
        f"(covering empty/small inputs, zeros, negatives, duplicates, boundary cases, tie-breaking) "
        f"for this function. Output ONLY the 8 call expressions, one per line:\n\n{prob.prompt}",
    )


def make_codet_asserts_prompt(eng: MLXEngine, prob: PublicProblem) -> str:
    return eng.format_chat(
        CODET_ASSERT_SYS,
        f"Write 8 diverse Python `assert {prob.entry_point}(...) == ...` test cases "
        f"(covering normal and edge cases) for this function. Output ONLY the assert lines:\n\n{prob.prompt}",
    )


def make_diff_oracle_prompt(
    eng: MLXEngine,
    prob: PublicProblem,
    expr: str,
    out_a: Tuple[bool, str],
    out_b: Tuple[bool, str],
    enable_thinking: bool = False,
) -> str:
    ra = out_a[1] if out_a[0] else f"raises {out_a[1]}"
    rb = out_b[1] if out_b[0] else f"raises {out_b[1]}"
    user = (
        f"Function specification:\n```python\n{prob.prompt}```\n\n"
        f"Two candidate implementations DISAGREE on this single input:\n"
        f"  Input call: `{expr}`\n"
        f"  Candidate A returns: `{ra}`\n"
        f"  Candidate B returns: `{rb}`\n\n"
        f"Carefully trace the docstring specification on `{expr}` step by step, then end with ONE line:\n"
        f"`VERDICT: A` or `VERDICT: B` or `VERDICT: NEITHER`"
    )
    return eng.format_chat(DIFF_ORACLE_SYS, user, enable_thinking=enable_thinking)


def make_repair_prompt(
    eng: MLXEngine,
    prob: PublicProblem,
    broken_code: str,
    failure_msg: str,
    enable_thinking: bool = False,
) -> str:
    sys_msg = (
        "You are an expert Python debugger. Briefly diagnose the exact root cause of the failing test, "
        "then output the full corrected Python function inside a single ```python code block."
        if enable_thinking
        else REPAIR_SYS
    )
    user = (
        f"Function specification:\n```python\n{prob.prompt}```\n\n"
        f"Current buggy implementation:\n```python\n{broken_code}```\n\n"
        f"Observed failure on concrete test:\n  {failure_msg}\n\n"
        f"Fix the bug and output the full corrected Python function in a ```python block."
    )
    return eng.format_chat(sys_msg, user, enable_thinking=enable_thinking)


def parse_probe_expressions(raw: str, entry_point: str, max_exprs: int = 8) -> List[str]:
    """Parse clean, concrete Python call expressions `entry_point(...)` from model output."""
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    text = text.replace("```python", "").replace("```py", "").replace("```", "")
    out: List[str] = []
    seen = set()
    for line in text.splitlines():
        s = line.strip().lstrip("-*0123456789.) ").strip()
        if not s or entry_point not in s:
            continue
        # Strip inline assert / == / # comment if model accidentally emitted one
        if s.startswith("assert "):
            s = s[len("assert ") :].strip()
        if "==" in s:
            s = s.split("==")[0].strip()
        if "#" in s:
            s = s.split("#")[0].strip()
        s = s.rstrip(",;")
        if not s.startswith(f"{entry_point}("):
            m = re.search(rf"({re.escape(entry_point)}\(.*\))", s)
            if not m:
                continue
            s = m.group(1).strip()
        if s in seen:
            continue
        try:
            node = ast.parse(s, mode="eval")
            if not isinstance(node.body, ast.Call):
                continue
        except SyntaxError:
            continue
        seen.add(s)
        out.append(s)
        if len(out) >= max_exprs:
            break
    return out


def parse_codet_asserts(raw: str, entry_point: str, max_asserts: int = 8) -> List[str]:
    """Parse clean `assert entry_point(...) == ...` lines for the CodeT baseline."""
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    text = text.replace("```python", "").replace("```py", "").replace("```", "")
    out: List[str] = []
    seen = set()
    for line in text.splitlines():
        s = line.strip().lstrip("-*0123456789.) ").strip()
        if not s or entry_point not in s:
            continue
        if not s.startswith("assert "):
            continue
        if "#" in s:
            s = s.split("#")[0].strip()
        if s in seen:
            continue
        try:
            ast.parse(s)
        except SyntaxError:
            continue
        seen.add(s)
        out.append(s)
        if len(out) >= max_asserts:
            break
    return out


def parse_diff_verdict(raw: str) -> str:
    """Return 'A', 'B', or 'NEITHER' from a differential oracle trace."""
    text = raw.split("</think>")[-1].strip() if "</think>" in raw else re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    m = re.findall(r"VERDICT\s*:\s*(A|B|NEITHER)\b", text, flags=re.IGNORECASE)
    if m:
        return m[-1].upper()
    # Fallback check on last line
    last = text.splitlines()[-1].upper() if text.splitlines() else ""
    if "CANDIDATE A" in last or re.search(r"\bA\b", last):
        return "A"
    if "CANDIDATE B" in last or re.search(r"\bB\b", last):
        return "B"
    return "NEITHER"


def make_trace_audit_prompt(
    eng: MLXEngine,
    prob: PublicProblem,
    draft_code: str,
    probe_pairs: List[Tuple[str, Tuple[bool, str]]],
    enable_thinking: bool = True,
) -> str:
    """Execution-Trace Spec Audit: show draft's actual runtime outputs on synthesized edge cases
    and ask a brief thinking verifier to either confirm `OK` or output the corrected function."""
    sys_msg = (
        "You are an expert Python code auditor. Inspect the draft function and its actual runtime outputs "
        "on the concrete edge-case inputs against the docstring. Keep your thinking concise. "
        "If the draft is already 100% bug-free on ALL edge cases, output ONLY `AUDIT: OK`. "
        "If there is ANY bug or edge-case discrepancy, output the full corrected Python function inside a ```python block."
    )
    lines = []
    for expr, (ok, val) in probe_pairs[:6]:
        res_s = val if ok else f"raises {val}"
        lines.append(f"  {expr}  =>  {res_s}")
    trace_block = "\n".join(lines) if lines else "  (no probe calls)"
    user = (
        f"Function specification:\n```python\n{prob.prompt}```\n\n"
        f"Draft implementation:\n```python\n{draft_code}```\n\n"
        f"Actual sandboxed execution outputs of this draft on edge cases:\n{trace_block}\n\n"
        f"Audit the draft carefully. Output `AUDIT: OK` if completely correct, or output the fixed ```python function."
    )
    return eng.format_chat(sys_msg, user, enable_thinking=enable_thinking)
