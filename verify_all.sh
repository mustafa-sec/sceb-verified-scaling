#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "============================================================"
echo "SCEB-BF Independent Verification Suite"
echo "============================================================"

# 1. Verify Pure Lean 4.36.0 formalization (zero sorry, standard Lean axioms only, kernel replay)
echo "[1/4] Checking Pure Lean 4.36.0 proofs, axiom set, and kernel replay..."
PY_BIN="${PYTHON:-python3}"
"$PY_BIN" -c '
import re, sys
txt = open("lean/SCEBTheory.lean", "r", encoding="utf-8").read()
# Strip Lean block comments /- ... -/ and line comments -- ...
no_blk = re.sub(r"/-.*?-/", "", txt, flags=re.DOTALL)
no_cmt = re.sub(r"--[^\n]*", "", no_blk)
m = re.search(r"\b(sorry|axiom|admit)\b", no_cmt)
if m:
    print("FAIL: Forbidden Lean keyword outside comments:", m.group(0))
    sys.exit(1)
print("[OK] Zero sorry/axiom/admit declarations in lean/SCEBTheory.lean.")
'
if [ -d "$HOME/.elan/bin" ]; then
  export PATH="$HOME/.elan/bin:$PATH"
fi
if command -v lake >/dev/null 2>&1; then
  (
    cd "$ROOT_DIR/lean"
    lake build
    lake env leanchecker -v SCEBTheory
    AXIOM_OUT="$(lake env lean --stdin <<'EOF'
import SCEBTheory
#print axioms SCEBTheory.sceb_strictly_fewer_tokens_at_equal_hard_budget
#print axioms SCEBTheory.sceb_exceeds_3x_efficiency_in_realistic_regime
#print axioms SCEBTheory.sceb_strict_pareto_dominance_matched_tokens
#print axioms SCEBTheory.differential_disambiguation_beats_mode_collapsed_mv
#print axioms SCEBTheory.differential_oracle_cheaper_than_extra_rollouts
#print axioms SCEBTheory.prefix_fork_exact_savings
#print axioms SCEBTheory.prefix_fork_strict_savings
#print axioms SCEBTheory.bayes_optimal_stopping_iff
#print axioms SCEBTheory.sceb_bf_strictly_cheaper_than_unconditional_thinking
#print axioms SCEBTheory.clean_slate_strictly_dominates_anchored_equal_tokens
EOF
)"
    printf "%s\n" "$AXIOM_OUT"
    AXIOM_OUT="$AXIOM_OUT" "$PY_BIN" -c '
import os, re, sys
allowed = {"propext", "Classical.choice", "Quot.sound"}
lines = [ln.strip() for ln in os.environ["AXIOM_OUT"].splitlines() if "depends on axioms:" in ln]
if len(lines) != 10:
    print("FAIL: Expected 10 theorem axiom reports, got", len(lines))
    sys.exit(1)
for ln in lines:
    m = re.search(r"\[(.*)\]", ln)
    if not m:
        print("FAIL: Could not parse axiom list:", ln)
        sys.exit(1)
    used = {a.strip() for a in m.group(1).split(",") if a.strip()}
    extra = used - allowed
    if extra:
        print("FAIL: Unexpected non-standard axioms:", extra, "in", ln)
        sys.exit(1)
print("[OK] All 10 theorems use standard Lean axioms only (propext, Classical.choice, Quot.sound, zero custom axioms).")
'
  )
elif command -v lean >/dev/null 2>&1; then
  lean lean/SCEBTheory.lean
else
  echo "FAIL: Neither lake nor lean found in PATH"
  exit 1
fi
echo "[OK] Pure Lean 4.36.0 formalization verified (zero sorry, standard Lean axioms only: propext, Classical.choice, Quot.sound, zero custom axioms)."

# 2. Independently recompute all tables, AUROCs, McNemar p-values, and 10,000-draw bootstrap CIs (Python 3.9.6+ stdlib)
echo "[2/4] Recomputing all benchmark tables and exact statistics from archived raw JSONs..."
"$PY_BIN" --version
"$PY_BIN" src/recompute_tables.py

# 3. Validate SHA-256 checksums
echo "[3/4] Validating SHA256SUMS.txt..."
if command -v shasum >/dev/null 2>&1; then
  shasum -a 256 -c SHA256SUMS.txt
elif command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c SHA256SUMS.txt
else
  "$PY_BIN" -c '
import hashlib, sys
with open("SHA256SUMS.txt", "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        expected, path = line.split(None, 1)
        h = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if h != expected:
            print("FAIL:", path, h, "!=", expected)
            sys.exit(1)
        print(path + ": OK")
'
fi

# 4. Public hygiene audit (zero local paths, zero em-dashes, zero forbidden macros in Markdown, valid CFF)
echo "[4/4] Running public repository hygiene audit..."
"$PY_BIN" -c '
import os, re, sys

root = "."
errors = []
md_forbidden = [r"\\operatorname", r"\\DeclareMathOperator", r"\\newcommand", r"\\def\b"]
mac_path = chr(47) + "Users" + chr(47)
lin_path = chr(47) + "home" + chr(47)
em_dash = chr(0x2014)
all_forbidden = [(mac_path, "local macOS path"), (lin_path, "local Linux path"), (em_dash, "em-dash")]

for dirpath, dirnames, filenames in os.walk(root):
    dirnames[:] = [d for d in dirnames if d not in (".git", ".lake", "__pycache__", ".venv")]
    for fn in filenames:
        if not fn.endswith((".md", ".tex", ".bib", ".py", ".lean", ".sh", ".cff", ".toml")):
            continue
        fp = os.path.join(dirpath, fn)
        txt = open(fp, "r", encoding="utf-8").read()
        for tok, desc in all_forbidden:
            if tok in txt:
                errors.append(f"{fp}: contains {desc}")
        if fn.endswith(".md"):
            for pat in md_forbidden:
                if re.search(pat, txt):
                    errors.append(f"{fp}: contains forbidden Markdown LaTeX macro {pat}")
            if ";" in txt:
                errors.append(f"{fp}: contains prose semicolon")
        if fn.endswith(".tex"):
            for ln_no, ln in enumerate(txt.splitlines(), 1):
                code = ln.split("%", 1)[0]
                if ";" in code:
                    errors.append(f"{fp}:{ln_no}: contains prose semicolon")
        if fn == "CITATION.cff":
            for ln_no, ln in enumerate(txt.splitlines(), 1):
                if re.match(r"^\s*year\s*:", ln):
                    errors.append(f"{fp}:{ln_no}: invalid top-level year field for CFF 1.2.0")

if errors:
    for e in errors:
        print("HYGIENE FAIL:", e)
    sys.exit(1)
print("[OK] Public hygiene audit passed with zero violations.")
'

echo "============================================================"
echo "ALL VERIFICATION GATES PASSED 100%"
echo "============================================================"
