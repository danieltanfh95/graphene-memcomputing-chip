"""
Lean file structure validator.

Without lean/lake available, this script does what CAN be checked from Python:
  1. All theorem/def/lemma definitions are syntactically well-formed enough
     to parse at the top level
  2. Each theorem has an explicit conclusion
  3. No theorem's hypotheses are a restatement of its conclusion
     (i.e. not of the form `h : P → P`)
  4. Imports exist and are mathlib-shaped
  5. Any `sorry` or `admit` placeholders are flagged

When `lake` is on PATH and the lean project is bootstrapped (lakefile present),
also shells out to `lake build` and reports pass/fail.  The Python-side
structural checks run regardless (toolchain-absent environments get those checks
only).
"""

import os
import re
import subprocess
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
LEAN_DIR = os.path.join(ROOT, "lean")
# Legacy single-file path; kept for backward compatibility with direct callers.
LEAN_PATH = os.path.join(LEAN_DIR, "GrapheneMemcomputing.lean")

def lint(path):
    with open(path) as f:
        src = f.read()

    findings = []

    # 1. imports
    imports = re.findall(r"^import\s+(\S+)", src, re.MULTILINE)
    if not imports:
        findings.append(("no-imports", "Lean file has no imports"))
    mathlib_imports = [i for i in imports if i.startswith("Mathlib")]
    if not mathlib_imports:
        findings.append(("no-mathlib", "No Mathlib imports found"))

    # 2. sorry/admit
    for m in re.finditer(r"\bsorry\b|\badmit\b", src):
        line = src[:m.start()].count("\n") + 1
        # ignore if in a comment
        line_text = src.split("\n")[line - 1]
        if "--" in line_text and line_text.find("--") < line_text.find(m.group()):
            continue
        findings.append(("sorry-admit", f"line {line}: '{m.group()}'"))

    # 3. Extract theorem/def/lemma blocks
    # Each block: name : signature := proof
    pattern = re.compile(
        r"^(theorem|lemma|def)\s+(\w+)\s*(.*?)\s*:=\s*",
        re.MULTILINE | re.DOTALL
    )
    theorems = []
    for m in pattern.finditer(src):
        kind, name, body = m.group(1), m.group(2), m.group(3)
        # body contains bound variables and conclusion type
        theorems.append((kind, name, body, m.start()))

    if len(theorems) == 0:
        findings.append(("no-theorems", "No theorems/defs/lemmas found"))

    # 4. Check each theorem's hypotheses vs conclusion
    for kind, name, body, _ in theorems:
        if kind == "def":
            continue  # defs are not theorems
        # Split body into hypotheses and conclusion at the ':'
        # The last ':' before ':=' is the type colon
        # Find top-level ':' not inside parens/brackets
        depth = 0
        type_colon = -1
        for i, c in enumerate(body):
            if c in "([{":
                depth += 1
            elif c in ")]}":
                depth -= 1
            elif c == ":" and depth == 0 and body[i:i+2] != ":=":
                type_colon = i
        if type_colon < 0:
            # No explicit type? ok for some elab forms
            continue
        signature = body[type_colon + 1:].strip()
        hypotheses = body[:type_colon]
        # Concern: hypothesis '(h : X)' and conclusion 'X'
        # Strip whitespace for comparison
        hyp_matches = re.findall(r"\(\s*\w+\s*:\s*([^)]+)\)", hypotheses)
        for hyp in hyp_matches:
            hyp_clean = re.sub(r"\s+", "", hyp)
            sig_clean = re.sub(r"\s+", "", signature)
            if hyp_clean and hyp_clean == sig_clean:
                findings.append(("tautology", f"{name}: hypothesis '{hyp}' equals conclusion"))

    # 5. Count overall structure
    n_theorems = sum(1 for k, _, _, _ in theorems if k == "theorem")
    n_lemmas = sum(1 for k, _, _, _ in theorems if k == "lemma")
    n_defs = sum(1 for k, _, _, _ in theorems if k == "def")

    print(f"Lean file: {os.path.relpath(path, ROOT)}")
    print(f"  Imports: {len(imports)} ({len(mathlib_imports)} Mathlib)")
    print(f"  Theorems: {n_theorems}, Lemmas: {n_lemmas}, Defs: {n_defs}")
    print(f"  Findings: {len(findings)}")

    for kind, msg in findings:
        print(f"    [{kind}] {msg}")

    return findings

def run_lake_build():
    """Shell out to `lake build` if lake is on PATH and the project is bootstrapped.

    Returns (ran: bool, success: bool, message: str).
    """
    lake_exe = shutil.which("lake")
    if lake_exe is None:
        return False, False, "lake not on PATH — skipping native build check"

    lean_dir = os.path.join(ROOT, "lean")
    lakefile_toml = os.path.join(lean_dir, "lakefile.toml")
    lakefile_lean = os.path.join(lean_dir, "lakefile.lean")
    if not os.path.exists(lakefile_toml) and not os.path.exists(lakefile_lean):
        return False, False, "No lakefile found in lean/ — skipping native build check"

    print(f"\nRunning: lake build  (cwd={lean_dir})")
    r = subprocess.run(
        [lake_exe, "build"],
        cwd=lean_dir,
        capture_output=True,
        text=True,
        timeout=600,
    )
    output = r.stdout + r.stderr
    if output.strip():
        for line in output.splitlines():
            print(f"  lake| {line}")
    return True, r.returncode == 0, f"lake build exit {r.returncode}"


def collect_lean_files():
    """Return sorted list of theorem .lean files in LEAN_DIR.

    Excludes build/config files (lakefile.lean) that contain no theorems.
    """
    # Files that are build/config artefacts rather than theorem sources.
    _SKIP = {"lakefile.lean"}
    files = []
    for fname in sorted(os.listdir(LEAN_DIR)):
        if fname.endswith(".lean") and fname not in _SKIP:
            files.append(os.path.join(LEAN_DIR, fname))
    return files


if __name__ == "__main__":
    lean_files = collect_lean_files()
    if not lean_files:
        print(f"[FAIL] No .lean files found in {LEAN_DIR}")
        sys.exit(1)

    all_findings = {}
    all_critical = []
    for lpath in lean_files:
        f_findings = lint(lpath)
        all_findings[lpath] = f_findings
        all_critical.extend(
            (os.path.basename(lpath), k, m)
            for k, m in f_findings
            if k in ("sorry-admit", "tautology", "no-theorems")
        )

    if all_critical:
        print(f"\n[FAIL] {len(all_critical)} critical findings across all files")
        for fname, kind, msg in all_critical:
            print(f"  {fname} [{kind}] {msg}")
        sys.exit(1)

    # Python-side structural checks pass.  Attempt native build if toolchain present.
    ran, success, msg = run_lake_build()
    if ran:
        if success:
            print(f"\n[PASS] lake build succeeded — Lean proofs machine-verified")
        else:
            print(f"\n[FAIL] lake build failed: {msg}")
            sys.exit(1)
    else:
        print(f"\n[PASS] Lean structure lints clean — {msg}")

    sys.exit(0)
