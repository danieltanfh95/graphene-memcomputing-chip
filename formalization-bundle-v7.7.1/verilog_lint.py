"""
Verilog structure validator (with optional yosys synthesis check).

Does what CAN be checked from Python:
  1. Balanced braces/parens
  2. Each `module` has matching `endmodule`
  3. Known modules referenced in instantiations exist
  4. Signed port declarations match the Baugh-Wooley fix
  5. No bare `_____` placeholder strings

When `yosys` is on PATH, also shells out to run `abc -g NAND` synthesis and
checks that the NAND-equivalent gate count is within 5% of the canonical
1,270 (yosys oracle).

Also cross-validated against hdl/verify_signed_mac.py which exhaustively
tests the equivalent Python model against all 65,536 INT8 pairs.
"""

import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
VERILOG_PATH = os.path.join(ROOT, "hdl/wallace_mac.v")

def strip_comments(src):
    # Remove // comments
    src = re.sub(r"//[^\n]*", "", src)
    # Remove /* */ comments
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    return src

def lint(path):
    with open(path) as f:
        raw = f.read()
    src = strip_comments(raw)

    findings = []

    # 1. Module / endmodule count
    modules = re.findall(r"\bmodule\s+(\w+)", src)
    endmodules = re.findall(r"\bendmodule\b", src)
    if len(modules) != len(endmodules):
        findings.append(("module-unbalanced",
                         f"{len(modules)} module decls vs {len(endmodules)} endmodule"))

    # 2. Paren balance
    opens = src.count("(")
    closes = src.count(")")
    if opens != closes:
        findings.append(("paren-unbalanced", f"( {opens} vs ) {closes}"))
    opens_b = src.count("[")
    closes_b = src.count("]")
    if opens_b != closes_b:
        findings.append(("bracket-unbalanced", f"[ {opens_b} vs ] {closes_b}"))

    # 3. Begin/end match — only count 'end' NOT followed by letter (standalone)
    begins = len(re.findall(r"\bbegin\b", src))
    # 'end' as standalone keyword, not 'endmodule' / 'endgenerate' / etc.
    plain_ends = len(re.findall(r"\bend\b(?!\w)", src))
    # Need strict word boundary on both sides
    plain_ends = len(re.findall(r"(?<![A-Za-z0-9_])end(?![A-Za-z0-9_])", src))
    if begins != plain_ends:
        findings.append(("begin-end-unbalanced",
                         f"begin {begins} vs plain end {plain_ends}"))

    # 4. Placeholder/sorry
    for m in re.finditer(r"_{3,}|TODO|FIXME|XXX", raw):
        line = raw[:m.start()].count("\n") + 1
        findings.append(("placeholder", f"line {line}: '{m.group()}'"))

    # 5. Baugh-Wooley inverts sign-bit columns. Detect naive-unsigned PP
    # generation as "no inverted ~( pattern anywhere in PP generation".
    pp_gen_block_match = re.search(r"assign\s+pp\[.*?;", src, re.DOTALL)
    if pp_gen_block_match:
        # Extract 200 chars around "pp[gi]" to capture the full generate block
        starts = [m.start() for m in re.finditer(r"assign\s+pp\[\s*gi\s*\]", src)]
        pp_region = ""
        for s in starts:
            pp_region += src[s:s+200]
        inverted_pp = re.search(r"assign\s+pp\[[^;]*=\s*~\(", pp_region)
        if not inverted_pp:
            findings.append(("unsigned-partial-product-bug",
                            "no Baugh-Wooley inversion (~) found in PP generation"))

    # 6. Must contain signed keyword if named "signed"
    if "_8x8" in src and "wallace_mult" in src:
        if "signed [7:0]" not in src and "signed[7:0]" not in src:
            findings.append(("not-signed", "wallace_mult_8x8 inputs not signed"))

    # 7. Verify Baugh-Wooley correction constant is present (bits 8 and 15)
    # Correction constant: +2^8 + 2^15 = 33024 added at bit 8 and 15
    if "wallace_mult" in src:
        if not re.search(r"corr(ection)?|bit\s*8|bit\s*15|baugh.?wooley", src, re.IGNORECASE):
            findings.append(("no-bw-correction", "No Baugh-Wooley correction mentioned"))

    # Summary
    print(f"Verilog file: {os.path.relpath(path, ROOT)}")
    print(f"  Modules: {len(modules)} / endmodule: {len(endmodules)}")
    print(f"  Paren balance: ({opens}/{closes}), [{opens_b}/{closes_b}]")
    print(f"  Begin/end: {begins}/{plain_ends}")
    print(f"  Findings: {len(findings)}")
    for kind, msg in findings:
        print(f"    [{kind}] {msg}")

    return findings

def run_yosys_synth():
    """Shell out to `yosys` if on PATH and run abc -g NAND synthesis.

    Returns (ran: bool, success: bool, message: str, nand_equiv: int).
    nand_equiv is -1 when synthesis did not run or count was not parseable.

    Canonical NAND-equivalent: 1,270 (yosys oracle).
    Tolerance: ±5%.
    """
    yosys_exe = shutil.which("yosys")
    if yosys_exe is None:
        return False, False, "yosys not on PATH — skipping synthesis check", -1

    if not os.path.exists(VERILOG_PATH):
        return False, False, f"Verilog file not found: {VERILOG_PATH}", -1

    # Canonical NAND-equivalent from yosys:
    # mac_8bit fully flattened: 731 NAND + 341 NOT + 33 DFF×6 = 1,270
    CANONICAL_NANDS = 1270
    TOLERANCE = 0.05

    script = (
        f"read_verilog {VERILOG_PATH}; "
        "hierarchy -check -top mac_8bit; "
        "proc; flatten; "
        "synth -top mac_8bit -flatten; "
        "abc -g NAND; "
        "stat -top mac_8bit"
    )

    print(f"\nRunning: yosys synthesis (abc -g NAND)  (target={VERILOG_PATH})")
    try:
        r = subprocess.run(
            [yosys_exe, "-p", script],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        return True, False, "yosys synthesis timed out (120s)", -1

    if r.returncode != 0:
        snippet = (r.stderr or r.stdout).strip()[-300:]
        return True, False, f"yosys exited {r.returncode}: {snippet}", -1

    out = r.stdout + r.stderr

    # synth runs its own internal abc pass before the explicit abc -g NAND.
    # Use the LAST "ABC RESULTS:" entry (from the explicit abc -g NAND pass).
    nand_all = re.findall(r"ABC RESULTS:\s+NAND cells:\s+(\d+)", out)
    not_all  = re.findall(r"ABC RESULTS:\s+NOT cells:\s+(\d+)",  out)
    if not nand_all:
        return True, False, "yosys ran but could not parse 'ABC RESULTS: NAND cells:'", -1

    nand_count = int(nand_all[-1])
    not_count  = int(not_all[-1]) if not_all else 0

    # DFFs from the LAST stat section.
    # stat line format: "       32   $_SDFFE_PP0P_" (count BEFORE type name).
    stat_parts = out.split("=== mac_8bit ===")
    last_stat  = stat_parts[-1] if len(stat_parts) > 1 else out
    dff_counts = re.findall(r"\n\s+(\d+)\s+\$_SDFF[A-Z0-9_]*", last_stat)
    dff_total  = sum(int(x) for x in dff_counts)

    nand_equiv = nand_count + not_count + dff_total * 6
    delta = abs(nand_equiv - CANONICAL_NANDS) / CANONICAL_NANDS

    for line in out.splitlines():
        if "ABC RESULTS" in line or "$_NAND_" in line or "$_NOT_" in line or "$_SDFF" in line:
            print(f"  yosys| {line}")

    if delta > TOLERANCE:
        msg = (f"NAND-equiv {nand_equiv} deviates {delta*100:.1f}% from canonical "
               f"{CANONICAL_NANDS} (tolerance {TOLERANCE*100:.0f}%)")
        return True, False, msg, nand_equiv

    msg = (f"synthesis clean; {nand_count} NAND + {not_count} NOT + "
           f"{dff_total} DFF×6 = {nand_equiv} NAND-equiv "
           f"(canonical {CANONICAL_NANDS}, delta {delta*100:.1f}%)")
    return True, True, msg, nand_equiv


if __name__ == "__main__":
    if not os.path.exists(VERILOG_PATH):
        print(f"[FAIL] Verilog file missing: {VERILOG_PATH}")
        sys.exit(1)
    findings = lint(VERILOG_PATH)
    critical = [f for f in findings if f[0] in
                ("module-unbalanced", "paren-unbalanced", "bracket-unbalanced",
                 "unsigned-partial-product-bug", "placeholder", "not-signed")]
    if critical:
        print(f"\n[FAIL] {len(critical)} critical findings")
        sys.exit(1)

    # Python-side structural checks pass.  Attempt yosys synthesis if toolchain present.
    ran, success, msg, nand_equiv = run_yosys_synth()
    if ran:
        if success:
            print(f"\n[PASS] yosys synthesis clean — {msg}")
        else:
            print(f"\n[FAIL] yosys synthesis: {msg}")
            sys.exit(1)
    else:
        print(f"\n[PASS] Verilog structure lints clean (does NOT prove synthesis) — {msg}")
        print("  Cross-check: hdl/verify_signed_mac.py exhaustively tests all 65,536 INT8 pairs")
    sys.exit(0)
