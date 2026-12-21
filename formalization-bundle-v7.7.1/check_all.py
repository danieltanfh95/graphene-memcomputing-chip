"""
Consolidated consistency checker.

Runs:
  1. All SystemConfig cross-layer assertions
  2. Every Python script under formalization/ (must exit 0)
  3. Scrape numeric headlines from script outputs and check them against
     SystemConfig canonical values. Fails when a script prints a number
     that disagrees with canon by more than tolerance.
  4. Script-level claim checks: thermal duty cycle 0..1, Barron fit
     actually succeeds when marked OK, etc.

Exit code != 0 when any claim is violated.

Run: python3 check_all.py
"""

import os
import re
import sys
import subprocess
import math

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from system_model import SystemConfig, assert_consistent, SystemConsistencyError

# =============================================================================
# CANON
# =============================================================================
sc = SystemConfig()

# Numeric canonicals that downstream scripts must match (tolerance 2%)
CANON = {
    "INT8_MAC_tiles":   sc.int8_mac_tiles,
    "wafer_area_cm2":   round(sc.wafer_area_cm2, 1),
    "max_die_cm2":      sc.max_die_square_cm2,
    "die_area_cm2":     sc.die_area_cm2,
    "TTFT_target_s":    sc.ttft_target_s,
    "workload_expanded":  sc.workload_attention_expanded + sc.workload_weight_prefill,
    "workload_absorbed":  sc.workload_attention_absorbed + sc.workload_weight_prefill,
    "decode_total_20_W":    sc.decode_total_power_W(clock_util=0.2),
    "decode_total_100_W":   sc.decode_total_power_W(clock_util=1.0),
    "prefill_compute_kW":   sc.prefill_compute_power_avg_W() / 1000,
    "prefill_total_avg_kW": sc.prefill_total_power_avg_W() / 1000,
    "e_mac_pJ":             sc.e_per_mac_pJ(),
    "adc_prefill_W":        sc.adc_power_prefill_W,
    "expert_route_INT8":    sc.expert_routing_GBps(1),
}

results = {"pass": [], "fail": []}

def record_pass(name):
    results["pass"].append(name)
    print(f"  [PASS] {name}")

def record_fail(name, detail):
    results["fail"].append((name, detail))
    print(f"  [FAIL] {name}: {detail}")

# =============================================================================
# 1. SYSTEM MODEL ASSERTIONS
# =============================================================================
print("=" * 70)
print("1) System model consistency")
print("=" * 70)
try:
    assert_consistent(sc, verbose=False)
    record_pass("system_model.assert_consistent")
except SystemConsistencyError as e:
    record_fail("system_model.assert_consistent", str(e))

# =============================================================================
# 2. SCRIPTS MUST EXIT 0
# =============================================================================
print("\n" + "=" * 70)
print("2) All scripts exit 0")
print("=" * 70)

script_outputs = {}
for dp, subdirs, fs in os.walk(ROOT):
    # skip pycache and .lake (lake's downloaded dependency packages)
    if "__pycache__" in dp or ".lake" in dp:
        continue
    # also prune subdirs so os.walk doesn't descend into .lake at all
    subdirs[:] = [d for d in subdirs if d != ".lake" and d != "__pycache__"]
    for f in fs:
        # invariant_checks.py runs barron_fit.py twice as part of its
        # mutation tests, total ~600 s; it has a dedicated 900 s run in
        # section 4b. Skip it here to avoid double-running.
        if f.endswith(".py") and f not in ("check_all.py", "invariant_checks.py"):
            p = os.path.join(dp, f)
            relp = os.path.relpath(p, ROOT)
            try:
                r = subprocess.run(["python3", p], capture_output=True,
                                   text=True, timeout=300, cwd=ROOT)
                if r.returncode == 0:
                    record_pass(f"exit0: {relp}")
                    script_outputs[relp] = r.stdout
                else:
                    record_fail(f"exit0: {relp}",
                                f"rc={r.returncode}, stderr={r.stderr[:200]}")
            except subprocess.TimeoutExpired:
                record_fail(f"exit0: {relp}", "timeout 300s")

# =============================================================================
# 3. CROSS-SCRIPT NUMERIC CONSISTENCY
# =============================================================================
print("\n" + "=" * 70)
print("3) Script outputs match canonical values")
print("=" * 70)

def find_all_numbers(text, patterns):
    """Match multiple regex patterns for the same metric across different
    print formats. Returns list of all matches."""
    out = []
    for pat in patterns:
        for m in re.finditer(pat, text):
            try:
                out.append(float(m.group(1).replace(",", "")))
            except (ValueError, IndexError):
                pass
    return out

# INT8 tile count: accept MULTIPLE formats 
INT8_PATTERNS = [
    r"INT8[^0-9]*?(\d[\d,]*)\s*tiles",
    r"INT8\s*MAC\s*tiles?[:\s]+(\d[\d,]*)",
    r"INT8\s+Wallace\+CLA\s+MAC[^0-9]*?(\d[\d,]*)\s*tiles",
    r"MAC_TILES\s*=\s*(\d[\d,_]*)",
]
for relp, out in script_outputs.items():
    vals = find_all_numbers(out, INT8_PATTERNS)
    for val in vals:
        # Allow FP8 variant (28,224) explicitly
        if abs(val - CANON["INT8_MAC_tiles"]) > 1 and abs(val - 28224) > 1:
            record_fail(f"INT8 tiles in {relp}",
                        f"printed {val:.0f}, canon {CANON['INT8_MAC_tiles']}")
        elif abs(val - CANON["INT8_MAC_tiles"]) <= 1:
            record_pass(f"INT8 tiles match in {relp}: {val:.0f}")

# Die/chip size claims — single-die context must stay <= 21.2 cm
# lines marked infeasible/hypothetical are exempt (they are
# describing impossibilities, not claims).
DIE_PATTERNS = [
    r"(\d+(?:\.\d+)?)\s*cm\s*(chip side|monolithic|single-die|single die|side)",
    r"single\s*(?:-|\s)*die[^0-9]*?(\d+(?:\.\d+)?)\s*cm",
    r"chip\s*side[:\s]+(\d+(?:\.\d+)?)",
]
EXEMPT_CONTEXT = re.compile(r"infeasible|hypothetical|not.{0,10}realiz|not.{0,10}fab.{0,10}realiz",
                             re.IGNORECASE)
for relp, out in script_outputs.items():
    for pat in DIE_PATTERNS:
        for m in re.finditer(pat, out, re.I):
            # Context window: 100 chars before the match
            start = max(0, m.start() - 100)
            context = out[start:m.end()]
            if EXEMPT_CONTEXT.search(context):
                continue  # described as infeasible, not a claim
            cm = float(m.group(1))
            if cm > 21.3:
                record_fail(f"die-size claim in {relp}",
                            f"'{cm} cm' exceeds 300mm wafer 21.2 cm")

# CANON self-consistency: re-derive each headline CANON entry from a fresh
# SystemConfig and compare within 5%. This catches manual CANON edits or
# SystemConfig version drift where CANON was not rebuilt. A matching
# mutation test in invariant_checks.py locks the specific numeric values.
print("\n--- CANON cross-check: headline entries must match SystemConfig ---")
_sc_canon = SystemConfig()
_CANON_DERIVATIONS = {
    "decode_total_20_W":    lambda s: s.decode_total_power_W(clock_util=0.2),
    "decode_total_100_W":   lambda s: s.decode_total_power_W(clock_util=1.0),
    "prefill_compute_kW":   lambda s: s.prefill_compute_power_avg_W() / 1000,
    "prefill_total_avg_kW": lambda s: s.prefill_total_power_avg_W() / 1000,
    "e_mac_pJ":             lambda s: s.e_per_mac_pJ(),
    "adc_prefill_W":        lambda s: s.adc_power_prefill_W,
    "expert_route_INT8":    lambda s: s.expert_routing_GBps(1),
}
_CANON_TOL = 0.05
for _canon_key, _derive_fn in _CANON_DERIVATIONS.items():
    _canon_val = CANON.get(_canon_key)
    if _canon_val is None:
        record_fail(f"CANON key missing: {_canon_key}", "key not in CANON dict")
        continue
    _fresh_val = _derive_fn(_sc_canon)
    _rel_err = abs(_fresh_val - _canon_val) / (abs(_canon_val) + 1e-30)
    if _rel_err <= _CANON_TOL:
        record_pass(f"CANON[{_canon_key}] = {_canon_val:.4g} matches SystemConfig within {_CANON_TOL*100:.0f}%")
    else:
        record_fail(f"CANON[{_canon_key}] drift",
                    f"CANON={_canon_val:.4g}, SystemConfig={_fresh_val:.4g}, delta={_rel_err*100:.1f}%")

# =============================================================================
# 4. CLAIM CHECKS
# =============================================================================
print("\n" + "=" * 70)
print("4) Semantic claim checks")
print("=" * 70)

for relp, out in script_outputs.items():
    # Duty cycle must be 0..1
    for m in re.finditer(r"[Dd]uty\s*cycle[^%\n]*?(-?\d+(?:\.\d+)?)\s*%", out):
        duty = float(m.group(1))
        if duty < 0 or duty > 100.5:
            record_fail(f"duty cycle in {relp}",
                        f"{duty}% not in [0, 100]")
        else:
            record_pass(f"duty cycle OK in {relp}: {duty}%")
    # Prefills/hour must not exceed physical max for TTFT
    max_rate = 3600 / CANON["TTFT_target_s"]
    for m in re.finditer(r"([\d\.]+)\s*prefills?/hour", out):
        rate = float(m.group(1))
        if rate > max_rate * 1.01:
            record_fail(f"prefill rate in {relp}",
                        f"{rate:.0f}/hr exceeds physical max {max_rate:.0f}")

# Barron: any gate marked OK must actually have 0 sign errors
# AND fitted parameters must respect the stated bound
if "software/barron_fit.py" in script_outputs:
    out = script_outputs["software/barron_fit.py"]
    # now verify max_err along with sign_errors
    for m in re.finditer(
        r"(\w+)\s+(\d+)\s+([\d\.]+)\s+([\d\.]+)\s+(\d+)\s+(OK|\.\.\.)", out
    ):
        gate, K, loss, max_err, sign_errs, verdict = m.groups()
        sign_errs_i = int(sign_errs)
        max_err_f = float(max_err)
        if verdict == "OK":
            if sign_errs_i > 0:
                record_fail(f"barron {gate} K={K}",
                            f"OK but {sign_errs_i} sign errors")
            elif max_err_f >= 0.05:
                record_fail(f"barron {gate} K={K}",
                            f"OK but max_err {max_err_f} >= 0.05")
            else:
                record_pass(f"barron {gate} K={K}: OK (err {max_err_f}, 0 sign)")
    # Verify no "largest parameter" exceeds bound 2.0 (if script emits it)
    for m in re.finditer(r"largest\s+\|p\|\s*=\s*([\d\.]+)", out, re.I):
        v = float(m.group(1))
        if v > 2.01:
            record_fail(f"barron param bound: {v} > 2.0")
        else:
            record_pass(f"barron param bound respected: {v} <= 2.0")

# Thermal: — don't trust the printed label; independently
# verify temperature against the limit.
CHIP_TEMP_LIMIT_C = 85
for relp, out in script_outputs.items():
    for m in re.finditer(r"Chip T.*?(\d+(?:\.\d+)?)\s*C\s*\[(PASS|FAIL)\]", out):
        temp = float(m.group(1))
        verdict = m.group(2)
        # Independent check: temperature must truly be <= limit
        actually_ok = temp <= CHIP_TEMP_LIMIT_C
        if verdict == "FAIL" or not actually_ok:
            record_fail(f"thermal in {relp}",
                        f"chip {temp} C (limit {CHIP_TEMP_LIMIT_C}), label={verdict}")
        else:
            record_pass(f"thermal in {relp}: {temp} C <= {CHIP_TEMP_LIMIT_C}")

# Missing required metrics counts as a failure
REQUIRED_METRICS = {
    "system_model.py": [
        (r"Weight-only:\s+([\d\.]+)\s*s", "Weight LB"),
        (r"Attention:\s+([\d\.]+)\s*s", "Attention LB"),
        (r"Combined.*LB:\s+([\d\.]+)\s*s", "Combined causal LB"),
        (r"Dies needed:\s+(\d+)", "Die count"),
    ],
    "software/barron_fit.py": [
        (r"largest\s+\|p\|=([\d\.]+)", "Barron param bound"),
    ],
    "thermal/mode_c_continuous.py": [
        (r"Duty cycle.*?([\d\.]+)\s*%", "Duty cycle"),
        (r"Required flow:\s+([\d\.]+)", "Required flow"),
    ],
}
for script, metrics in REQUIRED_METRICS.items():
    if script not in script_outputs:
        record_fail(f"required script absent", script)
        continue
    for pattern, name in metrics:
        if not re.search(pattern, script_outputs[script]):
            record_fail(f"missing metric in {script}", name)
        else:
            record_pass(f"required metric in {script}: {name}")

# =============================================================================
# 4b. ADVERSARIAL SELF-TEST
# =============================================================================
print("\n" + "=" * 70)
print("4b) Adversarial self-test — checker must reject deliberately false claims")
print("=" * 70)

# Each test: a fake script output, must cause at least one failure when
# the check_all logic runs against it. If no failure, the checker is weak.

def run_checker_against(fake_outputs):
    """Rerun selected checks against fake_outputs. Return list of failures."""
    faux_failures = []
    def ff(name, detail):
        faux_failures.append((name, detail))

    # INT8 tiles
    for relp, out in fake_outputs.items():
        vals = find_all_numbers(out, INT8_PATTERNS)
        for val in vals:
            if abs(val - CANON["INT8_MAC_tiles"]) > 1 and abs(val - 28224) > 1:
                ff(f"INT8 tiles in {relp}", f"{val:.0f}")
    # Die size
    for relp, out in fake_outputs.items():
        for pat in DIE_PATTERNS:
            for m in re.finditer(pat, out, re.I):
                cm = float(m.group(1))
                if cm > 21.3:
                    ff(f"die-size {relp}", f"{cm} cm")
    # Duty cycle — accept 'duty cycle' followed by ANYTHING then %
    for relp, out in fake_outputs.items():
        for m in re.finditer(r"[Dd]uty\s*cycle[^%\n]*?(-?\d+(?:\.\d+)?)\s*%", out):
            duty = float(m.group(1))
            if duty > 100.5:
                ff(f"duty in {relp}", f"{duty}%")
    # Prefill rate
    max_rate = 3600 / CANON["TTFT_target_s"]
    for relp, out in fake_outputs.items():
        for m in re.finditer(r"([\d\.]+)\s*prefills?/hour", out):
            rate = float(m.group(1))
            if rate > max_rate * 1.01:
                ff(f"prefill rate in {relp}", f"{rate}/hr")
    # Thermal temperature
    for relp, out in fake_outputs.items():
        for m in re.finditer(r"Chip T.*?(\d+(?:\.\d+)?)\s*C\s*\[(PASS|FAIL)\]", out):
            temp = float(m.group(1))
            verdict = m.group(2)
            if verdict == "FAIL" or temp > CHIP_TEMP_LIMIT_C:
                ff(f"thermal in {relp}", f"{temp} C")
    # Barron OK with sign errors or high max_err
    for relp, out in fake_outputs.items():
        for m in re.finditer(
            r"(\w+)\s+(\d+)\s+([\d\.]+)\s+([\d\.]+)\s+(\d+)\s+(OK|\.\.\.)", out
        ):
            sign_errs = int(m.group(5))
            max_err = float(m.group(4))
            verdict = m.group(6)
            if verdict == "OK" and sign_errs > 0:
                ff(f"barron verdict {relp}", f"sign_errs={sign_errs}")
            if verdict == "OK" and max_err >= 0.05:
                ff(f"barron max_err {relp}", f"max_err={max_err}")
    # Barron param bound
    for relp, out in fake_outputs.items():
        for m in re.finditer(r"largest\s+\|p\|\s*=\s*([\d\.]+)", out, re.I):
            v = float(m.group(1))
            if v > 2.01:
                ff(f"barron bound {relp}", f"|p|={v}")

    return faux_failures

## Lean + Verilog structural lints
print("\n--- Lean + Verilog structural lints ---")
for lint_script in ["lean_lint.py", "verilog_lint.py"]:
    p = os.path.join(ROOT, lint_script)
    try:
        r = subprocess.run(["python3", p], capture_output=True, text=True,
                           timeout=30, cwd=ROOT)
        if r.returncode == 0:
            record_pass(f"{lint_script}: PASS")
        else:
            record_fail(f"{lint_script}: FAIL", r.stdout.splitlines()[-1] if r.stdout else "")
    except Exception as e:
        record_fail(f"{lint_script} error", str(e))

## Invariant check suite
print("\n--- Invariant checks ---")
try:
    r = subprocess.run(["python3", os.path.join(ROOT, "invariant_checks.py")],
                       capture_output=True, text=True, timeout=900, cwd=ROOT)
    if r.returncode == 0:
        # Count passes from stdout
        pass_count = r.stdout.count("[PASS]")
        record_pass(f"invariant_checks: {pass_count} checks pass")
    else:
        fails = [l for l in r.stdout.splitlines() if "[FAIL]" in l]
        for f in fails:
            record_fail("invariant_checks", f.strip())
except Exception as e:
    record_fail("invariant_checks error", str(e))

## Sensitivity: inputs must drive outputs
print("\n--- Sensitivity: declared inputs must drive outputs ---")
_sc0 = SystemConfig()
# Perturb tokens_per_sec_decode — decode power should scale
sc_fast = SystemConfig(tokens_per_sec_decode=1000)
if abs(sc_fast.decode_compute_W() - _sc0.decode_compute_W()) / _sc0.decode_compute_W() > 0.5:
    record_pass("sensitivity: decode power scales with tokens_per_sec_decode")
else:
    record_fail("sensitivity: tokens_per_sec_decode disconnected",
                f"old {_sc0.decode_compute_W():.1f}, new {sc_fast.decode_compute_W():.1f}")
# Perturb adc_bits — ADC power should scale
sc_adc = SystemConfig(adc_bits=16)
if sc_adc.adc_power_decode_W / _sc0.adc_power_decode_W > 1.5:
    record_pass("sensitivity: ADC power scales with adc_bits")
else:
    record_fail("sensitivity: adc_bits disconnected",
                f"old {_sc0.adc_power_decode_W:.2f}, new {sc_adc.adc_power_decode_W:.2f}")
# Perturb memory_GB — memory area should scale
sc_mem = SystemConfig(memory_GB=1500)
if abs(sc_mem.memory_area_cm2 - 2 * _sc0.memory_area_cm2) / _sc0.memory_area_cm2 < 0.05:
    record_pass("sensitivity: memory_area scales with memory_GB")
else:
    record_fail("sensitivity: memory_GB disconnected",
                f"old {_sc0.memory_area_cm2:.0f}, new {sc_mem.memory_area_cm2:.0f}")
# Invalid prefill_path must fail assertion
try:
    sc_bad = SystemConfig(prefill_path="nonsense")
    assert_consistent(sc_bad)
    record_fail("sensitivity: invalid prefill_path accepted",
                "nonsense path passed assertion")
except SystemConsistencyError:
    record_pass("sensitivity: invalid prefill_path rejected")

MUTATIONS = [
    ("INT8 MAC tiles: 31,024",
     {"fake.py": "  INT8 MAC tiles:       31,024"}),
    ("INT8 MAC: 31,024 tiles",
     {"fake.py": "  INT8 MAC: 31,024 tiles"}),
    ("900 cm^2 die claim as 'cm chip side'",
     {"fake.py": "  single-die: 30.0 cm chip side"}),
    ("Duty cycle 132.8%",
     {"fake.py": "  Duty cycle: 132.8%"}),
    ("Duty cycle at 4.6 kW burst: 132.8%",
     {"fake.py": "  Duty cycle at 4.6 kW burst: 132.8%"}),
    ("398.3 prefills/hour",
     {"fake.py": "  Throughput: 398.3 prefills/hour"}),
    ("120 C chip marked PASS",
     {"fake.py": "  Chip T: 120.0 C  [PASS]"}),
    ("Barron OK with 7 sign errors",
     {"fake.py": "XOR     4      1.0012     0.603                     7        OK  largest |p|=1.20"}),
    ("Barron max err 0.9 marked OK",
     {"fake.py": "XOR     4      1.0012     0.900                     0        OK  largest |p|=1.20"}),
    ("Barron parameter magnitude 2.5",
     {"fake.py": "XOR     4      1.0012     0.000                     0        OK  largest |p|=2.50"}),
]

for mutation_name, fake_out in MUTATIONS:
    failures = run_checker_against(fake_out)
    if failures:
        record_pass(f"mutation rejected: {mutation_name}")
    else:
        # "Barron max err 0.9 marked OK" — max_err not currently checked.
        # That's a real weakness; record it rather than skip.
        record_fail(f"mutation NOT rejected: {mutation_name}",
                    "checker is too weak here")

# Max-error check for the Barron verdict: the regex that extracts the
# verdict above only captures sign_errors, so this patch adds a max_err
# check to catch any Barron fit where the sign is right but the magnitude
# error is too large.
def _check_barron_max_err(out):
    failures = []
    for m in re.finditer(
        r"(\w+)\s+(\d+)\s+([\d\.]+)\s+([\d\.]+)\s+(\d+)\s+(OK|\.\.\.)", out
    ):
        gate, K, loss, max_err, sign_errs, verdict = m.groups()
        if verdict == "OK" and float(max_err) >= 0.05:
            failures.append((f"barron {gate} K={K} max_err {max_err}", "OK with high err"))
    return failures

# =============================================================================
# 5. SUMMARY
# =============================================================================
print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"  Passed: {len(results['pass'])}")
print(f"  Failed: {len(results['fail'])}")
if results["fail"]:
    print("\nFAILURES:")
    for name, detail in results["fail"]:
        print(f"  {name}: {detail}")
    sys.exit(1)
print("\nALL CHECKS PASS")
sys.exit(0)
