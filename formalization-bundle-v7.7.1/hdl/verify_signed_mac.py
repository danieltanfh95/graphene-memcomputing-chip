#!/usr/bin/env python3
"""
Independent verification of the signed Baugh-Wooley MAC.

A partial-product generator of the form `pp[gi][gj] = a[gj-gi] & b[gi]`
treats signed inputs as unsigned and is wrong on 74.6% of signed INT8 pairs.
wallace_mac.v uses Baugh-Wooley partial-product generation:
  - Rows 0..6, a's sign-bit column:    invert a[7] & b[gi]
  - Row 7 (b's sign), a[0..6] columns: invert a[gj-7] & b[7]
  - Sign-sign cell [7][14]:             keep uninverted
  - Correction constant: +2^8 + 2^15 (bits 8 and 15 set)

This script simulates the Verilog's exact logic in Python and tests every
INT8 pair. All 65,536 pairs must produce the correct signed product.
"""

import sys as _sys, os as _os
_this = _os.path.dirname(_os.path.abspath(__file__))
_root = _os.path.abspath(_os.path.join(_this, '..'))
if _root not in _sys.path:
    _sys.path.insert(0, _root)
import constants as _C

def signed_int8(x_unsigned):
    """Convert 8-bit unsigned int to Python signed int."""
    return x_unsigned - 256 if x_unsigned >= 128 else x_unsigned

def baugh_wooley_mult_8x8(a_u, b_u):
    """
    Simulates the Verilog wallace_mult_8x8 at the partial-product and
    summation level. a_u, b_u are 0..255 (bit patterns for signed int8).
    Returns the 16-bit unsigned result (which is the two's complement
    representation of the signed product).
    """
    # Extract individual bits
    a_bit = [(a_u >> i) & 1 for i in range(8)]
    b_bit = [(b_u >> i) & 1 for i in range(8)]

    # Generate 8 partial products, each 16 bits, exactly as the Verilog does
    pp = []
    for gi in range(8):
        pp_row = 0
        for gj in range(16):
            if gj < gi or gj - gi >= 8:
                bit = 0
            elif gi < 7 and (gj - gi) == 7:
                # a's sign-bit column in rows 0..6: invert a[7] & b[gi]
                bit = (~(a_bit[7] & b_bit[gi])) & 1
            elif gi == 7 and (gj - gi) < 7:
                # Row 7 (b's sign), a[0..6] columns: invert a[gj-7] & b[7]
                bit = (~(a_bit[gj - 7] & b_bit[7])) & 1
            else:
                # Normal partial product (and sign-sign cell at [7][14])
                bit = a_bit[gj - gi] & b_bit[gi]
            pp_row |= (bit << gj)
        pp.append(pp_row)

    # Baugh-Wooley correction constant: bits 8 and 15 set
    correction = (1 << 8) | (1 << 15)  # = 0x8100

    total = sum(pp) + correction
    return total & 0xFFFF  # 16-bit truncation


def to_signed16(x):
    """Convert 16-bit unsigned to Python signed."""
    return x - 65536 if x >= 32768 else x


# Exhaustive test
correct = 0
wrong = 0
first_errors = []
for a_u in range(256):
    for b_u in range(256):
        a_s = signed_int8(a_u)
        b_s = signed_int8(b_u)
        expected = a_s * b_s
        got_u = baugh_wooley_mult_8x8(a_u, b_u)
        got_s = to_signed16(got_u)
        if got_s == expected:
            correct += 1
        else:
            wrong += 1
            if len(first_errors) < 5:
                first_errors.append((a_s, b_s, expected, got_s))

print("=" * 72)
print("INDEPENDENT VERIFICATION: Baugh-Wooley signed 8x8 multiplier")
print("=" * 72)
print(f"\n  Exhaustive test over all 65,536 INT8 x INT8 pairs:")
print(f"    Correct:   {correct:>6,}")
print(f"    Incorrect: {wrong:>6,}")
print(f"    Accuracy:  {100*correct/65536:.2f}%")

if wrong == 0:
    print("\n  [PASS] All 65,536 signed pairs produce correct products.")
    print("  The naive unsigned multiplication has a 74.6% error rate on signed")
    print("  inputs; Baugh-Wooley correction eliminates it.")
else:
    print(f"\n  [FAIL] First 5 failures:")
    for a, b, exp, got in first_errors:
        print(f"    {a:4d} * {b:4d}: expected {exp:>7d}, got {got:>7d}")

# Signed-multiplication spot checks
print("\n" + "=" * 72)
print("SIGNED MULTIPLICATION SPOT CHECKS:")
print("=" * 72)
print(f"\n  {'a':>5} {'b':>5} {'expected':>10} {'result':>12}")
test_cases = [(3, 5), (-1, 1), (-128, 1), (-1, -1), (-128, -128)]
for a_s, b_s in test_cases:
    a_u = a_s + 256 if a_s < 0 else a_s
    b_u = b_s + 256 if b_s < 0 else b_s
    expected = a_s * b_s
    got_s = to_signed16(baugh_wooley_mult_8x8(a_u, b_u))
    marker = "OK" if got_s == expected else "FAIL"
    print(f"  {a_s:>5} {b_s:>5} {expected:>10} {got_s:>12}  [{marker}]")

print("\n" + "=" * 72)
print("This is a software model of the Verilog. True gate-level verification")
print("requires Yosys synthesis + iverilog simulation; this Python model")
print("reproduces the Verilog partial-product equations exactly and tests")
print("all 65,536 signed INT8 pairs.")
print("=" * 72)
