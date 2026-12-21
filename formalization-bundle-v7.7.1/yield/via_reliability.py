#!/usr/bin/env python3
"""
Via reliability at 1000-layer stack.

Industrial 3D NAND sees ~0.1% via failure rate per layer; at 1000 layers,
this is a first-order concern. Via redundancy is NECESSARY, straightforward
engineering.
"""

import sys as _sys, os as _os
_this = _os.path.dirname(_os.path.abspath(__file__))
_root = _os.path.abspath(_os.path.join(_this, '..'))
if _root not in _sys.path:
    _sys.path.insert(0, _root)
import constants as _C

import numpy as np
from scipy.stats import binom

# ============================================================================
# CONSTANTS
# ============================================================================

N_STACK_LAYERS = _C.N_FUNCTIONAL_LAYERS   # 1000 (3D stack, not model blocks)
VIA_FAILURE_RATE_PER_LAYER = 1e-3   # 0.1% industrial 3D NAND
# Each interconnect in the stack passes through N_STACK_LAYERS layer interfaces
# and potentially has vias at every boundary

# Per interconnect: probability it survives all 1000 layer transitions
P_SURVIVES_SINGLE_PATH = (1 - VIA_FAILURE_RATE_PER_LAYER) ** N_STACK_LAYERS

print("=" * 72)
print("VIA RELIABILITY AT 1000-LAYER STACK")
print("=" * 72)

print(f"""
  INDUSTRIAL BASELINE: 3D NAND via failure rate ~{VIA_FAILURE_RATE_PER_LAYER*100:.1f}% per layer.

  SINGLE-PATH PROBABILITY of 1000-layer interconnect:
    P(survives) = (1 - {VIA_FAILURE_RATE_PER_LAYER:.0e})^{N_STACK_LAYERS} = {P_SURVIVES_SINGLE_PATH:.3f}
    Expected failure rate per interconnect: {(1-P_SURVIVES_SINGLE_PATH)*100:.1f}%

  This is INFEASIBLE without redundancy.
  A chip with billions of interconnects would have billions of failures.
""")

# ============================================================================
# VIA REDUNDANCY
# ============================================================================

print("=" * 72)
print("REDUNDANT VIA ANALYSIS")
print("=" * 72)

# N_REDUNDANT vias in parallel per logical interconnect
# P(all N vias fail at any one layer) = p^N
# P(at least one via survives at every layer) = (1 - p^N)^N_STACK_LAYERS

print(f"\n  {'Redundancy':<12} {'P(any layer failure)':<22} {'P(interconnect works)':<22}")
print("  " + "-" * 60)

for N_REDUNDANT in [1, 2, 3, 5, 10]:
    p_layer_fails = VIA_FAILURE_RATE_PER_LAYER ** N_REDUNDANT
    p_interconnect_works = (1 - p_layer_fails) ** N_STACK_LAYERS
    print(f"  {N_REDUNDANT:<12d} {p_layer_fails:<22.2e} {p_interconnect_works*100:<22.6f}%")

print(f"""

  VERDICT: 3-way via redundancy sufficient for 1000-layer stack.
  P(works) = {(1 - VIA_FAILURE_RATE_PER_LAYER**3)**N_STACK_LAYERS * 100:.4f}% per interconnect.

  Area cost: 3x via area per interconnect.
  Via footprint at 1 um^2 per via: 3 um^2 instead of 1 um^2.

  AT CHIP SCALE:
    Total interconnects: ~10 billion
    P(single-interconnect fail at 3-way): {(1 - (1 - VIA_FAILURE_RATE_PER_LAYER**3)**N_STACK_LAYERS):.2e}
    Expected failed interconnects: ~{int(1e10 * (1 - (1 - VIA_FAILURE_RATE_PER_LAYER**3)**N_STACK_LAYERS)):,}
    Memory ECC and routing repair handle this residual.

  IMPORTANT TOPOLOGY QUALIFICATION:
    This calculation assumes redundancy is RESTORED at every layer interface
    (surviving via can reconnect to a different surviving via next layer).
    If three vias form THREE SEPARATE 1000-layer paths with no intermediate
    reconnection, P(all three fail) = (1 - 0.999^1000)^3 = 25.3% per
    interconnect. Intermediate reconnection is essential.
""")

# ============================================================================
# COST OF REDUNDANCY
# ============================================================================

print("=" * 72)
print("AREA COST OF VIA REDUNDANCY")
print("=" * 72)

# Typical chip routing: ~20% of area is for interconnect
BASE_VIA_AREA_FRACTION = 0.20
N_REDUNDANT_ADOPTED = 3
REDUNDANT_VIA_AREA_FRACTION = BASE_VIA_AREA_FRACTION * N_REDUNDANT_ADOPTED

print(f"""
  Base via/routing fraction of chip: {BASE_VIA_AREA_FRACTION*100:.0f}%
  With {N_REDUNDANT_ADOPTED}x via redundancy: {REDUNDANT_VIA_AREA_FRACTION*100:.0f}%
  Extra chip area needed: {(N_REDUNDANT_ADOPTED - 1) * BASE_VIA_AREA_FRACTION * 100:.0f}% of chip

  This is additive to the existing 15% routing allowance in the memory
  geometry. Updated routing + via budget: ~55% of chip for interconnect
  and vias, 45% for compute + memory tiles.

  Chip area for same functional capacity grows by ~40%:
    NV adapter, 1 sequence, 10 um^2/tile:  38.4 x 38.4 cm
    With 3x via redundancy: ~45 x 45 cm

  Alternative: tighter via pitch to fit more redundant vias per area.
  Industrial 3D NAND targets 1-2 um via pitch, achievable for graphene stack.
""")

# ============================================================================
# SUMMARY
# ============================================================================

print("=" * 72)
print("SUMMARY")
print("=" * 72)

print(f"""
  VIA RELIABILITY at 1000-layer stack:
    Without redundancy: {(1-P_SURVIVES_SINGLE_PATH)*100:.0f}% interconnect failure (infeasible)
    With 3x redundancy: {(1-(1-VIA_FAILURE_RATE_PER_LAYER**3)**N_STACK_LAYERS)*100:.4f}% failure (manageable)

  AREA COST: +40% chip area for via redundancy
  INDUSTRY PRECEDENT: 3D NAND uses via redundancy at similar scales
  COMBINED WITH MEMORY ECC (yield/full_chip_yield.py): overall chip yield remains near 100%

  Note: this is engineering extrapolation from 3D NAND. Graphene-specific
  via metallurgy (W plug through hBN dielectric) may have different failure
  mode statistics. First-gen prototype should measure actual via failure rate.
""")

