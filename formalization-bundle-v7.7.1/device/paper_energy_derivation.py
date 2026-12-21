#!/usr/bin/env python3
"""
Paper-aligned energy derivation.

Replaces the (1/2)|V_H - V_L|·|Q_H - Q_L| approach, which captures only the capacitive
floor computed at some physical voltage pair, with the paper's actual three-
floor derivation (Section 6 of graphene_mz_memcomputing_paper.pdf).

Per primitive call of f_G(V_x, V_y):
  1. Landauer:           k_B T ln(2) per bit, 5-bit precision
  2. Shot noise floor:   N >= 4^b electrons at eV_bias each
  3. Capacitive charge:  (1/2) C V^2 for gate swing

Three floors are INDEPENDENT physical lower bounds. They sum to the per-call
energy. f_G is the paper's Kwant-extracted signed observable 2T - 1 on
dimensionless V_x, V_y in [-1, +1], NOT a physical OFF/ON switching transition.
"""

import numpy as np
from scipy import constants as C

k_B = C.k
e = C.e
T_ROOM = 300.0

# ============================================================================
# FLOOR 1: LANDAUER
# ============================================================================

def landauer_floor_aJ(bits=5, T=T_ROOM):
    """k_B T ln(2) per irreversible bit at T, converted to aJ."""
    E_bit = k_B * T * np.log(2)
    return E_bit * bits * 1e18

# ============================================================================
# FLOOR 2: SHOT NOISE
# ============================================================================

def shot_noise_floor_aJ(bits=5, V_bias_mV=10):
    """
    Paper Section 6: for b-bit precision, need at least N = 4^b electrons
    per operation so that sqrt(N)/N ~ 2^-b. Each electron dissipates eV_bias
    at the drain-source bias.

    At V_bias = 10 mV, eV_bias = 10 meV = 1.6 zJ per electron.
    5 bits -> N = 1024 electrons -> 1.6 zJ x 1024 = 1.6 aJ.
    """
    N = 4**bits
    V_bias_J = V_bias_mV * 1e-3 * e  # eV -> J
    return N * V_bias_J * 1e18

# ============================================================================
# FLOOR 3: CAPACITIVE CHARGING
# ============================================================================

def capacitive_floor_aJ(C_fF=1.0, V_swing_mV=100):
    """
    Paper Section 6: (1/2) C V^2 per transition.
    Default 1 fF is paper's conservative back-gated graphene estimate.
    Zhao 2024 top-gate reduces by 1-2 orders of magnitude (0.01-0.1 fF).
    """
    C_F = C_fF * 1e-15
    V_V = V_swing_mV * 1e-3
    E = 0.5 * C_F * V_V**2
    return E * 1e18

# ============================================================================
# TOTAL PER PRIMITIVE CALL
# ============================================================================

def per_call_energy_aJ(bits=5, T=T_ROOM, V_bias_mV=10, C_fF=1.0, V_swing_mV=100):
    """Sum of three independent floors, as paper does."""
    e1 = landauer_floor_aJ(bits, T)
    e2 = shot_noise_floor_aJ(bits, V_bias_mV)
    e3 = capacitive_floor_aJ(C_fF, V_swing_mV)
    return e1 + e2 + e3, (e1, e2, e3)

# ============================================================================
# REPORT
# ============================================================================

if __name__ == "__main__":
    print("=" * 72)
    print("PAPER-ALIGNED THREE-FLOOR ENERGY")
    print("=" * 72)

    # f_G: paper's Kwant-extracted signed transmission observable, f_G = 2T - 1
    # on [-1, +1]. V_x, V_y are dimensionless rescaled gate parameters, NOT
    # physical voltages. Logic is produced by a trained Barron composition of
    # K copies of f_G: g(x,y) = sum_k c_k f_G(a_k x + b_k y + d_k, e_k x + f_k y + h_k) + bias.
    # Each term runs on one MZ tile. Energy per primitive call (one f_G
    # evaluation) is bounded below by three independent physical floors.

    print("-" * 72)
    print("At paper's stated parameters (5-bit precision, 300 K, 10 mV bias,")
    print("1 fF cap, 100 mV swing):")
    print("-" * 72)

    E_total, (e1, e2, e3) = per_call_energy_aJ()
    print(f"  Floor 1 (Landauer, 5 bits at 300 K):        {e1:7.4f} aJ")
    print(f"  Floor 2 (shot noise, 4^5 e- at 10 mV bias): {e2:7.4f} aJ")
    print(f"  Floor 3 (cap. charging, 1 fF x 100 mV):     {e3:7.4f} aJ")
    print(f"  ----------------------------------------------")
    print(f"  SUM per primitive call:                      {E_total:7.4f} aJ")
    print(f"  Paper's figure:                                 6.6    aJ")

    # Zhao 2024 top-gate geometry
    E_zhao_10x, _ = per_call_energy_aJ(C_fF=0.1)
    E_zhao_100x, _ = per_call_energy_aJ(C_fF=0.01)
    print(f"""
  WITH ZHAO 2024 TOP-GATE GEOMETRY (paper notes 10-100x smaller C):
  10x smaller C (0.1 fF):   {E_zhao_10x:.3f} aJ
  100x smaller C (0.01 fF): {E_zhao_100x:.3f} aJ
""")

    # NAND and MAC scaling
    try:
        import sys as _sys2, os as _os2
        _this2 = _os2.path.dirname(_os2.path.abspath(__file__))
        _root2 = _os2.path.abspath(_os2.path.join(_this2, '..'))
        if _root2 not in _sys2.path:
            _sys2.path.insert(0, _root2)
        import constants as _C2
    except Exception:
        _C2 = None
    MULTIPLIER_NANDS = 320                        # paper's 8x8 unsigned multiplier core only
    FULL_INT8_MAC_NANDS = _C2.INT8_MAC_NANDS if _C2 is not None else 1270   # yosys oracle on wallace_mac.v
    TILES_PER_NAND_ = _C2.TILES_PER_NAND if _C2 is not None else 14
    TMAC_ = _C2.TMAC if _C2 is not None else 115e12

    print("=" * 72)
    print("SCALING TO NAND AND MAC")
    print("=" * 72)
    print(f"""
  Per primitive call:                 {E_total:.2f} aJ
  Per NAND (14 tiles, paper):         {TILES_PER_NAND_*E_total:.1f} aJ
  8x8 multiplier core (paper, {MULTIPLIER_NANDS} NANDs): {MULTIPLIER_NANDS*TILES_PER_NAND_*E_total*1e-3:.2f} fJ
  (Paper's own figure for the 8x8 multiplier core: 29 fJ)
  Full INT8 MAC with accumulator (yosys oracle, {FULL_INT8_MAC_NANDS:,} NANDs):
                                      {FULL_INT8_MAC_NANDS*TILES_PER_NAND_*E_total*1e-3:.2f} fJ

  At {TMAC_/1e12:.0f} TMAC/s workload for DeepSeek-V3.1 at 100 tok/s:
    Bare compute (8x8 multiplier only): {TMAC_ * MULTIPLIER_NANDS * TILES_PER_NAND_ * E_total * 1e-18:.3f} W
    Bare compute (full INT8 MAC):       {TMAC_ * FULL_INT8_MAC_NANDS * TILES_PER_NAND_ * E_total * 1e-18:.3f} W
""")

    # Bias current energy inconsistency
    PERIPHERY_CONSERVATIVE = _C2.PERIPHERY_DERATE_CONSERVATIVE if _C2 is not None else 9.6
    print("=" * 72)
    print("BIAS CURRENT ENERGY INCONSISTENCY")
    print("=" * 72)
    print(f"""
  Shot-noise floor 1.64 aJ assumes minimum electron count (1024 = 4^5) at
  eV_bias = 10 meV each. A bias circuit at 10 mV across 10 kOhm:
    I = V/R = 1 uA   ->   E_bias_1ns = IVt = 10 aJ  (6x the floor, 6,242 e-)

  The 6.6 aJ figure is a theoretical floor. Real per-call energy under the
  stated bias values will sit at 10-30 aJ. The canonical periphery derating
  ({PERIPHERY_CONSERVATIVE}x conservative, from constants.py) absorbs this:
  {PERIPHERY_CONSERVATIVE}x * 6.6 aJ = {PERIPHERY_CONSERVATIVE*6.6:.1f} aJ per call, which
  covers a 10 aJ bias floor plus other periphery costs.
""")

    # Periphery derating envelope on the full INT8 MAC
    print("=" * 72)
    print("PERIPHERY DERATING (canonical envelope on full INT8 MAC)")
    print("=" * 72)
    bare = TMAC_ * FULL_INT8_MAC_NANDS * TILES_PER_NAND_ * E_total * 1e-18
    AGGRESSIVE = _C2.PERIPHERY_DERATE_AGGRESSIVE if _C2 is not None else 6.1
    OPTIMISTIC = _C2.PERIPHERY_DERATE_OPTIMISTIC if _C2 is not None else 6.5
    PESSIMISTIC = _C2.PERIPHERY_DERATE_PESSIMISTIC if _C2 is not None else 35.5
    print(f"\n  Compute power range at {TMAC_/1e12:.0f} TMAC/s:")
    print(f"    Bare (no periphery):                       {bare:7.2f} W")
    print(f"    Aggressive  ({AGGRESSIVE}x):                       {bare*AGGRESSIVE:7.2f} W")
    print(f"    Optimistic  ({OPTIMISTIC}x):                       {bare*OPTIMISTIC:7.2f} W")
    print(f"    Conservative ({PERIPHERY_CONSERVATIVE}x, default):              {bare*PERIPHERY_CONSERVATIVE:7.2f} W")
    print(f"    Pessimistic  ({PESSIMISTIC}x):                      {bare*PESSIMISTIC:7.2f} W")

    # Deployment envelopes from paper's own table
    print("\n" + "=" * 72)
    print("PAPER'S DEPLOYMENT ENVELOPES (page 8)")
    print("=" * 72)
    envelopes = [
        ("Wearable always-on",   1_000,   1e3, 6.6e-12),
        ("Edge-ML array",       10_000,   1e5, 6.6e-9),
        ("On-chip simulator", 1_000_000,  1e6, 6.6e-6),
    ]
    for name, N, f, P in envelopes:
        P_check = N * f * E_total * 1e-18
        print(f"  {name}: {N:>9,} tiles @ {f:.0e} Hz -> {P*1e6:.3f} µW (paper) / {P_check*1e6:.3f} µW (ours)")

    print("\n" + "=" * 72)
    print("ENERGY-PER-OPERATION DEFINITION")
    print("=" * 72)
    print(f"""
  The 6.6 aJ figure is energy per PRIMITIVE CALL of f_G(V_x, V_y), computed
  as the three-floor sum (Landauer + shot noise + capacitive). Logic emerges
  from trained K-term Barron composition with Schmitt restoration; a simple
  OFF/ON switching test does not apply.

  Compute power estimate at {TMAC_/1e12:.0f} TMAC/s spans {bare*AGGRESSIVE:.0f}-{bare*PESSIMISTIC:.0f} W
  across the canonical derating envelope. See device/periphery_circuit_design.py
  for the component-level derivation.
""")

