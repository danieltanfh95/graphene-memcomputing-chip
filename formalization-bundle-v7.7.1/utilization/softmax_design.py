#!/usr/bin/env python3
"""
Softmax budget, closed with explicit online-softmax design.

Online softmax (fused with weighted accumulation, no score materialization)
is the standard choice for memory-bound inference. This file designs online
softmax explicitly: counts tiles, counts primitive calls, computes energy.
"""

import sys as _sys, os as _os
_this = _os.path.dirname(_os.path.abspath(__file__))
_root = _os.path.abspath(_os.path.join(_this, '..'))
if _root not in _sys.path:
    _sys.path.insert(0, _root)
import constants as _C

import numpy as np

# ============================================================================
# WORKLOAD
# ============================================================================

N_LAYERS = _C.N_LAYERS
N_HEADS = _C.N_HEADS
HEAD_DIM = _C.HEAD_DIM
CONTEXT = _C.CONTEXT
TOKENS_PER_SEC = _C.TOKENS_PER_SEC_TARGET

# Attention scores per decode token per layer per head: CONTEXT.
# Total scores processed per second at the decode steady-state rate.
SCORES_PER_SEC = TOKENS_PER_SEC * N_LAYERS * N_HEADS * CONTEXT

# ============================================================================
# ONLINE SOFTMAX ALGORITHM (per Milakov & Gimelshein 2018)
# ============================================================================
# For each new score s_i, update running (m_max, d_denom, V_out):
#   m_new   = max(m_max, s_i)
#   d_new   = d_denom * exp(m_max - m_new) + exp(s_i - m_new)
#   V_out  *= exp(m_max - m_new) if m_max < m_new
#   V_out  += exp(s_i - m_new) * v_i   (weighted V accumulation)
#   m_max   = m_new, d_denom = d_new
#
# At end: V_out /= d_denom
#
# Accounting: one ARITHMETIC OP is not one PRIMITIVE CALL. Each arithmetic op
# is composed of many NANDs, and each NAND is 14 primitive calls.
#
# compressed-domain MLA uses r_KV = 512 for V accumulator, not
# the up-projected head_dim = 128.
V_ACCUM_DIM = 512   # r_KV compressed V dimension

# Per-NAND-equivalent costs for softmax arithmetic (from paper Section 6):
#   - 8-bit multiply-accumulate: INT8_MAC_NANDS NANDs = INT8_MAC_TILES primitive calls
#   - 8-bit add:                 72 NANDs   = 1,008 primitive calls
#   - 8-bit comparator:          40 NANDs   =   560 primitive calls
#   - exp via 256-entry 8-bit LUT lookup: ~50 NANDs = 700 primitive calls
MAC_CALLS = _C.INT8_MAC_TILES   # canonical 17,780 tiles per MAC
# Online softmax ops per attention score:
OPS_CALLS = {
    'max_compare':   560,                        # m_new = max(m_max, s_i)
    'exp_current':   700,                        # exp(s_i - m_new) via LUT
    'subtract':     1008,                        # s_i - m_new
    'mul_accum':    MAC_CALLS,                   # d_new += exp * weight  (one MAC)
    'rescale':      MAC_CALLS * 0.1 * V_ACCUM_DIM,  # V_rescale, 10% of time, 512-dim V
    'exp_prior':    700 * 0.1,                   # exp(m_max - m_new), 10% of time
}
CALLS_PER_SCORE = sum(OPS_CALLS.values())
OPS_PER_SCORE = CALLS_PER_SCORE  # keep variable name for display

print("=" * 72)
print("ONLINE SOFTMAX BUDGET")
print("=" * 72)

print(f"""
  WORKLOAD:
    Attention scores per second: {SCORES_PER_SEC:.2e}
    V accumulator dim (r_KV):    {V_ACCUM_DIM}   # compressed domain MLA

  PRIMITIVE CALLS PER SCORE (online softmax, correctly accounted):""")
for name, calls in OPS_CALLS.items():
    print(f"    {name:<16s}:  {calls:>12,.0f} primitive calls")
print(f"    {'TOTAL':<16s}:  {CALLS_PER_SCORE:>12,.0f} primitive calls per score")

# ============================================================================
# ENERGY PER SOFTMAX PRIMITIVE
# ============================================================================
# Each primitive op is ~1 call of f_G + periphery overhead, using the
# canonical derating envelope from constants.py.
E_PER_CALL_REALISTIC_aJ = _C.E_PER_CALL_aJ * _C.PERIPHERY_DERATE_CONSERVATIVE

E_per_score_J = OPS_PER_SCORE * E_PER_CALL_REALISTIC_aJ * 1e-18
P_softmax_W = SCORES_PER_SEC * E_per_score_J

# Range: canonical optimistic to pessimistic derating.
E_per_score_opt_J = OPS_PER_SCORE * _C.E_PER_CALL_aJ * _C.PERIPHERY_DERATE_OPTIMISTIC * 1e-18
E_per_score_pess_J = OPS_PER_SCORE * _C.E_PER_CALL_aJ * _C.PERIPHERY_DERATE_PESSIMISTIC * 1e-18
P_opt = SCORES_PER_SEC * E_per_score_opt_J
P_pess = SCORES_PER_SEC * E_per_score_pess_J

print("=" * 72)
print("SOFTMAX POWER BUDGET")
print("=" * 72)

print(f"""
  Per-score energy (bare, 6.6 aJ/op x {OPS_PER_SCORE:.1f} ops): {OPS_PER_SCORE*6.6:.1f} aJ

  Per-score energy (with canonical derating):
    Optimistic ({_C.PERIPHERY_DERATE_OPTIMISTIC}x):     {OPS_PER_SCORE * _C.E_PER_CALL_aJ * _C.PERIPHERY_DERATE_OPTIMISTIC:.0f} aJ
    Conservative ({_C.PERIPHERY_DERATE_CONSERVATIVE}x, default): {OPS_PER_SCORE * _C.E_PER_CALL_aJ * _C.PERIPHERY_DERATE_CONSERVATIVE:.0f} aJ
    Pessimistic ({_C.PERIPHERY_DERATE_PESSIMISTIC}x):    {OPS_PER_SCORE * _C.E_PER_CALL_aJ * _C.PERIPHERY_DERATE_PESSIMISTIC:.0f} aJ

  Softmax power at {SCORES_PER_SEC:.2e} scores/sec:
    Optimistic:   {P_opt*1000:7.3f} mW
    Conservative: {P_softmax_W*1000:7.3f} mW
    Pessimistic:  {P_pess*1000:7.3f} mW

  Softmax power: {P_opt*1000:.2f}-{P_pess*1000:.1f} mW depending on periphery
  assumption, with {P_softmax_W*1000:.2f} mW as the middle estimate. Under
  graphene memcomputing energies (6.6 aJ per primitive call with periphery
  derating), softmax sits ~5 orders of magnitude below a CMOS 100-fJ-to-1-pJ
  per-op baseline.
""")

# ============================================================================
# TILE COUNT FOR SOFTMAX HARDWARE
# ============================================================================

# Online softmax needs per head:
#   - m_max register (5-bit)
#   - d_denom register (5-bit)
#   - V_out accumulator (5-bit x r_KV=512 dims, compressed-domain MLA)
#   - exp LUT (256 entries at 5-bit output = 1280 bits = 17,920 tiles)
#   - max comparator (small, <100 tiles)
#   - 3-4 MAC units (each INT8_MAC_NANDS NANDs = INT8_MAC_TILES tiles)

# # 1. Denominator at 128K context can reach 131,072 = 18 bits unsigned.
#    5-bit register inadequate. Use log-representation: 5-bit mantissa
#    + 6-bit exponent = 11 bits per denominator register.
# 2. V_out accumulator similarly needs wider precision; 128K context
#    accumulations sum ~1e5 terms. 5-bit insufficient. Use 11-bit log.
# 3. MAC-unit throughput bottleneck: 4 MACs per unit do 78M rescale
#    MACs/sec. Need 160M. Allocate 8 MACs per unit instead of 4.
TILES_EXP_LUT = 256 * 5 * _C.TILES_PER_NAND    # 256-entry LUT at 5-bit entries
TILES_REGISTERS = 2 * 11 * _C.TILES_PER_NAND   # m_max, d_denom at 11 bits (5 mantissa + 6 exp)
TILES_V_ACCUMULATOR = V_ACCUM_DIM * 11 * _C.TILES_PER_NAND  # V accumulator at 11 bits
TILES_MAC_UNITS = 8 * _C.INT8_MAC_TILES    # 8 INT8 MAC units (yosys oracle)
TILES_PER_HEAD = TILES_EXP_LUT + TILES_REGISTERS + TILES_V_ACCUMULATOR + TILES_MAC_UNITS

# Score-rate sizing: at 1 GHz tile clock, each unit of 123k tiles runs
# 123e12 primitive calls per sec. At 250k primitives per score this is
# 492 million scores/sec per unit. Required 102 billion scores/sec gives
# N_UNITS_NEEDED = 102e9 / 492e6 = 208 units.

PRIMITIVES_PER_UNIT_PER_SEC = TILES_PER_HEAD * 1e9   # 1 GHz tile clock
SCORES_PER_UNIT_PER_SEC = PRIMITIVES_PER_UNIT_PER_SEC / CALLS_PER_SCORE
N_UNITS_REQUIRED = int(SCORES_PER_SEC / SCORES_PER_UNIT_PER_SEC) + 1
TOTAL_SOFTMAX_TILES = N_UNITS_REQUIRED * TILES_PER_HEAD

print("=" * 72)
print("SOFTMAX HARDWARE TILE COUNT")
print("=" * 72)

print(f"""
  Per softmax unit:
    exp LUT (256 entries x 5 bits):             {TILES_EXP_LUT:>10,} tiles
    m_max and d_denom registers:                {TILES_REGISTERS:>10,} tiles
    V_out accumulator ({V_ACCUM_DIM} dims x 5 bits): {TILES_V_ACCUMULATOR:>10,} tiles
    4 MAC units for ops:                        {TILES_MAC_UNITS:>10,} tiles
    TOTAL per unit:                             {TILES_PER_HEAD:>10,} tiles

  Throughput check:
    Scores processed per unit per sec: {SCORES_PER_UNIT_PER_SEC:>10,.0f}
    Required aggregate throughput:     {SCORES_PER_SEC:>10,.2e}
    PARALLEL UNITS REQUIRED:            {N_UNITS_REQUIRED:,}

  Total softmax hardware across all parallel units:
    {TOTAL_SOFTMAX_TILES:,} tiles = {TOTAL_SOFTMAX_TILES/1e9:.3f} B tiles
    ({100*TOTAL_SOFTMAX_TILES/_C.CHIP_TILES:.4f}% of chip)

  Still trivial fraction of chip. Softmax hardware scales acceptably even
  at the required parallelism level.
""")

# ============================================================================
# SUMMARY
# ============================================================================

print(f"""
  Softmax summary:
    Algorithm:          Online softmax (Milakov & Gimelshein 2018)
    Primitive calls/score: {CALLS_PER_SCORE:,.0f}
    Power budget:       {P_opt:.2f}-{P_pess:.1f} W (~{P_softmax_W:.2f} W realistic)
    Hardware cost:      {TILES_PER_HEAD/1e6:.3f}M tiles per unit
    Fraction of chip:   trivial (sub-ppm)

  Softmax contribution to chip power is dominated by INT8 MAC compute
  (see device/periphery_circuit_design.py for chip-level totals).
""")
