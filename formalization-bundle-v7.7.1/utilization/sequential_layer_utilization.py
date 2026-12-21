#!/usr/bin/env python3
"""
Sequential layer utilization analysis.

A critical architectural issue: DeepSeek-V3.1 has
61 sequential transformer layers. The 115 TMAC/s throughput is aggregate across
all layers. For single-user interactive inference, compute must be replicated
per layer, otherwise single-sequence decode runs at ~1.6 tok/s.

This script computes the two deployment modes:
  - Single-user interactive (requires compute replication)
  - Aggregate throughput (multi-user pipelined)

and shows the tile area, compute power, and static leakage for each.
"""

import sys as _sys, os as _os
_this = _os.path.dirname(_os.path.abspath(__file__))
_root = _os.path.abspath(_os.path.join(_this, '..'))
if _root not in _sys.path:
    _sys.path.insert(0, _root)
import constants as _C

import math

# ============================================================================
# WORKLOAD CONSTANTS
# ============================================================================

N_LAYERS = 61           # DeepSeek-V3.1 transformer layers
TMAC_AGGREGATE = 115e12 # 100 tok/s aggregate at 128K context
TOKENS_PER_SEC = 100    # Target throughput

# Per-token compute: 1.15 TMACs
# Per-layer per-token: 18.85 GMACs
MACS_PER_TOKEN = TMAC_AGGREGATE / TOKENS_PER_SEC
MACS_PER_LAYER_PER_TOKEN = MACS_PER_TOKEN / N_LAYERS

# ============================================================================
# DEPLOYMENT MODE A: AGGREGATE THROUGHPUT (multi-user pipeline)
# ============================================================================

print("=" * 72)
print("DEPLOYMENT MODE A: AGGREGATE THROUGHPUT (multi-user pipelined)")
print("=" * 72)

MAC_UNITS_AGG = 115_048   # Minimum for 115 TMAC/s at 1 GHz
MAC_UNITS_PER_LAYER_AGG = MAC_UNITS_AGG // N_LAYERS

layer_time_s = MACS_PER_LAYER_PER_TOKEN / (MAC_UNITS_PER_LAYER_AGG * 1e9)
sequential_time_s = N_LAYERS * layer_time_s
single_user_tps = 1.0 / sequential_time_s

print(f"""
  Total MAC units:              {MAC_UNITS_AGG:,}
  MAC units per layer:          {MAC_UNITS_PER_LAYER_AGG:,}
  MACs required per layer/token: {MACS_PER_LAYER_PER_TOKEN/1e9:.2f}G
  Time per layer (sequential):  {layer_time_s*1e3:.2f} ms
  Time per token:               {sequential_time_s*1e3:.0f} ms
  Single-user tok/sec:          {single_user_tps:.2f} tok/s

  Aggregate throughput requires N parallel user sequences, where N is such
  that aggregate TMAC/s = 115. Each user sees ~{single_user_tps:.1f} tok/s.

  Use case: batched inference service, API with many concurrent users.
  NOT suitable for: single-user chat, coding assistant, interactive agent.
""")

# ============================================================================
# DEPLOYMENT MODE B: SINGLE-USER INTERACTIVE (compute replication)
# ============================================================================

print("=" * 72)
print("DEPLOYMENT MODE B: SINGLE-USER INTERACTIVE (compute replication)")
print("=" * 72)

# For 100 tok/s single-user, each token must take 10 ms total.
# Across 61 sequential layers, each layer gets 10/61 = 164 microseconds.
# Each layer must complete 18.85 GMACs in that window.
TOKEN_TIME_S = 1.0 / TOKENS_PER_SEC  # 10 ms
LAYER_TIME_S_INT = TOKEN_TIME_S / N_LAYERS  # 164 us
MACS_PER_LAYER = MACS_PER_LAYER_PER_TOKEN  # 18.85 G per token
MAC_RATE_PER_LAYER = MACS_PER_LAYER / LAYER_TIME_S_INT  # MACs/sec required
MAC_UNITS_PER_LAYER_INT = math.ceil(MAC_RATE_PER_LAYER / 1e9)  # at 1 GHz/MAC
MAC_UNITS_INT_TOTAL = MAC_UNITS_PER_LAYER_INT * N_LAYERS

print(f"""
  Time budget per token:        {TOKEN_TIME_S*1e3:.0f} ms (for {TOKENS_PER_SEC} tok/s)
  Time budget per layer:        {LAYER_TIME_S_INT*1e6:.0f} us (for 61 sequential layers)
  MACs required per layer:      {MACS_PER_LAYER/1e9:.2f} G per token
  MAC rate per layer:           {MAC_RATE_PER_LAYER/1e12:.1f} TMAC/s per layer
  Required MAC units per layer: {MAC_UNITS_PER_LAYER_INT:,} (at 1 GHz each)
  Total MAC units (61 layers):  {MAC_UNITS_INT_TOTAL:,}
  Replication factor:           {MAC_UNITS_INT_TOTAL/MAC_UNITS_AGG:.1f}x aggregate case
""")

# ============================================================================
# AREA IMPACT
# ============================================================================

print("=" * 72)
print("AREA IMPACT")
print("=" * 72)

# INT8 canonical: 1,270 NAND-equiv (yosys oracle on hdl/wallace_mac.v) x 14
# primitives/NAND = 17,780 tiles. INT8 is the construction default; FP8 is a
# larger alternative at 28,224 tiles.
TILES_PER_MAC_INT8 = _C.INT8_MAC_TILES    # 17,780 (yosys oracle)
TILES_PER_MAC_FP8  = _C.FP8_MAC_TILES     # 28,224 (wide-product semantics)
TILES_PER_MAC_DEFAULT = TILES_PER_MAC_INT8   # construction default
TILES_PER_MAC_FP8_ALT = TILES_PER_MAC_FP8    # larger alternative

compute_tiles_agg_min = MAC_UNITS_AGG * TILES_PER_MAC_DEFAULT
compute_tiles_agg_real = MAC_UNITS_AGG * TILES_PER_MAC_FP8_ALT
compute_tiles_int_min = MAC_UNITS_INT_TOTAL * TILES_PER_MAC_DEFAULT
compute_tiles_int_real = MAC_UNITS_INT_TOTAL * TILES_PER_MAC_FP8_ALT

# Memory: NV adapter version = 14.138 T tiles (NV-adapter at 10 um^2/tile, 128K FP16 KV cache)
MEMORY_TILES_NV = 14.138e12
MEMORY_TILES_VOLATILE = 21.314e12

print(f"""
  MAC synthesis range:
    INT8 Wallace+CLA MAC (canonical): {TILES_PER_MAC_INT8:,} tiles/MAC
    FP8 wide-product MAC (alternative):    {TILES_PER_MAC_FP8:,} tiles/MAC

  MODE A (aggregate, 115,048 MAC units):
    Compute tiles: {compute_tiles_agg_min/1e9:.2f}B - {compute_tiles_agg_real/1e9:.2f}B
    Fraction of NV memory fabric:   {100*compute_tiles_agg_min/MEMORY_TILES_NV:.3f}% - {100*compute_tiles_agg_real/MEMORY_TILES_NV:.3f}%

  MODE B (single-user, {MAC_UNITS_INT_TOTAL:,} MAC units):
    Compute tiles: {compute_tiles_int_min/1e9:.1f}B - {compute_tiles_int_real/1e9:.1f}B
    Fraction of NV memory fabric:   {100*compute_tiles_int_min/MEMORY_TILES_NV:.3f}% - {100*compute_tiles_int_real/MEMORY_TILES_NV:.3f}%

  Single-user replication costs ~0.5-1% of chip area; area is not limiting.
""")

# ============================================================================
# POWER IMPACT
# ============================================================================

print("=" * 72)
print("POWER IMPACT")
print("=" * 72)

# Energy is per-primitive-call (three-floor sum: Landauer + shot noise + capacitive), not per transition.
# Paper Section 6 three-floor sum: Landauer + shot noise + capacitive = 6.6 aJ.
# This is the energy PER CALL of f_G, not per OFF/ON switching transition.
# Each tile in a MAC runs one call per MAC. So per-tile energy in compute
# power is the paper's 6.6 aJ (three-floor sum, Section 6).
E_PER_CALL_AJ = 6.6  # Paper's three-floor sum at paper's stated parameters
E_PER_CALL_J = E_PER_CALL_AJ * 1e-18

# Active compute power is the SAME in both modes because aggregate TMACs
# per second to satisfy the workload is identical
P_compute_min = TMAC_AGGREGATE * TILES_PER_MAC_DEFAULT * E_PER_CALL_J
P_compute_real = TMAC_AGGREGATE * TILES_PER_MAC_FP8_ALT * E_PER_CALL_J

print(f"""
  Active BARE compute power (no periphery, paper's 6.6 aJ per call):
    At {TILES_PER_MAC_DEFAULT:,} tiles/MAC: {P_compute_min:.2f} W
    At {TILES_PER_MAC_FP8_ALT:,} tiles/MAC: {P_compute_real:.2f} W

  With paper's 100x periphery derating (Section 8):
    At {TILES_PER_MAC_DEFAULT:,} tiles/MAC: {P_compute_min*100:.1f} W
    At {TILES_PER_MAC_FP8_ALT:,} tiles/MAC: {P_compute_real*100:.1f} W

  Static leakage from idle MAC units in Mode B:
    Each MAC is active ~1.6% of the time (duty cycle 1/N_LAYERS)
    (At INT8 MAC = {TILES_PER_MAC_INT8:,} tiles per MAC unit:)
    If per-tile leakage is 1 pW (optimistic graphene):
      Mode A idle leakage: {115048 * TILES_PER_MAC_DEFAULT * 1e-12:.2f} W
      Mode B idle leakage: {MAC_UNITS_INT_TOTAL * TILES_PER_MAC_DEFAULT * 1e-12:.2f} W
    If per-tile leakage is 10 pW (realistic unknown):
      Mode A idle leakage: {115048 * TILES_PER_MAC_DEFAULT * 10e-12:.1f} W
      Mode B idle leakage: {MAC_UNITS_INT_TOTAL * TILES_PER_MAC_DEFAULT * 10e-12:.1f} W
    If per-tile leakage is 100 pW (pessimistic):
      Mode A idle leakage: {115048 * TILES_PER_MAC_DEFAULT * 100e-12:.1f} W
      Mode B idle leakage: {MAC_UNITS_INT_TOTAL * TILES_PER_MAC_DEFAULT * 100e-12:.1f} W

  Mode B has 61x more MAC units; if per-tile static leakage is high,
  Mode B static power could dominate.
""")

# ============================================================================
# SOFTMAX BUDGET
# ============================================================================

print("=" * 72)
print("SOFTMAX ATTENTION-SCORE BUDGET")
print("=" * 72)

# At 128K context, 128 heads, 100 tok/s:
# One new decode token attends to L=128K prior positions, 128 heads, 61 layers.
# Scores per token = 128e3 x 128 x 61 ~ 1.0e9
# At 100 tok/s: 1.0e11 scores/sec
SCORES_PER_SEC = 102.34e9

print("  Interpretation 1: 'per score' means ONE operation (exp or multiply)")
for e_per_score_fj in [10, 100, 1000]:
    p_softmax = SCORES_PER_SEC * e_per_score_fj * 1e-15
    print(f"    Energy per score: {e_per_score_fj:4d} fJ -> softmax power: {p_softmax*1000:7.2f} mW")

print("\n  Interpretation 2: 'per score' means FULL accumulation (exp + sum + div + V weighting)")
print("  Assuming ~1000 ops per logical score:")
for e_per_score_pj in [10, 100, 1000]:
    p_softmax = SCORES_PER_SEC * e_per_score_pj * 1e-12
    print(f"    Energy per score: {e_per_score_pj:4d} pJ -> softmax power: {p_softmax:6.2f} W")

print("""
  External 10.23 W figure (at 100 fJ per score) assumes ~1000 ops per score;
  direct arithmetic under 1-op-per-score gives mW-scale. Softmax power ranges
  10 mW to 100 W depending on implementation; online softmax (fused with
  weighted accumulation) sits at the low end.
""")

# ============================================================================
# CHIP POWER SUMMARY
# ============================================================================

print("=" * 72)
print("CHIP POWER")
print("=" * 72)

# External reference scenarios for cross-checking.
scenarios = {
    "Low-leakage NV":        18.3,
    "Middle-leakage NV":     23.0,
    "High-leakage NV":       70.5,
    "Low-leakage volatile":  25.6,
    "Middle-leakage volatile": 95.8,
    "High-leakage volatile": 798.4,
}

print("\n  Conditional scenarios (one equivalent transition per tile per MAC):")
for name, power in scenarios.items():
    print(f"    {name:30s}: {power:7.1f} W")

print(f"""
  These EXCLUDE: readout circuit energy, softmax, RMSNorm, RoPE, SiLU,
  MoE routing, residual movement, prefill, fault correction.

  Under the joint feasibility envelope:
    0.11505 * E_MAC_fJ + 0.03328 * E_bit_fJ + P_other <= 88.72 W

  At 400 fJ/bit communication and 10 W P_other:
    Max complete MAC energy: 568.5 fJ
    At {TILES_PER_MAC_DEFAULT:,} tiles/MAC: average per-tile event budget = 46.2 aJ
    Paper's per-call energy: 6.6 aJ
    Headroom factor: 7.0x for ALL circuit losses beyond the paper's
    three floors. Paper's own Section 8 periphery derating is 100x,
    which exceeds this headroom. The envelope is tight.

  This headroom must cover: readout, restoration, fan-out, bias circuitry,
  clock distribution, static leakage.
""")

# ============================================================================
# DEPLOYMENT RECOMMENDATION
# ============================================================================

print("=" * 72)
print("DEPLOYMENT RECOMMENDATION")
print("=" * 72)

print(f"""
  For single-user interactive inference at 100 tok/s:
    - Replicate compute per layer (Mode B)
    - {MAC_UNITS_INT_TOTAL/1e6:.1f}M MAC units total, each active 1/61 of time
    - Area cost: 0.5-1% of chip (acceptable)
    - Static leakage: must verify per-tile standby current experimentally

  For batched multi-user service at 100 tok/s aggregate:
    - Use Mode A with 115,048 MAC units
    - Per-user latency: ~0.6 sec per token
    - Acceptable for non-interactive API use
    - Dramatically higher compute utilization (98%+ vs 1.6%)

  The report must declare which deployment mode its power numbers refer to.
  Both are legitimate; the use cases differ.
""")

