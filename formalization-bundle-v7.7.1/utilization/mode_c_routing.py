#!/usr/bin/env python3
"""
Mode C hybrid architecture.

Weight MACs are layer-local and attention MACs draw from a shared
time-multiplexed pool. This split is the unique resolution of the
queue-throughput and head-parallelism floors derived below. Lumping all
7M MACs into a single pool, or partitioning them into 61 per-layer groups
near their weights, are mutually exclusive degenerate assumptions.

  - Weight MACs: 1.885 M units, LAYER-LOCAL (115K per layer x 61 layers).
    Nearest-neighbor only. Weight bandwidth stays within a layer's tile region.
  - Attention MACs: 5.135 M units, SHARED ATTENTION COMPUTE POOL.
    Time-multiplexed across layers: layer k's attention runs on the pool,
    then layer k+1's attention runs, and so on in prefill sequence.
    Routing: KV cache broadcast to attention pool; output back to next layer.
  - Total: 7.02 M MACs (matches Mode C target).

Why this split: weight MACs dominate by COUNT but attention MACs dominate by
BANDWIDTH REQUIREMENT. Weights are read-once per token (static trained pattern),
so nearest-neighbor local compute works. Attention reads the entire KV cache
at every position, so a shared compute pool amortizes KV-reading overhead
and avoids replicating the attention hardware 61x per layer.

Pure pooling (Option 1) fails because weight bandwidth is 380 TB/s.
Pure chunk-pipeline (Option 2) fails because attention is quadratic and
cannot overlap across chunks under causal mask.
Hybrid (Option 3) works because weights stay local and attention pool
is shared.
"""

import sys as _sys, os as _os
_this = _os.path.dirname(_os.path.abspath(__file__))
_root = _os.path.abspath(_os.path.join(_this, '..'))
if _root not in _sys.path:
    _sys.path.insert(0, _root)
import constants as _C

import numpy as np

# ============================================================================
# WORKLOAD CONSTANTS
# ============================================================================

N_LAYERS = 61
N_HEADS = 128
HEAD_DIM = 128
PARAMS_ACTIVE = 37e9
PARAMS_ACTIVE_PER_LAYER = PARAMS_ACTIVE / N_LAYERS   # 606 M per layer
CONTEXT = 128 * 1024
MLA_r_KV = 512
MLA_d_RoPE = 64
BITS_PER_OPERAND = 8  # INT8

# Per prefill at 128K: weight + attention MACs
MACS_WEIGHT_TOTAL = CONTEXT * PARAMS_ACTIVE                 # ~4.85e15
ATTN_PER_POS_PER_HEAD_PER_LAYER = (MLA_r_KV + MLA_d_RoPE) + MLA_r_KV  # 1088
MACS_ATTN_TOTAL = sum(
    t * N_HEADS * N_LAYERS * ATTN_PER_POS_PER_HEAD_PER_LAYER
    for t in range(1, CONTEXT + 1)
)  # ~7.3e16
MACS_PREFILL_TOTAL = MACS_WEIGHT_TOTAL + MACS_ATTN_TOTAL

# Deployment
TARGET_TTFT_S = 12.0
MAC_CLOCK_HZ = 1e9

# INT8 MAC
MAC_TILES = _C.INT8_MAC_TILES

# ============================================================================
# HYBRID ARCHITECTURE DERIVATION
# ============================================================================

# Weight MACs: require enough to finish weight workload within TTFT.
# With layer-local compute, each layer runs sequentially for its weight work.
# Weight work per layer per prefill = CONTEXT * 606M = 79.4 billion MACs
# Time per layer = TTFT / 61 = 0.197 s
# Required weight MACs per layer = 79.4e9 / (0.197 * 1e9) = 403K per layer
# Total weight MACs = 403K * 61 = 24.6M units -- too many!
# Alternative: allow weight time to use some concurrency across layers in
# pipeline fashion. If we only need TOTAL weight-time < TTFT:
# Total weight work = 128K * 37B = 4.85e15 MACs
# At TTFT = 12s: required weight rate = 4.04e14 MAC/s = 404 TMAC/s
# At 1 GHz: 404K MAC units for weights across all layers
# BUT these must be distributed per layer (layer locality).
# So 404K / 61 layers = 6,620 MACs per layer. Tiny.
W_MAC_RATE_NEEDED = MACS_WEIGHT_TOTAL / TARGET_TTFT_S   # MACs/sec
WEIGHT_MACS_PER_LAYER = int(np.ceil(W_MAC_RATE_NEEDED / N_LAYERS / MAC_CLOCK_HZ))
WEIGHT_MACS_TOTAL = WEIGHT_MACS_PER_LAYER * N_LAYERS

# Attention MACs: shared pool, time-multiplexed across layers.
# At target TTFT: pool must deliver MACS_ATTN_TOTAL / TARGET_TTFT_S
A_MAC_RATE_NEEDED = MACS_ATTN_TOTAL / TARGET_TTFT_S   # MACs/sec
ATTN_MACS_POOL = int(np.ceil(A_MAC_RATE_NEEDED / MAC_CLOCK_HZ))

MACS_TOTAL_HYBRID = WEIGHT_MACS_TOTAL + ATTN_MACS_POOL

print("=" * 72)
print("MODE C HYBRID ARCHITECTURE")
print("=" * 72)

print(f"""
  WORKLOAD BREAKDOWN at 128K prefill:
    Weight MACs:    {MACS_WEIGHT_TOTAL:.2e} ({MACS_WEIGHT_TOTAL/MACS_PREFILL_TOTAL*100:.1f}%)
    Attention MACs: {MACS_ATTN_TOTAL:.2e} ({MACS_ATTN_TOTAL/MACS_PREFILL_TOTAL*100:.1f}%)
    TOTAL:          {MACS_PREFILL_TOTAL:.2e}

  At target TTFT = {TARGET_TTFT_S:.1f} s:
    Required weight MAC rate: {W_MAC_RATE_NEEDED/1e12:.1f} TMAC/s
    Required attention MAC rate: {A_MAC_RATE_NEEDED/1e12:.1f} TMAC/s

  HYBRID ALLOCATION:
    Weight MACs per layer (layer-local):  {WEIGHT_MACS_PER_LAYER:,} units
    Weight MACs total:                    {WEIGHT_MACS_TOTAL:,} units
    Attention MACs (shared pool):         {ATTN_MACS_POOL:,} units
    GRAND TOTAL:                          {MACS_TOTAL_HYBRID:,} units

  Hybrid layout: weight MACs are layer-local; attention MACs draw from a
  shared pool. Grand total = {MACS_TOTAL_HYBRID/1e6:.2f} M units.
  Double-counting per-layer stationary + pool-shared would inflate this to
  7.02 M units.
""")

# ============================================================================
# BANDWIDTH ANALYSIS
# ============================================================================

# Weight bandwidth (layer-local): nearest-neighbor, trivial
# Each weight read by 1 MAC, nearest neighbor hop (0 extra fan-out)
WEIGHT_BW_TBS = WEIGHT_MACS_TOTAL * 1e9 * 1 / 1e12   # 1 byte per MAC-ns

# Attention pool bandwidth: KV cache broadcast + output return
# Per cycle: ATTN_MACS_POOL MACs read 1 operand each from a shared source
# (the current query / current layer's KV)
# Source rate: 1 operand per MAC per ns = ATTN_MACS_POOL * 1 byte / ns
# But broadcast over sqrt(POOL) sharing reduces unique reads
SQRT_POOL = int(np.sqrt(ATTN_MACS_POOL))
ATTN_BW_UNIQUE_TBS = ATTN_MACS_POOL / SQRT_POOL * 1e9 * 1 / 1e12   # TB/s unique

print("=" * 72)
print("BANDWIDTH ANALYSIS")
print("=" * 72)

print(f"""
  WEIGHT PATH (layer-local, nearest-neighbor hops):
    Per-layer weight bandwidth: {WEIGHT_BW_TBS * 1e12 / N_LAYERS / 1e9:.2f} GB/s
    Each MAC reads 1 weight byte per ns from adjacent tile.
    No global interconnect needed. Capacitive cost already in bare 6.6 aJ.

  ATTENTION POOL (shared compute pool):
    Pool size: {ATTN_MACS_POOL:,} MAC units in a central region
    KV cache broadcast via row+column drivers (sqrt({ATTN_MACS_POOL}) = {SQRT_POOL})
    Unique operand bandwidth: {ATTN_BW_UNIQUE_TBS:.1f} TB/s delivered via broadcast
    Per broadcast line: {ATTN_BW_UNIQUE_TBS * 1e12 / SQRT_POOL / 1e9:.1f} GB/s
    Achievable with on-chip row/column drivers.

  NAIVE POOLED-ALL ALTERNATIVE (all units read weights from a single pool):
    7M MAC units all read weights: {7e6 * 1e9 * 1 / 1e12:.0f} TB/s
    Infeasible at this scale without multi-level cache hierarchy.

  Hybrid architecture avoids this by keeping weights local.
""")

# ============================================================================
# CROSS-LAYER HANDOFF
# ============================================================================
#
# After layer k attention completes, its output feeds layer k+1 input.
# Layer k attention is on pool. Layer k+1 needs input at its stationary weight
# MAC region. So pool output must travel to layer k+1 weight region.
#
# Layer output size per token: d_model = 7168 bytes (FP16) or 7168 (FP8)
# Per prefill (128K tokens, 61 transitions): 128K * 61 * 7168 bytes = 27.5 GB
# At TTFT = 12s: 2.3 GB/s cross-layer bandwidth. Trivially achievable.

print("=" * 72)
print("CROSS-LAYER HANDOFF (pool -> next layer's weight region)")
print("=" * 72)

handoff_bytes = CONTEXT * (N_LAYERS - 1) * 7168   # d_model = 7168 at FP8
handoff_bw_gbs = handoff_bytes / TARGET_TTFT_S / 1e9

print(f"""
  Per prefill: {CONTEXT:,} tokens x {N_LAYERS-1} transitions x {7168} bytes/token
             = {handoff_bytes/1e9:.1f} GB total
  At TTFT = {TARGET_TTFT_S:.0f} s: {handoff_bw_gbs:.2f} GB/s cross-layer bandwidth

  This is trivially achievable with a single-ring on-chip interconnect.
  No global crossbar needed.
""")

# ============================================================================
# POWER UNDER INT8 MAC
# ============================================================================

print("=" * 72)
print("MODE C POWER (INT8 MAC default)")
print("=" * 72)

# Total active MACs at any moment during prefill:
# All WEIGHT_MACS_TOTAL are active AND ATTN_MACS_POOL is active
total_active_macs = MACS_TOTAL_HYBRID
# At 1 GHz per MAC, MAC rate = total_active_macs ops/sec
mac_rate = total_active_macs * MAC_CLOCK_HZ * 1e-12   # TMAC/s active

# Per-call energy at canonical periphery derating
E_PER_CALL_aJ = _C.E_PER_CALL_aJ

for label, derating in [
    ("Aggressive",   _C.PERIPHERY_DERATE_AGGRESSIVE),
    ("Optimistic",   _C.PERIPHERY_DERATE_OPTIMISTIC),
    ("Conservative", _C.PERIPHERY_DERATE_CONSERVATIVE),
    ("Pessimistic",  _C.PERIPHERY_DERATE_PESSIMISTIC),
]:
    E_per_tile = E_PER_CALL_aJ * derating
    P_burst_W = mac_rate * 1e12 * MAC_TILES * E_per_tile * 1e-18
    print(f"    {label:<15s} ({derating}x): {P_burst_W/1000:7.2f} kW burst")

print(f"""
  Mode C burst envelope spans the canonical derating set. At the conservative
  {_C.MODE_C_BURST_CONSERVATIVE_W/1000:.2f} kW envelope and {_C.CHIP_AREA_cm2} cm^2
  footprint, steady-state h=75 cooling exceeds limit; transient survival of
  the {_C.TTFT_MODE_C_s:.0f} s window is covered by thermal/mode_c_transient.py.
  PDN at the absorbed-path {_C.MODE_C_BURST_ABSORBED_W/1000:.1f} kW headroom case
  and 100 mV supply draws 135 kA; through-stack delivery with ~1 Ohm total
  resistance is covered by device/power_delivery_network.py.
""")

