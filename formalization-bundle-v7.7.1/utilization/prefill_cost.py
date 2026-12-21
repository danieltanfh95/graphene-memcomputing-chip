#!/usr/bin/env python3
"""
Prefill cost analysis.

Quantifies prefill latency, energy, and the impact on user-facing
time-to-first-token (TTFT) for a 128K context, a separate workload
from the decode budget.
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

N_LAYERS = 61
N_HEADS = 128
HEAD_DIM = 128
PARAMS_ACTIVE = 37e9      # active params per forward pass (MoE)
MLA_r_KV = 512
MLA_d_RoPE = 64
CONTEXT = 128 * 1024

# ============================================================================
# PREFILL COMPUTE
# ============================================================================
# For a prompt of length L tokens:
#   - Weight MACs per token: 37B (active params times 2 for mul-add in MAC)
#   - Attention MACs per token: scales with token's position (causal mask)
#     Average per token across prefill = (L+1)/2 for causal attention
#   - MLA compressed: (576 + 512) ops per cached pos per head per layer

def prefill_macs(L):
    """
    Total MACs required to prefill L tokens. Uses MAC count, not FLOP count.
    Attention in COMPRESSED DOMAIN (matrix absorption):
      - Score: Q_abs . c_kv, cost = r_KV + d_RoPE = 576 MACs per pos per head
      - V weighted sum: attn . c_kv (compressed), cost = r_KV = 512 MACs per pos per head
      - Up-projection done ONCE per output, not per cached position
    Per position per head per layer: (r_KV + d_RoPE) + r_KV = 576 + 512 = 1088 MACs
    """
    # Weights: one MAC per active parameter per token (NOT 2x)
    E_weights = L * PARAMS_ACTIVE
    # Attention: compressed-domain MLA with matrix absorption
    PER_POS_PER_HEAD_PER_LAYER = (MLA_r_KV + MLA_d_RoPE) + MLA_r_KV  # 576 + 512 = 1088
    E_attn = sum(
        t * N_HEADS * N_LAYERS * PER_POS_PER_HEAD_PER_LAYER
        for t in range(1, L+1)
    )
    return E_weights + E_attn

# At L = 128K context:
L = CONTEXT
total_macs = prefill_macs(L)

print("=" * 72)
print("PREFILL COST")
print("=" * 72)

print(f"""
  Prefill workload for L = {L:,} tokens:
    Weight MACs (active params x L):           {L * PARAMS_ACTIVE:.2e}
    Attention MACs (compressed-domain MLA):    {sum(t * N_HEADS * N_LAYERS * ((MLA_r_KV + MLA_d_RoPE) + MLA_r_KV) for t in range(1, L+1)):.2e}
      Per pos per head per layer: (r_KV+d_RoPE) + r_KV = 1088 MACs
    TOTAL MACs for prefill:                    {total_macs:.2e}

  Compare per decode token:
    1.15 TMACs per decode token (steady-state)
    Prefill is {total_macs/1.15e12:.0f}x the work of one decode token.
""")

# ============================================================================
# TIME TO FIRST TOKEN
# ============================================================================
# Prefill has different parallelism than decode. During prefill, we process
# all L tokens simultaneously (not sequentially). Each layer's matmul is
# a (L x d_model) x (d_model x d_ff) matrix, which parallelizes over tokens.
#
# Two deployment modes:
#   - Mode A: 115K MAC units. At 115 TMAC/s throughput, prefill takes:
#     total_macs / 115e12 seconds
#   - Mode B: 7M MAC units (compute replicated per layer). Prefill throughput
#     is still limited by SEQUENTIAL LAYERS, but each layer processes all L
#     tokens in parallel.

# Mode A (aggregate throughput)
MAC_UNITS_A = 115_048
TIME_MODE_A_s = total_macs / 115e12

# Mode B (replicated per layer) - each layer has 115K MAC units
# Each layer processes L tokens x (37B / 61) active params each
# Compute per layer = L * 2 * (37B/61) + L*(L+1)/2 * attention per layer
macs_per_layer = (L * PARAMS_ACTIVE / N_LAYERS +
                   sum(t * N_HEADS * ((MLA_r_KV + MLA_d_RoPE) + MLA_r_KV) for t in range(1, L+1)))
time_per_layer_s = macs_per_layer / 115e12   # 115 TMAC/s per layer in Mode B
TIME_MODE_B_s = N_LAYERS * time_per_layer_s

# Mode C: 7M MAC units POOLED for prefill (sequential across layers, but
# all 7M MACs on one layer at a time). This exploits that during prefill
# token-level parallelism is high but layers are still sequential.
# use SystemConfig canonical
import sys as __sys, os as __os
__sys.path.insert(0, __os.path.abspath(__os.path.join(__os.path.dirname(__file__), '..')))
from system_model import SystemConfig
__sc = SystemConfig()
time_pool_per_layer = macs_per_layer / (__sc.pool_total * 1e9)
TIME_MODE_C_s = N_LAYERS * time_pool_per_layer

print("=" * 72)
print("TIME TO FIRST TOKEN")
print("=" * 72)

print(f"""
  Mode A (115K MAC units, aggregate throughput):
    Total time:    {TIME_MODE_A_s:7.1f} seconds
    TTFT penalty:  {TIME_MODE_A_s:.0f} s before first token

  Mode B (7M MAC units, fixed per-layer compute replication):
    Per-layer time:  {time_per_layer_s*1e3:7.1f} ms (same as Mode A per layer)
    Total time ({N_LAYERS} layers): {TIME_MODE_B_s:.1f} seconds
    TTFT penalty:  {TIME_MODE_B_s:.0f} s before first token
    NOTE: same as Mode A because per-layer MAC rate is the same

  Mode C (canonical: {__sc.pool_total:,} MAC hybrid: {__sc.pool_weight:,} WL + {__sc.pool_attention:,} AT, expanded-domain):
    Per-layer time:  {time_pool_per_layer*1000:7.3f} ms (all 7M MACs on one layer)
    Total time ({N_LAYERS} layers): {TIME_MODE_C_s:.2f} seconds
    TTFT penalty:  {TIME_MODE_C_s:.1f} s before first token
    This is architecturally cheap: just wiring + crossbar for prefill routing
""")

# ============================================================================
# ENERGY FOR PREFILL
# ============================================================================
# INT8 MAC count from yosys oracle on hdl/wallace_mac.v (INT8 is the construction default).
CALLS_PER_MAC = _C.INT8_MAC_TILES  # 17,780 tiles
E_PER_CALL_REALISTIC_aJ = _C.E_PER_CALL_aJ * _C.PERIPHERY_DERATE_CONSERVATIVE
E_prefill_J = total_macs * CALLS_PER_MAC * E_PER_CALL_REALISTIC_aJ * 1e-18

print("=" * 72)
print("PREFILL ENERGY")
print("=" * 72)

# Mode C activates ALL 7M MAC units for 12 s.
# Power in Mode C scales with the compute parallelism factor (~61x decode).
# Scaling from decode power is the dominant architectural constraint.

from system_model import SystemConfig as _SC
P_decode_steady_W = int(round(_SC().decode_total_power_W(clock_util=1.0)))
P_mode_A_B_prefill = E_prefill_J / TIME_MODE_A_s
P_mode_C_prefill = E_prefill_J / TIME_MODE_C_s

print(f"""
  Total prefill energy at realistic derating:  {E_prefill_J:.3e} J

  Average power during prefill:
    Mode A/B (115K MAC units):   {P_mode_A_B_prefill:>8.0f} W  (~=decode steady-state)
    Mode C ({__sc.pool_total:,} MAC hybrid): {P_mode_C_prefill/1000:>6.2f} kW  (61x decode compute)

  Mode C is a high-power burst, not a steady-state operating point.

  Mode C power at component periphery scenarios (compute + routing broadcast
  from mode_c_routing.py; routing broadcast is ~2.5 aJ/MAC-cycle amortized):""")
for label, derating_factor in [
    (f"Aggressive ({_C.PERIPHERY_DERATE_AGGRESSIVE}x)",   _C.PERIPHERY_DERATE_AGGRESSIVE),
    (f"Optimistic ({_C.PERIPHERY_DERATE_OPTIMISTIC}x)",   _C.PERIPHERY_DERATE_OPTIMISTIC),
    (f"Conservative ({_C.PERIPHERY_DERATE_CONSERVATIVE}x)", _C.PERIPHERY_DERATE_CONSERVATIVE),
    (f"Pessimistic ({_C.PERIPHERY_DERATE_PESSIMISTIC}x)",   _C.PERIPHERY_DERATE_PESSIMISTIC),
]:
    P = _C.TMAC * CALLS_PER_MAC * _C.E_PER_CALL_aJ * 1e-18 * derating_factor * _C.N_LAYERS
    print(f"    {label:<25s}: {P/1000:>7.2f} kW")

print(f"""
  FRAMING: Mode C trades thermal/power-delivery burden for TTFT.
  Three options:
    1. Accept {P_mode_C_prefill/1000:.0f} kW prefill burst, design power delivery for it
    2. Partial pooling (e.g. 10x instead of 61x): TTFT 1-2 minutes at 10x power
    3. Stay in Mode A: TTFT {TIME_MODE_A_s:.0f} s but power stays at ~130 W

  This construction does not claim prefill is "within steady-state budget". Mode C is a
  distinct operating mode with its own power envelope.
""")

# ============================================================================
# USER EXPERIENCE SUMMARY
# ============================================================================

print("=" * 72)
print("USER EXPERIENCE SUMMARY")
print("=" * 72)

print(f"""
  For a {L//1024:.0f}K context prefill + 100-token response:

  MODE A (shared pipeline, 115K MAC units, many users):
    Time to first token:   {TIME_MODE_A_s:.0f} s
    Per-token decode:      0.61 s (1.64 tok/s single-user)
    Total (100 tokens):    {TIME_MODE_A_s + 61:.0f} s
    Per-user experience:   Only viable for batch / background use.

  MODE B (per-layer fixed replication, 7M MAC units):
    Time to first token:   {TIME_MODE_B_s:.0f} s (same as A)
    Per-token decode:      0.01 s (100 tok/s per user)
    Total (100 tokens):    {TIME_MODE_B_s + 1:.1f} s
    Per-user experience:   TTFT prohibitive for interactive chat.

  MODE C (pooled compute for prefill, 7M MAC units routed to one layer
   at a time during prefill, then redistributed for decode):
    Time to first token:   {TIME_MODE_C_s:.1f} s
    Per-token decode:      0.01 s (100 tok/s per user)
    Total (100 tokens):    {TIME_MODE_C_s + 1:.1f} s
    Per-user experience:   Acceptable TTFT.
    Architecture cost:     prefill routing crossbar, included in
                           Routing allowance (15%).

  COMPARISON WITH SILICON:
    H100 at ~2 PFLOPS prefill: 128K context TTFT ~30-60 s
    Our Mode C: {TIME_MODE_C_s:.1f} s (3-5x faster than H100 at prefill)
    This advantage comes from having 7M parallel MAC units available
    for pooled compute, vs H100's 132 SMs each running independently.
""")

# ============================================================================
# SUMMARY
# ============================================================================

print(f"""
  Prefill closed:
    Workload:  {total_macs:.1e} MACs for 128K prefill (quadratic attention)
    Mode A/B TTFT (no pooling): {TIME_MODE_A_s:.0f} s (prohibitive)
    Mode C TTFT (pooled compute): {TIME_MODE_C_s:.1f} s (acceptable)

  Prefill MODE A/B power stays at steady-state budget (just longer duration).
  Prefill MODE C is a HIGH-POWER BURST (see utilization/mode_c_routing.py and thermal/mode_c_transient.py).
  User-visible TTFT with Mode C routing: {TIME_MODE_C_s:.1f} s for 128K.
""")
