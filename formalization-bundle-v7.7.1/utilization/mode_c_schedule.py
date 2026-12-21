"""
Mode C schedule with correct MLA attention workload and causal constraint.

Absorbed (compressed) MLA: 1088 MACs per (causal position, head, layer)
Expanded-domain:           320  MACs per (position, head, layer)

The correct absorbed attention workload is:
  W_AT = 61 * 128 * 1088 * N(N+1)/2 = 7.30e16 MACs for 128K prefill

Under causal constraint (token t attends to positions 1..t), the second
half of the prompt contains ~75% of attention work, so even with full
pool the optimistic schedule lower bound is ~15 s, not 12 s.

This script models both absorbed and expanded-domain paths with the
causal constraint explicit.
"""

import sys as _sys, os as _os
_this = _os.path.dirname(_os.path.abspath(__file__))
_root = _os.path.abspath(_os.path.join(_this, '..'))
if _root not in _sys.path:
    _sys.path.insert(0, _root)
import constants as _C

# --- Inputs ---
N = _C.CONTEXT           # 131072 tokens
L = _C.N_LAYERS          # 61 layers
H = _C.N_HEADS           # 128 heads
CLOCK_HZ = 1e9

# Workloads (from constants.py canonical derivation)
W_AT_absorbed = _C.WORKLOAD_ATTENTION_ABSORBED
W_AT_expanded = _C.WORKLOAD_ATTENTION_EXPANDED
W_WL = _C.WORKLOAD_WEIGHT_PREFILL

# Pool sizes
POOL_ABSORBED_IDEAL = _C.MAC_UNITS_ATTENTION_POOL_ABSORBED_IDEAL      # 6.08M ideal-footprint pool, insufficient for 12 s TTFT
POOL_absorbed = _C.MAC_UNITS_ATTENTION_POOL_ABSORBED  # 7.5M
POOL_expanded = _C.MAC_UNITS_ATTENTION_POOL_EXPANDED  # 2.24M
WL_UNITS = _C.MAC_UNITS_WEIGHT_LAYER_LOCAL      # 404K

print("=" * 72)
print("MODE C SCHEDULE")
print("=" * 72)

print(f"""
WORKLOAD BREAKDOWN:
  Weight MACs (prefill): {W_WL:.3e}
  Attention MACs (absorbed MLA, causal): {W_AT_absorbed:.3e}
  Attention MACs (expanded-domain): {W_AT_expanded:.3e}
  Total absorbed: {_C.WORKLOAD_PREFILL_ABSORBED:.3e}
  Total expanded: {_C.WORKLOAD_PREFILL_EXPANDED:.3e}
  Expanded speedup: {_C.PREFILL_EXPANDED_SPEEDUP:.2f}x
""")

# =============================================================================
# POOL UTILIZATION CHECK
# =============================================================================
def pool_util(W_AT, pool, ttft):
    return W_AT / (pool * CLOCK_HZ * ttft)

print("POOL UTILIZATION:")
print(f"  6.08M pool, absorbed W=7.30e16, 12 s: {pool_util(W_AT_absorbed, POOL_ABSORBED_IDEAL, 12)*100:.1f}%")
print(f"  7.5M pool, absorbed, 12 s:           {pool_util(W_AT_absorbed, POOL_absorbed, 12)*100:.1f}%")
print(f"  2.24M pool, expanded, 12 s:          {pool_util(W_AT_expanded, POOL_expanded, 12)*100:.1f}%")

# =============================================================================
# CAUSAL SCHEDULE LOWER BOUND
# =============================================================================
#
# Under constant-rate token admission T/N tokens entering per time slot:
# attention work for token t is ~t * (per-token attention MAC rate).
# The TOTAL work that must complete by time T is the full W_AT.
# But tokens 1..N/2 are admitted in [0, T/2], and their work is at most
# (N/2)^2/2 * (per-token rate) = 25% of total. So 75% of attention work
# arrives for the second half of the tokens, and must complete in T/2.
# Required pool rate in second half: 0.75 * W_AT / (T/2) = 1.5 * W_AT / T.
# This is 1.5x the average rate. So TTFT_min = 1.5 * W_AT / (pool * clock).

def causal_lower_bound_ttft(W_AT, pool):
    avg_ttft = W_AT / (pool * CLOCK_HZ)
    return 1.5 * avg_ttft   # second-half surge factor

print(f"\nCAUSAL LOWER-BOUND TTFT (constant-rate admission):")
print(f"  6.08M pool, absorbed: {causal_lower_bound_ttft(W_AT_absorbed, POOL_ABSORBED_IDEAL):.2f} s")
print(f"  7.5M pool, absorbed:  {causal_lower_bound_ttft(W_AT_absorbed, POOL_absorbed):.2f} s")
print(f"  2.24M pool, expanded: {causal_lower_bound_ttft(W_AT_expanded, POOL_expanded):.2f} s")
print(f"  (6.08M absorbed pool: causal lower bound is "
      f"{causal_lower_bound_ttft(W_AT_absorbed, POOL_ABSORBED_IDEAL):.1f} s, insufficient for 12 s target)")

# =============================================================================
# BLOCKED SCHEDULE (batch tokens, drain attention between batches)
# =============================================================================
# Admit tokens in B batches of N/B each. Each batch i can start attention
# work after it enters. The LAST batch (i=B) sees the full-context attention
# cost. If batches enter back-to-back, batch i enters at time (i-1)*T/B.
# Total attention time for batch i: proportional to i * (prompt_size/B)^2.
# Sum over batches: total attention work (same as before).
# With small batches, admission and attention more interleaved -> less peak.

# Model: with B=infinity (token-by-token), peak is 1.5x avg; with B=1, peak is 1x.
# Interpolate: peak_factor = 1 + 0.5/B

def blocked_ttft(W_AT, pool, B):
    peak_factor = 1 + 0.5 / B
    return peak_factor * W_AT / (pool * CLOCK_HZ)

print(f"\nBLOCKED SCHEDULE TTFT (batching reduces peak, B = batches):")
for B in [1, 2, 4, 8, 16]:
    ttft = blocked_ttft(W_AT_absorbed, POOL_absorbed, B)
    print(f"  B={B:2d}: TTFT = {ttft:.2f} s")

# =============================================================================
# EXPANDED-DOMAIN RECOMMENDATION
# =============================================================================
print("=" * 72)
print("RECOMMENDATION")
print("=" * 72)
print(f"""
  Expanded-domain prefill: 2.96x less arithmetic (2.63e16 vs 7.78e16),
  2.24M AT pool fits one ~450 cm^2 die, TTFT 12 s achievable with
  {blocked_ttft(W_AT_expanded, POOL_expanded, 4):.1f} s causal bound at B=4 blocks.
  Decode uses compressed-domain MLA (KV cache size benefit, not throughput).

  Expanded-domain requires tiled K/V materialization in-die; the tiled
  projection + checkpoint size model is deferred.
""")
