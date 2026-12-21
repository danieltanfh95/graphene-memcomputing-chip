"""
MCM partition sketch for Mode C prefill.

How does the Mode C compute pool partition across dies? This script picks a
partition strategy and checks that each die is self-consistent.

Partition axes:
  - By layer (model-parallel across layers): die_k holds layers L_k..L_k+2
  - By head (tensor-parallel across heads): die_k holds heads H_k..H_k+5
  - By pool/function: separate WL dies and AT pool dies
  - Hybrid
"""

import sys as _sys, os as _os
_this = _os.path.dirname(_os.path.abspath(__file__))
_root = _os.path.abspath(_os.path.join(_this, '..'))
if _root not in _sys.path:
    _sys.path.insert(0, _root)
import constants as _C
import math

# --- Workload scale ---
LAYERS = _C.N_LAYERS                       # 61
N_HEADS = _C.N_HEADS                       # 128
# Use canonical expanded-domain pool from constants.py
TOTAL_WL_UNITS = _C.MAC_UNITS_WEIGHT_LAYER_LOCAL        # 404K
TOTAL_AT_UNITS = _C.MAC_UNITS_ATTENTION_POOL            # 2.24M expanded-domain
DIE_AREA_cm2 = _C.DIE_AREA_cm2             # 450 cm^2 (300 mm wafer inscribed square)
MAC_SIDE_um = (_C.INT8_MAC_TILES * _C.TILE_AREA_um2) ** 0.5
MAC_AREA_cm2 = (MAC_SIDE_um / 1e4) ** 2
TOKENS_PER_SEC = _C.CONTEXT / _C.TTFT_MODE_C_s    # ~10,923 tok/s prefill rate

print("=" * 70)
print("MCM PARTITION SKETCH")
print("=" * 70)

# ============================================================================
# PARTITION A: LAYER-PARALLEL (one die per ~3 layers)
# ============================================================================
# 61 layers / 3 = 20 compute dies + 2-3 aux dies for softmax/memory
LAYERS_PER_DIE_A = 3
N_DIES_A_COMPUTE = math.ceil(LAYERS / LAYERS_PER_DIE_A)
# Each die holds: 3 layers worth of WL + its share of AT pool
WL_PER_DIE_A = TOTAL_WL_UNITS * LAYERS_PER_DIE_A / LAYERS
AT_PER_DIE_A = TOTAL_AT_UNITS / N_DIES_A_COMPUTE
COMPUTE_PER_DIE_A = (WL_PER_DIE_A + AT_PER_DIE_A) * MAC_AREA_cm2
# Total weight bytes at FP8 (1 byte per param); bytes-per-die = per-layer share
WEIGHTS_GB_TOTAL = _C.N_PARAMS_TOTAL / 1e9   # ~671 GB at FP8
WEIGHTS_GB_PER_DIE_A = WEIGHTS_GB_TOTAL / LAYERS * LAYERS_PER_DIE_A   # ~33 GB

print(f"""
PARTITION A: LAYER-PARALLEL (model-parallel)
  Dies: {N_DIES_A_COMPUTE} compute + 2 aux = {N_DIES_A_COMPUTE + 2}
  Layers per die: {LAYERS_PER_DIE_A}
  Per die:
    WL units: {WL_PER_DIE_A:,.0f}
    AT share: {AT_PER_DIE_A:,.0f}
    Compute area: {COMPUTE_PER_DIE_A:.0f} cm^2 ({COMPUTE_PER_DIE_A/DIE_AREA_cm2*100:.0f}% of die)
    Weights on-die: {WEIGHTS_GB_PER_DIE_A:.0f} GB

  Inter-die traffic:
    (a) Pipeline forward: layer-N output -> die holding layer N+1
    (b) Attention pool K/V shuttles across dies (K/V are die-local per
        token's layer, but AT_pool is shared across dies)

  Bandwidth: forward activation at {int(TOKENS_PER_SEC):,} tok/s * 7168 bytes = 78 GB/s per
    die boundary in the pipeline. UCIe margin: ~15 TB/s per die, so {15000/78:.0f}x
    headroom.

  PRO: natural model-parallel; weights stay die-local (no shared storage)
  CON: AT pool spans dies, requires reduction across dies for softmax
""")

# ============================================================================
# PARTITION B: HEAD-PARALLEL (tensor-parallel on attention)
# ============================================================================
# 128 heads / 16 = 8 head-groups, each on one die
HEADS_PER_DIE_B = 16
N_DIES_B_COMPUTE = N_HEADS // HEADS_PER_DIE_B    # 8
# WL distributed proportional to heads touched = all layers' WL on each die
# AT pool split by head: each die has 1/8 of the pool
WL_PER_DIE_B = TOTAL_WL_UNITS * HEADS_PER_DIE_B / N_HEADS
AT_PER_DIE_B = TOTAL_AT_UNITS * HEADS_PER_DIE_B / N_HEADS
COMPUTE_PER_DIE_B = (WL_PER_DIE_B + AT_PER_DIE_B) * MAC_AREA_cm2

print(f"""
PARTITION B: HEAD-PARALLEL (tensor-parallel)
  Dies: {N_DIES_B_COMPUTE} (one per 16 heads)
  Per die:
    WL units: {WL_PER_DIE_B:,.0f} (its heads' share, all layers)
    AT units: {AT_PER_DIE_B:,.0f}
    Compute area: {COMPUTE_PER_DIE_B:.0f} cm^2 ({COMPUTE_PER_DIE_B/DIE_AREA_cm2*100:.0f}% of die)
    Weights on-die: 670/{N_DIES_B_COMPUTE:.0f} = {670/N_DIES_B_COMPUTE:.0f} GB (sharded Q,K,V by head)

  Inter-die traffic:
    (a) Softmax reduce across heads (per-layer, per-token):
        Each head emits 128 FP8 bytes -> reduce across 128 heads -> all-gather
        {int(TOKENS_PER_SEC):,} tok/s * 61 layers * 128 heads * 128 bytes = 11 GB/s. Tiny.
    (b) FFN output (shared across heads): all-reduce 7168 bytes per token
        {int(TOKENS_PER_SEC):,} * 61 * 7168 = 4.7 GB/s per die. Negligible.

  PRO: minimal inter-die traffic; each die runs autonomously for most of time
  CON: weights sharded by head -> need careful Q/K/V layout at fab
""")

# ============================================================================
# PARTITION C: HYBRID (RECOMMENDED)
# ============================================================================
# 6 dies head-parallel (24 heads per die, 1072 cm^2 WL+AT) +
# 1 shared memory die for KV cache spill
# 450 cm^2 die, allocate 350 for compute, 100 for aux (mem + ADC + routing)
COMPUTE_BUDGET_PER_DIE_cm2 = 350
TOTAL_COMPUTE_AREA_cm2 = (TOTAL_WL_UNITS + TOTAL_AT_UNITS) * MAC_AREA_cm2
N_DIES_C = math.ceil(TOTAL_COMPUTE_AREA_cm2 / COMPUTE_BUDGET_PER_DIE_cm2)
# Allocate attention heads AND MoE experts and shared FFN together
# Head-sharding alone doesn't partition MoE/FFN.
# Heads per die = whole-number divisor, floor so no die overflows
HEADS_PER_DIE_C = N_HEADS // N_DIES_C   # FLOOR, not ceil
if HEADS_PER_DIE_C * N_DIES_C < N_HEADS:
    # Remainder heads go to dedicated dies
    EXTRA_HEAD_DIES = math.ceil((N_HEADS - HEADS_PER_DIE_C * N_DIES_C) / HEADS_PER_DIE_C)
    N_DIES_C += EXTRA_HEAD_DIES
WL_PER_DIE_C = TOTAL_WL_UNITS * HEADS_PER_DIE_C / N_HEADS
AT_PER_DIE_C = TOTAL_AT_UNITS * HEADS_PER_DIE_C / N_HEADS
COMPUTE_PER_DIE_C = (WL_PER_DIE_C + AT_PER_DIE_C) * MAC_AREA_cm2

print(f"""
PARTITION C: HEAD-PARALLEL HYBRID (area-correct)
  Dies: {N_DIES_C} compute + 1 memory/control = {N_DIES_C + 1}
  Per die:
    Heads: {HEADS_PER_DIE_C}
    WL + AT units: {WL_PER_DIE_C + AT_PER_DIE_C:,.0f}
    Compute area: {COMPUTE_PER_DIE_C:.0f} cm^2 ({COMPUTE_PER_DIE_C/DIE_AREA_cm2*100:.0f}% of {DIE_AREA_cm2} cm^2 die)
    Headroom: {(1 - COMPUTE_PER_DIE_C/DIE_AREA_cm2)*100:.0f}% for memory+routing+ADC

  MoE routing (DeepSeek-V3.1, 256 experts + 1 shared per MoE layer):
    Experts per die: {256 // N_DIES_C} (plus shared)
    All-to-all BW: {int(2 * 7168 * TOKENS_PER_SEC * LAYERS / 1e9)} GB/s aggregate
    Inter-die total: ~{int(2 * 7168 * TOKENS_PER_SEC * LAYERS / 1e9 + 16)} GB/s (MoE + head-reduce + FFN)
    UCIe headroom: ~{int(15000 / (2 * 7168 * TOKENS_PER_SEC * LAYERS / 1e9 + 16))}x
""")
