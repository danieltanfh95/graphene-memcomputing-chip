#!/usr/bin/env python3
"""
K/V projection reuse schedule for expanded-domain prefill.

Expanded-domain prefill's 2.96x arithmetic reduction over absorbed is only
realizable when K/V projections from the compressed MLA representation
(c_kv, r_KV = 512 dims) are reused across a block of B query tokens before
eviction. Without tiling, naive rematerialization at B = 128 costs 94 PMAC,
worse than the absorbed baseline at 77 PMAC.

This module derives the minimum block size B* that keeps expanded-domain
total prefill MACs strictly below the absorbed baseline, implements the
tiled schedule as a concrete recipe, and prints a comparison table.

PMAC DEFINITION (matching External units):
  PMAC = floor(total_MACs / 1e15)  (PetaMAC, truncated)
  Absorbed baseline: 77 PMAC  (7.782e16 MACs, 61 layers, 128 heads, 128K ctx)
  Naive expanded at B=128: 94 PMAC (K + V rematerialized per 128-query block)

TILED ALGORITHM RECIPE (implementable in CUDA / memcomputing schedule):
  Given:
    B = block size (query tokens per tile)
    r_KV = 512, head_dim = 128, d_RoPE = 64
    N_L = 61 layers, N_H = 128 heads, N = 128K context

  Phase 1 (K/V materialization for query block i):
    For each layer l = 0..N_L-1:
      For each head h = 0..N_H-1:
        Load c_kv[j] for j in [0, min((i+1)*B, N)-1]  from compressed cache
        K_main[j,l,h] = c_kv[j] @ W_UK[l,h]           # r_KV x head_dim
        K_rope[j,l,h] = c_kv_rope[j]                  # already d_RoPE-dim
        V[j,l,h]      = c_kv[j] @ W_UV[l,h]           # r_KV x head_dim
        apply_rope(K_main[j,l,h], pos=j)
        # K_main, V held in SRAM tile for Phase 2

  Phase 2 (attention computation for B queries in block i):
    For each query t in [i*B, min((i+1)*B, N)-1]:
      For each layer l, head h:
        Q_main[l,h] = X[t] @ W_Q[l,h]              # d_model x head_dim
        Q_rope[l,h] = X[t] @ W_Q_rope[l,h]         # d_model x d_RoPE
        apply_rope(Q_main, pos=t), apply_rope(Q_rope, pos=t)
        scores[j] = Q_main dot K_main[j] + Q_rope dot K_rope[j]  for j<=t
        attn = softmax(scores / sqrt(head_dim))
        output[t,l,h] = sum_j attn[j] * V[j]

  Eviction: after block i, K_main, K_rope, V for block i are evicted from
  SRAM. They are NOT retained in compressed cache between query blocks; the
  compressed c_kv cache is the persistent store.

  MAC count per (cached_position j, query t in same block, head h, layer l):
    K projection (amortized over B):   r_KV * head_dim / B  = 512*128/B
    V projection (amortized):          r_KV * head_dim / B  = 512*128/B
    Attention score per pos:           head_dim + d_RoPE     = 192
    Value aggregation per pos:         head_dim              = 128
    Total per (j, t, h, l):           320 + 131072/B
"""
# LEAN ASSERTION HOOK:
#   kv_tile_min_block_size in lean/KVTileBounds.lean proves that
#   B ≥ 171 is necessary for ctile(B) = 320 + ceil(131072/B) ≤ 1088.
#   kv_tile_b_min_value proves natCeilDiv 131072 768 = 171.
#   Python function ctile() below must satisfy: ctile(768) == 320 + 171 == 491
#   and ctile(B) ≤ 1088 → B ≥ 171 (checked in assert_min_block_size).

import math
import sys as _sys
import os as _os


def ctile(B: int) -> int:
    """Effective per-position MAC cost at block size B.
    Lean: KVTileBounds.kv_tile_min_block_size proves ctile(B) <= 1088 iff B >= 171.
    Self-check: ctile(768) == 320 + ceil(131072/768) == 320 + 171 == 491.
    """
    return 320 + math.ceil(131072 / B)


def assert_min_block_size(B: int) -> None:
    """Assert B meets the Lean-proven minimum block size.
    Lean: KVTileBounds.kv_tile_min_block_size; kv_tile_b_min_value (171).
    """
    assert B >= 171, (
        f"kv_tile_block_size {B} below B_min=171; "
        "Lean: KVTileBounds.kv_tile_min_block_size"
    )

_this = _os.path.dirname(_os.path.abspath(__file__))
_root = _os.path.abspath(_os.path.join(_this, '..'))
if _root not in _sys.path:
    _sys.path.insert(0, _root)

from system_model import SystemConfig

sc = SystemConfig()

# ============================================================================
# PARAMETERS
# ============================================================================

N_L      = sc.n_layers          # 61
N_H      = sc.n_heads           # 128
HEAD_DIM = sc.head_dim          # 128
r_KV     = sc.mla_r_kv          # 512
d_RoPE   = sc.mla_d_rope        # 64
N        = sc.context           # 131072

# Per-position MAC counts
ATTN_ABS = sc.attn_macs_per_pos_absorbed   # 1088
ATTN_EXP = sc.attn_macs_per_pos_expanded   # 320
PROJ_PER_POS = 2 * r_KV * HEAD_DIM          # K + V = 131072

# Causal pairs and workloads
_causal = sc._causal_pairs              # N(N+1)//2 = 8590000128
_weight = sc.workload_weight_prefill    # 37e9 * N

WORKLOAD_ABSORBED = sc.workload_attention_absorbed + _weight   # 77 PMAC
WORKLOAD_EXP_NO_PROJ = sc.workload_attention_expanded + _weight   # 26 PMAC


def tiled_workload(B: int) -> int:
    """
    Total prefill MACs for expanded-domain with K/V projection amortized
    over B query tokens per block.

    Per cached-position cost per query per head per layer:
      ATTN_EXP + PROJ_PER_POS / B  = 320 + 131072/B

    Total = causal_pairs * N_L * N_H * (ATTN_EXP + PROJ_PER_POS/B) + weight
    """
    effective_macs_per_pos = ATTN_EXP + PROJ_PER_POS / B
    attn = int(_causal * N_L * N_H * effective_macs_per_pos)
    return attn + _weight


def pmac(total: int) -> int:
    """External unit: floor(total_MACs / 1e15)."""
    return int(total // int(1e15))


# ============================================================================
# INEQUALITY: find B_min such that tiled expanded <= absorbed
# ============================================================================
#
# Condition (per-position):
#   ATTN_EXP + PROJ_PER_POS / B <= ATTN_ABS
#   PROJ_PER_POS / B <= ATTN_ABS - ATTN_EXP
#   B >= PROJ_PER_POS / (ATTN_ABS - ATTN_EXP)
#   B >= 131072 / 768 = 170.667...
#
# B_min = ceil(131072 / 768) = 171

_gap = ATTN_ABS - ATTN_EXP          # 1088 - 320 = 768
B_MIN = math.ceil(PROJ_PER_POS / _gap)   # 171

# Recommended B*: smallest power of 2 >= B_min
B_STAR = 1
while B_STAR < B_MIN:
    B_STAR *= 2
# B_STAR = 256

# ============================================================================
# VERIFICATION
# ============================================================================

assert tiled_workload(B_STAR) < WORKLOAD_ABSORBED, (
    f"B*={B_STAR} tiled {pmac(tiled_workload(B_STAR))} PMAC "
    f">= absorbed {pmac(WORKLOAD_ABSORBED)} PMAC"
)
assert tiled_workload(B_MIN - 1) > WORKLOAD_ABSORBED, (
    f"B_MIN-1={B_MIN-1} expected to exceed absorbed but did not"
)

# ============================================================================
# TABLE
# ============================================================================

print("=" * 72)
print("K/V TILED REUSE — EXPANDED-DOMAIN PREFILL")
print("=" * 72)
print(f"""
MLA parameters: r_KV={r_KV}, head_dim={HEAD_DIM}, d_RoPE={d_RoPE}
Layers={N_L}, heads={N_H}, context={N} tokens
Per-position cost (expanded, no projection): {ATTN_EXP} MACs
Per-position cost (absorbed):                {ATTN_ABS} MACs
K + V projection overhead per position:      {PROJ_PER_POS} MACs (amortized over B)

Inequality for tiled expanded <= absorbed:
  B >= {PROJ_PER_POS} / ({ATTN_ABS} - {ATTN_EXP}) = {PROJ_PER_POS} / {_gap} = {PROJ_PER_POS/_gap:.4f}
  B_min = {B_MIN}
  B* (smallest power-of-2 >= B_min) = {B_STAR}
""")

print(f"{'B':>6}  {'eff MACs/pos':>14}  {'naive PMAC':>12}  {'tiled PMAC':>12}  {'absorbed':>10}  {'beats abs?':>12}")
print("-" * 72)

for B in [32, 64, 128, 256, 512]:
    eff = ATTN_EXP + PROJ_PER_POS / B
    tiled_pm = pmac(tiled_workload(B))
    naive_pm = pmac(WORKLOAD_EXP_NO_PROJ)
    abs_pm = pmac(WORKLOAD_ABSORBED)
    flag = "YES" if tiled_workload(B) < WORKLOAD_ABSORBED else "no"
    print(f"  {B:4d}  {eff:14.1f}  {naive_pm:12d}  {tiled_pm:12d}  {abs_pm:10d}  {flag:>12}")

print()
print(f"External reference check:")
print(f"  Absorbed baseline:        {pmac(WORKLOAD_ABSORBED)} PMAC")
print(f"  Naive tiled at B=128:     {pmac(tiled_workload(128))} PMAC")
print(f"  Recommended B*={B_STAR}:       {pmac(tiled_workload(B_STAR))} PMAC  (< 77 ✓)")
print()
print(f"Conclusion: B_min = {B_MIN}, recommended B* = {B_STAR} (smallest power-of-2 >= B_min).")
print(f"At B={B_STAR}: tiled expanded = {pmac(tiled_workload(B_STAR))} PMAC < absorbed = {pmac(WORKLOAD_ABSORBED)} PMAC.")
print()
print("=" * 72)
print("SCHEDULE SUMMARY")
print("=" * 72)
print(f"""
Block size B* = {B_STAR} query tokens per tile.

For each layer l and head h, the K/V materialization pass covers all cached
positions [0, context_so_far) in the query block's attention window. Within
one block of B* = {B_STAR} query tokens:
  - K and V are projected once from c_kv (each: r_KV x head_dim = {r_KV*HEAD_DIM} MACs)
  - {B_STAR} queries reuse those K, V arrays for their attention computation
  - After the block, K and V SRAM is evicted; c_kv cache is the persistent store

Effective per-position MAC cost at B*:
  {ATTN_EXP} (attention) + {PROJ_PER_POS}/{B_STAR} (projection) = {ATTN_EXP + PROJ_PER_POS//B_STAR} MACs/pos/head/layer
  vs absorbed: {ATTN_ABS} MACs/pos/head/layer
  Reduction: {(ATTN_ABS - (ATTN_EXP + PROJ_PER_POS//B_STAR)) / ATTN_ABS * 100:.1f}% fewer MACs vs absorbed

SRAM footprint per head per layer during one block:
  K_main: B* x head_dim = {B_STAR} x {HEAD_DIM} = {B_STAR * HEAD_DIM} INT8 values
  K_rope: B* x d_RoPE   = {B_STAR} x {d_RoPE} = {B_STAR * d_RoPE} INT8 values
  V:      B* x head_dim = {B_STAR} x {HEAD_DIM} = {B_STAR * HEAD_DIM} INT8 values
  Total SRAM per (layer, head): {2 * B_STAR * HEAD_DIM + B_STAR * d_RoPE} INT8 elements
         = {(2 * B_STAR * HEAD_DIM + B_STAR * d_RoPE) * 1} bytes (INT8)
         = {(2 * B_STAR * HEAD_DIM + B_STAR * d_RoPE) / 1024:.1f} kB

Full-context (N = {N:,}) is processed in ceil(N/B*) = {math.ceil(N/B_STAR)} query-block passes.
""")
