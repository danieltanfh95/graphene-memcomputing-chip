#!/usr/bin/env python3
"""
NV memory geometry, computed end-to-end.

Computes every number from first principles and prints both computed values
and reference values, flagging any mismatch.

KV precision: MLA spec declares FP16, so KV tiles = 1.032T (not 0.516T
for 8-bit KV). KV budget includes aggregate-pipeline load for Mode A
(~61 concurrent 128K-context sequences).
"""
import sys as _sys, os as _os
_this = _os.path.dirname(_os.path.abspath(__file__))
_root = _os.path.abspath(_os.path.join(_this, '..'))
if _root not in _sys.path:
    _sys.path.insert(0, _root)
import constants as _C

# ============================================================================
# CONFIGURATION (single source of truth; all numbers derive from these)
# ============================================================================

# DeepSeek-V3.1
N_PARAMS_TOTAL = 671e9        # parameters
N_LAYERS = 61
N_HEADS = 128
HEAD_DIM = 128
MLA_r_KV = 512
MLA_d_RoPE = 64
CONTEXT = 128 * 1024
VOCAB_SIZE = 129280

# Precision choices (declared explicitly)
BITS_PER_WEIGHT_FP8 = 8        # DeepSeek V3.1 is natively FP8
BITS_PER_KV_FP16 = 16          # KV at FP16 to avoid attention accuracy loss
BITS_PER_ADAPTER = 8           # adapter LoRA weights

# Tiles per bit, by storage type.
# Frozen weights are ALWAYS NV in this architecture. The volatile/NV
# distinction applies to the ADAPTER region only (needs frequent updates).
TILES_PER_BIT_WEIGHT = 2       # NV floating-gate storage for frozen weights
TILES_PER_BIT_KV_VOL = 14      # KV needs fast updates, always volatile
TILES_PER_BIT_ADAPTER_NV = 2   # NV adapter storage (daily-updated)
TILES_PER_BIT_ADAPTER_VOL = 14 # volatile adapter storage (continuously-updated)

# Adapter parameter count: ~520 Gbit at 8 bits/weight = 65 GB of adapter params
ADAPTER_BITS = 520e9

# Routing allowance (fraction of memory tiles)
ROUTING_FRAC_VOL = 0.15
ROUTING_FRAC_NV = 0.15

# Compute+LUT tiles (small fixed allocation)
COMPUTE_LUT_TILES = 2e9

# ============================================================================
# COMPUTE MEMORY BUDGETS FROM FIRST PRINCIPLES
# ============================================================================

def tiles_T(bits, tiles_per_bit):
    """Return tile count in trillions."""
    return bits * tiles_per_bit / 1e12

# Weights (always NV)
bits_weights = N_PARAMS_TOTAL * BITS_PER_WEIGHT_FP8
T_weights = tiles_T(bits_weights, TILES_PER_BIT_WEIGHT)

# KV cache for ONE sequence at 128K context
bits_kv_per_seq = (MLA_r_KV + MLA_d_RoPE) * BITS_PER_KV_FP16 * N_LAYERS * CONTEXT
T_kv_one_seq = tiles_T(bits_kv_per_seq, TILES_PER_BIT_KV_VOL)

# Adapter
T_adapter_nv = tiles_T(ADAPTER_BITS, TILES_PER_BIT_ADAPTER_NV)
T_adapter_vol = tiles_T(ADAPTER_BITS, TILES_PER_BIT_ADAPTER_VOL)

# Routing (per-configuration)
def routing_T(base_T, frac):
    return base_T * frac

# ============================================================================
# CONFIGURATIONS
# ============================================================================

def print_config(name, weights_T, kv_T, adapter_T, routing_T_val, compute_T):
    total = weights_T + kv_T + adapter_T + routing_T_val + compute_T
    print(f"\n  {name}:")
    print(f"    Weights:      {weights_T:8.3f} T tiles")
    print(f"    KV cache:     {kv_T:8.3f} T tiles")
    print(f"    Adapter:      {adapter_T:8.3f} T tiles")
    print(f"    Routing:      {routing_T_val:8.3f} T tiles")
    print(f"    Compute+LUT:  {compute_T:8.3f} T tiles")
    print(f"    TOTAL:        {total:8.3f} T tiles")
    return total

print("=" * 72)
print("NV GEOMETRY, END-TO-END COMPUTATION")
print("=" * 72)
print(f"""
  Inputs (single source of truth):
    DeepSeek-V3.1 total parameters:  {N_PARAMS_TOTAL/1e9:.0f} B
    Transformer layers:              {N_LAYERS}
    MLA r_KV / d_RoPE:               {MLA_r_KV} / {MLA_d_RoPE}
    Context length:                  {CONTEXT/1024:.0f}K
    Adapter bits:                    {ADAPTER_BITS/1e9:.0f} G
    Weight precision (FP8):          {BITS_PER_WEIGHT_FP8} bits
    KV precision (FP16):             {BITS_PER_KV_FP16} bits
    Tiles/bit (weights, always NV):  {TILES_PER_BIT_WEIGHT}
    Tiles/bit (KV volatile):         {TILES_PER_BIT_KV_VOL}
    Tiles/bit (adapter NV):          {TILES_PER_BIT_ADAPTER_NV}
    Tiles/bit (adapter volatile):    {TILES_PER_BIT_ADAPTER_VOL}

  Derived per-seq KV cache:  {T_kv_one_seq*1000:.1f} G tiles at FP16
""")

# Configuration A: NV weights + VOLATILE adapter, 1 sequence
base_vol = T_weights + T_kv_one_seq + T_adapter_vol + COMPUTE_LUT_TILES/1e12
rout_vol = routing_T(base_vol, ROUTING_FRAC_VOL)
total_vol = print_config(
    "Configuration A: NV weights + VOLATILE adapter, 1 sequence",
    T_weights, T_kv_one_seq, T_adapter_vol, rout_vol, COMPUTE_LUT_TILES/1e12
)

# Configuration B: NV weights + NV adapters, 1 sequence
base_nv = T_weights + T_kv_one_seq + T_adapter_nv + COMPUTE_LUT_TILES/1e12
rout_nv = routing_T(base_nv, ROUTING_FRAC_NV)
total_nv_one = print_config(
    "Configuration B: NV weights + NV adapter, 1 sequence",
    T_weights, T_kv_one_seq, T_adapter_nv, rout_nv, COMPUTE_LUT_TILES/1e12
)

# Configuration C: NV + 61 concurrent sequences (Mode A aggregate pipeline)
N_CONCURRENT = 61
kv_T_many = T_kv_one_seq * N_CONCURRENT
base_nv_many = T_weights + kv_T_many + T_adapter_nv + COMPUTE_LUT_TILES/1e12
rout_nv_many = routing_T(base_nv_many, ROUTING_FRAC_NV)
total_nv_many = print_config(
    f"Configuration C: NV + {N_CONCURRENT} concurrent sequences (Mode A, pipelined)",
    T_weights, kv_T_many, T_adapter_nv, rout_nv_many, COMPUTE_LUT_TILES/1e12
)

# ============================================================================
# REFERENCE COMPARISON
# ============================================================================

print("\n" + "=" * 72)
print("COMPARISON WITH PAPER-STATED MEMORY VOLUMES")
print("=" * 72)

reference_vol = {"weights": 10.736, "kv": 0.516, "adapter": 7.280, "routing": 2.780, "total": 21.314}
reference_nv = {"weights": 10.736, "kv": 0.516, "adapter": 1.040, "routing": 1.844, "total": 14.138}

def compare(label, ours, reference):
    diff = ours - reference
    pct = 100 * diff / reference if reference > 0 else 0
    marker = " " if abs(pct) < 1 else "!"
    print(f"  {label:30s}  ours={ours:8.3f}  ref={reference:8.3f}  diff={pct:+6.1f}%  {marker}")

print(f"\n  VOLATILE-adapter config:")
compare("Weights (NV)", T_weights, reference_vol["weights"])
compare("KV (1 seq, FP16)", T_kv_one_seq, reference_vol["kv"])
compare("Adapter (volatile)", T_adapter_vol, reference_vol["adapter"])
compare("Total", total_vol, reference_vol["total"])

print(f"\n  NV-adapter config (1 sequence):")
compare("Weights (NV)", T_weights, reference_nv["weights"])
compare("KV (1 seq, FP16)", T_kv_one_seq, reference_nv["kv"])
compare("Adapter (NV)", T_adapter_nv, reference_nv["adapter"])
compare("Total", total_nv_one, reference_nv["total"])

# KV representation: 8-bit yields 0.516 T tiles, FP16 yields 1.03 T tiles per
# sequence; this bundle uses FP16 consistently throughout the breakdown.

# ============================================================================
# CHIP GEOMETRY UNDER TILE AREA ASSUMPTION
# ============================================================================

print("=" * 72)
print("CHIP GEOMETRY")
print("=" * 72)
# Tile areas: 1 um^2 (production target), 10 um^2 (canonical yield-model),
# 20 um^2 (first-generation prototype fab recipe). Production-target and
# prototype scales both shown below.

N_LAYERS_3D = 1000  # functional layers in Z

for tile_area_um2 in [1.0, 10.0, 20.0]:
    print(f"  Tile area {tile_area_um2:5.1f} um^2:")
    for name, T_total in [("Vol-adapter, 1 seq", total_vol),
                          ("NV-adapter, 1 seq", total_nv_one),
                          ("NV + 61 seqs (Mode A)", total_nv_many)]:
        area_cm2 = T_total * 1e12 * tile_area_um2 * 1e-8 / N_LAYERS_3D
        side_cm = area_cm2 ** 0.5
        print(f"    {name:25s}: {side_cm:6.1f} x {side_cm:6.1f} cm "
              f"({area_cm2:6.0f} cm^2)")
    print()

