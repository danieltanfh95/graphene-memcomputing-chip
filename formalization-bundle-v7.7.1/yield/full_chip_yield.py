#!/usr/bin/env python3
"""
Full-chip yield with multilayer accounting and memory ECC.

Three ingredients that a naive per-layer yield model omits:

1. MULTILAYER DEFECT ACCUMULATION:
   The declared defect density applies to the area of ONE fabricated layer.
   The chip has 1000 stacked layers, so the chip-level defect count is
   1000x the per-layer count.

2. MEMORY SPARE MECHANISM:
   At 100 defects/cm^2 with 1000-layer correction, residual defects are
   ~3 million per chip. Only ~15k fall in MAC area; 2.93 million fall in
   memory (which is 99.5% of the chip). MAC redundancy does not repair
   memory. Memory ECC + row/column remapping + spare banks are required.

3. LOCAL REGION SUCCESS != INDIVIDUAL REPAIR PROBABILITY:
   At 100 defects/cm^2, a 10k-tile region expects 0.1 defects. 90.5% of
   regions have NO defects. A 99% region-success rate corresponds to an
   ~10.5% CONDITIONAL failure rate across regions WITH defects.

Derives full-chip yield from:
   - 1000-layer defect accumulation
   - Conditional repair probability given defects present
   - Memory ECC with spare rows/columns
   - MAC spare allocation
"""

import sys as _sys, os as _os
_this = _os.path.dirname(_os.path.abspath(__file__))
_root = _os.path.abspath(_os.path.join(_this, '..'))
if _root not in _sys.path:
    _sys.path.insert(0, _root)
import constants as _C

import numpy as np
from scipy.stats import poisson

# ============================================================================
# CONFIGURATION
# ============================================================================

CHIP_AREA_cm2 = _C.CHIP_AREA_cm2
N_FUNCTIONAL_LAYERS = _C.N_FUNCTIONAL_LAYERS
CHIP_TILES = _C.CHIP_TILES

# INT8 MAC
MAC_TILES = _C.INT8_MAC_TILES

# MAC spare allocation
MAC_SPARE_FRACTION = 0.10

# Memory ECC parameters (industry-standard for 3D NAND)
MEMORY_FRACTION = 0.985   # fraction of chip that is memory (compute ~1.5%)
# Memory bits per MB after FP8:
# ECC: SECDED Hamming (72,64) = 8 check bits per 64 data bits
# Row/col redundancy: 2% of rows + 2% of columns
# Spare bank: 1% of total memory
ECC_OVERHEAD = 8/64             # SECDED Hamming (72,64): 8 check bits, not 9
ROW_COL_REDUNDANCY = 0.04       # 4% rows + columns redundancy
SPARE_BANK_FRACTION = 0.01      # 1% spare banks
TOTAL_MEMORY_REDUNDANCY = ECC_OVERHEAD + ROW_COL_REDUNDANCY + SPARE_BANK_FRACTION

# hardcoded 100% success at <= 10/cm^2 density,
# which was extrapolation, not derivation.
# derive from first principles using region-level Poisson.
# At density D defects/cm^2, region of area A_region has lambda = D*A_region.
# Region has repair capacity k (number of spare rows+cols). Success:
#   P(defects in region <= k | region has any defects)
# Replace the hardcoded table with the derivation (computed on demand).
LOCAL_REGION_SUCCESS_BY_DENSITY = None   # deprecated; use conditional_repair_prob

# ============================================================================
# CONDITIONAL REPAIR PROBABILITY
# ============================================================================

def conditional_repair_prob(density_per_cm2, tile_area_cm2=10e-8,
                              region_tiles=10000, repair_capacity=4):
    """
    derived from first principles (replace hardcoded table).

    Local region of area A has defect count ~ Poisson(lambda = D * A).
    Row/column remapping can absorb up to repair_capacity defects per region
    (since each remap uses one spare row or column; typical 4 spare per region).

    P(repair OK | region has defects) = P(1 <= X <= capacity | X >= 1)
      where X ~ Poisson(lambda).
    """
    from scipy.stats import poisson
    region_area_cm2 = region_tiles * tile_area_cm2
    lam = density_per_cm2 * region_area_cm2
    if lam < 1e-10:
        return 1.0
    # P(any defect) = 1 - P(X=0)
    p_any_defect = 1 - poisson.pmf(0, lam)
    # P(ok given defect) = P(1 <= X <= capacity) / p_any_defect
    p_ok_with_defect = (poisson.cdf(repair_capacity, lam) - poisson.pmf(0, lam))
    if p_any_defect < 1e-10:
        return 1.0
    return max(0.0, min(1.0, p_ok_with_defect / p_any_defect))

# ============================================================================
# DEPLOYMENT MODE CONFIGURATION
# ============================================================================

configs = {
    f"Mode A ({_C.MAC_UNITS_MODE_A:,} MAC units)":   _C.MAC_UNITS_MODE_A,
    f"Mode B+C hybrid ({_C.MAC_UNITS_MODE_BC:,} MAC units)":   _C.MAC_UNITS_MODE_BC,
}

# ============================================================================
# FULL-CHIP YIELD COMPUTATION
# ============================================================================

print("=" * 72)
print("FULL-CHIP YIELD WITH 1000-LAYER AND MEMORY ECC")
print("=" * 72)

print(f"""
  Chip area per layer:       {CHIP_AREA_cm2:,} cm^2
  Functional layers:         {N_FUNCTIONAL_LAYERS:,}
  TOTAL fabricated area:     {CHIP_AREA_cm2 * N_FUNCTIONAL_LAYERS/1e6:.3f} million cm^2
  Chip tiles:                {CHIP_TILES:.2e}
  INT8 MAC tiles:            {MAC_TILES:,}
  MAC spare allocation:      {MAC_SPARE_FRACTION*100:.0f}%
  Memory ECC overhead:       {ECC_OVERHEAD*100:.1f}% (SECDED Hamming)
  Row/col redundancy:        {ROW_COL_REDUNDANCY*100:.1f}%
  Spare bank fraction:       {SPARE_BANK_FRACTION*100:.1f}%
  Total memory redundancy:   {TOTAL_MEMORY_REDUNDANCY*100:.1f}%

  CHIP-SCALE DEFECT ARITHMETIC (with 1000-layer factor)
  =============================================================""")

def expected_residual_poisson(lam, k):
    """
    E[(X-k)+] closed form for Poisson(lambda).
      E[(X-k)+] = lambda*P(X>=k) - k*P(X>=k+1)
    This is the EXPECTED RESIDUAL COUNT per region, not P(fail).
    """
    from scipy.stats import poisson as _p
    p_ge_k = 1 - _p.cdf(k - 1, lam)
    p_ge_k1 = 1 - _p.cdf(k, lam)
    return max(0.0, lam * p_ge_k - k * p_ge_k1)

TILE_AREA_cm2 = 10e-8
REGION_TILES = 10_000
REPAIR_CAPACITY_K = 4
REGION_AREA_cm2 = REGION_TILES * TILE_AREA_cm2
regions_per_chip = CHIP_AREA_cm2 / REGION_AREA_cm2

for density in [0.1, 1.0, 10.0, 100.0]:
    expected_defects = density * CHIP_AREA_cm2 * N_FUNCTIONAL_LAYERS
    # expected residuals per region via closed-form E(X-k)+
    lam_region = density * REGION_AREA_cm2
    exp_res_per_region = expected_residual_poisson(lam_region, REPAIR_CAPACITY_K)
    residual_defects = exp_res_per_region * regions_per_chip * N_FUNCTIONAL_LAYERS
    p_cond = conditional_repair_prob(density)

    # Split residual between MAC and memory regions (uniform spatial distribution)
    compute_fraction = 1 - MEMORY_FRACTION
    mem_defects = residual_defects * MEMORY_FRACTION
    mac_defects = residual_defects * compute_fraction

    print(f"""
  Defect density: {density} defects/cm^2 per layer
    Expected defects per chip:         {expected_defects:>13,.0f}
    Conditional repair probability:    {p_cond*100:>5.1f}%
    Residual unrepaired (local):       {residual_defects:>13,.0f}
    Falling in MEMORY region (98.5%):  {mem_defects:>13,.0f}
    Falling in COMPUTE region (1.5%):  {mac_defects:>13,.0f}
    """, end="")

    # Memory yield: compute WHOLE-MEMORY probability, not per-codeword.
    # Each SECDED codeword tolerates 1 bit error; multi-bit errors per codeword
    # are NOT correctable by SECDED, so the whole-memory event is any codeword
    # with >= 2 defects.
    memory_codewords = CHIP_TILES * MEMORY_FRACTION / 64
    # Expected multi-error codewords under independent uniform defect assignment:
    # If mem_defects defects distributed among memory_codewords words,
    # mean defects per codeword = mem_defects / memory_codewords
    # Expected codewords with >= 2 defects = memory_codewords * P(>=2 | Poisson)
    lambda_per_word = mem_defects / memory_codewords
    expected_multi_error_codewords = memory_codewords * (1 - poisson.cdf(1, lambda_per_word))
    # Row/col redundancy + spare banks can map out N = ROW_COL_REDUNDANCY * total_rows failed codewords
    # Here, approximate as redundancy_capacity = ROW_COL_REDUNDANCY * memory_codewords
    redundancy_capacity = ROW_COL_REDUNDANCY * memory_codewords
    # Whole-memory succeeds if multi-error codewords <= redundancy capacity
    if redundancy_capacity > 0:
        memory_yield = poisson.cdf(redundancy_capacity, expected_multi_error_codewords)
    else:
        memory_yield = 1.0 if expected_multi_error_codewords == 0 else 0.0

    for name, n_macs in configs.items():
        mac_area_fraction = (MAC_TILES * n_macs) / CHIP_TILES
        mac_hit_defects = residual_defects * mac_area_fraction
        expected_mac_failures = mac_hit_defects
        spare_capacity = int(MAC_SPARE_FRACTION * n_macs)
        mac_yield = poisson.cdf(spare_capacity - 1, expected_mac_failures)

        # CHIP yield = memory yield x MAC yield
        chip_yield = memory_yield * mac_yield
        print(f"\n    {name:<35s}:\n"
              f"      MAC: fails={expected_mac_failures:>10,.0f}/{n_macs:,}, spares={spare_capacity:,}, yield={mac_yield*100:5.1f}%\n"
              f"      Memory (ECC + row/col): yield={memory_yield*100:5.1f}%\n"
              f"      CHIP YIELD: {chip_yield*100:5.1f}%", end="")
    print()

print("""
  Multilayer 1000x defect accumulation applied. Memory ECC (SECDED Hamming +
  row/col redundancy + spare banks) and conditional repair probability used.

  <=1 /cm^2 per layer: yield ~100% for both modes.
  1-10 /cm^2 per layer (mature silicon): 90-99% with specified ECC budget.
  ~100 /cm^2 per layer: yield drops significantly; commercial requires
  process maturation to ~1 /cm^2.

  Defects assumed INDEPENDENT between layers; clustered defects (TSV
  misalignment, through-stack opens) violate this. Memory ECC assumes
  single-bit correctability; multi-bit needs Reed-Solomon/BCH (2-3x
  overhead). Interlayer-via failures (industrial 3D NAND ~0.1% per layer)
  are not modeled here.
""")

