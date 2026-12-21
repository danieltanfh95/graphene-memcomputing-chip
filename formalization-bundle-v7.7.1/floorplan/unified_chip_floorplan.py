"""
Unified chip floorplan.

Assembles the full chip area budget: PDN via array, signal routing, memory
with ECC and spares, MAC compute, and MAC spares. Produces a cross-check
on the ~45-50 cm chip side figure in constants.py, showing that compute-only
accounting (which gives ~20 cm) understates the required area.
"""

import sys, os
_this_dir = os.path.dirname(os.path.abspath(__file__))
_root_dir = os.path.abspath(os.path.join(_this_dir, '..'))
if _root_dir not in sys.path:
    sys.path.insert(0, _root_dir)
import constants as _C

print("=" * 70)
print("UNIFIED CHIP FLOORPLAN")
print("=" * 70)

# --------- 1. MAC COMPUTE ---------
# Mode C total: MAC_UNITS_MODE_BC units at MAC_SIDE_um pitch each
N_MAC = _C.MAC_UNITS_MODE_BC
# MAC side pitch from INT8_MAC_TILES * TILE_AREA_um2 (canonical 17,780 * 10 = 177,800 um^2)
# -> sqrt(177,800) = 421.7 um side at ideal density.
MAC_SIDE_um = (_C.INT8_MAC_TILES * _C.TILE_AREA_um2) ** 0.5
MAC_PITCH_cm = MAC_SIDE_um / 10_000
A_mac_per_cm2 = (MAC_PITCH_cm) ** 2
A_mac_total_cm2 = N_MAC * A_mac_per_cm2
print(f"\n1. MAC COMPUTE")
print(f"   {N_MAC:,} MAC units at {MAC_SIDE_um:.0f} um pitch")
print(f"   Per-unit area: {A_mac_per_cm2*1e4:.3f} mm^2")
print(f"   Total MAC area: {A_mac_total_cm2:.1f} cm^2")

# --------- 2. MAC SPARES ---------
# Yield spare for MAC units: 20% headroom (yield/full_chip_yield.py)
MAC_SPARE_FRAC = 0.20
A_mac_spare_cm2 = A_mac_total_cm2 * MAC_SPARE_FRAC
print(f"\n2. MAC SPARES ({MAC_SPARE_FRAC*100:.0f}% of MAC compute)")
print(f"   Area: {A_mac_spare_cm2:.1f} cm^2")

# --------- 3. MEMORY WITH ECC + SPARE BANKS ---------
# 128K context, FP8 KV cache = 128K * 61 layers * 2 (K,V) * 128 heads * 128 dim * 1 byte
# Plus weights (~670 GB FP8, ~335 GB with INT4 pack)
# Baseline: ~750 GB on-die memory
MEMORY_GB = 750
MEMORY_BITS = MEMORY_GB * 8 * 1e9
# ECC overhead 8/64 + spare row/column 5%
ECC_OVERHEAD = 8/64
SPARE_BANK_FRAC = 0.05
MEMORY_BIT_DENSITY = 10e9  # 10 Gb per cm^2 (optimistic for distributed off-die DRAM-like density)
A_mem_cells_cm2 = MEMORY_BITS / MEMORY_BIT_DENSITY
A_mem_ecc_cm2 = A_mem_cells_cm2 * ECC_OVERHEAD
A_mem_spare_cm2 = A_mem_cells_cm2 * SPARE_BANK_FRAC
A_mem_total_cm2 = A_mem_cells_cm2 + A_mem_ecc_cm2 + A_mem_spare_cm2
print(f"\n3. MEMORY ({MEMORY_GB} GB)")
print(f"   Cells: {A_mem_cells_cm2:.1f} cm^2")
print(f"   ECC (SECDED 8/64): {A_mem_ecc_cm2:.1f} cm^2")
print(f"   Spare banks (5%): {A_mem_spare_cm2:.1f} cm^2")
print(f"   Total memory: {A_mem_total_cm2:.1f} cm^2")

# --------- 4. PDN VIAS ---------
# 1 V package rail design uses fewer vias than 100 mV
# At 1 V with 42 kW pessimistic: ~2000 vias needed (vs 11,250 budget)
# At 150 um via pitch grid: each via consumes (150 um)^2 of floor area
# But vias are stacked on compute, so PDN area doesn't add directly.
# redundant signal routing vias (for 3x via redundancy) DO displace signal routing.
# Signal via overhead: ~5% of total chip area for routing + redundancy
SIGNAL_ROUTING_FRAC = 0.05
# We'll size this against sum-of-other-areas, so compute after.

# --------- 5. SOFTMAX + ACCUMULATOR LOGIC ---------
# Softmax engine: 10% of MAC compute area
SOFTMAX_FRAC = 0.10
A_softmax_cm2 = A_mac_total_cm2 * SOFTMAX_FRAC
print(f"\n4. SOFTMAX + REDUCTION LOGIC ({SOFTMAX_FRAC*100:.0f}% of MAC compute)")
print(f"   Area: {A_softmax_cm2:.1f} cm^2")

# --------- 6. PERIPHERY (ADC, drivers) ---------
# ADC is shared across MAC outputs, ~1 ADC per 17,780 primitives
# At MAC-unit granularity: 1 ADC per MAC (6.5M ADCs)
# Per-ADC area: ~0.01 mm^2 for 8-bit SAR at 1 GS/s
ADC_AREA_mm2 = 0.01
A_adc_cm2 = N_MAC * ADC_AREA_mm2 / 100
print(f"\n5. ADC ARRAY ({N_MAC:,} ADCs at {ADC_AREA_mm2} mm^2 each)")
print(f"   Area: {A_adc_cm2:.1f} cm^2")

# --------- 7. CLOCK TREE ---------
# Clock tree scaled to the full MCM footprint (constants.CLOCK_POWER_FULL_UTIL_W),
# area ~2% of chip
# Compute after main add, apply as overhead

# --------- SUM ---------
A_subtotal_cm2 = (A_mac_total_cm2 + A_mac_spare_cm2 + A_mem_total_cm2 +
                   A_softmax_cm2 + A_adc_cm2)
# Now add signal routing + clock tree overhead
ROUTING_OVERHEAD = SIGNAL_ROUTING_FRAC + 0.02  # 5% routing + 2% clock
A_overhead_cm2 = A_subtotal_cm2 * ROUTING_OVERHEAD
A_total_cm2 = A_subtotal_cm2 + A_overhead_cm2

print(f"\n" + "=" * 70)
print(f"SUBTOTAL (functional blocks):   {A_subtotal_cm2:.1f} cm^2")
print(f"Signal routing + clock (7%):    {A_overhead_cm2:.1f} cm^2")
print(f"TOTAL CHIP AREA:                {A_total_cm2:.1f} cm^2")

chip_side_cm = A_total_cm2 ** 0.5
# frame as INFEASIBLE monolithic equivalent, not a claim.
print(f"\nMonolithic-equivalent (infeasible): would require {chip_side_cm:.1f}-cm hypothetical square die")
print(f"  [INFEASIBLE] {chip_side_cm:.1f} cm exceeds 21.2 cm wafer max -- MUST partition to MCM")
print("=" * 70)

# Compare to constants.py reported value
print(f"\nconstants.py CHIP_SIDE_ideal_cm: {_C.CHIP_SIDE_ideal_cm} cm")
if abs(chip_side_cm - _C.CHIP_SIDE_ideal_cm) > 3.0:
    print(f"[WARN] Floorplan derives {chip_side_cm:.1f} cm; constants.py says "
          f"{_C.CHIP_SIDE_ideal_cm} cm. Delta > 3 cm requires reconciliation.")
else:
    print(f"[OK] Within 3 cm of constants.py canonical.")

print(f"""
  {chip_side_cm:.0f} cm result: Mode C prefill requires MCM or multi-wafer
  integration ({A_mac_total_cm2:.0f} cm^2 compute alone, {MAC_SIDE_um:.0f} um/MAC).
  CHIP_SIDE_ideal_cm = {_C.CHIP_SIDE_ideal_cm} cm is the Mode A decode footprint.

  Mode C options at 450 cm^2 per 300mm wafer:
  (a) {int(A_total_cm2/450)}-die MCM at 450 cm^2 each
  (b) reticle stitching to {chip_side_cm:.0f} cm (max demonstrated: 3-reticle)
  (c) time-tile Mode C' with {A_total_cm2/450:.0f}x penalty
  (d) expanded-domain prefill (2.96x less compute) fits a single die

  Expanded-domain (d) + small MCM (a) gives TTFT 12 s feasible. A single
  ~45-cm-side die is not fab-realizable on 300mm wafers; Cerebras WSE-3 at
  462 cm^2 is the industrial precedent.
""")
