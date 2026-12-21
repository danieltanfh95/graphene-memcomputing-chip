#!/usr/bin/env python3
"""
Conversion amortization derived from signal path.

Shared-converter accounting assigns one ADC decision to every 562 primitive
calls on a count basis, but sharing a converter reduces converter COUNT and
does not reduce energy per DECISION unless one conversion serves many
primitive calls. The derivation below traces where ADC decisions actually
happen in the signal path:

1. INTRA-NAND restoration: handled by Schmitt tiles that are COUNTED IN the
   paper's 14-tile NAND (2 of 14 are Schmitt restoration). Energy already in
   paper's 92 aJ per NAND.

2. INTER-NAND cascade: within a MAC block, NAND outputs cascade through
   restoration as part of normal propagation. NO external ADC decision.

3. MAC OUTPUT to storage/routing: the final MAC result needs to be converted
   to an 8-bit digital value to be stored in memory or routed to next layer.
   One 8-bit ADC per MAC output. 8 comparator decisions per MAC output.

4. KV CACHE READS: compressed-domain MLA reads from KV cache produce digital
   values; no ADC decisions on the read path (ADC happened at WRITE).

So the REAL ratio is:
  ADC decisions per primitive call = (8 decisions per MAC output) / (N_tiles per MAC)
                                    = 8 / 17780
                                    = 3.4e-4 decisions per primitive call

This is MUCH smaller than the 1/562 counting-sharing ratio. ADC decisions
amortize BETTER on the signal-path derivation than on the sharing ratio alone.

The sharing-reduces-count argument applies to physical converter area, not
energy per decision. For 115 TMAC/s workload with 1 decision per 17,780
primitive calls, total ADC decisions = 115e12 x 8 = 920 Gdecisions/sec.
Physical converter count depends on how many can be serviced by one SAR ADC
at 1 GS/s: 920 Gdecisions / 1 Gdec/sec = 920 physical ADCs.
"""

import sys as _sys, os as _os
_this = _os.path.dirname(_os.path.abspath(__file__))
_root = _os.path.abspath(_os.path.join(_this, '..'))
if _root not in _sys.path:
    _sys.path.insert(0, _root)
import constants as _C

# ============================================================================
# SIGNAL PATH BREAKDOWN
# ============================================================================

# Paper's 14-tile NAND composition (Section 2)
TILES_PER_NAND = 14
RESTORATION_TILES_PER_NAND = 2   # Schmitt restoration pair
COMPOSER_TILES_PER_NAND = 12     # f_G composer

# INT8 MAC composition (Baugh-Wooley 8x8 + Kogge-Stone 32-bit)
NANDS_PER_MAC = _C.INT8_MAC_NANDS  # 1,270 (yosys oracle)
TILES_PER_MAC = NANDS_PER_MAC * TILES_PER_NAND   # 17,780

# ADC specification
ADC_BITS = _C.ADC_BITS
ADC_ENERGY_PER_COMPARATOR_fJ = _C.ADC_ENERGY_PER_COMPARATOR_fJ   # SAR comparator core
COMPARATOR_DECISIONS_PER_ADC = ADC_BITS

# ============================================================================
# DERIVE ADC EVENT RATE
# ============================================================================

# For each MAC output, one ADC conversion to 8-bit digital
# No ADC decisions internal to the MAC (NAND cascade uses analog-domain Schmitt)
ADC_DECISIONS_PER_MAC = COMPARATOR_DECISIONS_PER_ADC   # 8 comparator ops per MAC output

# Per primitive f_G call (unit of paper's energy accounting):
ADC_DECISIONS_PER_PRIMITIVE = ADC_DECISIONS_PER_MAC / TILES_PER_MAC   # ~3.4e-4

# Energy per primitive call from ADC:
E_ADC_PER_PRIMITIVE_aJ = ADC_DECISIONS_PER_PRIMITIVE * ADC_ENERGY_PER_COMPARATOR_fJ * 1e3   # fJ -> aJ

# ============================================================================
# PHYSICAL ADC COUNT
# ============================================================================

TMAC = _C.TMAC
MAC_OUTPUTS_PER_SEC = TMAC   # one output per MAC
ADC_DECISIONS_PER_SEC = MAC_OUTPUTS_PER_SEC * COMPARATOR_DECISIONS_PER_ADC

# At 1 GS/s per SAR ADC:
ADC_SAMPLE_RATE_PER_UNIT = 1e9
PHYSICAL_ADC_COUNT = int(ADC_DECISIONS_PER_SEC / ADC_SAMPLE_RATE_PER_UNIT)

# ============================================================================
# REPORT
# ============================================================================

print("=" * 72)
print("CONVERSION AMORTIZATION FROM SIGNAL PATH")
print("=" * 72)

print(f"""
  SIGNAL PATH (from paper Section 2 and INT8 MAC composition):

  Layer 0 - Primitive f_G call: pure analog, no quantization
  Stage 1 - NAND tile (14 primitives):
    12 composer tiles produce an analog output
    2 Schmitt restoration tiles snap to +/-0.66 analog binary levels
    NO EXTERNAL ADC per NAND. Restoration cost is in paper's 92 aJ per NAND.
  Stage 2 - NAND cascade within a MAC block:
    Analog propagation from NAND to NAND. Schmitt restoration between stages.
    NO EXTERNAL ADC within MAC compute.
  Stage 3 - MAC OUTPUT to storage/routing:
    One 8-bit ADC conversion per MAC output.
    {COMPARATOR_DECISIONS_PER_ADC} comparator decisions per conversion.
    {ADC_ENERGY_PER_COMPARATOR_fJ} fJ per comparator decision.

  ADC EVENT RATE:
    Per MAC output:     {COMPARATOR_DECISIONS_PER_ADC} comparator decisions
    Per primitive call: {ADC_DECISIONS_PER_PRIMITIVE:.2e} decisions (amortized across MAC tiles)

  ADC ENERGY PER PRIMITIVE CALL:
    {ADC_DECISIONS_PER_PRIMITIVE:.2e} decisions x {ADC_ENERGY_PER_COMPARATOR_fJ} fJ/decision = {E_ADC_PER_PRIMITIVE_aJ:.2f} aJ per primitive call

  Compared to bare {_C.E_PER_CALL_aJ} aJ: ADC adds {E_ADC_PER_PRIMITIVE_aJ/_C.E_PER_CALL_aJ*100:.1f}% to per-call energy.
""")

print("=" * 72)
print("PHYSICAL CONVERTER COUNT")
print("=" * 72)

_full_adc_chip_W = TMAC * _C.ADC_ENERGY_PER_COMPARATOR_fJ * 1e-15 * _C.INT8_MAC_TILES
print(f"""
  At {TMAC/1e12:.0f} TMAC/s workload:
    MAC outputs per second: {MAC_OUTPUTS_PER_SEC:.2e}
    Comparator decisions per second: {ADC_DECISIONS_PER_SEC:.2e}

  Assuming SAR ADC at 1 GS/s per physical unit: required physical ADC count is {PHYSICAL_ADC_COUNT:,} units.

  At ~5,000 tiles per 8-bit ADC (standard CMOS process scaling): total ADC area {PHYSICAL_ADC_COUNT * 5000:,} tiles, fraction of chip (vs {_C.CHIP_TILES/1e12:.0f}T tiles) {PHYSICAL_ADC_COUNT * 5000 / _C.CHIP_TILES * 100:.5f}%. Trivial area impact.

  The challenge is routing comparator decisions through a hierarchy that doesn't bottleneck. A conservative design routing every analog signal through a full ADC would draw approximately {_full_adc_chip_W/1000:.1f} kW at {_C.ADC_ENERGY_PER_COMPARATOR_fJ} fJ per primitive. Signal-path analysis shows MAC-level amortization is natural.
""")

# ============================================================================
# AGGREGATE ADC POWER
# ============================================================================

print("=" * 72)
print("AGGREGATE ADC POWER")
print("=" * 72)

from system_model import SystemConfig as _SC2
_sc2 = _SC2()
_decode_compute_W = _sc2.decode_compute_W()
_softmax_W = _C.SOFTMAX_POWER_MIDDLE_W
_mem_W = _C.MEMORY_IO_POWER_W
P_ADC_W = ADC_DECISIONS_PER_SEC * ADC_ENERGY_PER_COMPARATOR_fJ * 1e-15
print(f"""
  Decisions per second: {ADC_DECISIONS_PER_SEC:.2e}
  Energy per decision: {ADC_ENERGY_PER_COMPARATOR_fJ} fJ
  Aggregate ADC power: {P_ADC_W:.2f} W
  Chip power (decode envelope, canonical conservative derating):
    {_decode_compute_W:.0f} (compute) + {_softmax_W:.0f} (softmax) + {P_ADC_W:.0f} (ADC) + {_mem_W:.0f} (memory) = {_decode_compute_W + _softmax_W + P_ADC_W + _mem_W:.0f} W
""")

