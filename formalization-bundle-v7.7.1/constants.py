#!/usr/bin/env python3
"""
Canonical physical + process constants for the graphene memcomputing chip.
Any claim in README must match these values.
"""

# ============================================================================
# WORKLOAD (DeepSeek-V3.1)
# ============================================================================

N_PARAMS_TOTAL = 671e9
PARAMS_ACTIVE = 37e9
N_LAYERS = 61
N_HEADS = 128
HEAD_DIM = 128
MLA_r_KV = 512
MLA_d_RoPE = 64
CONTEXT = 128 * 1024
VOCAB_SIZE = 129280

TOKENS_PER_SEC_TARGET = 100
TMAC = 115e12
CLOCK_HZ = 1e9                      # 1 GHz MAC-level clock

# ============================================================================
# DEVICE (paper)
# ============================================================================

E_PER_CALL_aJ = 6.6
TILES_PER_NAND = 14
NAND_PER_MUX = 4

# ============================================================================
# MAC IMPLEMENTATIONS
# ============================================================================

# INT8 MAC canonical: Wallace tree 8x8 signed + Kogge-Stone 32-bit + DFFs.
# yosys abc -g NAND on hdl/wallace_mac.v gives 731 NAND + 341 NOT + 33 DFF×6
# = 1,270 NAND-equiv -> 17,780 tiles. The Verilog is the ground-truth oracle.
INT8_MAC_NANDS = 1270
INT8_MAC_TILES = INT8_MAC_NANDS * TILES_PER_NAND  # 17,780 - yosys oracle

# FP8 MAC wide-product (hdl/fp8_mac_design.py)
FP8_MAC_NANDS = 2016
FP8_MAC_TILES = FP8_MAC_NANDS * TILES_PER_NAND  # 28224

# Construction default: INT8 (smaller, adequate per-tensor scaling)
TILES_PER_MAC = INT8_MAC_TILES

# ============================================================================
# CHIP GEOMETRY (with via redundancy)
# ============================================================================

# Core chip (NV adapter, 1 sequence, 10 um^2/tile, pre-via-redundancy)
CHIP_AREA_cm2 = 1473
CHIP_SIDE_cm = 38.4
CHIP_TILES = 14.731e12
TILE_AREA_um2 = 10
N_FUNCTIONAL_LAYERS = 1000

# With 3x via redundancy: +40% area
CHIP_AREA_ideal_cm2 = 2063          # 1473 * 1.4 - IDEAL footprint, NOT fab-realizable
CHIP_SIDE_ideal_cm = 45.4           # sqrt(2063) - exceeds all current wafers

# canonical: wafer-realizable geometry
import math
WAFER_300mm_AREA_cm2 = math.pi * 15**2       # 706.9 cm^2 total wafer area
MAX_DIE_SQUARE_cm2 = (30 / math.sqrt(2))**2  # 450.0 cm^2 inscribed square
MAX_DIE_SIDE_cm = 30 / math.sqrt(2)          # 21.2 cm
CEREBRAS_WSE3_cm2 = 462.25                   # closest industrial precedent

# canonical die budget: 450 cm^2 (safe margin below 462 WSE)
DIE_AREA_cm2 = 450
DIE_SIDE_cm = DIE_AREA_cm2 ** 0.5            # 21.2 cm

# ============================================================================
# PERIPHERY (derating + ADC amortization)
# ============================================================================

# Periphery derating values with the ADC term accounted separately (ADC fires
# at MAC output, not per primitive), matching periphery_circuit_design.py with
# zeroed adc_energy_aJ in the per-primitive derating aggregate:
PERIPHERY_DERATE_AGGRESSIVE = 6.1
PERIPHERY_DERATE_OPTIMISTIC = 6.5
PERIPHERY_DERATE_CONSERVATIVE = 9.6
PERIPHERY_DERATE_PESSIMISTIC = 35.5
PERIPHERY_DERATE_DEFAULT = PERIPHERY_DERATE_CONSERVATIVE

ADC_BITS = 8
# End-to-end per 8-bit conversion: SAR comparator core (~10 fJ) + reference
# ladder + switching + output driver. One conversion per MAC output;
# 17,780x automatic amortization over primitive f_G calls.
ADC_ENERGY_PER_CONVERSION_fJ = 80.0
ADC_ENERGY_PER_COMPARATOR_fJ = 10.0   # SAR comparator core cost (8 per conversion)
# Aggregate at 115 TMAC/s: 80 fJ * 1 conversion/MAC * 115e12 = 9.2 W.
ADC_POWER_W = 9.2

# Softmax
SOFTMAX_POWER_MIDDLE_W = 19.0

# Memory + IO baseline
MEMORY_IO_POWER_W = 15.0

# Clock power (device/clock_distribution.py): scaled to chip area, activation-dependent
CLOCK_POWER_FULL_UTIL_W = 309       # 2063 cm^2 MCM chip at full util
# CLOCK_POWER_GATED_W: full 2063 cm^2 MCM at 20% utilization.
# Decode mode runs on a single 450 cm^2 die, not the full MCM.
# Use decode_total_W for the correct decode power value.
CLOCK_POWER_GATED_W = 62            # 2063 cm^2 MCM at 20% util; DO NOT use for decode
CLOCK_POWER_MODE_C_W = 192          # Mode C prefill: 62% average util
                                    #   (WL banks 100% + AT pool 60% weighted
                                    #   by pool size; see mode_c_schedule.py)

# ============================================================================
# WORKLOAD BREAKDOWN
# ============================================================================
# Compressed-domain (absorbed) MLA: (r_KV + d_RoPE) + r_KV = 576+512 = 1088
#   MACs per (causal position, head, layer)
# Expanded-domain:                  (HEAD_DIM + d_RoPE) + HEAD_DIM = 320
#   MACs per (position, head, layer)
# Causal: token t attends to positions 1..t. Total over t=1..N = N(N+1)/2 pairs.

ATTN_MACS_PER_POS_ABSORBED = (MLA_r_KV + MLA_d_RoPE) + MLA_r_KV   # 1088
ATTN_MACS_PER_POS_EXPANDED = (HEAD_DIM + MLA_d_RoPE) + HEAD_DIM   # 320

_causal_pairs = CONTEXT * (CONTEXT + 1) // 2      # ~8.59e9 for 128K
WORKLOAD_ATTENTION_ABSORBED = N_LAYERS * N_HEADS * ATTN_MACS_PER_POS_ABSORBED * _causal_pairs
WORKLOAD_ATTENTION_EXPANDED = N_LAYERS * N_HEADS * ATTN_MACS_PER_POS_EXPANDED * _causal_pairs

# Weight MACs: PARAMS_ACTIVE * CONTEXT = 37e9 * 131072 = 4.85e15
WORKLOAD_WEIGHT_PREFILL = int(PARAMS_ACTIVE * CONTEXT)

# Total prefill workload
WORKLOAD_PREFILL_ABSORBED = WORKLOAD_ATTENTION_ABSORBED + WORKLOAD_WEIGHT_PREFILL  # 7.78e16
WORKLOAD_PREFILL_EXPANDED = WORKLOAD_ATTENTION_EXPANDED + WORKLOAD_WEIGHT_PREFILL  # 2.63e16
PREFILL_EXPANDED_SPEEDUP = WORKLOAD_PREFILL_ABSORBED / WORKLOAD_PREFILL_EXPANDED

# ============================================================================
# DEPLOYMENT MODES
# ============================================================================

MAC_UNITS_MODE_A = 115_048

# Mode C hybrid pool sizing.
# Pool must satisfy W_AT / (POOL * CLOCK * TTFT) <= 1.
# At 7.30e16 MACs, 6.08M pool, 1 GHz, 12 s: utilization = 100%, no margin.
# To hit 12 s with margin, pool must be larger OR workload smaller.
#   (a) Absorbed with headroom: AT pool = 7.5M, TTFT 12 s, utilization 81%
#   (b) Expanded-domain: AT pool = 2.24M, TTFT 12 s, utilization 81%
#   (c) Absorbed with longer TTFT: AT pool = 6.08M, TTFT 15 s (causal lower bound)
MAC_UNITS_WEIGHT_LAYER_LOCAL = 404_186     # 6626 per layer x 61 layers
MAC_UNITS_ATTENTION_POOL_ABSORBED_IDEAL = 6_081_079   # absorbed-workload pool at ideal footprint
# Alternatives:
MAC_UNITS_ATTENTION_POOL_ABSORBED = 7_500_000   # 81% utilization headroom
MAC_UNITS_ATTENTION_POOL_EXPANDED = 2_240_000   # 2.63e16 at 12 s, 81% util
# canonical: expanded-domain prefill as preferred path
MAC_UNITS_ATTENTION_POOL = MAC_UNITS_ATTENTION_POOL_EXPANDED
MAC_UNITS_MODE_BC = MAC_UNITS_WEIGHT_LAYER_LOCAL + MAC_UNITS_ATTENTION_POOL  # 2.64M

# TTFT values
TTFT_MODE_A_s = 677        # 7.78e16 / (115,048 x 1e9)
TTFT_MODE_C_s = 12.0       # workload / pool at 1 GHz
TTFT_MODE_C_CAUSAL_LB_s = 15.0   # schedule lower bound under constant-rate admission

# Mode C burst power.
# MODE_C_BURST_CONSERVATIVE_W is derived from SystemConfig.prefill_total_power_avg_W():
# 6947.7 W = compute + softmax + ADC + memory + area-scaled clock at 62% utilisation
# over the full MCM chip area.
MODE_C_BURST_ABSORBED_W = 13_500       # absorbed path with 6.5M pool
MODE_C_BURST_EXPANDED_UNACCOUNTED_W = 4_600  # back-of-envelope (omitted ADC + softmax); not canonical
MODE_C_BURST_CONSERVATIVE_W = 6_948     # canonical: SystemConfig.prefill_total_power_avg_W()

# ============================================================================
# BASELINES
# ============================================================================

SILICON_2DGX_H100_kW = 20.4       # raw max rated, no PUE

# ============================================================================
# POWER BUDGET (non-overlapping; each contribution counted once)
# ============================================================================

def decode_compute_W(derating=PERIPHERY_DERATE_DEFAULT):
    """Pure compute power: TMAC * tiles * energy * derating. No overlaps."""
    return TMAC * TILES_PER_MAC * E_PER_CALL_aJ * 1e-18 * derating

def decode_total_W(derating=PERIPHERY_DERATE_DEFAULT, clock_util=0.2):
    """Decode total with clock, softmax, ADC, memory. Each counted ONCE.

    Clock scales with the decode-mode chip area (450 cm^2 single die),
    not the full MCM area (2063 cm^2). Decode runs on one die.
    """
    compute = decode_compute_W(derating)
    # Decode-mode chip: single 450 cm^2 die (not the 2063 cm^2 MCM).
    # Baseline CLOCK_POWER_FULL_UTIL_W = 309 W is for 2063 cm^2 at full utilisation.
    DECODE_CHIP_AREA_cm2 = 450.0
    MCM_AREA_cm2 = 2063.0
    clock = CLOCK_POWER_FULL_UTIL_W * (DECODE_CHIP_AREA_cm2 / MCM_AREA_cm2) * clock_util
    return compute + SOFTMAX_POWER_MIDDLE_W + ADC_POWER_W + MEMORY_IO_POWER_W + clock

if __name__ == "__main__":
    print(f"canonical CONSTANTS")
    print(f"=" * 60)
    print(f"INT8 MAC tiles:       {INT8_MAC_TILES:,}")
    print(f"FP8 MAC tiles:        {FP8_MAC_TILES:,}")
    print(f"Chip area (base):     {CHIP_AREA_cm2} cm^2")
    print(f"Chip area (ideal footprint, not fab-realizable): {CHIP_AREA_ideal_cm2} cm^2")
    print(f"Chip side (ideal footprint, not fab-realizable): {CHIP_SIDE_ideal_cm} cm")
    print(f"TMAC/s:               {TMAC/1e12}")
    print(f"Per call:             {E_PER_CALL_aJ} aJ")
    print(f"Mode C MAC units:     {MAC_UNITS_MODE_BC:,}")
    print(f"TTFT Mode A/B:        {TTFT_MODE_A_s} s")
    print(f"TTFT Mode C:          {TTFT_MODE_C_s} s")
    print(f"Mode C burst (cons.): {MODE_C_BURST_CONSERVATIVE_W} W")
    print(f"Silicon baseline:     {SILICON_2DGX_H100_kW} kW")
    print(f"=" * 60)
    print(f"DECODE COMPUTE at conservative derating: {decode_compute_W():.1f} W")
    print(f"DECODE TOTAL at 20% clock utilization:    {decode_total_W():.1f} W")
    print(f"DECODE TOTAL at 100% clock utilization:   {decode_total_W(clock_util=1.0):.1f} W")
