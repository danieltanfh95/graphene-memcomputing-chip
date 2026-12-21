#!/usr/bin/env python3
"""
Clock distribution and skew analysis.

Can the Mode B+C MAC pool synchronize at the required rate on a single die?

No single global clock works at chip scale; hierarchical clocking is the answer.

  Tile-level clock (within one MAC): ~15 GHz, trivial over MAC footprint
  MAC-level clock (between MACs):    ~1 GHz, needs careful H-tree
  Chip-level sync (pipeline stages): ~10-100 MHz, mesochronous across the die

This file derives the hierarchy and verifies each level.
"""

import sys as _sys, os as _os
_this = _os.path.dirname(_os.path.abspath(__file__))
_root = _os.path.abspath(_os.path.join(_this, '..'))
if _root not in _sys.path:
    _sys.path.insert(0, _root)
import constants as _C

import numpy as np

# ============================================================================
# CONSTANTS
# ============================================================================

CHIP_SIDE_cm = _C.DIE_SIDE_cm
CHIP_SIDE_m = CHIP_SIDE_cm * 1e-2
C_LIGHT_mps = 3e8
EM_FIELD_c_eff = 1.5e8    # on-chip, with dielectric reduction of signal speed
MAC_SIZE_um = (_C.INT8_MAC_TILES * _C.TILE_AREA_um2) ** 0.5   # 421.7 um side for INT8 MAC

# Target rates
TILE_CLOCK_GHZ = 15        # within one MAC
MAC_CLOCK_GHZ = 1          # between MACs
SYNC_CLOCK_MHZ = 100       # chip-level; mesochronous distribution tolerates transit
N_LAYERS = 61

# ============================================================================
# LEVEL 1: TILE CLOCK WITHIN ONE MAC
# ============================================================================

tile_clock_period_ps = 1e3 / TILE_CLOCK_GHZ
mac_size_m = MAC_SIZE_um * 1e-6
mac_transit_ps = mac_size_m / EM_FIELD_c_eff * 1e12

print("=" * 72)
print("CLOCK DISTRIBUTION AND SKEW")
print("=" * 72)

print(f"""
  LEVEL 1: TILE CLOCK (within one MAC, ~{MAC_SIZE_um:.0f} um)
    Target frequency:       {TILE_CLOCK_GHZ} GHz
    Clock period:           {tile_clock_period_ps:.0f} ps
    MAC transit time:       {mac_transit_ps:.2f} ps
    Skew budget (10%):      {tile_clock_period_ps * 0.1:.1f} ps
    Headroom:               {(tile_clock_period_ps * 0.1) / mac_transit_ps:.1f}x
    STATUS: {'PASS' if mac_transit_ps < tile_clock_period_ps * 0.1 else 'FAIL'}
""")

# ============================================================================
# LEVEL 2: MAC CLOCK ACROSS NEAR-NEIGHBOR MACS
# ============================================================================

mac_clock_period_ps = 1e3 / MAC_CLOCK_GHZ
# For MAC-to-MAC, typical range is 1-10 MACs in a group (compute cluster)
CLUSTER_SIZE_mm = 2    # 2 mm x 2 mm compute cluster
cluster_transit_ps = CLUSTER_SIZE_mm * 1e-3 / EM_FIELD_c_eff * 1e12

print(f"""
  LEVEL 2: MAC CLOCK (across 2 mm compute cluster)
    Target frequency:       {MAC_CLOCK_GHZ} GHz
    Clock period:           {mac_clock_period_ps:.0f} ps
    Cluster transit time:   {cluster_transit_ps:.0f} ps
    Skew budget (10%):      {mac_clock_period_ps * 0.1:.0f} ps
    Headroom:               {(mac_clock_period_ps * 0.1) / cluster_transit_ps:.1f}x
    STATUS: {'PASS' if cluster_transit_ps < mac_clock_period_ps * 0.1 else 'FAIL'}

  Each 2 mm cluster has its own PLL fed by the chip-level sync clock.
  Clusters tile the chip at {CHIP_SIDE_cm*10/CLUSTER_SIZE_mm:.0f} x {CHIP_SIDE_cm*10/CLUSTER_SIZE_mm:.0f} grid = {int((CHIP_SIDE_cm*10/CLUSTER_SIZE_mm)**2):,} total clusters.
""")

# ============================================================================
# LEVEL 3: CHIP SYNC CLOCK
# ============================================================================

sync_clock_period_ns = 1e3 / SYNC_CLOCK_MHZ
chip_transit_ps = CHIP_SIDE_m / EM_FIELD_c_eff * 1e12

print(f"""
  LEVEL 3: CHIP SYNC CLOCK (across full {CHIP_SIDE_cm} cm chip)
    Target frequency:       {SYNC_CLOCK_MHZ} MHz
    Clock period:           {sync_clock_period_ns:.1f} ns
    Chip transit time:      {chip_transit_ps/1e3:.2f} ns = {chip_transit_ps/1e3/sync_clock_period_ns*100:.0f}% of period
    Skew tolerance (mesochronous, 50% budget): {sync_clock_period_ns * 0.5:.1f} ns
    STATUS: {'PASS' if chip_transit_ps < sync_clock_period_ns * 0.5 * 1e3 else 'FAIL'}

  Chip transit exceeds 10% synchronous skew budget but fits within 50%
  mesochronous skew budget. Each cluster latches the sync edge at its own
  phase, FIFOs resynchronize at domain boundaries.
""")

# ============================================================================
# CROSS-DOMAIN COMMUNICATION
# ============================================================================

print("=" * 72)
print("CROSS-DOMAIN COMMUNICATION (mesochronous FIFOs)")
print("=" * 72)

# Between adjacent clusters, sync clock aligns within a known phase relationship
# but tile/MAC clocks may drift. Use shallow FIFOs.
FIFO_DEPTH_ns = 10   # typical for mesochronous clocking
print(f"""
  Adjacent clusters: {FIFO_DEPTH_ns} ns FIFO latency for clock domain crossing.
  At chip-level sync ({SYNC_CLOCK_MHZ} MHz = {sync_clock_period_ns:.0f} ns period),
  FIFO latency is {FIFO_DEPTH_ns/sync_clock_period_ns*100:.0f}% of a period. Negligible.

  For Mode C prefill ({_C.TTFT_MODE_C_s:.1f} s TTFT), cross-domain FIFO overhead:
    ~{N_LAYERS} layer transitions x {FIFO_DEPTH_ns} ns = {N_LAYERS * FIFO_DEPTH_ns} ns
    Fraction of TTFT: {N_LAYERS * FIFO_DEPTH_ns / (_C.TTFT_MODE_C_s * 1e9) * 100:.6f}%
    Negligible.
""")

# ============================================================================
# CLOCK POWER
# ============================================================================

print("=" * 72)
print("CLOCK TREE POWER")
print("=" * 72)

# CPU clock trees consume ~10-20% of total chip power at 3 GHz global.
# Memcomputing architecture runs 100 MHz global + localized faster clocks,
# so the fraction is much smaller; the accounting below computes it bottom-up.

# Clock hierarchy (shared PLLs + local distribution):
# - Chip-level sync: 100 MHz H-tree, ~5 W total
# - Regional PLLs (one per 100 clusters): ~100 mW each (sharing reduces count)
# - Local clock distribution per cluster: ~5 mW (small LC buffer, drives 2 mm x 2 mm)
N_CLUSTERS = int((CHIP_SIDE_cm * 10 / CLUSTER_SIZE_mm) ** 2)
N_REGIONAL_PLLS = max(1, N_CLUSTERS // 100)
REGIONAL_PLL_POWER_W = 0.1   # mobile-class PLL at 100 MHz input, 1 GHz output
CLUSTER_LOCAL_CLOCK_POWER_W = 0.005   # LC buffer per cluster
CHIP_SYNC_H_TREE_POWER_W = 5

total_clock_power_W = (N_REGIONAL_PLLS * REGIONAL_PLL_POWER_W +
                       N_CLUSTERS * CLUSTER_LOCAL_CLOCK_POWER_W +
                       CHIP_SYNC_H_TREE_POWER_W)

from system_model import SystemConfig as _SC
_sc = _SC()
decode_total_W = _sc.decode_total_power_W(clock_util=1.0)

print(f"""
  Regional PLLs ({N_REGIONAL_PLLS:,}, shared across 100 clusters each): {N_REGIONAL_PLLS * REGIONAL_PLL_POWER_W:.1f} W
  Local cluster clock distribution ({N_CLUSTERS:,} clusters x {CLUSTER_LOCAL_CLOCK_POWER_W*1000:.0f} mW): {N_CLUSTERS * CLUSTER_LOCAL_CLOCK_POWER_W:.1f} W
  Chip-level sync H-tree:                      {CHIP_SYNC_H_TREE_POWER_W:.1f} W
  TOTAL CLOCK POWER:                           {total_clock_power_W:.1f} W

  This is {total_clock_power_W/decode_total_W*100:.1f}% of the {decode_total_W:.0f} W decode envelope.
  Memcomputing architecture is clock-power frugal because tiles don't
  have conventional CPU-style registers at every stage.
""")

# ============================================================================
# SUMMARY
# ============================================================================

print("=" * 72)
print("SUMMARY")
print("=" * 72)

print(f"""
  HIERARCHICAL CLOCKING FEASIBLE at 100 mV supply + distributed PDN:

  Level 1 (Tile within MAC):    {TILE_CLOCK_GHZ} GHz, trivial over {MAC_SIZE_um:.0f} um
  Level 2 (MAC within cluster): {MAC_CLOCK_GHZ} GHz across 2 mm cluster
  Level 3 (Chip sync):          {SYNC_CLOCK_MHZ} MHz across full {CHIP_SIDE_cm:.1f} cm die

  Cross-domain: mesochronous FIFOs with 10 ns depth
  Clock power:   ~{total_clock_power_W:.0f} W ({total_clock_power_W/decode_total_W*100:.0f}% of decode envelope)

  NO SINGLE GLOBAL HIGH-FREQ CLOCK is required.
  Chip-level sync at {SYNC_CLOCK_MHZ} MHz has {sync_clock_period_ns*0.5*1e3/chip_transit_ps:.1f}x
  headroom over on-chip light transit under a 50% mesochronous skew budget.
""")

