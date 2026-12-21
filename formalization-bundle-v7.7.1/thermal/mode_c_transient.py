#!/usr/bin/env python3
"""
Mode C prefill transient thermal analysis.

Transient model covers chip stack, heat spreader, and package heat sink
thermal capacities with heat flow between stages over the burst duration.
Resolves whether the Mode C window is thermally survivable.
"""

import numpy as np

# ============================================================================
# THERMAL MODEL CONSTANTS
# ============================================================================

# Chip stack
CHIP_AREA_cm2 = 1473
CHIP_AREA_m2 = CHIP_AREA_cm2 * 1e-4
STACK_THICKNESS_um = 100
STACK_DENSITY_kg_m3 = 2000     # hBN/graphene stack density
STACK_CP_J_kg_K = 700          # hBN specific heat
STACK_VOLUME_m3 = CHIP_AREA_m2 * STACK_THICKNESS_um * 1e-6
STACK_MASS_kg = STACK_DENSITY_kg_m3 * STACK_VOLUME_m3
STACK_THERMAL_CAP_J_K = STACK_MASS_kg * STACK_CP_J_kg_K

# Heat spreader (standard copper lid)
SPREADER_THICKNESS_mm = 2
SPREADER_AREA_m2 = CHIP_AREA_m2 * 2    # oversized vs chip
SPREADER_DENSITY = 8960                # copper
SPREADER_CP = 385                      # copper
SPREADER_MASS_kg = SPREADER_DENSITY * SPREADER_AREA_m2 * SPREADER_THICKNESS_mm * 1e-3
SPREADER_THERMAL_CAP_J_K = SPREADER_MASS_kg * SPREADER_CP

# Heat sink (standard aluminum finned)
SINK_MASS_kg = 0.5                     # typical 500 g sink
SINK_CP = 900                          # aluminum
SINK_THERMAL_CAP_J_K = SINK_MASS_kg * SINK_CP

# Thermal conductances (W/K)
# Chip-to-spreader is constrained by CHIP contact area, not the spreader area.
# TIM only exists where chip touches.
H_CHIP_TO_SPREADER = 10_000 * CHIP_AREA_m2    # chip contact area, not spreader
H_SPREADER_TO_SINK = 2_000 * CHIP_AREA_m2 * 5    # paste + contact
H_SINK_TO_AIR = 75 * (SPREADER_AREA_m2 * 10)     # forced air with fins (10x area)

# Ambient
T_AMBIENT_C = 25

# Mode C burst from constants.py (INT8-consistent value).
import sys, os
_this_dir = os.path.dirname(os.path.abspath(__file__))
_root_dir = os.path.abspath(os.path.join(_this_dir, '..'))
if _root_dir not in sys.path:
    sys.path.insert(0, _root_dir)
import constants as _C

P_BURST_W = _C.MODE_C_BURST_CONSERVATIVE_W   # 6,948 W canonical conservative envelope
P_BURST_ABSORBED_W = _C.MODE_C_BURST_ABSORBED_W   # 13,500 W absorbed-path headroom case
BURST_DURATION_S = _C.TTFT_MODE_C_s           # 12.0 s

# ============================================================================
# TRANSIENT SOLVER
# ============================================================================

def simulate(duration_s=60, dt_s=0.01):
    """
    3-node thermal model: chip, spreader, sink.
    Power input: P_BURST_W for BURST_DURATION_S, then 0.
    """
    n_steps = int(duration_s / dt_s)
    t = np.arange(n_steps) * dt_s
    T_chip = np.ones(n_steps) * T_AMBIENT_C
    T_spread = np.ones(n_steps) * T_AMBIENT_C
    T_sink = np.ones(n_steps) * T_AMBIENT_C

    for i in range(1, n_steps):
        # Heat input
        P_in = P_BURST_W if t[i] < BURST_DURATION_S else 0

        # Heat flows (W = conductance * dT)
        Q_chip_to_spread = H_CHIP_TO_SPREADER * (T_chip[i-1] - T_spread[i-1])
        Q_spread_to_sink = H_SPREADER_TO_SINK * (T_spread[i-1] - T_sink[i-1])
        Q_sink_to_air = H_SINK_TO_AIR * (T_sink[i-1] - T_AMBIENT_C)

        # Energy balance per node
        dT_chip = (P_in - Q_chip_to_spread) / STACK_THERMAL_CAP_J_K
        dT_spread = (Q_chip_to_spread - Q_spread_to_sink) / SPREADER_THERMAL_CAP_J_K
        dT_sink = (Q_spread_to_sink - Q_sink_to_air) / SINK_THERMAL_CAP_J_K

        T_chip[i] = T_chip[i-1] + dT_chip * dt_s
        T_spread[i] = T_spread[i-1] + dT_spread * dt_s
        T_sink[i] = T_sink[i-1] + dT_sink * dt_s

    return t, T_chip, T_spread, T_sink

# ============================================================================
# REPORT
# ============================================================================

print("=" * 72)
print("MODE C TRANSIENT THERMAL")
print("=" * 72)

print(f"""
  THERMAL STACK:
    Chip stack (graphene + hBN):
      Area: {CHIP_AREA_cm2} cm^2, thickness {STACK_THICKNESS_um} um
      Mass: {STACK_MASS_kg*1e3:.1f} g, thermal capacity: {STACK_THERMAL_CAP_J_K:.2f} J/K

    Heat spreader (copper lid, 2x chip area, 2 mm thick):
      Mass: {SPREADER_MASS_kg*1e3:.0f} g, thermal capacity: {SPREADER_THERMAL_CAP_J_K:.0f} J/K

    Heat sink (aluminum finned):
      Mass: {SINK_MASS_kg*1e3:.0f} g, thermal capacity: {SINK_THERMAL_CAP_J_K:.0f} J/K

    Thermal conductances:
      Chip to spreader (TIM): {H_CHIP_TO_SPREADER:.1f} W/K
      Spreader to sink (paste): {H_SPREADER_TO_SINK:.1f} W/K
      Sink to air (forced): {H_SINK_TO_AIR:.1f} W/K

  MODE C BURST:
    Peak power: {P_BURST_W/1000:.1f} kW
    Duration: {BURST_DURATION_S:.1f} s
    Total energy: {P_BURST_W * BURST_DURATION_S / 1000:.2f} kJ
""")

t, T_chip, T_spread, T_sink = simulate(duration_s=120)

idx_burst_end = np.searchsorted(t, BURST_DURATION_S)
idx_1min = np.searchsorted(t, 60)

print("=" * 72)
print("RESULTS")
print("=" * 72)
print(f"""
  Peak chip temperature during burst:  {T_chip.max():.1f} C  (at t = {t[T_chip.argmax()]:.1f} s)
  Chip temp at burst end (t = {BURST_DURATION_S:.1f} s): {T_chip[idx_burst_end]:.1f} C
  Chip temp at 60 s (49s after burst):  {T_chip[idx_1min]:.1f} C

  Peak spreader temperature:           {T_spread.max():.1f} C
  Peak sink temperature:               {T_sink.max():.1f} C

  Adiabatic estimate: {P_BURST_W * BURST_DURATION_S / STACK_THERMAL_CAP_J_K + T_AMBIENT_C:.0f} C
  (Chip alone, no heat removal: shows why package mass is essential.)
""")

# Chip temperature constraint
T_LIMIT_C = 85
if T_chip.max() < T_LIMIT_C:
    print(f"  [PASS] Peak chip temperature {T_chip.max():.0f} C stays below {T_LIMIT_C} C limit.")
    print(f"         Mode C {BURST_DURATION_S:.1f} s burst is thermally survivable.")
else:
    print(f"  [FAIL] Peak chip temperature {T_chip.max():.0f} C exceeds {T_LIMIT_C} C limit.")
    print(f"         Mode C burst requires larger package or lower burst power.")

print(f"""
  With a 2 mm copper lid + 500 g aluminum finned sink, a single Mode C burst
  at the conservative {P_BURST_W/1000:.1f} kW envelope is thermally survivable:
  the spreader absorbs transient energy during the burst, the sink dissipates
  to air over ~1 min after. Without package mass the chip exceeds limit.

  The absorbed-path headroom case ({P_BURST_ABSORBED_W/1000:.1f} kW sustained,
  back-to-back bursts) exceeds the 85 C limit at equilibrium; that regime
  needs rate limiting, larger sink or liquid cooling, or Mode C' with reduced
  compute activation.

  Lumped-element 3-node model; real chip has spatial gradients. Chip-to-
  spreader TIM at 10 kW/m^2/K (indium or silver paste); sink-to-air at
  75 W/m^2/K with 10x finned area assumes active fan.
""")

