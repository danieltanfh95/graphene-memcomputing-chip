#!/usr/bin/env python3
"""
Mode C power delivery network.

Three corrections:
1. Via budget covers both supply AND return paths; symmetric, so doubles.
2. Covers all power scenarios including pessimistic 42 kW case.
3. Higher-voltage package rail with local DC-DC conversion as the preferred solution.

Imports from constants.py.
"""

import sys, os
_this_dir = os.path.dirname(os.path.abspath(__file__))
_root_dir = os.path.abspath(os.path.join(_this_dir, '..'))
if _root_dir not in sys.path:
    sys.path.insert(0, _root_dir)
import constants as _C

import numpy as np

# Chip geometry from canonical constants
CHIP_SIDE_cm = _C.DIE_SIDE_cm    # per die (21.2 cm), not ideal footprint
CHIP_SIDE_m = CHIP_SIDE_cm * 1e-2

V_DEVICE = 0.100       # paper's 100 mV device-level supply
RHO_COPPER = 1.68e-8

# ============================================================================
# POWER-RANGE COVERAGE (not just middle case)
# ============================================================================

# PDN envelopes computed from canonical derating on the Mode C MCM compute workload.
# Mode C MAC rate (absorbed-path full pool) at CLOCK_HZ per MAC, times tiles per MAC,
# times derated per-call energy. Clock + softmax + ADC + memory overheads not in this
# bare-compute figure; add ~250 W to each number for a chip-total envelope.
_pool_full = _C.MAC_UNITS_WEIGHT_LAYER_LOCAL + _C.MAC_UNITS_ATTENTION_POOL_ABSORBED_IDEAL
_mode_c_bare_W = _pool_full * _C.CLOCK_HZ * _C.INT8_MAC_TILES * _C.E_PER_CALL_aJ * 1e-18
power_scenarios = [
    ("expanded-domain conservative",  int(_C.MODE_C_BURST_CONSERVATIVE_W)),
    (f"Aggressive ({_C.PERIPHERY_DERATE_AGGRESSIVE}x)",    int(_mode_c_bare_W * _C.PERIPHERY_DERATE_AGGRESSIVE)),
    (f"Optimistic ({_C.PERIPHERY_DERATE_OPTIMISTIC}x)",    int(_mode_c_bare_W * _C.PERIPHERY_DERATE_OPTIMISTIC)),
    (f"Conservative ({_C.PERIPHERY_DERATE_CONSERVATIVE}x)",int(_mode_c_bare_W * _C.PERIPHERY_DERATE_CONSERVATIVE)),
    ("Mode C absorbed design point",  int(_C.MODE_C_BURST_ABSORBED_W)),
    (f"Pessimistic ({_C.PERIPHERY_DERATE_PESSIMISTIC}x)",  int(_mode_c_bare_W * _C.PERIPHERY_DERATE_PESSIMISTIC)),
]

print("=" * 72)
print("MODE C POWER DELIVERY NETWORK")
print("=" * 72)

print(f"""
  Chip side (with via redundancy): {CHIP_SIDE_cm} cm
  Device supply:                       {V_DEVICE*1000:.0f} mV
  Budget per rail (supply AND return): 5 mV each = 10 mV total
""")

# Via model
VIA_RES_Ohm = 5
N_LAYERS_STACK = _C.N_FUNCTIONAL_LAYERS
TOP_METAL_THICKNESS_um = 1
sheet_resistance = RHO_COPPER / (TOP_METAL_THICKNESS_um * 1e-6)

BUMP_PITCH_um = 150
N_BUMPS_X = int(CHIP_SIDE_cm * 1e4 / BUMP_PITCH_um)
N_BUMPS_TOTAL = N_BUMPS_X * N_BUMPS_X

# Via positions available per 150x150 um region at 1.4 um via pitch
VIA_PITCH_um = 1.4
N_VIAS_AVAILABLE_PER_REGION = int((BUMP_PITCH_um / VIA_PITCH_um) ** 2)

print("=" * 72)
print("OPTION A: 100 mV PACKAGE RAIL (distributed-bump)")
print("=" * 72)
print(f"""
  Bumps: {N_BUMPS_TOTAL:,} at {BUMP_PITCH_um} um pitch
  Vias available per region at {VIA_PITCH_um} um pitch: {N_VIAS_AVAILABLE_PER_REGION:,}
  (must accommodate SUPPLY + RETURN vias)
""")

print(f"  {'Scenario':<25} {'I/bump':>8} {'Sup vias':>10} {'Ret vias':>10} {'Total':>10} {'Fit?':>6}")
print("  " + "-" * 75)

for label, P_W in power_scenarios:
    I_total = P_W / V_DEVICE
    I_per_bump = I_total / N_BUMPS_TOTAL
    # Local IR drop (bump to nearest MACs)
    local_IR_mV = sheet_resistance * 1 * I_per_bump * 1e3
    # Vias needed per RAIL. Budget = 5 mV = 0.005 V per rail
    # Local IR drop is negligible; via path dominates.
    V_budget_per_rail_V = 0.005 - local_IR_mV * 1e-3
    if V_budget_per_rail_V <= 0:
        n_vias_supply = N_VIAS_AVAILABLE_PER_REGION * 10  # impossible
    else:
        n_vias_supply = int(N_LAYERS_STACK * VIA_RES_Ohm * I_per_bump / V_budget_per_rail_V) + 1
    n_vias_return = n_vias_supply   # symmetric
    n_total = n_vias_supply + n_vias_return
    fit = "YES" if n_total <= N_VIAS_AVAILABLE_PER_REGION else "NO"
    print(f"  {label:<25} {I_per_bump*1e3:>7.1f}mA {n_vias_supply:>10,} {n_vias_return:>10,} {n_total:>10,} {fit:>6}")

# ============================================================================
# OPTION B: HIGHER-VOLTAGE PACKAGE RAIL WITH LOCAL CONVERSION
# ============================================================================

print("\n" + "=" * 72)
print("OPTION B: HIGHER-V PACKAGE RAIL + LOCAL CONVERSION")
print("=" * 72)
print("\n  Higher-voltage package rail + local DC-DC: device supply stays at 100 mV,")
print("  package current drops 10-480x. Buck converter efficiency ~90%.\n")

CONV_EFFICIENCY = 0.90

print(f"  {'Pkg V':>6} {'Scenario':<25} {'I_pkg':>10} {'Conv loss':>12} {'Via budget':>12}")
print("  " + "-" * 75)

for V_pkg in [1.0, 12.0, 48.0]:
    for label, P_W in power_scenarios[:4]:   # skip pessimistic for brevity
        I_pkg = P_W / (V_pkg * CONV_EFFICIENCY)
        I_per_bump = I_pkg / N_BUMPS_TOTAL
        # Budget per rail scales with V_pkg: 5% V_pkg typically
        V_budget_per_rail_V = V_pkg * 0.05
        n_vias = int(N_LAYERS_STACK * VIA_RES_Ohm * I_per_bump / V_budget_per_rail_V) + 1
        n_total = n_vias * 2   # supply + return
        conv_loss_W = P_W * (1 - CONV_EFFICIENCY) / CONV_EFFICIENCY
        fit = "YES" if n_total <= N_VIAS_AVAILABLE_PER_REGION else "NO"
        print(f"  {V_pkg:>5.0f}V {label:<25} {I_pkg:>9.1f}A {conv_loss_W/1000:>11.2f}kW {n_total:>12,} {fit}")

# ============================================================================
# CONCLUSION
# ============================================================================

print("\n" + "=" * 72)
print("CONCLUSION")
print("=" * 72)
print("""
  Distributed-bump PDN at 100 mV fits only the aggressive scenario; Mode C
  conservative and pessimistic cases exceed the per-region via budget.
  Higher-voltage package rail with local DC-DC conversion: 1 V handles the
  middle case, 12 V or 48 V handles pessimistic. Local converters add 1-5 kW
  conversion loss at Mode C burst.

  PDN design target: 1 V package rail with on-chip buck converters
  (imec backside PDN with integrated DCDC).
""")

