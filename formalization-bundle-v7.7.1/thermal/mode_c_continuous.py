"""
Mode C continuous-operation thermal design.

Water flow is sized from heat-balance physics first, then cold plate R is added.
At 2 L/min, 13.5 kW heats water by 97 K (outlet boils). Flow must be derived,
not assumed.
"""

import sys as _sys, os as _os
_this = _os.path.dirname(_os.path.abspath(__file__))
_root = _os.path.abspath(_os.path.join(_this, '..'))
if _root not in _sys.path:
    _sys.path.insert(0, _root)
import constants as _C
from system_model import SystemConfig as _SC

# --- Burst parameters ---
P_BURST_W = _C.MODE_C_BURST_CONSERVATIVE_W
P_BURST_ABSORBED_W = _C.MODE_C_BURST_ABSORBED_W
P_DECODE_W = int(round(_SC().decode_total_power_W(clock_util=1.0)))  # full-util decode envelope
T_AMBIENT_C = 25
T_CHIP_LIMIT_C = 85
BURST_DURATION_s = _C.TTFT_MODE_C_s

print("=" * 70)
print("MODE C CONTINUOUS THERMAL (heat-balance-first)")
print("=" * 70)
print(f"\nBurst power at expanded-domain Mode C: {P_BURST_W:,} W")
print(f"Burst power at absorbed Mode C: {P_BURST_ABSORBED_W:,} W")

# ============================================================================
# OPTION 1: AIR + RATE LIMITING
# ============================================================================
R_SINK_AIR = 0.01   # K/W, large air sink
P_AVG_MAX_AIR = (T_CHIP_LIMIT_C - T_AMBIENT_C) / R_SINK_AIR
# Cap duty cycle at 1 to avoid claiming >100% throughput.
_duty_raw = (P_AVG_MAX_AIR - P_DECODE_W) / (P_BURST_W - P_DECODE_W)
DUTY_AIR = min(1.0, max(0.0, _duty_raw))
CYCLE_PERIOD_s = BURST_DURATION_s / DUTY_AIR if DUTY_AIR > 0 else float('inf')
# Can't do more than 1 prefill per BURST_DURATION even at duty=1
THROUGHPUT_PREFILLS_PER_HR_AIR = min(3600 / BURST_DURATION_s,
                                     3600 / CYCLE_PERIOD_s)
# Also note if raw duty > 1: sink is over-sized for the load
AIR_OVER_PROVISIONED = _duty_raw > 1.0

print(f"""
OPTION 1: AIR + RATE LIMIT
  R_sink (large finned): {R_SINK_AIR:.3f} K/W
  Max sustained P at 85 C: {P_AVG_MAX_AIR:.0f} W
  Duty cycle at {P_BURST_W/1000:.1f} kW burst / {P_DECODE_W} W decode: {DUTY_AIR*100:.1f}% (raw {_duty_raw*100:.1f}%{', sink over-provisioned' if AIR_OVER_PROVISIONED else ''})
  Cycle period for one {BURST_DURATION_s:.0f} s burst: {CYCLE_PERIOD_s:.1f} s
  Throughput: {THROUGHPUT_PREFILLS_PER_HR_AIR:.1f} prefills/hour
""")

# ============================================================================
# OPTION 2: LARGER AIR SINK
# ============================================================================
R_SINK_NEEDED = (T_CHIP_LIMIT_C - T_AMBIENT_C) / P_BURST_W
AIR_PRACTICAL_FLOOR = 0.005
if R_SINK_NEEDED < AIR_PRACTICAL_FLOOR:
    print(f"""OPTION 2: LARGER AIR SINK
  Required R_sink: {R_SINK_NEEDED:.4f} K/W
  Practical air floor: {AIR_PRACTICAL_FLOOR:.4f} K/W
  VERDICT: NOT viable on air alone; need liquid.
""")
else:
    print(f"""OPTION 2: LARGER AIR SINK
  Required R_sink: {R_SINK_NEEDED:.4f} K/W (achievable with large sink)
  VERDICT: feasible at {P_BURST_W/1000:.1f} kW expanded-domain Mode C.
""")

# ============================================================================
# OPTION 3: LIQUID COLD PLATE
# ============================================================================
CP_WATER = 4180
def flow_for_rise(P, dT):
    m_dot = P / (CP_WATER * dT)
    return m_dot * 60  # L/min at water density

DT_COOLANT = 20
FLOW_Lmin = flow_for_rise(P_BURST_W, DT_COOLANT)
R_COLD_PLATE = 0.002
T_CHIP_LIQUID = T_AMBIENT_C + DT_COOLANT/2 + P_BURST_W * R_COLD_PLATE
PUMP_W = int(5 * FLOW_Lmin)
FAN_W = 500
PUE_OVERHEAD = PUMP_W + FAN_W
PUE = (P_BURST_W + PUE_OVERHEAD) / P_BURST_W

print(f"""OPTION 3: LIQUID COLD PLATE (heat-balance-first)
  Thermal load: {P_BURST_W/1000:.1f} kW (expanded-domain Mode C)
  Target coolant rise: {DT_COOLANT} C (inlet 25 -> outlet {25+DT_COOLANT})
  Required flow: {FLOW_Lmin:.1f} L/min
  R_cold_plate: {R_COLD_PLATE} K/W
  Chip T: {T_CHIP_LIQUID:.1f} C  [{'PASS' if T_CHIP_LIQUID < T_CHIP_LIMIT_C else 'FAIL'}]
  Pump: {PUMP_W} W, Fan: {FAN_W} W, PUE: {PUE:.3f}

  Sensitivity:
    10 C rise -> {flow_for_rise(P_BURST_W, 10):.1f} L/min
    20 C rise -> {flow_for_rise(P_BURST_W, 20):.1f} L/min
    30 C rise -> {flow_for_rise(P_BURST_W, 30):.1f} L/min

  For absorbed Mode C (13.5 kW):
    20 C rise -> {flow_for_rise(P_BURST_ABSORBED_W, 20):.1f} L/min
    (2 L/min would be insufficient by 10x)
""")

# ============================================================================
# DEPLOYMENT MATRIX
# ============================================================================
# Mode C' single-die at 450 cm^2, expanded-domain, 2.24M AT pool.
# Single-die compute-area lower bound:
#   max_macs = DIE_AREA_cm2 / mac_area_cm2
#   TTFT_s   = WORKLOAD_PREFILL_EXPANDED / (max_macs * CLOCK_HZ)
_mac_area_cm2 = (_C.INT8_MAC_TILES * _C.TILE_AREA_um2) / 1e8
_max_macs_single_die = _C.DIE_AREA_cm2 / _mac_area_cm2
MODE_C_PRIME_TTFT_s = _C.WORKLOAD_PREFILL_EXPANDED / (_max_macs_single_die * _C.CLOCK_HZ)
MAX_RATE_MODE_C_PRIME = 3600 / MODE_C_PRIME_TTFT_s

print("=" * 70)
print("DEPLOYMENT MATRIX")
print("=" * 70)
print(f"""
  Mode C (MCM, full 2.24M pool, 12 s TTFT per prefill):
    Peak throughput: {3600/12:.1f} prefills/hour per chip, cooling-limited
    Air + rate limit: {THROUGHPUT_PREFILLS_PER_HR_AIR:.1f} prefills/hour (desktop)
    Liquid at {FLOW_Lmin:.1f} L/min: continuous (server/datacenter)

  Mode C' (single ~450 cm^2 die, time-tiled pool, ~{MODE_C_PRIME_TTFT_s:.0f} s TTFT):
    Maximum rate (no cooling bound): {MAX_RATE_MODE_C_PRIME:.1f} prefills/hour
    Rate limit matters only if cooling bound tighter than this.
    Air sink likely sufficient at expanded-domain reduced burst.

  Mode C'' (if absorbed-domain required, 13.5 kW burst):
    Need {flow_for_rise(P_BURST_ABSORBED_W, 20):.1f} L/min liquid cooling.
""")
