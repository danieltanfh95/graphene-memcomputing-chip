"""
MCM vs time-tiling vs reticle-stitching trade analysis.

The unified floorplan surfaced that Mode C prefill needs more area than one
one 450 cm^2 die can hold. Three options exist; this script models each
with TTFT, bandwidth, power, and yield impact.
"""

import sys as _sys, os as _os
_this = _os.path.dirname(_os.path.abspath(__file__))
_root = _os.path.abspath(_os.path.join(_this, '..'))
if _root not in _sys.path:
    _sys.path.insert(0, _root)
import constants as _C
import math

# --- Workload (absorbed-path full-parallel sizing; worst-case for area) ---
TOTAL_PREFILL_MACS = _C.WORKLOAD_PREFILL_ABSORBED
TTFT_FULL_POOL_s = _C.TTFT_MODE_C_s
MAC_SIDE_um = (_C.INT8_MAC_TILES * _C.TILE_AREA_um2) ** 0.5
MAC_AREA_cm2 = (MAC_SIDE_um / 1e4) ** 2
TOTAL_MAC_UNITS_FULL = _C.MAC_UNITS_ATTENTION_POOL_ABSORBED_IDEAL

COMPUTE_AREA_NEEDED_cm2 = TOTAL_MAC_UNITS_FULL * MAC_AREA_cm2
MEMORY_AREA_cm2 = 85 + 648 + 1700 + 1500  # mem + ADC + softmax + routing from unified floorplan
TOTAL_AREA_NEEDED_cm2 = COMPUTE_AREA_NEEDED_cm2 + MEMORY_AREA_cm2

print("=" * 72)
print("MCM vs TIME-TILING vs RETICLE-STITCHING TRADE")
print("=" * 72)
print(f"\nMode C full-parallel requires: {TOTAL_AREA_NEEDED_cm2:.0f} cm^2")
print(f"  Compute: {COMPUTE_AREA_NEEDED_cm2:.0f} cm^2 at {MAC_SIDE_um:.0f} um/MAC")
print(f"  Memory + ADC + softmax + routing: {MEMORY_AREA_cm2:.0f} cm^2")

# ============================================================================
# OPTION A: MULTI-CHIP MODULE
# ============================================================================
print("\n" + "=" * 72)
print("OPTION A: MULTI-CHIP MODULE (MCM)")
print("=" * 72)

# 300 mm wafer caps die at ~450 cm^2 (inscribed square); the Cerebras WSE-3
# wafer-scale precedent sits at 462 cm^2.
DIE_AREA_cm2 = _C.DIE_AREA_cm2            # 450 cm^2
N_DIES = math.ceil(TOTAL_AREA_NEEDED_cm2 / DIE_AREA_cm2)

# Inter-die bandwidth: Mode C's attention pool routes across the whole thing.
# Each AT request needs K,V values + queries delivered to pool.
# Prefill token rate: CONTEXT / TTFT; AT requests per second: that rate x N_LAYERS.
# Each request: 7168 bytes query + ~256 KB K/V context (MLA compressed);
# average bytes per request ~0.3 MB.
_prefill_tok_per_s = _C.CONTEXT / _C.TTFT_MODE_C_s                  # ~10,923 tok/s
_at_requests_per_s = _prefill_tok_per_s * _C.N_LAYERS               # ~666K/s
INTER_DIE_BW_GBps_NEEDED = _at_requests_per_s * 0.3 / 1000           # ~200 GB/s aggregate
# Per die-pair boundary at ~N_DIES^0.5 dies in grid, each needs:
BOUNDARY_PAIRS = 2 * N_DIES ** 0.5 * (N_DIES ** 0.5 - 1)
PER_PAIR_BW_GBps = INTER_DIE_BW_GBps_NEEDED / max(BOUNDARY_PAIRS, 1)

# UCIe (Universal Chiplet Interconnect Express) spec: 1.35 TB/s per cm of edge.
# Each die has 4 * DIE_SIDE_cm total edge; 1/4 shared with each neighbor.
UCIE_TBps_per_cm = 1.35
PER_DIE_EDGE_cm = 4 * DIE_AREA_cm2 ** 0.5
PER_DIE_UCIE_BW_TBps = UCIE_TBps_per_cm * PER_DIE_EDGE_cm

# Yield impact: each die gets KGD-sorted at wafer test before assembly
# Only known-good dies go into the MCM. Post-sort yield effectively 100%
# for assembled parts; cost is wafer wastage (1/die_yield more wafers).
# Then MCM assembly itself has its own yield.
DIE_YIELD = 0.7  # at the wafer level
POST_KGD = True  # known-good-die sorting
MCM_ASSEMBLY_YIELD = 0.95  # bump + bridge yield
WAFER_OVERHEAD = 1 / DIE_YIELD  # need ~1.43x more wafer starts
TOTAL_MCM_YIELD = MCM_ASSEMBLY_YIELD if POST_KGD else (DIE_YIELD ** N_DIES) * MCM_ASSEMBLY_YIELD

# Power: absorbed-path burst across dies, needs per-die PDN
POWER_PER_DIE_kW = _C.MODE_C_BURST_ABSORBED_W / 1000 / N_DIES

print(f"""
  Dies: {N_DIES} at {DIE_AREA_cm2} cm^2 each
  Die edge perimeter: {PER_DIE_EDGE_cm:.0f} cm/die (shared with neighbors)
  UCIe bandwidth available per die: {PER_DIE_UCIE_BW_TBps:.1f} TB/s
  Inter-die BW needed: {INTER_DIE_BW_GBps_NEEDED:.0f} GB/s aggregate
                      = {INTER_DIE_BW_GBps_NEEDED / N_DIES / 1000:.2f} TB/s per die
  BW margin: {PER_DIE_UCIE_BW_TBps / (INTER_DIE_BW_GBps_NEEDED / N_DIES / 1000):.0f}x

  Yield: ({DIE_YIELD})^{N_DIES} dies * {MCM_ASSEMBLY_YIELD} assembly = {TOTAL_MCM_YIELD*100:.1f}%
  Power per die: {POWER_PER_DIE_kW:.1f} kW

  TTFT: {TTFT_FULL_POOL_s:.1f} s (preserved)
  Cost: {N_DIES} dies at ~$5K each = ${N_DIES * 5:,}K material + assembly
  Known-good analog: Cerebras WSE-3 is a single ~462 cm^2 wafer-scale piece,
    not MCM at this scale; closest MCM analog is Apple M2 Ultra (2 dies,
    ~1 TB/s bridge).""")

# ============================================================================
# OPTION B: TIME-TILING (Mode C')
# ============================================================================
print("\n" + "=" * 72)
print("OPTION B: TIME-TILING ON SINGLE DIE (Mode C')")
print("=" * 72)

# Use 450 cm^2 single-die wafer-realizable limit.
COMPUTE_BUDGET_SINGLE_DIE_cm2 = _C.DIE_AREA_cm2 - 100
TILE_FACTOR = COMPUTE_AREA_NEEDED_cm2 / COMPUTE_BUDGET_SINGLE_DIE_cm2

# Scale pool sizes down by TILE_FACTOR, TTFT scales up by TILE_FACTOR
SCALED_WL_UNITS = int(_C.MAC_UNITS_WEIGHT_LAYER_LOCAL / TILE_FACTOR)
SCALED_AT_UNITS = int(_C.MAC_UNITS_ATTENTION_POOL_ABSORBED_IDEAL / TILE_FACTOR)
SCALED_TTFT_s = TTFT_FULL_POOL_s * TILE_FACTOR

# At scaled TTFT, continuous power drops (less switching)
SCALED_POWER_kW = _C.MODE_C_BURST_ABSORBED_W / 1000 / TILE_FACTOR

print(f"""
  Compute budget on single 21-cm-side die: {COMPUTE_BUDGET_SINGLE_DIE_cm2} cm^2
  Full-parallel compute need: {COMPUTE_AREA_NEEDED_cm2:.0f} cm^2
  Tile factor: {TILE_FACTOR:.1f}x

  Scaled pool sizes:
    WL: {SCALED_WL_UNITS:,} units (vs {_C.MAC_UNITS_WEIGHT_LAYER_LOCAL:,} full)
    AT: {SCALED_AT_UNITS:,} units (vs {_C.MAC_UNITS_ATTENTION_POOL_ABSORBED_IDEAL:,} full)
    Total: {(SCALED_WL_UNITS + SCALED_AT_UNITS):,} units

  TTFT: {SCALED_TTFT_s:.1f} s per prefill (vs {TTFT_FULL_POOL_s:.1f} s MCM)
  Compute burst power: {SCALED_POWER_kW:.1f} kW (vs {_C.MODE_C_BURST_ABSORBED_W/1000:.1f} kW absorbed-path MCM)

  Yield: single-die wafer yield {DIE_YIELD * 100:.0f}% (no compound hit)
  Cost: single die ~$5K

  Trade: {TILE_FACTOR:.0f}x slower prefill for single-die path.
  Fit: acceptable when TTFT budget is lax (background jobs, long-form Q&A
       where user already waits ~minute). Unacceptable for interactive chat.""")

# ============================================================================
# OPTION C: RETICLE STITCHING
# ============================================================================
print("\n" + "=" * 72)
print("OPTION C: RETICLE STITCHING TO ~150-cm-side piece")
print("=" * 72)

# Known tech: TSMC CoWoS-L (interposer stitching), Intel Foveros Direct
# Current demonstrated: 2-3 reticles stitched. 150 cm requires ~25 reticles.
RETICLE_cm = 3.3  # ~11 cm^2 reticle max
RETICLES_NEEDED = math.ceil(((TOTAL_AREA_NEEDED_cm2) ** 0.5) / RETICLE_cm)
PRECEDENT_RETICLES = 3

print(f"""
  Reticles to stitch: {RETICLES_NEEDED} side (= {RETICLES_NEEDED**2} reticle fields)
  Current precedent: Cerebras is single-reticle wafer-scale integration via
    wafer-scale inter-chip routing, NOT reticle stitching. Reticle stitching
    beyond 3 fields is not demonstrated.

  TTFT: {TTFT_FULL_POOL_s:.1f} s (if achievable)
  Yield: new process, unknown. Published CoWoS-L yield at 2-reticle
    stitching: ~60%. At {RETICLES_NEEDED**2}-reticle, naive compound <1%.
  Cost: experimental; would require TSMC/Samsung as partner.

  Fit: not viable for the first-generation chip. Keep as long-term research track.""")

# ============================================================================
# RECOMMENDATION
# ============================================================================
print("\n" + "=" * 72)
print("RECOMMENDATION")
print("=" * 72)
print(f"""
  For first fabrication: OPTION B (time-tiling, Mode C').
    - 1 die, ships on today's reticle stitching.
    - TTFT {SCALED_TTFT_s:.0f} s per prefill.
    - Acceptable for the batch-processing serving path.
    - Chip remains single {_C.DIE_AREA_cm2} cm^2 die (wafer-realizable).

  For second generation (if demand): OPTION A (MCM).
    - {N_DIES} dies at {DIE_AREA_cm2} cm^2 each.
    - TTFT {TTFT_FULL_POOL_s:.1f} s preserved.
    - UCIe inter-die bandwidth has {PER_DIE_UCIE_BW_TBps / (INTER_DIE_BW_GBps_NEEDED / N_DIES / 1000):.0f}x headroom.
    - Yield {TOTAL_MCM_YIELD*100:.1f}% at ({DIE_YIELD}, {MCM_ASSEMBLY_YIELD}) assumptions.

  Reticle stitching deferred as a longer-term research track.
""")
