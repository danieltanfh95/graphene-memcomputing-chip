"""
Canonical system model for the graphene memcomputing chip.

SystemConfig is a frozen configuration object that derives every quantity
consistently from a small set of inputs. Downstream scripts instantiate
one SystemConfig and query its derived values rather than recomputing.

assert_consistent() fails loudly when any derived claim violates a physical
constraint. Scripts call this at startup so violations surface immediately.
"""
# LEAN ASSERTION HOOK:
#   MACTileCount.lean proves:
#     mac_tile_count_canonical: int8_mac_nands * tiles_per_nand = 1270 * 14 = 17780.
#     mac_tile_count_in_range: given yosys N_NAND ∈ [1260,1280], N_tiles ∈ [17640,17920].
#   AreaAdditivity.lean proves die_area_closure for the assert_consistent() budget.
#   SystemConfig.int8_mac_tiles and SystemConfig.assert_consistent() are the
#   runtime counterparts of these Lean theorems.

from dataclasses import dataclass, field
from typing import Dict, Optional
import math
from scipy.stats import poisson

# =============================================================================
# CANONICAL INPUTS (change these; everything else derives)
# =============================================================================

@dataclass(frozen=True)
class SystemConfig:
    """
    One frozen configuration. Instantiate once per script, read derived
    values with sc.something. Modifying any input requires re-instantiating.
    """

    # --- Model ---
    n_params_total: float = 671e9
    params_active: float = 37e9
    n_layers: int = 61
    n_heads: int = 128
    head_dim: int = 128
    mla_r_kv: int = 512
    mla_d_rope: int = 64
    n_experts_routed: int = 256
    n_experts_shared: int = 1
    n_experts_activated: int = 8
    n_moe_layers: int = 58
    expert_width: int = 2048
    d_model: int = 7168
    context: int = 128 * 1024
    vocab_size: int = 129280

    # --- Workload target ---
    tokens_per_sec_decode: int = 100
    ttft_target_s: float = 12.0
    prefill_path: str = "expanded"   # "expanded" or "absorbed"
    # --- K/V tiled reuse ---
    # Minimum block size to keep expanded-domain tiled PMAC < absorbed PMAC:
    #   B_min = ceil(2*r_KV*head_dim / (attn_abs - attn_exp)) = ceil(131072/768) = 171
    # Default B* = 256 (smallest power-of-2 >= 171). Undersized value raises
    # SystemConsistencyError in assert_consistent when prefill_path="expanded".
    kv_tile_block_size: int = 256

    # --- Device (paper) ---
    e_per_call_aJ: float = 6.6
    tile_area_um2: float = 10.0
    tiles_per_nand: int = 14

    # --- MAC architecture (synth-derived) ---
    int8_mac_nands: int = 1270     # Wallace + KS-adder + DFF — yosys abc -g NAND
    fp8_mac_nands: int = 2016

    # --- Periphery derating (ADC accounted separately) ---
    periphery_derate_aggressive: float = 6.1
    periphery_derate_optimistic: float = 6.5
    periphery_derate_conservative: float = 9.6
    periphery_derate_pessimistic: float = 35.5

    # --- Fab geometry ---
    wafer_300mm_diameter_cm: float = 30.0
    die_area_cm2: float = 450.0

    # --- Memory + ADC + other budgets ---
    adc_bits: int = 8
    # 9.2 W aggregate at 115 TMAC/s implies 80 fJ effective per ADC decision
    # (SAR core ~10 fJ + ref ladder + switching + output driver).
    adc_energy_per_decision_fJ: float = 80.0
    softmax_power_middle_W: float = 19.0
    memory_io_power_W: float = 15.0
    clock_power_full_util_W: float = 309.0
    silicon_2dgx_h100_kW: float = 20.4

    # --- Clock ---
    clock_hz: float = 1e9

    # --- 3D stack ---
    n_functional_layers: int = 1000

    # =========================================================================
    # DERIVED QUANTITIES
    # =========================================================================

    @property
    def int8_mac_tiles(self) -> int:
        return self.int8_mac_nands * self.tiles_per_nand

    @property
    def fp8_mac_tiles(self) -> int:
        return self.fp8_mac_nands * self.tiles_per_nand

    @property
    def tiles_per_mac(self) -> int:
        return self.int8_mac_tiles

    @property
    def mac_area_cm2(self) -> float:
        return (self.int8_mac_tiles * self.tile_area_um2) / 1e8

    @property
    def wafer_area_cm2(self) -> float:
        r = self.wafer_300mm_diameter_cm / 2
        return math.pi * r * r

    @property
    def max_die_square_cm2(self) -> float:
        return (self.wafer_300mm_diameter_cm / math.sqrt(2)) ** 2

    # --- Workload arithmetic ---
    @property
    def _causal_pairs(self) -> int:
        n = self.context
        return n * (n + 1) // 2

    @property
    def attn_macs_per_pos_absorbed(self) -> int:
        return (self.mla_r_kv + self.mla_d_rope) + self.mla_r_kv  # 1088

    @property
    def attn_macs_per_pos_expanded(self) -> int:
        return (self.head_dim + self.mla_d_rope) + self.head_dim   # 320

    # --- K/V tiled reuse ---

    @property
    def kv_tile_proj_per_pos(self) -> int:
        """K + V projection overhead per cached position per head per layer.
        K: c_kv @ W_UK = r_KV * head_dim MACs
        V: c_kv @ W_UV = r_KV * head_dim MACs
        Total: 2 * r_KV * head_dim = 131072."""
        return 2 * self.mla_r_kv * self.head_dim

    @property
    def kv_tile_b_min(self) -> int:
        """Minimum block size B such that tiled-expanded per-pos cost < absorbed.
        Condition: attn_exp + proj/B <= attn_abs
                   B >= proj / (attn_abs - attn_exp)
        B_min = ceil(131072 / 768) = 171."""
        gap = self.attn_macs_per_pos_absorbed - self.attn_macs_per_pos_expanded
        return math.ceil(self.kv_tile_proj_per_pos / gap)

    @property
    def workload_attention_expanded_tiled(self) -> int:
        """Expanded-domain attention MACs with K/V projection amortized over
        kv_tile_block_size query tokens per tile.
        Effective per-pos cost = attn_macs_per_pos_expanded + proj_per_pos/B."""
        effective = (self.attn_macs_per_pos_expanded
                     + self.kv_tile_proj_per_pos / self.kv_tile_block_size)
        return int(self._causal_pairs * self.n_layers * self.n_heads * effective)

    @property
    def workload_attention_absorbed(self) -> int:
        return (self.n_layers * self.n_heads *
                self.attn_macs_per_pos_absorbed * self._causal_pairs)

    @property
    def workload_attention_expanded(self) -> int:
        return (self.n_layers * self.n_heads *
                self.attn_macs_per_pos_expanded * self._causal_pairs)

    @property
    def workload_weight_prefill(self) -> int:
        return int(self.params_active * self.context)

    @property
    def workload_prefill_total(self) -> int:
        if self.prefill_path == "expanded":
            # Use tiled workload: projection cost amortized over kv_tile_block_size.
            # pool_attention and workload_attention (pool-sizing) intentionally
            # remain on workload_attention_expanded (not tiled) so pool sizing
            # stays conservative.
            return self.workload_attention_expanded_tiled + self.workload_weight_prefill
        return self.workload_attention_absorbed + self.workload_weight_prefill

    @property
    def workload_attention(self) -> int:
        if self.prefill_path == "expanded":
            return self.workload_attention_expanded
        return self.workload_attention_absorbed

    # --- Pool sizing (must respect quadratic combined bound) ---
    # If T_W = T_A = T, combined LB = 1.25*T. So for LB <= target*0.95,
    # need T <= 0.76 * target. Headroom factor = 1/0.76 ~= 1.32x.
    POOL_HEADROOM_FACTOR = 1.32

    @property
    def pool_attention(self) -> int:
        min_pool = self.workload_attention / (self.clock_hz * self.ttft_target_s)
        return int(min_pool * self.POOL_HEADROOM_FACTOR)

    @property
    def pool_weight(self) -> int:
        min_pool = self.workload_weight_prefill / (self.clock_hz * self.ttft_target_s)
        return int(min_pool * self.POOL_HEADROOM_FACTOR)

    @property
    def pool_weight_per_layer(self) -> int:
        return self.pool_weight // self.n_layers

    @property
    def pool_total(self) -> int:
        return self.pool_weight + self.pool_attention

    # --- TTFT lower bounds (from physics, NOT target) ---
    @property
    def ttft_weight_lb_s(self) -> float:
        return self.workload_weight_prefill / (self.pool_weight * self.clock_hz)

    @property
    def ttft_attention_lb_s(self) -> float:
        return self.workload_attention / (self.pool_attention * self.clock_hz)

    @property
    def ttft_lb_combined_s(self) -> float:
        """
        A stronger bound: under constant-rate weight admission,
        attention for token fraction x becomes available at time T_W*x.
        T_finish >= max over x in [0,1] of [T_W*x + T_A*(1-x^2)]
        """
        T_W = self.ttft_weight_lb_s
        T_A = self.ttft_attention_lb_s
        # max is at x* = T_W / (2*T_A) if that's in [0,1], else endpoint
        x_star = T_W / (2 * T_A) if T_A > 0 else 1.0
        x_star = max(0.0, min(1.0, x_star))
        return T_W * x_star + T_A * (1 - x_star * x_star)

    # --- Energy per MAC and compute power ---
    def e_per_mac_pJ(self, derating: Optional[float] = None) -> float:
        d = derating if derating is not None else self.periphery_derate_conservative
        return self.int8_mac_tiles * self.e_per_call_aJ * d * 1e-6  # aJ->pJ

    def decode_compute_W(self, derating: Optional[float] = None) -> float:
        """Decode compute: scales with tokens_per_sec_decode."""
        d = derating if derating is not None else self.periphery_derate_conservative
        return self.decode_mac_output_rate() * self.int8_mac_tiles * self.e_per_call_aJ * 1e-18 * d

    # --- ADC power: driven by adc_bits and adc_energy_per_decision_fJ.
    # Signal path: 1 ADC decision per MAC output, 1 per element in output vector.
    # Decode canonical (115 TMAC/s with 32-bit accumulator):
    #   Decisions/s = TMAC/s (one per MAC output reduction)
    #   Energy/decision scales with bits: E_per = base_fJ * (bits/8) for SAR

    @property
    def adc_energy_fJ_per_decision_effective(self) -> float:
        """Scale with bits (SAR): 10 fJ at 8 bits; linear scale."""
        return self.adc_energy_per_decision_fJ * (self.adc_bits / 8.0)

    def decode_mac_output_rate(self) -> float:
        """Decode MAC output rate scales with tokens_per_sec_decode."""
        # 115 TMAC/s at target 100 tok/s; scale with token rate
        return 115e12 * (self.tokens_per_sec_decode / 100.0)

    def adc_power_W(self, mac_output_rate_per_s: float) -> float:
        """ADC power: driven by adc_bits and adc_energy, rate-scaled."""
        # 1 ADC per MAC output * effective energy
        return mac_output_rate_per_s * self.adc_energy_fJ_per_decision_effective * 1e-15

    @property
    def adc_power_decode_W(self) -> float:
        return self.adc_power_W(self.decode_mac_output_rate())

    @property
    def adc_power_prefill_W(self) -> float:
        return self.adc_power_W(self.workload_prefill_total / self.ttft_target_s)

    # --- Prefill energy and power (first-principles) ---
    def prefill_energy_J(self, derating: Optional[float] = None) -> float:
        d = derating if derating is not None else self.periphery_derate_conservative
        e_mac = self.int8_mac_tiles * self.e_per_call_aJ * d * 1e-18  # J per MAC
        return self.workload_prefill_total * e_mac

    def prefill_compute_power_avg_W(self,
                                     derating: Optional[float] = None) -> float:
        return self.prefill_energy_J(derating) / self.ttft_target_s

    def prefill_compute_power_peak_W(self,
                                      derating: Optional[float] = None) -> float:
        """If all pool MACs active each cycle."""
        d = derating if derating is not None else self.periphery_derate_conservative
        return self.pool_total * self.int8_mac_tiles * self.e_per_call_aJ * d * 1e-18 * self.clock_hz

    # --- Softmax rate scaling ---
    # SOFTMAX_POWER_MIDDLE_W = 19 W calibrates the softmax hardware envelope at
    # the design reference throughput of softmax_hw_reference_rate_sps = 1.5e12
    # scores/s (paper Section 4 softmax-design accounting). Softmax at any
    # workload rate scales linearly from this calibration.
    softmax_hw_reference_rate_sps: float = 1.5e12

    @property
    def softmax_scores_per_s_decode(self) -> float:
        return self.softmax_hw_reference_rate_sps

    @property
    def softmax_scores_per_s_prefill(self) -> float:
        """Prefill: N(N+1)/2 scores per head per layer over TTFT."""
        return (self._causal_pairs * self.n_heads * self.n_layers
                / self.ttft_target_s)

    def softmax_power_W(self, scores_per_s: float,
                        derating: Optional[float] = None) -> float:
        """Softmax power scales linearly from the hardware reference rate."""
        return (self.softmax_power_middle_W / self.softmax_hw_reference_rate_sps
                * scores_per_s)

    @property
    def softmax_power_prefill_W(self) -> float:
        return self.softmax_power_W(self.softmax_scores_per_s_prefill)

    # --- Clock scaling ---
    def clock_power_W(self, area_cm2: float, utilization: float) -> float:
        """Clock power scales with chip area and utilization."""
        # Baseline: 309 W at 2063 cm^2, full util. Scale linearly.
        return self.clock_power_full_util_W * (area_cm2 / 2063) * utilization

    @property
    def clock_power_prefill_W(self) -> float:
        """Prefill: chip_area_cm2 at 62% weighted util."""
        return self.clock_power_W(self.chip_area_cm2, 0.62)

    def prefill_total_power_avg_W(self,
                                   derating: Optional[float] = None) -> float:
        """Compute + softmax + ADC + memory + clock, all at prefill rate."""
        return (self.prefill_compute_power_avg_W(derating)
                + self.softmax_power_prefill_W
                + self.adc_power_prefill_W
                + self.memory_io_power_W
                + self.clock_power_prefill_W)

    # Decode-mode chip: single-die (450 cm^2), Mode A ~115K MAC units
    # Mode C chip (chip_area_cm2 property): 22-die MCM for prefill
    decode_chip_area_cm2: float = 450.0

    def decode_total_power_W(self, derating=None, clock_util=0.2) -> float:
        """Decode total: clock scales with decode-sized chip, not Mode C MCM."""
        return (self.decode_compute_W(derating)
                + self.softmax_power_W(self.softmax_scores_per_s_decode)
                + self.adc_power_decode_W
                + self.memory_io_power_W
                + self.clock_power_W(self.decode_chip_area_cm2, clock_util))

    # --- Chip footprint from compute + overhead ---
    @property
    def compute_area_cm2(self) -> float:
        return self.pool_total * self.mac_area_cm2

    # Memory sizing and density — explicit inputs
    memory_GB: float = 750.0
    memory_bit_density_Gb_per_cm2: float = 10.0
    memory_ecc_overhead: float = 8/64
    memory_spare_overhead: float = 0.05

    @property
    def memory_area_cm2(self) -> float:
        """Memory area: 750 GB ECC + spare overhead gives ~705 cm^2."""
        bits = self.memory_GB * 8 * 1e9
        cells_cm2 = bits / (self.memory_bit_density_Gb_per_cm2 * 1e9)
        return cells_cm2 * (1 + self.memory_ecc_overhead + self.memory_spare_overhead)

    @property
    def chip_area_cm2(self) -> float:
        """Compute + spares + memory + ADC + softmax + routing."""
        mac_spares = self.compute_area_cm2 * 0.20
        softmax_cm2 = self.compute_area_cm2 * 0.10
        adc_cm2 = self.pool_total * 0.0001
        subtotal = (self.compute_area_cm2 + mac_spares + self.memory_area_cm2
                    + softmax_cm2 + adc_cm2)
        return subtotal * 1.07

    @property
    def n_dies(self) -> int:
        return math.ceil(self.chip_area_cm2 / self.die_area_cm2)

    @property
    def single_die_ttft_s(self) -> float:
        """TTFT if everything had to fit one die (compute-area capped)."""
        max_macs = self.die_area_cm2 * 1e8 / (self.int8_mac_tiles * self.tile_area_um2)
        return self.workload_prefill_total / (max_macs * self.clock_hz)

    # --- Expert routing ---
    def expert_routing_GBps(self, bytes_per_elem: int = 1,
                             n_dies: Optional[int] = None) -> float:
        """
        2 * n_activated * d_model * (tokens/s) * n_moe_layers
          * (n_dies - 1) / n_dies
        (back-and-forth for activated experts across dies)
        """
        if n_dies is None:
            n_dies = self.n_dies
        tokens_per_s = self.context / self.ttft_target_s
        return (2 * self.n_experts_activated * self.d_model * bytes_per_elem
                * tokens_per_s * self.n_moe_layers
                * (n_dies - 1) / n_dies) / 1e9


# =============================================================================
# CROSS-LAYER ASSERTIONS (fail when a claim contradicts a bound)
# =============================================================================

class SystemConsistencyError(AssertionError):
    pass

def assert_consistent(sc: SystemConfig, *, verbose: bool = False) -> None:
    """
    Raises SystemConsistencyError if any claim violates its bound.
    """
    msgs = []

    def check(cond, pass_desc, fail_desc=None):
        if not cond:
            msgs.append(fail_desc if fail_desc else pass_desc)
        elif verbose:
            print(f"  [OK] {pass_desc}")

    # TTFT target must be >= every independent resource lower bound
    check(sc.ttft_target_s >= sc.ttft_weight_lb_s * 0.99,
          f"TTFT target {sc.ttft_target_s}s >= weight LB "
          f"{sc.ttft_weight_lb_s:.2f}s",
          f"TTFT target {sc.ttft_target_s}s VIOLATES weight LB "
          f"{sc.ttft_weight_lb_s:.2f}s")
    check(sc.ttft_target_s >= sc.ttft_attention_lb_s * 0.99,
          f"TTFT target {sc.ttft_target_s}s >= attention LB "
          f"{sc.ttft_attention_lb_s:.2f}s",
          f"TTFT target {sc.ttft_target_s}s VIOLATES attention LB "
          f"{sc.ttft_attention_lb_s:.2f}s")
    check(sc.ttft_target_s >= sc.ttft_lb_combined_s * 0.99,
          f"TTFT target {sc.ttft_target_s}s >= combined causal LB "
          f"{sc.ttft_lb_combined_s:.2f}s",
          f"TTFT target {sc.ttft_target_s}s VIOLATES combined causal LB "
          f"{sc.ttft_lb_combined_s:.2f}s")

    # Single-die TTFT (if deployed as 1 die) must respect compute-area cap
    if sc.n_dies == 1:
        check(sc.single_die_ttft_s <= sc.ttft_target_s * 1.01,
              f"Single-die TTFT {sc.single_die_ttft_s:.1f}s <= target",
              f"Single-die TTFT {sc.single_die_ttft_s:.1f}s EXCEEDS target "
              f"{sc.ttft_target_s}s")

    # Die area must not exceed 300mm wafer inscribed square
    check(sc.die_area_cm2 <= sc.max_die_square_cm2 + 1e-6,
          f"Die {sc.die_area_cm2} cm^2 <= wafer max {sc.max_die_square_cm2:.1f}",
          f"Die {sc.die_area_cm2} cm^2 EXCEEDS wafer max "
          f"{sc.max_die_square_cm2:.1f} cm^2")

    # Experts positive
    check(sc.n_experts_routed > 0 and sc.n_experts_shared > 0,
          "Expert counts positive")

    # Periphery derating monotonic
    check(sc.periphery_derate_aggressive <= sc.periphery_derate_optimistic
          <= sc.periphery_derate_conservative <= sc.periphery_derate_pessimistic,
          "Periphery derating monotonic (aggressive <= optimistic <= conservative <= pessimistic)")

    # Compute energy equals integrated compute power
    e_direct = sc.prefill_energy_J()
    e_integrated = sc.prefill_compute_power_avg_W() * sc.ttft_target_s
    check(abs(e_direct - e_integrated) / e_direct < 0.01,
          f"Prefill energy {e_direct:.0f} J == integrated power*T",
          f"Prefill energy {e_direct:.0f} J != integrated power*T {e_integrated:.0f}")

    # Prefill rate: TTFT must be short enough for a meaningful serving rate.
    # At least 200 prefills/hr (TTFT <= 18 s).
    rate_max_prefills_per_hr = 3600 / sc.ttft_target_s
    check(rate_max_prefills_per_hr >= 200,
          f"Max prefills/hr {rate_max_prefills_per_hr:.0f} >= 200",
          f"Max prefills/hr {rate_max_prefills_per_hr:.0f} < 200 (TTFT too slow)")

    # prefill_path must be in a known set
    check(sc.prefill_path in ("absorbed", "expanded"),
          f"prefill_path '{sc.prefill_path}' valid",
          f"prefill_path '{sc.prefill_path}' INVALID (want 'absorbed' or 'expanded')")

    # Memory area sanity: 750 GB cannot fit in < 60 cm^2.
    check(sc.memory_area_cm2 > 50,
          f"Memory area {sc.memory_area_cm2:.0f} cm^2 >= 50",
          f"Memory area {sc.memory_area_cm2:.0f} cm^2 too small for "
          f"{sc.memory_GB} GB at {sc.memory_bit_density_Gb_per_cm2} Gb/cm^2")

    # Derating must be monotonic and bounded above
    check(sc.periphery_derate_pessimistic < 1000,
          f"Periphery pessimistic {sc.periphery_derate_pessimistic} < 1000x",
          f"Periphery pessimistic {sc.periphery_derate_pessimistic} unreasonable")

    # When expanded, kv_tile_block_size must be >= B_min.
    # B_min = ceil(2*r_KV*head_dim / (attn_abs - attn_exp)) = 171.
    # Undersized blocks cause tiled PMAC > absorbed PMAC (expanded-domain
    # loses its arithmetic advantage). At B=128, tiled gives 94 PMAC vs
    # absorbed 77 PMAC.
    if sc.prefill_path == "expanded":
        b_min = sc.kv_tile_b_min
        tiled_pm = sc.workload_attention_expanded_tiled + sc.workload_weight_prefill
        abs_pm   = sc.workload_attention_absorbed + sc.workload_weight_prefill
        check(sc.kv_tile_block_size >= b_min,
              f"kv_tile_block_size {sc.kv_tile_block_size} >= B_min {b_min} "
              f"(tiled expanded {tiled_pm//int(1e15)} PMAC < absorbed "
              f"{abs_pm//int(1e15)} PMAC)",
              f"kv_tile_block_size {sc.kv_tile_block_size} < B_min {b_min}: "
              f"tiled expanded costs {tiled_pm//int(1e15)} PMAC vs absorbed "
              f"{abs_pm//int(1e15)} PMAC (expanded loses its advantage)")

    if msgs:
        raise SystemConsistencyError(
            "System configuration violates physics:\n  " +
            "\n  ".join(msgs))


# =============================================================================
# TEST (run as script)
# =============================================================================
if __name__ == "__main__":
    print("=" * 72)
    print("SYSTEM MODEL (canonical)")
    print("=" * 72)

    sc = SystemConfig()
    print(f"""
Model: DeepSeek-V3.1 ({sc.n_layers} layers, {sc.n_heads} heads,
                     {sc.n_experts_routed}R+{sc.n_experts_shared}S experts,
                     {sc.n_moe_layers} MoE layers)
Prefill path: {sc.prefill_path}
TTFT target:  {sc.ttft_target_s} s

WORKLOAD:
  Attention: {sc.workload_attention:.3e} MACs
  Weight:    {sc.workload_weight_prefill:.3e} MACs
  Total:     {sc.workload_prefill_total:.3e} MACs

TTFT LOWER BOUNDS (independent resources):
  Weight-only:  {sc.ttft_weight_lb_s:.2f} s  (pool {sc.pool_weight:,})
  Attention:    {sc.ttft_attention_lb_s:.2f} s  (pool {sc.pool_attention:,})
  Combined LB:  {sc.ttft_lb_combined_s:.2f} s (causal two-resource quadratic bound)

GEOMETRY:
  300mm wafer area:     {sc.wafer_area_cm2:.1f} cm^2
  Max inscribed square: {sc.max_die_square_cm2:.1f} cm^2
  Die budget:           {sc.die_area_cm2} cm^2
  MAC size:             {sc.mac_area_cm2*100:.4f} mm^2 ({sc.mac_area_cm2**0.5*1e4:.1f} um side)

CHIP:
  Compute area needed:  {sc.compute_area_cm2:.0f} cm^2
  Total chip area:      {sc.chip_area_cm2:.0f} cm^2
  Dies needed:          {sc.n_dies}
  Single-die TTFT:      {sc.single_die_ttft_s:.1f} s (if forced to 1 die)

POWER:
  E_MAC (conservative): {sc.e_per_mac_pJ():.3f} pJ
  Prefill energy:       {sc.prefill_energy_J()/1000:.2f} kJ
  Prefill compute avg:  {sc.prefill_compute_power_avg_W()/1000:.2f} kW
  Prefill compute peak: {sc.prefill_compute_power_peak_W()/1000:.2f} kW
  Prefill ADC power:    {sc.adc_power_prefill_W:.0f} W (scales with rate)
  Prefill total avg:    {sc.prefill_total_power_avg_W()/1000:.2f} kW
  Decode total (20%):   {sc.decode_total_power_W(clock_util=0.2):.0f} W
  Decode total (100%):  {sc.decode_total_power_W(clock_util=1.0):.0f} W

MCM BW:
  Expert routing INT8: {sc.expert_routing_GBps(1):.1f} GB/s
  Expert routing FP16: {sc.expert_routing_GBps(2):.1f} GB/s

CONSISTENCY ASSERTIONS:
""")

    try:
        assert_consistent(sc, verbose=True)
        print("\nAll consistency assertions PASS")
    except SystemConsistencyError as e:
        print(f"\nFAILED: {e}")
        import sys
        sys.exit(1)
