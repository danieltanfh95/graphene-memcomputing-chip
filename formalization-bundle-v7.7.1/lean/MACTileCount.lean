/-
INT8 MAC tile-count identity.
Bundle claim: system_model.py, int8_mac_tiles = int8_mac_nands * tiles_per_nand.
Daniel Tan, December 2026.

The yosys abc -g NAND synthesis output (N_NAND = 1270) is an external oracle;
its value is axiomatised with a range bound. The tile count is then:
  N_tiles = N_NAND * tiles_per_nand = 1270 * 14 = 17780.
-/

import Mathlib.Tactic

namespace GrapheneMemcomputing.MACTileCount

/-- Axiom: yosys abc -g NAND synthesis of hdl/wallace_mac.v gives N_NAND
    NAND-equivalent gates in the range [1260, 1280].
    Source: yosys abc -g NAND on hdl/wallace_mac.v; canonical value 1270 =
    731 NAND + 341 NOT + 33 DFF×6, re-checked by invariant_checks.py. -/
axiom yosys_wallace_8x8_signed_nand_count : ∃ (N_NAND : ℕ), 1260 ≤ N_NAND ∧ N_NAND ≤ 1280

/-- Canonical NAND count from yosys.
    Source: system_model.py int8_mac_nands = 1270. -/
def canonical_nand_count : ℕ := 1270

/-- Tiles per NAND-equivalent: each physical graphene memcomputing tile implements
    one NAND-equivalent of logic.  tiles_per_nand = 14.
    Source: system_model.py tiles_per_nand = 14 (DFF = 6 NAND, Wallace tree gates). -/
def tiles_per_nand : ℕ := 14

/-- MAC tile-count identity: N_tiles = N_NAND * tiles_per_nand.
    Source: system_model.py int8_mac_tiles = int8_mac_nands * tiles_per_nand. -/
def mac_tile_count (N_NAND : ℕ) : ℕ := N_NAND * tiles_per_nand

/-- At the canonical NAND count, the tile count is exactly 17780.
    This is the canonical value. -/
theorem mac_tile_count_canonical : mac_tile_count canonical_nand_count = 17780 := by
  unfold mac_tile_count canonical_nand_count tiles_per_nand
  decide

/-- The tile count is monotone in the NAND count. -/
theorem mac_tile_count_monotone (n1 n2 : ℕ) (h : n1 ≤ n2) :
    mac_tile_count n1 ≤ mac_tile_count n2 := by
  unfold mac_tile_count tiles_per_nand
  exact Nat.mul_le_mul_right 14 h

/-- Given the yosys axiom, the tile count is in the range [17640, 17920]. -/
theorem mac_tile_count_in_range :
    ∃ (N_tiles : ℕ), 17640 ≤ N_tiles ∧ N_tiles ≤ 17920 ∧
    ∃ (N_NAND : ℕ), 1260 ≤ N_NAND ∧ N_NAND ≤ 1280 ∧ mac_tile_count N_NAND = N_tiles := by
  obtain ⟨N, hlo, hhi⟩ := yosys_wallace_8x8_signed_nand_count
  exact ⟨mac_tile_count N, by unfold mac_tile_count tiles_per_nand; omega,
         by unfold mac_tile_count tiles_per_nand; omega,
         N, hlo, hhi, rfl⟩

end GrapheneMemcomputing.MACTileCount
