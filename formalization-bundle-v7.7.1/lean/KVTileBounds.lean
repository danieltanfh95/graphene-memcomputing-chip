/-
K/V tile algebra bounds.
Bundle claim: kv_tiled_reuse.py, B_min derivation.
Daniel Tan, December 2026.

Proves: B_min = ceil(131072 / 768) = 171, and the per-tile cost constraint
  c_tile(B) = 320 + ceil(131072 / B) ≤ 1088  implies  B ≥ 171.
-/

import Mathlib.Tactic

namespace GrapheneMemcomputing.KVTileBounds

/-- Ceiling division of naturals: ceil(a / b) = (a + b - 1) / b for b > 0.
    Bundle claim: kv_tiled_reuse.py, the per-tile MAC cost formula. -/
def natCeilDiv (a b : ℕ) : ℕ := (a + b - 1) / b

/-- Per-tile cost at block size B: ATTN_EXP + ceil(K_latent / B).
    With ATTN_EXP = 320, K_latent = 131072. -/
def ctile (B : ℕ) : ℕ := 320 + natCeilDiv 131072 B

/-- The minimum block size B_min = ceil(131072 / 768) = 171.
    Bundle claim: kv_tiled_reuse.py line 129: B_MIN = math.ceil(PROJ_PER_POS / _gap). -/
theorem kv_tile_b_min_value : natCeilDiv 131072 768 = 171 := by decide

/-- If the per-tile cost stays within the absorbed budget (1088 MACs),
    then the block size satisfies B ≥ 171.
    Source: kv_tiled_reuse.py — inequality ATTN_EXP + K_latent/B ≤ ATTN_ABS. -/
theorem kv_tile_min_block_size (B : ℕ) (hB : 0 < B) (h : ctile B ≤ 1088) : 171 ≤ B := by
  unfold ctile natCeilDiv at h
  -- h : 320 + (131072 + B - 1) / B ≤ 1088
  have hB1 : 1 ≤ B := hB
  have hq : (131072 + B - 1) / B ≤ 768 := by omega
  -- Since B ≥ 1: 131072 + B - 1 = 131071 + B (Nat subtraction)
  have sub_eq : 131072 + B - 1 = 131071 + B := by omega
  rw [sub_eq] at hq
  -- Decompose via div/mod: B * q + r = 131071 + B
  have dmod : B * ((131071 + B) / B) + (131071 + B) % B = 131071 + B :=
    Nat.div_add_mod (131071 + B) B
  have rlt : (131071 + B) % B < B := Nat.mod_lt _ hB
  -- B * q ≥ 131072: from B*q + r = 131071+B and r < B
  have hBq_lb : 131072 ≤ B * ((131071 + B) / B) := by nlinarith
  -- B * q ≤ B * 768: from q ≤ 768 and B ≥ 0
  have hBq_ub : B * ((131071 + B) / B) ≤ B * 768 := by nlinarith [Nat.zero_le B]
  -- B * 768 ≥ 131072 → B ≥ 171 (since 170 * 768 = 130560 < 131072)
  have h768 : 131072 ≤ B * 768 := le_trans hBq_lb hBq_ub
  omega

end GrapheneMemcomputing.KVTileBounds
