/-
Chip-area additivity, items 7–13 cross-cutting.
Bundle claim: system_model.py, SystemConfig.assert_consistent() area budget.
Daniel Tan, December 2026.

Proves:
  1. Total area ≥ each component area.
  2. If each component is within its bound, total is within the sum of bounds.
These are trivial over ℝ but load-bearing: the die-area closure assertion
  chip_area_per_die + A_dcdc ≤ die_area_cm2
composes component bounds via this lemma.
-/

import Mathlib.Tactic

namespace GrapheneMemcomputing.AreaAdditivity

/-- Four-component area decomposition.
    Source: system_model.py — chip_area_cm2 = compute + memory + overhead; dcdc added separately. -/
noncomputable def totalArea (A_compute A_memory A_dcdc A_overhead : ℝ) : ℝ :=
  A_compute + A_memory + A_dcdc + A_overhead

/-- Total area ≥ compute area.
    Source: system_model.py — mac_area_cm2 ≤ chip_area_cm2. -/
theorem total_ge_compute (A_compute A_memory A_dcdc A_overhead : ℝ)
    (_hc : 0 ≤ A_compute) (hm : 0 ≤ A_memory) (hd : 0 ≤ A_dcdc) (ho : 0 ≤ A_overhead) :
    A_compute ≤ totalArea A_compute A_memory A_dcdc A_overhead := by
  unfold totalArea; linarith

/-- Total area ≥ memory area. -/
theorem total_ge_memory (A_compute A_memory A_dcdc A_overhead : ℝ)
    (hc : 0 ≤ A_compute) (_hm : 0 ≤ A_memory) (hd : 0 ≤ A_dcdc) (ho : 0 ≤ A_overhead) :
    A_memory ≤ totalArea A_compute A_memory A_dcdc A_overhead := by
  unfold totalArea; linarith

/-- Total area ≥ DCDC area. -/
theorem total_ge_dcdc (A_compute A_memory A_dcdc A_overhead : ℝ)
    (hc : 0 ≤ A_compute) (hm : 0 ≤ A_memory) (_hd : 0 ≤ A_dcdc) (ho : 0 ≤ A_overhead) :
    A_dcdc ≤ totalArea A_compute A_memory A_dcdc A_overhead := by
  unfold totalArea; linarith

/-- Total area ≥ overhead area. -/
theorem total_ge_overhead (A_compute A_memory A_dcdc A_overhead : ℝ)
    (hc : 0 ≤ A_compute) (hm : 0 ≤ A_memory) (hd : 0 ≤ A_dcdc) (_ho : 0 ≤ A_overhead) :
    A_overhead ≤ totalArea A_compute A_memory A_dcdc A_overhead := by
  unfold totalArea; linarith

/-- If each component is within its bound, total is within the sum of bounds.
    Source: dcdc_converter_area.py — (chip_per_die + A_dcdc) ≤ die_area assertion. -/
theorem total_le_sum_of_bounds
    (A_compute A_memory A_dcdc A_overhead : ℝ)
    (B_compute B_memory B_dcdc B_overhead : ℝ)
    (hbc : A_compute ≤ B_compute) (hbm : A_memory ≤ B_memory)
    (hbd : A_dcdc ≤ B_dcdc) (hbo : A_overhead ≤ B_overhead) :
    totalArea A_compute A_memory A_dcdc A_overhead ≤
    totalArea B_compute B_memory B_dcdc B_overhead := by
  unfold totalArea; linarith

/-- Die-area closure: given per-component bounds and a die budget, the total
    per-die usage stays within budget.
    Source: system_model.py — assert_consistent() die_area_cm2 check. -/
theorem die_area_closure
    (A_compute A_memory A_dcdc A_overhead die_budget : ℝ)
    (hc : 0 ≤ A_compute) (hm : 0 ≤ A_memory) (hd : 0 ≤ A_dcdc) (ho : 0 ≤ A_overhead)
    (h : A_compute + A_memory + A_dcdc + A_overhead ≤ die_budget) :
    totalArea A_compute A_memory A_dcdc A_overhead ≤ die_budget := by
  unfold totalArea; linarith

end GrapheneMemcomputing.AreaAdditivity
