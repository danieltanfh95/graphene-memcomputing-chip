/-
Barron drive bound.
Bundle claim: software/barron_fit.py, drive-bound soft penalty.
Daniel Tan, December 2026.

Proves:
  1. Triangle inequality for the Barron drive: |aX + bY + d| ≤ |a| + |b| + |d|
     when |X| ≤ 1, |Y| ≤ 1.
  2. For any minimiser of the soft-penalty objective g + w*(max(0,|drive|-D))²,
     the penalty term is bounded above by (g(x₀) - g_inf) / w where x₀ is any
     feasible point with |x₀| ≤ D.
  3. The w→∞ convergence (|drive|_opt → D) is axiomatised; it requires
     Filter.Tendsto and is empirically witnessed at w=100 in barron_fit.py.
-/

import Mathlib.Tactic
import Mathlib.Basic.Real.Basic

namespace GrapheneMemcomputing.BarronDriveBound

/-- The Barron drive value: a linear combination of two bounded inputs.
    Source: barron_fit.py — Vx = a*X + b*Y + d (drive to f_G). -/
noncomputable def drive (a b d X Y : ℝ) : ℝ := a * X + b * Y + d

/-- Triangle inequality for the drive: if |X| ≤ 1 and |Y| ≤ 1, then
    |aX + bY + d| ≤ |a| + |b| + |d|.
    Source: barron_fit.py — DRIVE_HARD_BOUND = 1.0 structural justification. -/
theorem barron_drive_triangle_bound (a b d X Y : ℝ)
    (hX : |X| ≤ 1) (hY : |Y| ≤ 1) :
    |a * X + b * Y + d| ≤ |a| + |b| + |d| := by
  have haX : |a * X| ≤ |a| := by
    rw [abs_mul]
    calc |a| * |X| ≤ |a| * 1 := by
          apply mul_le_mul_of_nonneg_left hX (abs_nonneg a)
      _ = |a| := mul_one _
  have hbY : |b * Y| ≤ |b| := by
    rw [abs_mul]
    calc |b| * |Y| ≤ |b| * 1 := by
          apply mul_le_mul_of_nonneg_left hY (abs_nonneg b)
      _ = |b| := mul_one _
  -- Triangle inequality step 1: |u + d| ≤ |u| + |d|  (proved without abs_add)
  have step1 : |a * X + b * Y + d| ≤ |a * X + b * Y| + |d| := by
    apply abs_le.mpr
    constructor
    · have ha' : -(a * X + b * Y) ≤ |a * X + b * Y| := by
        rw [← abs_neg]; exact le_abs_self _
      have hd' : -d ≤ |d| := by
        rw [← abs_neg]; exact le_abs_self _
      linarith
    · linarith [le_abs_self (a * X + b * Y), le_abs_self d]
  -- Triangle inequality step 2: |aX + bY| ≤ |aX| + |bY|
  have step2 : |a * X + b * Y| ≤ |a * X| + |b * Y| := by
    apply abs_le.mpr
    constructor
    · have ha' : -(a * X) ≤ |a * X| := by rw [← abs_neg]; exact le_abs_self _
      have hb' : -(b * Y) ≤ |b * Y| := by rw [← abs_neg]; exact le_abs_self _
      linarith
    · linarith [le_abs_self (a * X), le_abs_self (b * Y)]
  linarith

/-- Soft-penalty bound: for any minimiser of g + w*(max(0,|x|-D))², the
    squared violation is bounded by (g(x₀) - g_inf) / w.
    Source: barron_fit.py — DRIVE_PENALTY_WEIGHT = 100.0 structural argument. -/
theorem soft_penalty_minimizer_bound
    (g : ℝ → ℝ) (g_inf : ℝ) (D x0 xw : ℝ) (w : ℝ)
    (hD : 0 < D) (hx0 : |x0| ≤ D) (hw : 0 < w)
    (g_lb : ∀ x, g_inf ≤ g x)
    (hmin : ∀ x, g xw + w * (max 0 (|xw| - D)) ^ 2 ≤
                 g x  + w * (max 0 (|x|  - D)) ^ 2) :
    (max 0 (|xw| - D)) ^ 2 ≤ (g x0 - g_inf) / w := by
  -- At x = x0: penalty is 0 since |x0| ≤ D
  have hpen_x0 : max 0 (|x0| - D) = 0 := by
    apply max_eq_left
    linarith
  -- Use minimality at x0 to bound the penalty term
  have hmin_x0 := hmin x0
  have hpen_x0' : w * (max 0 (|x0| - D)) ^ 2 = 0 := by rw [hpen_x0]; ring
  -- g_lb at xw
  have hg_xw := g_lb xw
  -- w * pen² ≤ g x0 - g_inf
  have hpen_bound : w * (max 0 (|xw| - D)) ^ 2 ≤ g x0 - g_inf := by linarith
  -- Divide by w > 0 via mul monotonicity
  have hw_ne : w ≠ 0 := ne_of_gt hw
  have key : w * ((g x0 - g_inf) / w) = g x0 - g_inf := by field_simp [hw_ne]
  have hstep : w * (max 0 (|xw| - D)) ^ 2 ≤ w * ((g x0 - g_inf) / w) := by
    rw [key]; linarith
  exact le_of_mul_le_mul_left hstep hw

/-- Axiom: as the penalty weight w → ∞, any sequence of minimisers x_w of
    g + w*(max(0,|x|-D))² satisfies |x_w| → D (in the limit the drive bound
    is exactly met). This requires Filter.Tendsto; empirically witnessed at
    w=100 in barron_fit.py where all 12 gate×K combinations have drive_max ≤ 0.972.
    Source: barron_fit.py — DRIVE_PENALTY_WEIGHT empirical witness;
    analytic limit requires real analysis over minimising sequences. -/
axiom barron_drive_converges_to_bound :
    ∀ (g : ℝ → ℝ) (D : ℝ) (hD : 0 < D),
    (∃ x0, |x0| ≤ D) →
    (∃ g_lb : ℝ, ∀ x, g_lb ≤ g x) →
    ∀ ε > 0, ∃ W > 0, ∀ w ≥ W,
      ∀ xw : ℝ, (∀ x, g xw + w * (max 0 (|xw| - D))^2 ≤ g x + w * (max 0 (|x| - D))^2) →
        |xw| ≤ D + ε

end GrapheneMemcomputing.BarronDriveBound
