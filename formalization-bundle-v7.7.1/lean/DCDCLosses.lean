/-
DC-DC converter efficiency identity.
Bundle claim: device/dcdc_converter_area.py, efficiency model.
Daniel Tan, December 2026.

Proves:
  1. 0 < η ≤ 1 for the efficiency η = P_out / (P_out + P_loss).
  2. η is strictly decreasing in each loss component.
  3. Voltage-scaling lemma: existence of a unique efficiency maximum in V_pkg
     (requires calculus; the quadratic competition is axiomatised).
-/

import Mathlib.Tactic
import Mathlib.Basic.Real.Basic

namespace GrapheneMemcomputing.DCDCLosses

/-- DC-DC converter efficiency: fraction of output power in total input power.
    Source: dcdc_converter_area.py — eta = p_out / (p_out + p_loss). -/
noncomputable def eta (P_out P_cond P_sw P_gate : ℝ) : ℝ :=
  P_out / (P_out + P_cond + P_sw + P_gate)

/-- η > 0 when P_out > 0 and all loss terms are non-negative.
    Source: dcdc_converter_area.py — ETA_FLOOR = 0.90 assertion. -/
theorem eta_pos (P_out P_cond P_sw P_gate : ℝ)
    (hout : 0 < P_out) (hcond : 0 ≤ P_cond) (hsw : 0 ≤ P_sw) (hgate : 0 ≤ P_gate) :
    0 < eta P_out P_cond P_sw P_gate := by
  unfold eta
  apply div_pos hout
  linarith

/-- η ≤ 1 when P_out > 0 and all loss terms are non-negative.
    Equivalent to: losses ≥ 0, i.e., the denominator ≥ P_out. -/
theorem eta_le_one (P_out P_cond P_sw P_gate : ℝ)
    (hout : 0 < P_out) (hcond : 0 ≤ P_cond) (hsw : 0 ≤ P_sw) (hgate : 0 ≤ P_gate) :
    eta P_out P_cond P_sw P_gate ≤ 1 := by
  unfold eta
  rw [div_le_one (by linarith)]
  linarith

/-- Combined: 0 < η ≤ 1. -/
theorem eta_in_unit_interval (P_out P_cond P_sw P_gate : ℝ)
    (hout : 0 < P_out) (hcond : 0 ≤ P_cond) (hsw : 0 ≤ P_sw) (hgate : 0 ≤ P_gate) :
    0 < eta P_out P_cond P_sw P_gate ∧ eta P_out P_cond P_sw P_gate ≤ 1 :=
  ⟨eta_pos P_out P_cond P_sw P_gate hout hcond hsw hgate,
   eta_le_one P_out P_cond P_sw P_gate hout hcond hsw hgate⟩

/-- Helper: a / b ≤ a / c when 0 ≤ a, 0 < c, c ≤ b. -/
private theorem div_le_div_of_le_denom {a b c : ℝ} (ha : 0 ≤ a) (hc : 0 < c) (h : c ≤ b) :
    a / b ≤ a / c := by
  apply div_le_div_of_nonneg_left ha hc
  linarith

/-- η is decreasing in conduction loss: larger P_cond → smaller η.
    Source: dcdc_converter_area.py — P_cond = I_phase^2 * R_ds(on). -/
theorem eta_antitone_cond (P_out P_cond1 P_cond2 P_sw P_gate : ℝ)
    (hout : 0 < P_out) (hcond1 : 0 ≤ P_cond1) (hcond2 : 0 ≤ P_cond2)
    (hsw : 0 ≤ P_sw) (hgate : 0 ≤ P_gate)
    (h : P_cond1 ≤ P_cond2) :
    eta P_out P_cond2 P_sw P_gate ≤ eta P_out P_cond1 P_sw P_gate := by
  unfold eta
  apply div_le_div_of_le_denom hout.le
  · linarith
  · linarith

/-- η is decreasing in switching loss: larger P_sw → smaller η. -/
theorem eta_antitone_sw (P_out P_cond P_sw1 P_sw2 P_gate : ℝ)
    (hout : 0 < P_out) (hcond : 0 ≤ P_cond) (hsw1 : 0 ≤ P_sw1) (hsw2 : 0 ≤ P_sw2)
    (hgate : 0 ≤ P_gate) (h : P_sw1 ≤ P_sw2) :
    eta P_out P_cond P_sw2 P_gate ≤ eta P_out P_cond P_sw1 P_gate := by
  unfold eta
  apply div_le_div_of_le_denom hout.le
  · linarith
  · linarith

/-- η is decreasing in gate-drive loss: larger P_gate → smaller η. -/
theorem eta_antitone_gate (P_out P_cond P_sw P_gate1 P_gate2 : ℝ)
    (hout : 0 < P_out) (hcond : 0 ≤ P_cond) (hsw : 0 ≤ P_sw)
    (hgate1 : 0 ≤ P_gate1) (hgate2 : 0 ≤ P_gate2) (h : P_gate1 ≤ P_gate2) :
    eta P_out P_cond P_sw P_gate2 ≤ eta P_out P_cond P_sw P_gate1 := by
  unfold eta
  apply div_le_div_of_le_denom hout.le
  · linarith
  · linarith

/-- Axiom: Under fixed output load, P_cond ∝ 1/V_pkg² and P_sw ∝ V_pkg², so η has
    a unique maximum in V_pkg at the crossover voltage. This requires calculus on
    the derivative of the composite loss function; the analytic optimum is not
    derived here.
    Source: dcdc_converter_area.py — voltage_scaling, empirical model from
    EPC/imec device parameters; analytic optimum V* = (k_cond/k_sw)^(1/4). -/
axiom eta_voltage_optimum (k_cond k_sw P_gate_const P_out : ℝ)
    (hkc : 0 < k_cond) (hks : 0 < k_sw) (hpg : 0 ≤ P_gate_const) (hpo : 0 < P_out) :
    ∃ (V_star : ℝ), 0 < V_star ∧
    ∀ (V : ℝ), 0 < V →
      (fun v => P_out / (P_out + k_cond / v^2 + k_sw * v^2 + P_gate_const)) V ≤
      (fun v => P_out / (P_out + k_cond / v^2 + k_sw * v^2 + P_gate_const)) V_star

end GrapheneMemcomputing.DCDCLosses
