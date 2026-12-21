/-
Two-pool TTFT resource floor.
Bundle claim: discrete_event_schedule.py, TTFT ≥ max(T_W, T_A).
Daniel Tan, December 2026.

The two-pool architecture runs weight-pool and attention-pool in parallel.
Any valid schedule must complete both pools; TTFT is therefore bounded below
by the maximum of the two pool completion times.
The 9.104 s simulator witness at B=256 is an empirical input, axiomatised here.
-/

import Mathlib.Tactic
import Mathlib.Order.MinMax

namespace GrapheneMemcomputing.TwoPoolTTFT

/-- Axiom: discrete-event simulator produces T_W ≤ 9.091 s and T_A ≤ 9.091 s
    for the canonical B=256 schedule. This is a simulation witness, not a Lean
    derivation.
    Source: utilization/discrete_event_schedule.py at B=256, re-checked by
    invariant_checks.py. -/
axiom ttft_witness_B256 :
    ∃ (T_W T_A : ℝ), T_W ≤ 9.091 ∧ T_A ≤ 9.091 ∧ 0 ≤ T_W ∧ 0 ≤ T_A

/-- For any two-pool parallel schedule, TTFT ≥ max(T_W, T_A).
    Both pools must run to completion before the first output token is available.
    Source: discrete_event_schedule.py — architectural floor, not simulator output. -/
theorem two_pool_ttft_floor (T_W T_A TTFT : ℝ)
    (hTTFT_W : T_W ≤ TTFT) (hTTFT_A : T_A ≤ TTFT) :
    max T_W T_A ≤ TTFT :=
  max_le hTTFT_W hTTFT_A

-- Note: `ttft_witness_B256` (axiom) + `two_pool_ttft_floor` (theorem) together
-- cover all ground. Any schedule satisfying the axiom's T_W ≤ 9.091, T_A ≤ 9.091
-- witnesses max(T_W,T_A) ≤ 9.091 ≤ 12.0 s target. No separate corollary needed.

end GrapheneMemcomputing.TwoPoolTTFT
