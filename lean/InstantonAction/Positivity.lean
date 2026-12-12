import InstantonAction.Bounds
import InstantonAction.Kink
import InstantonAction.Sinc
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

open Finset Real

/-!
Positivity of the action and prefactor pieces the rate uses.
-/

theorem quarticWell_pos_coeff (V0 a x : ℝ) (hV : 0 ≤ V0) : 0 ≤ quarticWell V0 a x :=
  quarticWell_nonneg V0 a x hV

theorem kinkAction_nonneg (V0 a : ℝ) (ha : 0 ≤ a) (hV : 0 ≤ V0) : 0 ≤ kinkAction V0 a := by
  unfold kinkAction
  positivity

theorem kinetic_one_mode_nonneg (m β ν c : ℝ) (hm : 0 ≤ m) (hβ : 0 ≤ β) :
    0 ≤ m * (β / 4) * ν ^ 2 * c ^ 2 := by positivity

theorem spring_sum_nonneg {ι : Type} (s : Finset ι) (f : ι → ℝ) :
    0 ≤ ∑ i ∈ s, f i ^ 2 :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

theorem exp_neg_action_pos (S : ℝ) : 0 < exp (-S) := exp_pos _

theorem eckart_prefactor_pos (α b : ℝ) (hα : 0 < α) (hb : 0 < b) :
    0 < 2 * sqrt (π * α / b) := by positivity

theorem eckart_kappa_pos (α b : ℝ) (hα : 0 < α) (hb : 0 < b) :
    0 < 2 * sqrt (π * α / b) * exp (α * (b - 1) ^ 2 / b) := by positivity

theorem eckartReduced_nonpos (α b : ℝ) (hα : 0 ≤ α) (hb : 0 < b) :
    eckartReduced α b ≤ 0 := by
  simp only [eckartReduced]
  have hpos : 0 ≤ α * (b - 1) ^ 2 / b := by positivity
  have hneg : -α * (b - 1) ^ 2 / b = -(α * (b - 1) ^ 2 / b) := by ring
  rw [hneg]
  exact neg_nonpos.mpr hpos

theorem matsubara_factor_gt_one (ν ω2 : ℝ) (hν : 0 < ν ^ 2) (hω : 0 < ω2) :
    1 < (ν ^ 2 + ω2) / ν ^ 2 := by
  rw [lt_div_iff₀ hν]
  linarith

theorem sinh_div_pos (y : ℝ) (hy : y ≠ 0) : 0 < sinh y / y := by
  rcases lt_or_gt_of_ne hy with hy | hy
  · have hs : ¬ 0 ≤ sinh y := by
      rw [sinh_nonneg_iff]
      exact not_le.mpr hy
    exact div_pos_of_neg_of_neg (lt_of_not_ge hs) hy
  · exact div_pos (sinh_pos_iff.mpr hy) hy

theorem quartic_curvature_signs (V0 a : ℝ) (ha : a ≠ 0) (hV : 0 < V0) :
    quarticWellDeriv2 V0 a 0 < 0 ∧ 0 < quarticWellDeriv2 V0 a a := by
  have h := quarticWell_curvature V0 a ha
  constructor
  · rw [h.1]
    have hpos : (0 : ℝ) < 4 * V0 / a ^ 2 := by positivity
    have hform : -4 * V0 / a ^ 2 = -(4 * V0 / a ^ 2) := by ring
    rw [hform]
    exact neg_lt_zero.mpr hpos
  · rw [h.2.1]
    positivity

theorem sinc_gap_nonneg (u : ℝ) (hu : u ≠ 0) : 0 ≤ 1 - (sin u / u) ^ 2 :=
  (sinc_gap u hu).1

theorem bead_phase_pos (m N : ℕ) (hm : 0 < m) (hN : 0 < N) : 0 < beadPhase m N := by
  unfold beadPhase
  positivity
