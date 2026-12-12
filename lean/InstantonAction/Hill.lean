import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.Analysis.SpecialFunctions.ImproperIntegrals
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Trigonometric.EulerSineProd
import Mathlib.Analysis.SumIntegralComparisons
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

open scoped Topology

open Filter Finset MeasureTheory Real Set Matrix

/-!
Hill-determinant identities used by the rate: the free symbol, the `1/j⁴`
tail, Euler's sine product, and the bordered determinant of a diagonal zero mode.
-/

theorem hasDerivAt_free_cos (ν τ : ℝ) :
    HasDerivAt (fun t : ℝ => cos (ν * t)) (-ν * sin (ν * τ)) τ := by
  have hlin : HasDerivAt (fun t : ℝ => ν * t) ν τ := by
    refine ((hasDerivAt_id τ).const_mul ν).congr_deriv ?_
    ring
  refine ((hasDerivAt_cos (ν * τ)).comp τ hlin).congr_deriv ?_
  ring

theorem hasDerivAt_free_hill (ν τ : ℝ) :
    HasDerivAt (fun t : ℝ => -ν * sin (ν * t)) (-(ν ^ 2) * cos (ν * τ)) τ := by
  have hlin : HasDerivAt (fun t : ℝ => ν * t) ν τ := by
    refine ((hasDerivAt_id τ).const_mul ν).congr_deriv ?_
    ring
  have hsin := (hasDerivAt_sin (ν * τ)).comp τ hlin
  have h := hsin.const_mul (-ν)
  refine h.congr_deriv ?_
  ring

/-- `(-d²/dτ²) cos(ν τ) = ν² cos(ν τ)`. -/
theorem free_hill_symbol (ν τ : ℝ) :
    HasDerivAt (fun t : ℝ => -ν * sin (ν * t)) (-(ν ^ 2) * cos (ν * τ)) τ ∧
      HasDerivAt (fun t : ℝ => cos (ν * t)) (-ν * sin (ν * τ)) τ :=
  ⟨hasDerivAt_free_hill ν τ, hasDerivAt_free_cos ν τ⟩

theorem tail_double_window (C J : ℝ) (hJ : J ≠ 0) :
    C / (2 * J) ^ 3 = (1 / 7) * (C / J ^ 3 - C / (2 * J) ^ 3) := by
  field_simp [hJ]
  ring

theorem matsubara_remainder_seventh (C J : ℝ) (hC : 0 ≤ C) (hJ : 0 < J) :
    C / (2 * J) ^ 3 = (1 / 7) * (C / J ^ 3 - C / (2 * J) ^ 3) ∧
      0 ≤ C / J ^ 3 - C / (2 * J) ^ 3 := by
  constructor
  · exact tail_double_window C J (ne_of_gt hJ)
  · have h8 : (0 : ℝ) < (2 * J) ^ 3 := by positivity
    have hJ3 : 0 < J ^ 3 := by positivity
    have hle : 1 / (2 * J) ^ 3 ≤ 1 / J ^ 3 := by
      rw [one_div_le_one_div h8 hJ3]
      nlinarith
    have hdiff : 0 ≤ 1 / J ^ 3 - 1 / (2 * J) ^ 3 := sub_nonneg.mpr hle
    have := mul_nonneg hC hdiff
    simpa [div_eq_mul_inv, mul_sub] using this

theorem pair_kernel (j n : ℝ) (hj : j ≠ 0) (hjn : j + n ≠ 0) (hn : n ≠ 0) :
    1 / (j ^ 2 * (j + n) ^ 2) = (1 / n ^ 2) * (1 / j - 1 / (j + n)) ^ 2 := by
  field_simp [hj, hjn, hn]
  ring

theorem pair_kernel_reflect (j n : ℝ) (hj : j ≠ 0) (hjn : j + n ≠ 0) :
    1 / ((-j - n) ^ 2 * (-j) ^ 2) = 1 / (j ^ 2 * (j + n) ^ 2) := by
  have hsq : (-j - n) ^ 2 * (-j) ^ 2 = j ^ 2 * (j + n) ^ 2 := by ring
  rw [hsq]

theorem pair_le_fourth (j n : ℝ) (hj : 0 < j) (hn : 0 ≤ n) :
    1 / (j ^ 2 * (j + n) ^ 2) ≤ 1 / j ^ 4 := by
  have hjn : 0 < j + n := by linarith
  have hleft : 0 < j ^ 2 * (j + n) ^ 2 := by positivity
  have hright : 0 < j ^ 4 := by positivity
  rw [one_div_le_one_div hleft hright]
  have : j ≤ j + n := by linarith
  have hj0 : 0 ≤ j := hj.le
  have hsq : j ^ 2 ≤ (j + n) ^ 2 := by nlinarith
  nlinarith

/-- Euler's sine product tends to `sin(π · (y/π))`. -/
theorem tendsto_matsubara_sin (y : ℝ) :
    Tendsto (fun n : ℕ => π * (y / π) *
        ∏ j ∈ range n, (1 - (y / π) ^ 2 / ((j : ℝ) + 1) ^ 2))
      atTop (𝓝 (sin (π * (y / π)))) :=
  tendsto_euler_sin_prod (y / π)

/-- Border of a diagonal zero mode: `det = -(∏ kept eigenvalues)`. -/
theorem border_det_diagonal {n : ℕ} (d : Fin n → ℝ) :
    (fromBlocks (diagonal d) (0 : Matrix (Fin n) (Fin 2) ℝ) (0 : Matrix (Fin 2) (Fin n) ℝ)
        !![0, 1; 1, 0]).det = -∏ i, d i := by
  simp [det_fromBlocks_zero₂₁, det_diagonal, det_fin_two]

theorem log_abs_border_det {n : ℕ} (d : Fin n → ℝ) (hd : ∀ i, 0 < d i) :
    log |(fromBlocks (diagonal d) (0 : Matrix (Fin n) (Fin 2) ℝ)
        (0 : Matrix (Fin 2) (Fin n) ℝ) !![0, 1; 1, 0]).det|
      = ∑ i, log (d i) := by
  rw [border_det_diagonal]
  have hprod : 0 < ∏ i, d i := Finset.prod_pos fun i _ => hd i
  rw [abs_neg, abs_of_pos hprod, log_prod (fun i _ => (hd i).ne')]
