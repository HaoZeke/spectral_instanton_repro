import InstantonAction.Bounds
import InstantonAction.Kink
import Mathlib.Analysis.Convex.Deriv
import Mathlib.Analysis.Convex.Function
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

open Real Set

/-!
Convexity the action and the fluctuation logarithm rely on.
-/

lemma hasDerivAt_sq (x : ℝ) : HasDerivAt (fun t : ℝ => t ^ 2) (2 * x) x := by
  simpa using hasDerivAt_pow 2 x

lemma hasDerivAt_two_mul (x : ℝ) : HasDerivAt (fun t : ℝ => 2 * t) 2 x := by
  have h := (hasDerivAt_id x).const_mul 2
  exact h.congr_deriv (by ring)

theorem sq_convexOn : ConvexOn ℝ univ (fun t : ℝ => t ^ 2) := by
  refine convexOn_of_hasDerivWithinAt2_nonneg (f' := fun x : ℝ => 2 * x) (f'' := fun _ : ℝ => 2)
    (D := univ) convex_univ (continuous_pow 2).continuousOn ?_ ?_ ?_
  · intro x hx
    rw [interior_univ] at hx ⊢
    exact (hasDerivAt_sq x).hasDerivWithinAt
  · intro x hx
    rw [interior_univ] at hx ⊢
    exact (hasDerivAt_two_mul x).hasDerivWithinAt
  · intro x hx
    rw [interior_univ] at hx
    norm_num

theorem kinetic_convexOn (κ : ℝ) (hκ : 0 ≤ κ) :
    ConvexOn ℝ univ (fun c : ℝ => κ * c ^ 2) := by
  simpa [smul_eq_mul] using sq_convexOn.smul hκ

lemma eckartShape_alt (b : ℝ) (hb : b ≠ 0) :
    eckartReduced 1 b = -b + 2 - b⁻¹ := by
  simp [eckartReduced]
  field_simp [hb]
  ring

lemma hasDerivAt_eckartShape (b : ℝ) (hb : b ≠ 0) :
    HasDerivAt (fun t : ℝ => -t + 2 - t⁻¹) (-1 + b⁻¹ ^ 2) b := by
  have hid := hasDerivAt_id b
  have hneg := hid.neg
  have hinv := hasDerivAt_inv hb
  have hconst := hasDerivAt_const b (2 : ℝ)
  have h := (hneg.add hconst).sub hinv
  refine h.congr_deriv ?_
  ring

lemma hasDerivAt_eckartShape' (b : ℝ) (hb : b ≠ 0) :
    HasDerivAt (fun t : ℝ => -1 + t⁻¹ ^ 2) (-(2 * b⁻¹ ^ 3)) b := by
  have hinv := hasDerivAt_inv hb
  have hsq := hinv.pow 2
  have hconst := hasDerivAt_const b (-1 : ℝ)
  have h := hconst.add hsq
  refine h.congr_deriv ?_
  ring

theorem eckartReduced_concaveOn (α : ℝ) (hα : 0 ≤ α) :
    ConcaveOn ℝ (Ioi 0) (eckartReduced α) := by
  have hshape : ConcaveOn ℝ (Ioi 0) (eckartReduced 1) := by
    have hfun : EqOn (eckartReduced 1) (fun b : ℝ => -b + 2 - b⁻¹) (Ioi 0) := by
      intro b hb
      exact eckartShape_alt b (ne_of_gt hb)
    refine ConcaveOn.congr ?_ hfun.symm
    refine concaveOn_of_hasDerivWithinAt2_nonpos
      (f' := fun b : ℝ => -1 + b⁻¹ ^ 2) (f'' := fun b : ℝ => -(2 * b⁻¹ ^ 3))
      (D := Ioi (0 : ℝ)) (convex_Ioi 0) ?_ ?_ ?_ ?_
    · refine ContinuousOn.sub (ContinuousOn.add continuous_neg.continuousOn continuousOn_const) ?_
      refine ContinuousOn.inv₀ continuous_id.continuousOn ?_
      intro x hx
      exact ne_of_gt hx
    · intro b hb
      have hb0 : 0 < b := by simpa [interior_Ioi] using hb
      exact (hasDerivAt_eckartShape b (ne_of_gt hb0)).hasDerivWithinAt
    · intro b hb
      have hb0 : 0 < b := by simpa [interior_Ioi] using hb
      exact (hasDerivAt_eckartShape' b (ne_of_gt hb0)).hasDerivWithinAt
    · intro b hb
      have hb0 : 0 < b := by simpa [interior_Ioi] using hb
      have : 0 ≤ 2 * b⁻¹ ^ 3 := by positivity
      linarith
  have hsmul := hshape.smul hα
  refine hsmul.congr ?_
  intro b hb
  simp [eckartReduced]
  ring

lemma hasDerivAt_log_shift (ν2 t : ℝ) (ht : ν2 + t ≠ 0) :
    HasDerivAt (fun s : ℝ => log (ν2 + s)) (1 / (ν2 + t)) t := by
  have hlin : HasDerivAt (fun s : ℝ => ν2 + s) 1 t := by
    refine ((hasDerivAt_id t).const_add ν2).congr_deriv ?_
    ring
  refine ((hasDerivAt_log ht).comp t hlin).congr_deriv ?_
  ring

lemma hasDerivAt_inv_shift (ν2 t : ℝ) (ht : ν2 + t ≠ 0) :
    HasDerivAt (fun s : ℝ => 1 / (ν2 + s)) (-1 / (ν2 + t) ^ 2) t := by
  have hlin : HasDerivAt (fun s : ℝ => ν2 + s) 1 t := by
    refine ((hasDerivAt_id t).const_add ν2).congr_deriv ?_
    ring
  have hcomp := ((hasDerivAt_inv ht).comp t hlin)
  have hfun : ((fun y : ℝ => y⁻¹) ∘ (fun s : ℝ => ν2 + s)) = fun s : ℝ => 1 / (ν2 + s) := by
    funext s
    simp [one_div]
  rw [hfun] at hcomp
  refine hcomp.congr_deriv ?_
  field_simp [ht]

/-- `log(ν² + t)` is concave in the curvature shift. -/
theorem log_shift_concaveOn (ν2 : ℝ) (hν : 0 < ν2) :
    ConcaveOn ℝ (Ioi (-ν2)) (fun t : ℝ => log (ν2 + t)) := by
  refine concaveOn_of_hasDerivWithinAt2_nonpos
    (f' := fun t : ℝ => 1 / (ν2 + t)) (f'' := fun t : ℝ => -1 / (ν2 + t) ^ 2)
    (D := Ioi (-ν2)) (convex_Ioi (-ν2)) ?_ ?_ ?_ ?_
  · refine ContinuousOn.log ?_ ?_
    · fun_prop
    · intro t ht
      have : -ν2 < t := ht
      linarith
  · intro t ht
    have ht0 : -ν2 < t := by simpa [interior_Ioi] using ht
    have hne : ν2 + t ≠ 0 := by linarith
    exact (hasDerivAt_log_shift ν2 t hne).hasDerivWithinAt
  · intro t ht
    have ht0 : -ν2 < t := by simpa [interior_Ioi] using ht
    have hne : ν2 + t ≠ 0 := by linarith
    exact (hasDerivAt_inv_shift ν2 t hne).hasDerivWithinAt
  · intro t ht
    have ht0 : -ν2 < t := by simpa [interior_Ioi] using ht
    have hne : ν2 + t ≠ 0 := by linarith
    have hpos : 0 ≤ 1 / (ν2 + t) ^ 2 := by positivity
    have hform : -1 / (ν2 + t) ^ 2 = -(1 / (ν2 + t) ^ 2) := by ring
    rw [hform]
    exact neg_nonpos.mpr hpos

/-- The quartic well is convex on the outer shoulder `|x| ≥ a/√3`. -/
theorem quarticWell_convexOn_right (V0 a : ℝ) (ha : 0 < a) (hV : 0 ≤ V0) :
    ConvexOn ℝ (Ici (a / sqrt 3)) (quarticWell V0 a) := by
  refine convexOn_of_hasDerivWithinAt2_nonneg
    (f' := fun x : ℝ => 4 * V0 / a ^ 4 * x * (x ^ 2 - a ^ 2))
    (f'' := quarticWellDeriv2 V0 a)
    (D := Ici (a / sqrt 3)) (convex_Ici (a / sqrt 3))
    ?_ ?_ ?_ ?_
  · unfold quarticWell
    fun_prop
  · intro x hx
    have hx' : a / sqrt 3 < x := by simpa [interior_Ici] using hx
    exact (hasDerivAt_quarticWell V0 a x ha.ne').hasDerivWithinAt
  · intro x hx
    exact (hasDerivAt_quarticWellDeriv V0 a x ha.ne').hasDerivWithinAt
  · intro x hx
    have hx' : a / sqrt 3 < x := by simpa [interior_Ici] using hx
    have hx0 : 0 < x := by
      have : 0 < a / sqrt 3 := by positivity
      linarith
    simp [quarticWellDeriv2]
    have hden : 0 < a ^ 4 := by positivity
    have hnum : 0 ≤ 3 * x ^ 2 - a ^ 2 := by
      have hsq : (a / sqrt 3) ^ 2 < x ^ 2 := by
        have hpos : 0 ≤ a / sqrt 3 := by positivity
        exact (sq_lt_sq₀ hpos hx0.le).2 hx'
      have : (a / sqrt 3) ^ 2 = a ^ 2 / 3 := by
        rw [div_pow, sq_sqrt (by norm_num : (0 : ℝ) ≤ 3)]
      nlinarith
    exact div_nonneg (mul_nonneg (by linarith) hnum) hden.le
