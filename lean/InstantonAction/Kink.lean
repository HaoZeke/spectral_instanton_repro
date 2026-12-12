import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.SpecialFunctions.Arsinh
import Mathlib.Analysis.SpecialFunctions.Trigonometric.ArctanDeriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

open scoped Topology

open Filter Real intervalIntegral MeasureTheory Set

/-!
Kink action, sech identities, and the curvature of the quartic well.
-/

noncomputable def quarticWell (V0 a x : ℝ) : ℝ := V0 * (x ^ 2 / a ^ 2 - 1) ^ 2

noncomputable def quarticWellDeriv2 (V0 a x : ℝ) : ℝ :=
  4 * V0 * (3 * x ^ 2 - a ^ 2) / a ^ 4

noncomputable def kinkAction (V0 a : ℝ) : ℝ := (4 / 3) * a * sqrt (2 * V0)

noncomputable def kinkAntideriv (V0 a z : ℝ) : ℝ :=
  sqrt (2 * V0) * (z - z ^ 3 / (3 * a ^ 2))

lemma quarticWell_nonneg (V0 a x : ℝ) (hV : 0 ≤ V0) : 0 ≤ quarticWell V0 a x := by
  unfold quarticWell
  positivity

lemma quarticWell_poly (V0 a x : ℝ) (ha : a ≠ 0) :
    quarticWell V0 a x = V0 / a ^ 4 * (x ^ 2 - a ^ 2) ^ 2 := by
  unfold quarticWell
  field_simp [ha]

lemma hasDerivAt_quarticPoly (a x : ℝ) :
    HasDerivAt (fun t : ℝ => (t ^ 2 - a ^ 2) ^ 2) (4 * x * (x ^ 2 - a ^ 2)) x := by
  have hsq : HasDerivAt (fun t : ℝ => t ^ 2) (2 * x) x := by
    simpa using hasDerivAt_pow 2 x
  have hsub : HasDerivAt (fun t : ℝ => t ^ 2 - a ^ 2) (2 * x) x := by
    refine (hsq.sub (hasDerivAt_const x (a ^ 2))).congr_deriv ?_
    ring
  refine (hsub.pow 2).congr_deriv ?_
  ring

lemma hasDerivAt_quarticPoly' (a x : ℝ) :
    HasDerivAt (fun t : ℝ => 4 * t * (t ^ 2 - a ^ 2)) (4 * (3 * x ^ 2 - a ^ 2)) x := by
  have hid : HasDerivAt (fun t : ℝ => t) 1 x := hasDerivAt_id x
  have hsq : HasDerivAt (fun t : ℝ => t ^ 2) (2 * x) x := by
    simpa using hasDerivAt_pow 2 x
  have hsub : HasDerivAt (fun t : ℝ => t ^ 2 - a ^ 2) (2 * x) x := by
    refine (hsq.sub (hasDerivAt_const x (a ^ 2))).congr_deriv ?_
    ring
  have hmul := (hid.mul hsub).const_mul 4
  have hfun :
      (fun y : ℝ => 4 * ((fun t : ℝ => t) * (fun t : ℝ => t ^ 2 - a ^ 2)) y)
        = fun t : ℝ => 4 * t * (t ^ 2 - a ^ 2) := by
    funext t
    simp
    ring
  have hder : 4 * (1 * (x ^ 2 - a ^ 2) + x * (2 * x)) = 4 * (3 * x ^ 2 - a ^ 2) := by ring
  rw [hfun] at hmul
  exact hmul.congr_deriv hder

lemma hasDerivAt_quarticWell (V0 a x : ℝ) (ha : a ≠ 0) :
    HasDerivAt (quarticWell V0 a) (4 * V0 / a ^ 4 * x * (x ^ 2 - a ^ 2)) x := by
  have hpoly := hasDerivAt_quarticPoly a x
  have hmul := hpoly.const_mul (V0 / a ^ 4)
  have hfun : (fun t : ℝ => V0 / a ^ 4 * (t ^ 2 - a ^ 2) ^ 2) = quarticWell V0 a := by
    funext t
    exact (quarticWell_poly V0 a t ha).symm
  rw [← hfun]
  refine hmul.congr_deriv ?_
  ring

lemma hasDerivAt_quarticWellDeriv (V0 a x : ℝ) (ha : a ≠ 0) :
    HasDerivAt (fun t : ℝ => 4 * V0 / a ^ 4 * t * (t ^ 2 - a ^ 2)) (quarticWellDeriv2 V0 a x) x := by
  have hpoly := (hasDerivAt_quarticPoly' a x).const_mul (V0 / a ^ 4)
  have hfun : (fun t : ℝ => V0 / a ^ 4 * (4 * t * (t ^ 2 - a ^ 2)))
      = fun t : ℝ => 4 * V0 / a ^ 4 * t * (t ^ 2 - a ^ 2) := by
    funext t
    ring
  rw [hfun] at hpoly
  refine hpoly.congr_deriv ?_
  simp [quarticWellDeriv2]
  field_simp [ha]

/-- Curvature at the barrier and at a well. -/
theorem quarticWell_curvature (V0 a : ℝ) (ha : a ≠ 0) :
    quarticWellDeriv2 V0 a 0 = -4 * V0 / a ^ 2 ∧
      quarticWellDeriv2 V0 a a = 8 * V0 / a ^ 2 ∧
      quarticWellDeriv2 V0 a (-a) = 8 * V0 / a ^ 2 := by
  constructor
  · simp [quarticWellDeriv2]
    field_simp [ha]
  · constructor
    · simp [quarticWellDeriv2]
      field_simp [ha]
      ring
    · simp [quarticWellDeriv2]
      field_simp [ha]
      ring

lemma sqrt_two_quartic (V0 a x : ℝ) (ha : 0 < a) (hV : 0 ≤ V0) (hx : |x| ≤ a) :
    sqrt (2 * quarticWell V0 a x) = sqrt (2 * V0) * (1 - x ^ 2 / a ^ 2) := by
  have hx2 : x ^ 2 ≤ a ^ 2 := by
    rw [← sq_abs x, ← sq_abs a]
    exact (sq_le_sq).2 (by simpa [abs_of_pos ha] using hx)
  have hspan : 0 ≤ 1 - x ^ 2 / a ^ 2 := by
    have : x ^ 2 / a ^ 2 ≤ 1 := by
      rw [div_le_one (by positivity : 0 < a ^ 2)]
      exact hx2
    linarith
  unfold quarticWell
  have hsq : (x ^ 2 / a ^ 2 - 1) ^ 2 = (1 - x ^ 2 / a ^ 2) ^ 2 := by ring
  rw [hsq]
  have hmul : 0 ≤ 2 * V0 := by linarith
  rw [show 2 * (V0 * (1 - x ^ 2 / a ^ 2) ^ 2) = (2 * V0) * (1 - x ^ 2 / a ^ 2) ^ 2 by ring,
    sqrt_mul hmul, sqrt_sq hspan]

lemma integral_density_factor (a : ℝ) (ha : 0 < a) :
    (∫ x in (-a)..a, (1 - x ^ 2 / a ^ 2)) = 4 * a / 3 := by
  have hcont : Continuous (fun x : ℝ => 1 - x ^ 2 / a ^ 2) := by fun_prop
  have hint : IntervalIntegrable (fun x : ℝ => 1 - x ^ 2 / a ^ 2) volume (-a) a :=
    hcont.intervalIntegrable (-a) a
  have hderiv : ∀ x ∈ uIcc (-a) a,
      HasDerivAt (fun y => y - y ^ 3 / (3 * a ^ 2)) (1 - x ^ 2 / a ^ 2) x := by
    intro x _
    have hpow : HasDerivAt (fun y : ℝ => y ^ 3) (3 * x ^ 2) x := hasDerivAt_pow 3 x
    have hdiv : HasDerivAt (fun y : ℝ => y ^ 3 / (3 * a ^ 2)) (x ^ 2 / a ^ 2) x := by
      refine (hpow.div_const (3 * a ^ 2)).congr_deriv ?_
      field_simp
    exact (hasDerivAt_id x).sub hdiv
  rw [integral_eq_sub_of_hasDerivAt hderiv hint]
  field_simp [ha.ne']
  ring

/-- `∫_{-a}^{a} sqrt(2 V) dx = (4/3) a sqrt(2 V0)`. -/
theorem integral_kink_action (V0 a : ℝ) (ha : 0 < a) (hV : 0 ≤ V0) :
    (∫ x in (-a)..a, sqrt (2 * quarticWell V0 a x)) = kinkAction V0 a := by
  have hpt : ∀ x ∈ uIcc (-a) a,
      sqrt (2 * quarticWell V0 a x) = sqrt (2 * V0) * (1 - x ^ 2 / a ^ 2) := by
    intro x hx
    rw [uIcc_of_le (by linarith : -a ≤ a)] at hx
    exact sqrt_two_quartic V0 a x ha hV (abs_le.mpr hx)
  rw [integral_congr hpt, intervalIntegral.integral_const_mul, integral_density_factor a ha]
  simp [kinkAction, sqrt_mul (by norm_num : (0 : ℝ) ≤ 2)]
  ring

/-- `sech(arsinh z)² = 1/(1+z²)`. -/
theorem sech_arsinh_sq (z : ℝ) : (cosh (arsinh z))⁻¹ ^ 2 = (1 + z ^ 2)⁻¹ := by
  rw [cosh_arsinh, inv_pow, sq_sqrt (by positivity)]

lemma hasDerivAt_arctan_sinh (x : ℝ) :
    HasDerivAt (fun t : ℝ => arctan (sinh t)) ((cosh x)⁻¹) x := by
  have h := (hasDerivAt_arctan (sinh x)).comp x (hasDerivAt_sinh x)
  refine h.congr_deriv ?_
  have hsq : 1 + sinh x ^ 2 = cosh x ^ 2 := by
    have h := cosh_sq' x
    linarith
  rw [hsq]
  field_simp [(cosh_pos x).ne']

theorem integral_sech_symm (b : ℝ) :
    (∫ x in (-b)..b, (cosh x)⁻¹) = 2 * arctan (sinh b) := by
  have hcont : Continuous (fun x : ℝ => (cosh x)⁻¹) :=
    continuous_cosh.inv₀ (fun x => (cosh_pos x).ne')
  rw [integral_eq_sub_of_hasDerivAt (fun x _ => hasDerivAt_arctan_sinh x)
      (hcont.intervalIntegrable (-b) b), sinh_neg, arctan_neg]
  ring

lemma tendsto_sinh_atTop : Tendsto sinh atTop atTop := by
  let lower : ℝ → ℝ := fun x => (exp x + -1) / 2
  have hbase : Tendsto lower atTop atTop := by
    have hsub : Tendsto (fun x : ℝ => exp x + -1) atTop atTop :=
      tendsto_atTop_add_const_right atTop (-1) tendsto_exp_atTop
    have hmul :=
      (tendsto_const_mul_atTop_of_pos (by norm_num : (0 : ℝ) < 1 / 2)).mpr hsub
    refine hmul.congr fun x => ?_
    simp [lower, div_eq_mul_inv]
    ring
  have hge : ∀ x, 0 ≤ x → lower x ≤ sinh x := by
    intro x hx
    simp only [lower]
    rw [sinh_eq x, sub_eq_add_neg]
    have hexp : exp (-x) ≤ 1 := exp_le_one_iff.mpr (neg_nonpos.mpr hx)
    have hden : (0 : ℝ) < 2 := by norm_num
    rw [div_le_div_iff_of_pos_right hden]
    linarith
  have hmono : Tendsto (fun x : ℝ => if 0 ≤ x then sinh x else lower x) atTop atTop := by
    refine tendsto_atTop_mono ?_ hbase
    intro x
    by_cases hx : 0 ≤ x
    · simpa [hx] using hge x hx
    · simp [hx]
  refine hmono.congr' ?_
  filter_upwards [eventually_ge_atTop (0 : ℝ)] with x hx
  simp [hx]

/-- `∫ sech` over symmetric limits tends to `π`. -/
theorem tendsto_integral_sech :
    Tendsto (fun b : ℝ => ∫ x in (-b)..b, (cosh x)⁻¹) atTop (𝓝 π) := by
  have harctan : Tendsto arctan atTop (𝓝 (π / 2)) :=
    tendsto_nhds_of_tendsto_nhdsWithin tendsto_arctan_atTop
  have hcomp := harctan.comp tendsto_sinh_atTop
  have hmul := hcomp.const_mul (2 : ℝ)
  have hfun : (fun b : ℝ => ∫ x in (-b)..b, (cosh x)⁻¹) = fun b => 2 * arctan (sinh b) := by
    funext b
    exact integral_sech_symm b
  rw [hfun]
  have hπ : 2 * (π / 2) = π := by ring
  rw [← hπ]
  exact hmul

lemma kinkAntideriv_gap (V0 a y : ℝ) (ha : 0 < a) (hV : 0 ≤ V0) (hy0 : 0 ≤ y) (hya : y ≤ a) :
    0 ≤ kinkAntideriv V0 a a - kinkAntideriv V0 a y ∧
      kinkAntideriv V0 a a - kinkAntideriv V0 a y ≤ sqrt (2 * V0) * (a - y) := by
  have hdiff : kinkAntideriv V0 a a - kinkAntideriv V0 a y
      = sqrt (2 * V0) * ((a - y) - (a ^ 3 - y ^ 3) / (3 * a ^ 2)) := by
    simp [kinkAntideriv]
    ring
  have hfac : a ^ 3 - y ^ 3 = (a - y) * (a ^ 2 + a * y + y ^ 2) := by ring
  have hsum : a ^ 2 + a * y + y ^ 2 ≤ 3 * a ^ 2 := by nlinarith
  have hnonneg : 0 ≤ a - y := by linarith
  have hrest : 0 ≤ (a - y) - (a ^ 3 - y ^ 3) / (3 * a ^ 2) := by
    rw [hfac]
    have hden : 0 < 3 * a ^ 2 := by positivity
    have : (a - y) * (a ^ 2 + a * y + y ^ 2) / (3 * a ^ 2) ≤ a - y := by
      rw [div_le_iff₀ hden]
      nlinarith
    linarith
  have hroot : 0 ≤ sqrt (2 * V0) := sqrt_nonneg _
  constructor
  · rw [hdiff]
    nlinarith
  · rw [hdiff]
    have : (a - y) - (a ^ 3 - y ^ 3) / (3 * a ^ 2) ≤ a - y := by
      have : 0 ≤ (a ^ 3 - y ^ 3) / (3 * a ^ 2) := by
        have hden : 0 < 3 * a ^ 2 := by positivity
        have hnum : 0 ≤ a ^ 3 - y ^ 3 := by nlinarith [sq_nonneg y, hy0, hya]
        exact div_nonneg hnum hden.le
      linarith
    nlinarith

/-- `|tanh| ≤ 1`. -/
lemma abs_tanh_le_one (x : ℝ) : |tanh x| ≤ 1 := by
  rw [tanh_eq_sinh_div_cosh, abs_div, abs_of_pos (cosh_pos x), div_le_one (cosh_pos x)]
  have hsq : sinh x ^ 2 ≤ cosh x ^ 2 := by
    have h := cosh_sq_sub_sinh_sq x
    linarith
  exact abs_le_of_sq_le_sq hsq (cosh_pos x).le

/-- A kink truncated at `tanh(ω β/8)` is at most the missing Jacobi length below `2 S_kink`. -/
theorem kink_truncation_gap (V0 a β : ℝ) (ha : 0 < a) (hV : 0 < V0) (hβ : 0 < β) :
    let ω := sqrt (8 * V0 / a ^ 2)
    let y := a * tanh (ω * β / 8)
    let gap := 2 * kinkAction V0 a - 4 * kinkAntideriv V0 a y
    0 ≤ gap ∧ gap ≤ 4 * sqrt (2 * V0) * (a - y) := by
  intro ω y gap
  have hω : 0 ≤ ω := sqrt_nonneg _
  have hφ : 0 ≤ ω * β / 8 := by positivity
  have hy_ge : 0 ≤ y := by
    have ht : 0 ≤ tanh (ω * β / 8) := by
      rw [tanh_eq_sinh_div_cosh]
      exact div_nonneg (sinh_nonneg_iff.mpr hφ) (cosh_pos _).le
    simpa [y] using mul_nonneg ha.le ht
  have hy_le : y ≤ a := by
    have ht : tanh (ω * β / 8) ≤ 1 := by
      have habs := abs_tanh_le_one (ω * β / 8)
      exact (abs_le.mp habs).2
    simpa [y] using mul_le_mul_of_nonneg_left ht ha.le
  have h4 : 4 * kinkAntideriv V0 a a = 2 * kinkAction V0 a := by
    simp [kinkAntideriv, kinkAction]
    field_simp [ha.ne']
    ring
  have hgap : gap = 4 * (kinkAntideriv V0 a a - kinkAntideriv V0 a y) := by
    simp only [gap]
    linarith
  have hbound := kinkAntideriv_gap V0 a y ha hV.le hy_ge hy_le
  constructor
  · rw [hgap]
    nlinarith [hbound.1]
  · rw [hgap]
    nlinarith [hbound.2]
