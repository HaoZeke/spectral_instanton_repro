import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Complex.Trigonometric
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Complex
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

open Finset Real intervalIntegral MeasureTheory Set

/-!
Sinc gap and the bead kinetic ratio.

`0 ≤ 1 - (sin u / u)² ≤ u²/3` for `u ≠ 0`.
On `N` beads the mode-`m` kinetic energy is the continuum kinetic energy times
`(sin u / u)²`, with `u = π m / N`, whenever `2m` is not a multiple of `N`.
-/

noncomputable def sincH (u : ℝ) : ℝ := u ^ 4 - 3 * u ^ 2 + 3 * sin u ^ 2

noncomputable def sincH₁ (u : ℝ) : ℝ := 4 * u ^ 3 - 6 * u + 3 * sin (2 * u)

noncomputable def sincH₂ (u : ℝ) : ℝ := 12 * u ^ 2 - 6 + 6 * cos (2 * u)

noncomputable def sincH₃ (u : ℝ) : ℝ := 24 * u - 12 * sin (2 * u)

noncomputable def sincH₄ (u : ℝ) : ℝ := 24 * (1 - cos (2 * u))

lemma hasDerivAt_sincH₃ (u : ℝ) : HasDerivAt sincH₃ (sincH₄ u) u := by
  have hid : HasDerivAt (fun t : ℝ => t) 1 u := hasDerivAt_id u
  have h24 := (hid.const_mul 24).congr_deriv (by ring : (24 : ℝ) * 1 = 24)
  have hlin := (hid.const_mul 2).congr_deriv (by ring : (2 : ℝ) * 1 = 2)
  have hsin : HasDerivAt (fun t : ℝ => sin (2 * t)) (2 * cos (2 * u)) u := by
    refine ((hasDerivAt_sin (2 * u)).comp u hlin).congr_deriv ?_
    ring
  have h12 : HasDerivAt (fun t : ℝ => 12 * sin (2 * t)) (24 * cos (2 * u)) u := by
    refine (hsin.const_mul 12).congr_deriv ?_
    ring
  have hsub := h24.sub h12
  have hfun : (fun t : ℝ => 24 * t - 12 * sin (2 * t)) = sincH₃ := by
    funext t; simp [sincH₃]
  have hder : 24 - 24 * cos (2 * u) = sincH₄ u := by
    simp [sincH₄]; ring
  rw [← hfun, ← hder]
  exact hsub

lemma hasDerivAt_sincH₂ (u : ℝ) : HasDerivAt sincH₂ (sincH₃ u) u := by
  have hsq : HasDerivAt (fun t : ℝ => t ^ 2) (2 * u) u := by
    simpa using (hasDerivAt_pow 2 u)
  have h12 : HasDerivAt (fun t : ℝ => 12 * t ^ 2) (24 * u) u := by
    refine (hsq.const_mul 12).congr_deriv ?_
    ring
  have hid : HasDerivAt (fun t : ℝ => t) 1 u := hasDerivAt_id u
  have hlin := (hid.const_mul 2).congr_deriv (by ring : (2 : ℝ) * 1 = 2)
  have hcos : HasDerivAt (fun t : ℝ => cos (2 * t)) (-(2 * sin (2 * u))) u := by
    refine ((hasDerivAt_cos (2 * u)).comp u hlin).congr_deriv ?_
    ring
  have h6 : HasDerivAt (fun t : ℝ => 6 * cos (2 * t)) (-(12 * sin (2 * u))) u := by
    refine (hcos.const_mul 6).congr_deriv ?_
    ring
  have hconst : HasDerivAt (fun _ : ℝ => (-6 : ℝ)) 0 u := hasDerivAt_const u (-6)
  have hsum := (h12.add hconst).add h6
  have hfun : (fun t : ℝ => 12 * t ^ 2 + -6 + 6 * cos (2 * t)) = sincH₂ := by
    funext t; simp [sincH₂]; ring
  have hder : 24 * u + 0 + -(12 * sin (2 * u)) = sincH₃ u := by
    simp [sincH₃]; ring
  rw [← hfun, ← hder]
  exact hsum

lemma hasDerivAt_sincH₁ (u : ℝ) : HasDerivAt sincH₁ (sincH₂ u) u := by
  have hpow : HasDerivAt (fun t : ℝ => t ^ 3) (3 * u ^ 2) u := by
    simpa using hasDerivAt_pow 3 u
  have h4 : HasDerivAt (fun t : ℝ => 4 * t ^ 3) (12 * u ^ 2) u := by
    refine (hpow.const_mul 4).congr_deriv ?_
    ring
  have hid : HasDerivAt (fun t : ℝ => t) 1 u := hasDerivAt_id u
  have h6 : HasDerivAt (fun t : ℝ => 6 * t) 6 u := by
    refine (hid.const_mul 6).congr_deriv ?_
    ring
  have hlin := (hid.const_mul 2).congr_deriv (by ring : (2 : ℝ) * 1 = 2)
  have hsin : HasDerivAt (fun t : ℝ => sin (2 * t)) (2 * cos (2 * u)) u := by
    refine ((hasDerivAt_sin (2 * u)).comp u hlin).congr_deriv ?_
    ring
  have h3 : HasDerivAt (fun t : ℝ => 3 * sin (2 * t)) (6 * cos (2 * u)) u := by
    refine (hsin.const_mul 3).congr_deriv ?_
    ring
  have hsum := (h4.sub h6).add h3
  have hfun : (fun t : ℝ => 4 * t ^ 3 - 6 * t + 3 * sin (2 * t)) = sincH₁ := by
    funext t; simp [sincH₁]
  have hder : 12 * u ^ 2 - 6 + 6 * cos (2 * u) = sincH₂ u := by
    simp [sincH₂]
  rw [← hfun, ← hder]
  exact hsum

lemma hasDerivAt_sincH (u : ℝ) : HasDerivAt sincH (sincH₁ u) u := by
  have h4 : HasDerivAt (fun t : ℝ => t ^ 4) (4 * u ^ 3) u := by
    simpa using hasDerivAt_pow 4 u
  have h2 : HasDerivAt (fun t : ℝ => t ^ 2) (2 * u) u := by
    simpa using hasDerivAt_pow 2 u
  have h3u : HasDerivAt (fun t : ℝ => 3 * t ^ 2) (6 * u) u := by
    refine (h2.const_mul 3).congr_deriv ?_
    ring
  have hsin : HasDerivAt (fun t : ℝ => sin t) (cos u) u := hasDerivAt_sin u
  have hsq : HasDerivAt (fun t : ℝ => sin t ^ 2) (2 * sin u * cos u) u := by
    refine (hsin.pow 2).congr_deriv ?_
    ring
  have h3s : HasDerivAt (fun t : ℝ => 3 * sin t ^ 2) (6 * sin u * cos u) u := by
    refine (hsq.const_mul 3).congr_deriv ?_
    ring
  have hsin2 : 6 * sin u * cos u = 3 * sin (2 * u) := by
    rw [sin_two_mul]; ring
  have hsum := (h4.sub h3u).add h3s
  have hfun : (fun t : ℝ => t ^ 4 - 3 * t ^ 2 + 3 * sin t ^ 2) = sincH := by
    funext t; simp [sincH]
  have hder : 4 * u ^ 3 - 6 * u + 6 * sin u * cos u = sincH₁ u := by
    simp [sincH₁, hsin2]
  rw [← hfun, ← hder]
  exact hsum

lemma sincH₄_nonneg (u : ℝ) : 0 ≤ sincH₄ u := by
  have h := cos_le_one (2 * u)
  simp only [sincH₄]
  linarith

lemma sincH₄_cont : Continuous sincH₄ := by
  unfold sincH₄
  fun_prop

lemma sincH₃_cont : Continuous sincH₃ := by
  unfold sincH₃
  fun_prop

lemma sincH₂_cont : Continuous sincH₂ := by
  unfold sincH₂
  fun_prop

lemma sincH₁_cont : Continuous sincH₁ := by
  unfold sincH₁
  fun_prop

lemma sincH₃_zero : sincH₃ 0 = 0 := by simp [sincH₃, sin_zero]

lemma sincH₂_zero : sincH₂ 0 = 0 := by
  simp [sincH₂, cos_zero]

lemma sincH₁_zero : sincH₁ 0 = 0 := by simp [sincH₁, sin_zero]

lemma sincH_zero : sincH 0 = 0 := by simp [sincH, sin_zero]

lemma antideriv_nonneg {F f : ℝ → ℝ} {u : ℝ} (hu : 0 ≤ u)
    (hderiv : ∀ x ∈ uIcc 0 u, HasDerivAt F (f x) x)
    (hf : IntervalIntegrable f volume 0 u) (hF : F 0 = 0)
    (hnonneg : ∀ x ∈ Icc 0 u, 0 ≤ f x) : 0 ≤ F u := by
  have heq : (∫ x in (0 : ℝ)..u, f x) = F u - F 0 := integral_eq_sub_of_hasDerivAt hderiv hf
  have hge : 0 ≤ ∫ x in (0 : ℝ)..u, f x := integral_nonneg hu hnonneg
  linarith

lemma sincH₃_nonneg {u : ℝ} (hu : 0 ≤ u) : 0 ≤ sincH₃ u := by
  refine antideriv_nonneg hu (fun x _ => hasDerivAt_sincH₃ x)
    (sincH₄_cont.intervalIntegrable 0 u) sincH₃_zero (fun x _ => sincH₄_nonneg x)

lemma sincH₂_nonneg {u : ℝ} (hu : 0 ≤ u) : 0 ≤ sincH₂ u := by
  refine antideriv_nonneg hu (fun x _ => hasDerivAt_sincH₂ x)
    (sincH₃_cont.intervalIntegrable 0 u) sincH₂_zero (fun x hx => sincH₃_nonneg (hx.1))

lemma sincH₁_nonneg {u : ℝ} (hu : 0 ≤ u) : 0 ≤ sincH₁ u := by
  refine antideriv_nonneg hu (fun x _ => hasDerivAt_sincH₁ x)
    (sincH₂_cont.intervalIntegrable 0 u) sincH₁_zero (fun x hx => sincH₂_nonneg (hx.1))

lemma sincH_nonneg_of_nonneg {u : ℝ} (hu : 0 ≤ u) : 0 ≤ sincH u := by
  refine antideriv_nonneg hu (fun x _ => hasDerivAt_sincH x)
    ((by unfold sincH₁; fun_prop : Continuous sincH₁).intervalIntegrable 0 u) sincH_zero
    (fun x hx => sincH₁_nonneg (hx.1))

lemma sincH_even (u : ℝ) : sincH (-u) = sincH u := by
  unfold sincH
  rw [sin_neg]
  ring

theorem sincH_nonneg (u : ℝ) : 0 ≤ sincH u := by
  rcases le_total 0 u with hu | hu
  · exact sincH_nonneg_of_nonneg hu
  · have : 0 ≤ sincH (-u) := sincH_nonneg_of_nonneg (neg_nonneg.mpr hu)
    simpa [sincH_even] using this

/-- `0 ≤ 1 - (sin u / u)² ≤ u²/3` for every real `u ≠ 0`. -/
theorem sinc_gap (u : ℝ) (hu : u ≠ 0) :
    0 ≤ 1 - (sin u / u) ^ 2 ∧ 1 - (sin u / u) ^ 2 ≤ u ^ 2 / 3 := by
  have hu2 : 0 < u ^ 2 := sq_pos_of_ne_zero hu
  have hsq : (sin u / u) ^ 2 = sin u ^ 2 / u ^ 2 := by field_simp
  have hlow : sin u ^ 2 ≤ u ^ 2 := sin_sq_le_sq
  have hnonneg : 0 ≤ 1 - (sin u / u) ^ 2 := by
    rw [hsq, sub_nonneg, div_le_one hu2]
    exact hlow
  have hupper : 1 - (sin u / u) ^ 2 ≤ u ^ 2 / 3 := by
    by_cases h3 : 3 ≤ u ^ 2
    · have hsqnonneg : 0 ≤ (sin u / u) ^ 2 := by positivity
      have hle1 : 1 - (sin u / u) ^ 2 ≤ 1 := by linarith
      have h13 : (1 : ℝ) ≤ u ^ 2 / 3 := by
        rw [le_div_iff₀ (by norm_num : (0 : ℝ) < 3)]
        linarith
      exact hle1.trans h13
    · have hlt : u ^ 2 < 3 := lt_of_not_ge h3
      have hH := sincH_nonneg u
      simp only [sincH] at hH
      have hsin : 3 * u ^ 2 - u ^ 4 ≤ 3 * sin u ^ 2 := by linarith
      have hden : 0 < 3 * u ^ 2 := by positivity
      have hdiv : (3 * u ^ 2 - u ^ 4) / (3 * u ^ 2) ≤ sin u ^ 2 / u ^ 2 := by
        rw [div_le_div_iff₀ hden hu2]
        nlinarith
      have hid : (3 * u ^ 2 - u ^ 4) / (3 * u ^ 2) = 1 - u ^ 2 / 3 := by
        field_simp
      rw [hsq]
      linarith [hdiv, hid]
  exact ⟨hnonneg, hupper⟩

/-- Bead phase `u = π m / N`. -/
noncomputable def beadPhase (m N : ℕ) : ℝ := π * (m : ℝ) / (N : ℝ)

lemma sum_cos_bead_double (N m : ℕ) (hN : 0 < N)
    (h : ∀ j : ℤ, 4 * π * (m : ℝ) / (N : ℝ) ≠ (j : ℤ) * (2 * π)) :
    ∑ i ∈ range N,
        cos (4 * π * (m : ℝ) / (N : ℝ) * (i : ℝ) + 2 * π * (m : ℝ) / (N : ℝ)) = 0 := by
  let a : ℝ := 4 * π * (m : ℝ) / (N : ℝ)
  let b : ℝ := 2 * π * (m : ℝ) / (N : ℝ)
  have hs := sum_cos N (a := a) h b
  have harg : (N : ℝ) * a / 2 = 2 * (m : ℝ) * π := by
    simp only [a]
    field_simp
    ring
  have hsin : sin ((N : ℝ) * a / 2) = 0 := by
    rw [harg]
    have hzero := sin_int_mul_pi (2 * (m : ℤ))
    rw [← hzero]
    congr 1
    push_cast
    ring
  rw [hs, hsin, zero_mul, zero_div]

lemma sum_sin_sq_bead (N m : ℕ) (hN : 0 < N)
    (h : ∀ j : ℤ, 4 * π * (m : ℝ) / (N : ℝ) ≠ (j : ℤ) * (2 * π)) :
    ∑ i ∈ range N,
        sin (2 * π * (m : ℝ) * (i : ℝ) / (N : ℝ) + π * (m : ℝ) / (N : ℝ)) ^ 2
      = (N : ℝ) / 2 := by
  let theta : ℕ → ℝ := fun i =>
    2 * π * (m : ℝ) * (i : ℝ) / (N : ℝ) + π * (m : ℝ) / (N : ℝ)
  have hdouble : ∀ i ∈ range N,
      2 * theta i = 4 * π * (m : ℝ) / (N : ℝ) * (i : ℝ) + 2 * π * (m : ℝ) / (N : ℝ) := by
    intro i _
    simp only [theta]
    field_simp
    ring
  have hcos0 := sum_cos_bead_double N m hN h
  have hstep : ∀ i ∈ range N, sin (theta i) ^ 2 = (1 - cos (2 * theta i)) / 2 := by
    intro i _
    rw [sin_sq_eq_half_sub]
    ring
  rw [Finset.sum_congr rfl hstep]
  have hhalf : ∑ i ∈ range N, (1 - cos (2 * theta i)) / 2
      = (∑ i ∈ range N, (1 - cos (2 * theta i))) / 2 := by
    rw [Finset.sum_div]
  rw [hhalf, sum_sub_distrib, sum_const, card_range]
  have hcos : ∑ i ∈ range N, cos (2 * theta i) = 0 := by
    refine Eq.trans (Finset.sum_congr rfl ?_) hcos0
    intro i hi
    exact congrArg cos (hdouble i hi)
  rw [hcos, sub_zero]
  ring

/-- Squared bead steps of one cosine equal `2 N c² sin²(u)`. -/
theorem sum_bead_step_sq (c : ℝ) (m N : ℕ) (hN : 0 < N)
    (h : ∀ j : ℤ, 4 * π * (m : ℝ) / (N : ℝ) ≠ (j : ℤ) * (2 * π)) :
    ∑ j ∈ range N,
        (c * cos (2 * π * (m : ℝ) * ((j + 1 : ℕ) : ℝ) / (N : ℝ))
          - c * cos (2 * π * (m : ℝ) * (j : ℝ) / (N : ℝ))) ^ 2
      = 2 * (N : ℝ) * c ^ 2 * sin (beadPhase m N) ^ 2 := by
  let u : ℝ := beadPhase m N
  let theta : ℕ → ℝ := fun j => 2 * π * (m : ℝ) * (j : ℝ) / (N : ℝ) + u
  have hstep : ∀ j : ℕ,
      c * cos (2 * π * (m : ℝ) * ((j + 1 : ℕ) : ℝ) / (N : ℝ))
        - c * cos (2 * π * (m : ℝ) * (j : ℝ) / (N : ℝ))
      = -2 * c * sin u * sin (theta j) := by
    intro j
    let A : ℝ := 2 * π * (m : ℝ) * ((j + 1 : ℕ) : ℝ) / (N : ℝ)
    let B : ℝ := 2 * π * (m : ℝ) * (j : ℝ) / (N : ℝ)
    have hmid : (A + B) / 2 = theta j := by
      simp only [A, B, theta, u, beadPhase]
      field_simp
      push_cast
      ring
    have hdiff : (A - B) / 2 = u := by
      simp only [A, B, u, beadPhase]
      field_simp
      push_cast
      ring
    rw [show c * cos A - c * cos B = c * (cos A - cos B) by ring, cos_sub_cos A B, hmid, hdiff]
    ring
  have hsq : ∀ j ∈ range N,
      (c * cos (2 * π * (m : ℝ) * ((j + 1 : ℕ) : ℝ) / (N : ℝ))
        - c * cos (2 * π * (m : ℝ) * (j : ℝ) / (N : ℝ))) ^ 2
      = 4 * c ^ 2 * sin u ^ 2 * sin (theta j) ^ 2 := by
    intro j _
    rw [hstep j]
    ring
  rw [Finset.sum_congr rfl hsq, ← Finset.mul_sum]
  have hsin := sum_sin_sq_bead N m hN h
  have hsumsin : ∑ j ∈ range N, sin (theta j) ^ 2 = (N : ℝ) / 2 := by
    refine Eq.trans (Finset.sum_congr rfl ?_) hsin
    intro j _
    simp [theta, u, beadPhase]
  rw [hsumsin]
  ring

/-- Bead kinetic energy of one cosine is the continuum kinetic energy times `sinc²`. -/
theorem bead_kinetic_sinc (mMass β c : ℝ) (mode N : ℕ)
    (hβ : β ≠ 0) (hN : 0 < N) (hmode : 0 < mode)
    (h : ∀ j : ℤ, 4 * π * (mode : ℝ) / (N : ℝ) ≠ (j : ℤ) * (2 * π)) :
    let u := beadPhase mode N
    let steps := ∑ j ∈ range N,
      (c * cos (2 * π * (mode : ℝ) * ((j + 1 : ℕ) : ℝ) / (N : ℝ))
        - c * cos (2 * π * (mode : ℝ) * (j : ℝ) / (N : ℝ))) ^ 2
    let Texact := mMass * (β / 4) * (2 * π * (mode : ℝ) / β) ^ 2 * c ^ 2
    let Tbead := mMass * steps / (2 * (β / (N : ℝ)))
    Tbead = Texact * (sin u / u) ^ 2 := by
  intro u steps Texact Tbead
  have hsteps := sum_bead_step_sq c mode N hN h
  simp only [Tbead, Texact, steps, u, beadPhase, hsteps]
  field_simp
  ring

/-- The bead kinetic deficit of one cosine lies between `0` and `T u²/3`. -/
theorem bead_kinetic_gap (mMass β c : ℝ) (mode N : ℕ)
    (hm : 0 ≤ mMass) (hβ : 0 < β) (hN : 0 < N) (hmode : 0 < mode)
    (h : ∀ j : ℤ, 4 * π * (mode : ℝ) / (N : ℝ) ≠ (j : ℤ) * (2 * π)) :
    let u := beadPhase mode N
    let steps := ∑ j ∈ range N,
      (c * cos (2 * π * (mode : ℝ) * ((j + 1 : ℕ) : ℝ) / (N : ℝ))
        - c * cos (2 * π * (mode : ℝ) * (j : ℝ) / (N : ℝ))) ^ 2
    let Texact := mMass * (β / 4) * (2 * π * (mode : ℝ) / β) ^ 2 * c ^ 2
    let Tbead := mMass * steps / (2 * (β / (N : ℝ)))
    0 ≤ Texact - Tbead ∧ Texact - Tbead ≤ Texact * u ^ 2 / 3 := by
  intro u steps Texact Tbead
  have hratio := bead_kinetic_sinc mMass β c mode N hβ.ne' hN hmode h
  have hu : u ≠ 0 := by
    simp only [u, beadPhase]
    positivity
  have hgap := sinc_gap u hu
  have hT : 0 ≤ Texact := by
    simp only [Texact]
    positivity
  have hdiff : Texact - Tbead = Texact * (1 - (sin u / u) ^ 2) := by
    simp only [hratio, Tbead, Texact, steps, u]
    ring
  constructor
  · rw [hdiff]
    exact mul_nonneg hT hgap.1
  · rw [hdiff]
    have := mul_le_mul_of_nonneg_left hgap.2 hT
    linarith
