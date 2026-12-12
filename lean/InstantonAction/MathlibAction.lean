import InstantonAction.Bounds
import InstantonAction.Convexity
import InstantonAction.Hill
import InstantonAction.Kink
import InstantonAction.Positivity
import InstantonAction.Sinc
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

open intervalIntegral Real MeasureTheory

/-!
Real forms of the action identities.

`CoreRat.lean` clears the same algebra over `Rat` with no imports.
The steps that need a square root or a derivative are here.
Further modules prove the six claims: bounds, the sinc gap, the kink
integral, positivity, convexity, and the Hill identities used by the rate.
-/

/-- Leading pure-quartic action.

`ε = A² λ / 8` turns
`S = (A² β / 4) (ν² - ω²) + λ A⁴ β / 64`
into `-β ε² / λ`, with `ν² - ω² = -ε`. -/
theorem quartic_barrier_action (β ω ν lam A : ℝ) (hlam : lam ≠ 0)
    (hA : A ^ 2 * lam = 8 * (ω ^ 2 - ν ^ 2)) :
    A ^ 2 * β * (ν ^ 2 - ω ^ 2) / 4 + lam * A ^ 4 * β / 64
      = -β * (ω ^ 2 - ν ^ 2) ^ 2 / lam := by
  have hε : ω ^ 2 - ν ^ 2 = lam * A ^ 2 / 8 := by
    have h8 : (8 : ℝ) ≠ 0 := by norm_num
    field_simp [h8] at hA ⊢
    linarith
  have hν : ν ^ 2 - ω ^ 2 = -(ω ^ 2 - ν ^ 2) := by ring
  rw [hν, hε]
  field_simp [hlam]
  ring

/-- Eckart `S‡` once the angular integrals have been reduced.

`β = b * 2π / ω`, `T = β V0 (b-1) / b²`, `∫(V-V0) = β V0 (1/b - 1)`. -/
theorem eckart_action_from_integrals (b V0 ω : ℝ) (hb : b ≠ 0) (hω : ω ≠ 0) :
    let β := b * (2 * π) / ω
    let α := (2 * π) * V0 / ω
    let T := β * V0 * (b - 1) / b ^ 2
    let P := β * V0 / b - β * V0
    T + P = -α * (b - 1) ^ 2 / b := by
  intro β α T P
  simp only [β, α, T, P]
  field_simp [hb, hω]
  ring

/-- `∫_{-a}^{a} (1 - x²/a²) dx = 4a/3`, the rational factor of the kink action. -/
theorem integral_kink_density (a : ℝ) (ha : 0 < a) :
    (∫ x in (-a)..a, (1 - x ^ 2 / a ^ 2)) = 4 * a / 3 := by
  have hcont : Continuous (fun x : ℝ => 1 - x ^ 2 / a ^ 2) := by fun_prop
  have hint : IntervalIntegrable (fun x : ℝ => 1 - x ^ 2 / a ^ 2) volume (-a) a :=
    hcont.intervalIntegrable (-a) a
  have hderiv : ∀ x ∈ Set.uIcc (-a) a,
      HasDerivAt (fun x => x - x ^ 3 / (3 * a ^ 2)) (1 - x ^ 2 / a ^ 2) x := by
    intro x _
    have hpow : HasDerivAt (fun y : ℝ => y ^ 3) (3 * x ^ 2) x := hasDerivAt_pow 3 x
    have hdiv : HasDerivAt (fun y : ℝ => y ^ 3 / (3 * a ^ 2)) (x ^ 2 / a ^ 2) x := by
      have hraw := hpow.div_const (3 * a ^ 2)
      refine hraw.congr_deriv ?_
      field_simp
    exact (hasDerivAt_id x).sub hdiv
  rw [integral_eq_sub_of_hasDerivAt hderiv hint]
  field_simp [ha.ne']
  ring
