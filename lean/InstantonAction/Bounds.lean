import InstantonAction.Kink
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

open scoped Topology

open Filter Real intervalIntegral

/-!
Low-temperature and near-barrier bounds on the reduced action.
-/

noncomputable def eckartReduced (α b : ℝ) : ℝ := -α * (b - 1) ^ 2 / b

noncomputable def eckartFull (α b : ℝ) : ℝ := eckartReduced α b + α * b

noncomputable def quarticNear (ω lam δ : ℝ) : ℝ :=
  -(2 * π * ω ^ 3 / lam) * (2 * δ + δ ^ 2) ^ 2 / (1 + δ) ^ 3

theorem eckartFull_eq (α b : ℝ) (hb : b ≠ 0) :
    eckartFull α b = 2 * α - α / b := by
  simp [eckartFull, eckartReduced]
  field_simp [hb]
  ring

/-- Near the barrier, `0 ≤ δ ≤ 1`, the Eckart reduced action lies between `-α δ²` and `0`. -/
theorem eckart_near_barrier (α δ : ℝ) (hα : 0 ≤ α) (hδ : 0 ≤ δ) (hδ1 : δ ≤ 1) :
    -α * δ ^ 2 ≤ eckartReduced α (1 + δ) ∧ eckartReduced α (1 + δ) ≤ 0 := by
  have hb : 0 < 1 + δ := by linarith
  simp only [eckartReduced]
  have hδ' : 1 + δ - 1 = δ := by ring
  rw [hδ']
  constructor
  · rw [le_div_iff₀ hb]
    have ha : -α * δ ^ 2 ≤ 0 := by nlinarith
    have hmul : (-α * δ ^ 2) * δ ≤ 0 := mul_nonpos_of_nonpos_of_nonneg ha hδ
    linarith
  · rw [div_le_iff₀ hb]
    nlinarith

/-- For `b ≥ 1` the Eckart full action lies between `α` and `2α`, with gap `α/b`. -/
theorem eckart_low_temperature (α b : ℝ) (hα : 0 ≤ α) (hb : 1 ≤ b) :
    0 ≤ 2 * α - eckartFull α b ∧ 2 * α - eckartFull α b ≤ α ∧ eckartFull α b ≤ 2 * α := by
  have hb0 : b ≠ 0 := by linarith
  have hbpos : 0 < b := by linarith
  rw [eckartFull_eq α b hb0]
  have hgap : 0 ≤ α / b := by positivity
  have hle : α / b ≤ α := by
    rw [div_le_iff₀ hbpos]
    nlinarith
  constructor
  · linarith
  · constructor <;> linarith

lemma near_poly_upper (δ : ℝ) :
    4 * (1 + δ) ^ 3 - (2 + δ) ^ 2 = δ * (8 + 11 * δ + 4 * δ ^ 2) := by ring

lemma near_poly_lower (δ : ℝ) :
    9 * (1 + δ) ^ 3 - 8 * (2 + δ) ^ 2 = (δ - 1) * (9 * δ ^ 2 + 28 * δ + 23) := by ring

/-- On `0 ≤ δ ≤ 1` the pure-quartic reduced action is trapped between two multiples of `δ²`. -/
theorem quartic_near_barrier_bounds (ω lam δ : ℝ) (hω : 0 < ω) (hlam : 0 < lam)
    (hδ : 0 ≤ δ) (hδ1 : δ ≤ 1) :
    let c := 2 * π * ω ^ 3 / lam
    (9 / 8) * c * δ ^ 2 ≤ -quarticNear ω lam δ ∧ -quarticNear ω lam δ ≤ 4 * c * δ ^ 2 := by
  let lead : ℝ := 8 * π * ω ^ 3 / lam
  have hc : 0 < 2 * π * ω ^ 3 / lam := by positivity
  have hden : 0 < (1 + δ) ^ 3 := by positivity
  have hupper_poly : (2 * δ + δ ^ 2) ^ 2 ≤ 4 * δ ^ 2 * (1 + δ) ^ 3 := by
    have h := near_poly_upper δ
    have hfac : 0 ≤ δ * (8 + 11 * δ + 4 * δ ^ 2) := by positivity
    nlinarith
  have hlower_poly : (9 / 8) * δ ^ 2 * (1 + δ) ^ 3 ≤ (2 * δ + δ ^ 2) ^ 2 := by
    have h := near_poly_lower δ
    have hq : 0 ≤ 9 * δ ^ 2 + 28 * δ + 23 := by positivity
    have hδm : δ - 1 ≤ 0 := by linarith
    have hneg : (δ - 1) * (9 * δ ^ 2 + 28 * δ + 23) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hδm hq
    nlinarith
  have hnum_le : (2 * δ + δ ^ 2) ^ 2 ≤ 4 * δ ^ 2 * (1 + δ) ^ 3 := hupper_poly
  have hnum_ge : (9 / 8) * δ ^ 2 * (1 + δ) ^ 3 ≤ (2 * δ + δ ^ 2) ^ 2 := hlower_poly
  let c : ℝ := 2 * π * ω ^ 3 / lam
  have hdiv1 : c * (2 * δ + δ ^ 2) ^ 2 / (1 + δ) ^ 3 ≤ 4 * c * δ ^ 2 := by
    rw [div_le_iff₀ hden]
    have := mul_le_mul_of_nonneg_left hnum_le hc.le
    linarith
  have hdiv2 : (9 / 8) * c * δ ^ 2 ≤ c * (2 * δ + δ ^ 2) ^ 2 / (1 + δ) ^ 3 := by
    rw [le_div_iff₀ hden]
    have := mul_le_mul_of_nonneg_left hnum_ge hc.le
    linarith
  have hS : -quarticNear ω lam δ = c * (2 * δ + δ ^ 2) ^ 2 / (1 + δ) ^ 3 := by
    simp [quarticNear, c]
    ring
  rw [hS]
  exact ⟨hdiv2, hdiv1⟩

/-- One Eckart traversal equals `α = 2 π V0 / ω`. The closed loop is twice that. -/
theorem eckart_loop_coefficient (V0 ω a : ℝ) (hV : 0 < V0) (hω : 0 < ω) (ha : 0 < a) :
    sqrt (2 * (2 * V0 / (ω ^ 2 * a ^ 2)) * V0) * a * π = 2 * π * V0 / ω := by
  have hsq : 2 * (2 * V0 / (ω ^ 2 * a ^ 2)) * V0 = (2 * V0 / (ω * a)) ^ 2 := by
    field_simp
  rw [hsq, sqrt_sq (by positivity)]
  field_simp [hω.ne', ha.ne', hV.ne']
