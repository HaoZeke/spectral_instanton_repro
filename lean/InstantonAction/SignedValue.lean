import Mathlib.Analysis.SumIntegralComparisons
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

-- Algebraic core. Strong block convexity/concavity yields these two inequalities
-- for the mixed points (x*,u0) and (x0,u*); root existence is a separate theorem.
theorem signed_value_bracket (f v gx gu x u a b : ℝ)
    (ha : 0 < a) (hb : 0 < b)
    (hlo : f + gx*x + a*x^2/2 ≤ v)
    (hhi : v ≤ f + gu*u - b*u^2/2) :
    f - gx^2/(2*a) ≤ v ∧ v ≤ f + gu^2/(2*b) := by
  constructor
  · have h : 0 ≤ (a*x + gx)^2 / (2*a) :=
      div_nonneg (sq_nonneg _) (by linarith)
    have he : (a*x + gx)^2 / (2*a) = gx*x + a*x^2/2 + gx^2/(2*a) := by
      field_simp
      ring
    rw [he] at h
    linarith
  · have h : 0 ≤ (b*u - gu)^2 / (2*b) :=
      div_nonneg (sq_nonneg _) (by linarith)
    have he : (b*u - gu)^2 / (2*b) = b*u^2/2 - gu*u + gu^2/(2*b) := by
      field_simp
      ring
    rw [he] at h
    linarith

theorem frozen_signed_correction (f b n s e rem : ℝ) :
    f + b*e + s*e^2/2 + rem - (f - b*n/2)
      = s*(e+n)^2/2 + rem + (b-s*n)*(e+n/2) := by ring
