import Mathlib.Analysis.SumIntegralComparisons
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-- After analytically averaging a Gaussian shared curvature, the two-replica
quartic form has the claimed positive lower bound. Here u and v stand for
the two squared radii, and noise2 is the curvature variance in action units. -/
theorem doublet_replica_coercivity (k noise2 u v : ℝ) (hn : 0 ≤ noise2) :
    (k - noise2 / 4) * (u^2 + v^2)
      ≤ k * (u^2 + v^2) - noise2 / 8 * (u + v)^2 := by
  have hh : 0 ≤ noise2 / 8 * (u - v)^2 :=
    mul_nonneg (by linarith) (sq_nonneg _)
  nlinarith only [hh]

/-- On the diagonal ray the lower coefficient is attained. -/
theorem doublet_replica_diagonal (k noise2 u : ℝ) :
    k * (u^2 + u^2) - noise2 / 8 * (u + u)^2
      = 2 * (k - noise2 / 4) * u^2 := by
  ring
