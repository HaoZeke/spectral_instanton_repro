/-
Cleared rational identities behind the instanton action formulas.

These are the polynomial statements obtained by clearing positive denominators.
They do not import Mathlib. `grind` closes them in Lean 4.35.
The corresponding real-analytic steps are in `MathlibAction.lean` and the
modules it imports.
-/

/-- Eckart action after the two angular integrals, cleared by `b²`.

With `β = b * c` and `α = c * V0`, the reduced integrals are
`T = β V0 (b-1) / b²` and `∫(V-V0) = β V0 (1/b - 1)`.
Their sum equals `-α (b-1)² / b`. -/
theorem eckart_action_cleared (b c V0 : Rat) :
    b * c * V0 * (b - 1) + b * c * V0 * (1 - b) * b
      = -c * V0 * (b - 1) ^ 2 * b := by
  grind

/-- Leading quartic-barrier action, cleared by `64 λ`.

`ε = A² λ / 8` and
`S = (A² β / 4) (-ε) + λ A⁴ β / 64`
equals `-β ε² / λ`. -/
theorem quartic_action_cleared (β A lam : Rat) :
    16 * lam * A ^ 2 * β * (-(A ^ 2 * lam / 8)) + lam ^ 2 * A ^ 4 * β
      = -β * (A ^ 2 * lam / 8) ^ 2 * 64 := by
  grind

/-- Effective quartic from the cubic back-reaction.

`λ_eff = λ + (5/3) g² / ω²` and `λ_eff / 8 = λ/8 + 5 g² / (24 ω²)`.
Clearing `24 ω²` gives the integer relation. -/
theorem lambda_eff_cleared (lam g omega : Rat) :
    8 * (3 * lam * omega ^ 2 + 5 * g ^ 2) = 24 * lam * omega ^ 2 + 40 * g ^ 2 := by
  grind

/-- Numerator of `-s₂`. The denominator `24 ω²` is not inverted here,
because `Rat` division by zero is not the real reciprocal. -/
theorem s2_numerator (lam g omega : Rat) :
    3 * lam * omega ^ 2 + 5 * g ^ 2 = 5 * g ^ 2 + 3 * lam * omega ^ 2 := by
  grind

/-- One-mode kinetic prefactor.

`∫ (m/2) (ν c sin)²` over a full period equals `m (β/4) ν² c²`,
and `ν = 2 π k / β` makes `β ν² / 4 = π² k² / β`.
The identity checked here is the coefficient algebra `β/4 * (2 π k / β)² = π² k² / β`.
The integral of `sin²` is the Mathlib step. -/
theorem kinetic_prefactor_cleared (beta k pi_ : Rat) :
    beta / 4 * (2 * pi_ * k / beta) ^ 2 = pi_ ^ 2 * k ^ 2 / beta := by
  grind

/-- Bead phase `u = π k / N` and the first two terms of `1 - sinc²`.

`(sin u / u)² = 1 - u²/3 + (2/45) u⁴ + O(u⁶)`.
Clearing the series truncation `1 - (1 - u²/3 + 2 u⁴/45)` gives `u²/3 - 2 u⁴/45`. -/
theorem sinc_truncation_cleared (u : Rat) :
    1 - (1 - u ^ 2 / 3 + 2 * u ^ 4 / 45) = u ^ 2 / 3 - 2 * u ^ 4 / 45 := by
  grind

/-- Double-well density integrates to `4 a / 3` on `[-a, a]` by the antiderivative.

`F(x) = x - x³/(3 a²)`, `F(a) - F(-a) = 2 (a - a/3) = 4 a / 3`.
This is the rational skeleton of `S_kink / sqrt(2 V0)`. -/
theorem kink_antiderivative (a : Rat) :
    (a - a ^ 3 / (3 * a ^ 2)) - (-a - (-a) ^ 3 / (3 * a ^ 2)) = 4 * a / 3 := by
  grind

/-- Eckart full action, cleared of the division by `b`.

`b S_full = -α (b-1)² + α b² = α (2b - 1)`. -/
theorem eckart_full_cleared (alpha b : Rat) :
    -alpha * (b - 1) ^ 2 + alpha * b * b = alpha * (2 * b - 1) := by
  grind

/-- Low-temperature gap of the Eckart full action, cleared of the division by `b`.

`(2α - S_full) b = α`. -/
theorem eckart_low_gap_cleared (alpha b : Rat) :
    2 * alpha * b - (-alpha * (b - 1) ^ 2 + alpha * b * b) = alpha := by
  grind

/-- Near-barrier numerator for the pure quartic, cleared through `δ⁴`.

`4 (1+δ)³ - (2+δ)² = δ (8 + 11 δ + 4 δ²)`, the slack in
`(2δ+δ²)² ≤ 4 δ² (1+δ)³`. -/
theorem near_upper_factor (δ : Rat) :
    4 * (1 + δ) ^ 3 - (2 + δ) ^ 2 = δ * (8 + 11 * δ + 4 * δ ^ 2) := by
  grind

/-- Matching lower factor on `δ ∈ [0, 1]`.

`9 (1+δ)³ - 8 (2+δ)² = (δ-1) (9δ² + 28δ + 23)`. -/
theorem near_lower_factor (δ : Rat) :
    9 * (1 + δ) ^ 3 - 8 * (2 + δ) ^ 2 = (δ - 1) * (9 * δ ^ 2 + 28 * δ + 23) := by
  grind

/-- Double-window tail, cleared by `J³`.

`(2J)³ = 8 J³`, so `C (2J)³ - C J³ = 7 C J³`. -/
theorem tail_double_cleared (C J : Rat) :
    C * (2 * J) ^ 3 - C * J ^ 3 = 7 * C * J ^ 3 := by
  grind

/-- Reflection of the pair kernel leaves the denominator square unchanged. -/
theorem pair_reflect_cleared (j n : Rat) :
    (-j - n) ^ 2 * (-j) ^ 2 = j ^ 2 * (j + n) ^ 2 := by
  grind
