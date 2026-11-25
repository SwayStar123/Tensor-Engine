import Mathlib

set_option linter.unusedVariables false

theorem tube_increment (att' att j m2sup u1 v1 v2 theta : ℝ)
    (hv2 : 0 ≤ v2) (hθ : 0 ≤ theta)
    (h1 : |att' - att - j| ≤ m2sup / 2) (h2 : |j| ≤ u1)
    (h3 : m2sup ≤ v1 + theta * Real.sqrt v2) :
    |att' - att| ≤ u1 + (v1 + theta * Real.sqrt v2) / 2 := by
  have : |att' - att| ≤ |att' - att - j| + |j| := by
    have := abs_add_le (att' - att - j) j
    simpa using this
  linarith

#print axioms tube_increment
