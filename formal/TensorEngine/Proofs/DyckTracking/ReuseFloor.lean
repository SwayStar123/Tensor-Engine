/- A scalar recursion with program constants chosen once for all profiles. -/
import TensorEngine.Proofs.DyckTracking.ReuseBox
import TensorEngine.Proofs.DyckTracking.ReuseDensity

open MeasureTheory Finset Real
open scoped ENNReal

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k : ℕ} {U : Usage C M 0}

variable (U) in
/-- One plus the number of refocusing trees ending before `k` times the nonnegative radius. -/
def massCap (k : ℕ) (R : ℝ) : ℝ :=
  1 + ∑ j ∈ range k, ∑ t ∈ range j, Fintype.card (Refocusing U j t) * max R 0

/-- Radius and Gram floor of a gate cube, and the kernel envelope on it. -/
structure FloorStep where
  r : ℝ
  b : ℝ
  S : ℝ
  c : ℕ

def FloorStep.B (d : FloorStep) : ℝ := √(2*π)*d.S + (d.r+d.S)^2
def FloorStep.a (d : FloorStep) : ℕ := d.c*2+1

/-- Pay the full mass only quadratically. The cost of the earlier links is a fixed power. -/
def FloorStep.bound (d : FloorStep) (k : ℕ) (ρ L : ℝ) : ℝ :=
  exp (-(k * (d.B * ρ ^ d.a * L ^ 2))) * d.b

/-- These constants are valid simultaneously on *all* profiles, before choosing a region. -/
structure FloorStep.Valid (d : FloorStep) (U : Usage C M 0) (k : ℕ) : Prop where
  radius : 1 ≤ d.r
  pos : 0 < d.b
  box : GateFloor U k (volume.restrict (Metric.closedBall 0 d.r)) d.b
  nonneg : 0 ≤ d.S
  envelope : CubeEnvelope U k d.r d.S d.c

/-- The box bound transfers to the whole gate span, not just individual gates. -/
lemma GateFloor.transfer {b t : ℝ} {μ : Measure (Row k)} {n : PosProfile C} (h : FreeReusable U K)
    (hk : k < K) (hb : GateFloor U k μ b) (ht : 0 ≤ t) (hle : ENNReal.ofReal t • μ ≤ lawAt U n k) :
    GateFloor U k (lawAt U n k) (t * b) := by
  intro w v
  have hint (a b) : Integrable (fun u => xg U k a u * xg U k b u) (lawAt U n k) := by
    simpa only [inpAt_eq_xg] using integrable_inp_mul h hk a b
  rw [mul_assoc]
  refine (mul_le_mul_of_nonneg_left (hb w v) ht).trans ?_
  have hi := integrable_sq_sum (s := classBlock U k w) (F := xg U k) (fun a _ b _ => hint a b) v
  have hi' := integral_mono_measure hle (ae_of_all _ fun _ => sq_nonneg _) hi
  rwa [integral_smul_measure, ENNReal.toReal_ofReal ht, smul_eq_mul] at hi'

variable (h : FreeReusable U K) (hn₀ : ∃ n₀ : PosProfile C, ∀ j < K, 0 < pivot U n₀ j)
include h hn₀ in
lemma exists_floorStep (hk : k < K) : ∃ d : FloorStep, d.Valid U k := by
  obtain ⟨n₀, hp⟩ := hn₀
  obtain ⟨r, b, hr, hb, hbox⟩ := gateFloor_box h (gateIndep_of_pivot h hp) hk
  obtain ⟨S, c, hS, hs⟩ := kernel_envelope h (reuse_all_profiles h hp) hk.le hr
  exact ⟨⟨r, b, S, c⟩, hr, hb, hbox, hS, hs⟩

/-- The program constants do not depend on the radius. -/
def floorStep (hk : k < K) : FloorStep := (exists_floorStep h hn₀ hk).choose

/-- Common floor through the first `k` instructions. The first two steps cost constants, the
third at most an exponential in a quadratic, and each later step adds at most one exponential. -/
def reuseFloor (R : ℝ) : ℕ → ℝ
  | 0 => 1
  | k + 1 =>
    let δ := reuseFloor R k
    if hk : k < K then min δ ((floorStep h hn₀ hk).bound k (massCap U (k - 1) R / δ) (massCap U k R)) else δ

end TensorEngine.DyckTracking
