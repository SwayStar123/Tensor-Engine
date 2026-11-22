import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith

noncomputable section

namespace TensorEngine.TP4bLimits

/-- The last of the L + 1 weight tensors is the scalar readout [TP4b:549–569]. -/
structure AbcdParam (L : ℕ) where
  a : Fin (L + 1) → ℝ
  b : Fin (L + 1) → ℝ
  c : Fin (L + 1) → ℝ
  d : Fin (L + 1) → ℝ

namespace AbcdParam

variable {L : ℕ}

def shift (p : AbcdParam L) (θ : Fin (L + 1) → ℝ) : AbcdParam L :=
  ⟨p.a + θ, p.b - θ, p.c - θ, p.d + θ⟩

def Equivalent (p q : AbcdParam L) : Prop := ∃ θ, q = p.shift θ

/-- Exponents of physical initialization, physical step size, and the input to Q. -/
def scales (p : AbcdParam L) (i : Fin (L + 1)) : ℝ × ℝ × ℝ :=
  (p.a i + p.b i, p.a i + p.c i, p.d i - p.a i)

/-- Complete invariants of the finite-width symmetry [stmt:SGDsymmetry]. -/
theorem equivalent_iff_scales (p q : AbcdParam L) :
    p.Equivalent q ↔ ∀ i, p.scales i = q.scales i := by
  sorry

/-- Local per-layer interface to the sibling SGD formalization [eqn:abc_reduction]. -/
structure SgdExponents (L : ℕ) where
  a : Fin (L + 1) → ℝ
  b : Fin (L + 1) → ℝ
  c : Fin (L + 1) → ℝ

def toSgd (p : AbcdParam L) : SgdExponents L := ⟨p.a, p.b, p.c - p.d⟩

def radius (p : AbcdParam L) (i : Fin (L + 1)) : ℝ :=
  p.c i + p.a i - (if i.val = 0 then 0 else 1)

def r (p : AbcdParam L) [NeZero L] : ℝ :=
  Finset.univ.inf' Finset.univ_nonempty (fun i : Fin L => p.radius i.castSucc)

def outInit (p : AbcdParam L) : ℝ := p.a (Fin.last L) + p.b (Fin.last L)

def InitStable (p : AbcdParam L) : Prop :=
  (∀ i : Fin L, p.a i.castSucc + p.b i.castSucc = if i.val = 0 then 0 else 1/2) ∧
    1/2 ≤ p.outInit

def InitFaithful (p : AbcdParam L) : Prop :=
  (∀ i : Fin L, p.d i.castSucc = p.a i.castSucc + p.outInit) ∧
    p.d (Fin.last L) = p.a (Fin.last L)

def TrainBounds (p : AbcdParam L) [NeZero L] : Prop :=
  (∀ i, 0 ≤ p.radius i) ∧ 1 ≤ p.outInit + p.r ∧ p.b (Fin.last L) ≤ p.c (Fin.last L)

def ActiveOutput (p : AbcdParam L) [NeZero L] : Prop :=
  p.radius (Fin.last L) = 0 ∨ p.outInit + p.r = 1

/-- Canonical representatives are in the gauge of the two printed tables at the endpoints. -/
def uniform (L : ℕ) (s : ℝ) : AbcdParam L :=
  let a := fun i : Fin (L + 1) => if i = Fin.last L then 1-s else if i.val = 0 then 0 else s
  let fan := fun i : Fin (L + 1) => if i.val = 0 then (0 : ℝ) else 1
  ⟨a, fun i => (if i = Fin.last L then 1-s else fan i / 2) - a i,
    fun i => (if i = Fin.last L then 1 else s + fan i) - a i,
    fun i => if i = Fin.last L then a i else a i + (1-s)⟩

def mup (L : ℕ) : AbcdParam L := uniform L 0

def ntp (L : ℕ) : AbcdParam L := uniform L (1/2)

/- [TP4b:1748–1749] "and $r_{L+1}=1$ and $a_{L+1} + b_{L+1} = 1 - s$.
  For example, UP$_0$ is $\mu$P and UP$_{\nicefrac 1 2}$ is NTP."
  Specialize the two displayed abcd tables to one hidden layer and apply def:r. -/
/-- The printed readout radius fails on both named endpoints [defn:NTP, defn:mup]. -/
theorem endpoint_readout_radius :
    (mup 1).radius (Fin.last 1) = 0 ∧ (ntp 1).radius (Fin.last 1) = 0 := by
  norm_num [mup, ntp, uniform, radius, Fin.last]

def UniformConditions (p : AbcdParam L) (s : ℝ) : Prop :=
  p.InitStable ∧ p.InitFaithful ∧ (∀ i : Fin L, p.radius i.castSucc = s) ∧
    p.radius (Fin.last L) = 0 ∧ p.outInit = 1-s

/-- Corrected uniform-family uniqueness modulo the abcd symmetry [TP4b:1744–1750]. -/
theorem uniform_unique [NeZero L] (p : AbcdParam L) {s : ℝ} (hs : 0 ≤ s) (hs' : s ≤ 1/2) :
    p.UniformConditions s ↔ (uniform L s).Equivalent p := by
  sorry

/-- Every layer updates maximally and the readout is maximally initialized [rem:mupmaximal]. -/
theorem mup_unique [NeZero L] (p : AbcdParam L) :
    p.UniformConditions 0 ↔ (mup L).Equivalent p :=
  uniform_unique p (by norm_num) (by norm_num)

/-- The NT endpoint also requires maximal initialization noise [TP4b:1715–1718,1744–1750]. -/
theorem ntp_unique [NeZero L] (p : AbcdParam L) :
    (p.InitStable ∧ p.InitFaithful ∧ p.outInit = 1/2 ∧ p.radius (Fin.last L) = 0 ∧
      ∀ i : Fin L, p.outInit + p.radius i.castSucc = 1) ↔ (ntp L).Equivalent p := by
  have hu := uniform_unique p (s := 1/2) (by norm_num) (by norm_num)
  constructor
  · rintro ⟨hi,hg,ho,hr,hh⟩
    apply hu.mp
    refine ⟨hi,hg,?_,hr,?_⟩
    · intro i
      linarith [hh i]
    · linarith
  · intro h
    obtain ⟨hi,hg,hh,hr,ho⟩ := hu.mpr h
    refine ⟨hi,hg,?_,hr,?_⟩
    · linarith
    · intro i
      linarith [hh i]

/-- The stability inequalities exhaust the two possible feature scales [def:r, cor:dichotomyMain]. -/
theorem exponent_dichotomy [NeZero L] (p : AbcdParam L) (h : p.TrainBounds) :
    p.r = 0 ∨ 0 < p.r := by
  have hmin : 0 ≤ p.r := (Finset.le_inf'_iff _ _).2 (fun i _ => h.1 i.castSucc)
  exact (eq_or_lt_of_le hmin).imp Eq.symm id

end AbcdParam
end TensorEngine.TP4bLimits
