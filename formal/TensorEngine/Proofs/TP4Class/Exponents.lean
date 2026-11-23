import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.Basic
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Tactic.Linarith

/-! The predicates below are the numerical tests of [MP:49–87, 240–242] and [TP4:990–1007, 2521].
The stochastic definitions of stability and maximal updates quantify over training routines. -/

noncomputable section

namespace TensorEngine.TP4Class

/-- Exponents a, b, c for forward multipliers, stored initialization standard deviations and shared SGD rate [MP:25–27, defn:abc]. -/
@[ext] structure AbcParam (L : ℕ) where
  a : Fin (L + 1) → ℝ
  b : Fin (L + 1) → ℝ
  c : ℝ

namespace AbcParam

variable {L : ℕ}

def initCost (p : AbcParam L) (j : Fin (L + 1)) : ℝ := p.a j + p.b j

def stepCost (p : AbcParam L) (j : Fin (L + 1)) : ℝ := 2 * p.a j + p.c

def firstIndicator (i : Fin L) : ℝ := if i.val = 0 then 1 else 0

/-- Hidden SGD cost after the fan-in correction in prop:maximalupdate [TP4:990]. -/
def bodyCost (p : AbcParam L) (i : Fin L) : ℝ := p.stepCost i.castSucc - 1 + firstIndicator i

/-- Per-layer decay of the hidden weight's own contribution [TP4:988–992, prop:maximalupdate]. -/
def layerR (p : AbcParam L) (i : Fin L) : ℝ :=
  min (p.initCost (Fin.last L)) (p.stepCost (Fin.last L)) + p.bodyCost i

/-- Minimum over the nonempty body [MP:49–53, def:r]. -/
def r [NeZero L] (p : AbcParam L) : ℝ :=
  Finset.univ.inf' Finset.univ_nonempty p.layerR

/-- Hidden initialization equalities and readout bound [MP:60–63]. -/
def InitStable (p : AbcParam L) : Prop :=
  (∀ i : Fin L, p.initCost i.castSucc = (1 - firstIndicator i) / 2) ∧
    1 / 2 ≤ p.initCost (Fin.last L)

def BodyStable [NeZero L] (p : AbcParam L) : Prop := 0 ≤ p.r

def LogitStable [NeZero L] (p : AbcParam L) : Prop :=
  1 ≤ p.stepCost (Fin.last L) ∧ 1 ≤ p.initCost (Fin.last L) + p.r

/-- Pseudostability, the arithmetic side of thm:stabilityconditions [MP:56–75, 240–242]. -/
def Pseudostable [NeZero L] (p : AbcParam L) : Prop := p.InitStable ∧ p.BodyStable ∧ p.LogitStable

def ReadoutMaxUpdate (p : AbcParam L) : Prop := p.stepCost (Fin.last L) = 1

def ReadoutMaxInit [NeZero L] (p : AbcParam L) : Prop := p.initCost (Fin.last L) + p.r = 1

/-- Equality in at least one readout bound [MP:84–87], interpreted on the pseudostable set. -/
def ReadoutTight [NeZero L] (p : AbcParam L) : Prop := p.ReadoutMaxInit ∨ p.ReadoutMaxUpdate

/-- Equality test for the matrix's own update [TP4:988–992, 1005–1007]. -/
def MaxUpdated (p : AbcParam L) : Fin (L + 1) → Prop :=
  Fin.lastCases (motive := fun _ => Prop) p.ReadoutMaxUpdate (fun i => p.layerR i = 0)

def UniformBody [NeZero L] (p : AbcParam L) : Prop := ∀ i, p.layerR i = p.r

def FullyMaximal [NeZero L] (p : AbcParam L) : Prop :=
  p.Pseudostable ∧ (∀ j, p.MaxUpdated j) ∧ p.ReadoutMaxInit

/-- Exponent form of the two readout equalities and uniformupdate [TP4:2520–2537]. -/
def UniformMaximal [NeZero L] (p : AbcParam L) : Prop :=
  p.Pseudostable ∧ p.UniformBody ∧ p.ReadoutMaxUpdate ∧ p.ReadoutMaxInit

/-- Critical readout init exponent in the variance calculation with stable hidden initialization [MP:278]. -/
def CriticalReadoutInit (p : AbcParam L) : Prop := p.initCost (Fin.last L) = 1 / 2

/-- The same shift acts on input, hidden matrices and readout [TP4:658–666, stmt:SGDsymmetry, §9a-1]. -/
def shift (p : AbcParam L) (θ : ℝ) : AbcParam L :=
  ⟨fun j => p.a j + θ, fun j => p.b j - θ, p.c - 2 * θ⟩

def SameOrbit (p q : AbcParam L) : Prop := ∃ θ, q = p.shift θ

/-- Complete invariants for SGD with one global learning rate [TP4:660–666, stmt:SGDsymmetry]. -/
theorem sameOrbit_iff_costs (p q : AbcParam L) :
    SameOrbit p q ↔ p.initCost = q.initCost ∧ p.stepCost = q.stepCost := by
  constructor
  · rintro ⟨θ, rfl⟩
    constructor
    · funext j
      change p.a j + p.b j = (p.a j + θ) + (p.b j - θ)
      linarith only
    · funext j
      change 2 * p.a j + p.c = 2 * (p.a j + θ) + (p.c - 2 * θ)
      linarith only
  · rintro ⟨hInit, hStep⟩
    have ha : q.a = (p.shift ((p.c - q.c) / 2)).a := by
      funext j
      have h : 2 * p.a j + p.c = 2 * q.a j + q.c := congrFun hStep j
      change q.a j = p.a j + (p.c - q.c) / 2
      linarith only [h]
    refine ⟨(p.c - q.c) / 2, AbcParam.ext ha ?_ ?_⟩
    · funext j
      have h : p.a j + p.b j = q.a j + q.b j := congrFun hInit j
      have hj : q.a j = p.a j + (p.c - q.c) / 2 := congrFun ha j
      change q.b j = p.b j - (p.c - q.c) / 2
      linarith only [h, hj]
    · change q.c = p.c - 2 * ((p.c - q.c) / 2)
      linarith only

theorem shift_add (p : AbcParam L) (s t : ℝ) : (p.shift s).shift t = p.shift (s + t) := by
  apply AbcParam.ext
  · funext j
    change (p.a j + s) + t = p.a j + (s + t)
    exact add_assoc _ _ _
  · funext j
    change (p.b j - s) - t = p.b j - (s + t)
    linarith only
  · change (p.c - 2 * s) - 2 * t = p.c - 2 * (s + t)
    linarith only

theorem shift_zero (p : AbcParam L) : p.shift 0 = p := by
  ext <;> simp [shift]

theorem costs_shift (p : AbcParam L) (θ : ℝ) :
    p.initCost = (p.shift θ).initCost ∧ p.stepCost = (p.shift θ).stepCost :=
  (sameOrbit_iff_costs p (p.shift θ)).mp ⟨θ, rfl⟩

variable [NeZero L]

theorem rates_shift (p : AbcParam L) (θ : ℝ) :
    (p.shift θ).layerR = p.layerR ∧ (p.shift θ).r = p.r := by
  obtain ⟨hInit, hStep⟩ := costs_shift p θ
  have hLayer : (p.shift θ).layerR = p.layerR := by
    funext i
    unfold layerR bodyCost
    rw [← hInit, ← hStep]
  refine ⟨hLayer, ?_⟩
  unfold r
  rw [hLayer]

/-- Each exponent test descends to the global SGD orbit [stmt:SGDsymmetry, TP4:658–666]. -/
theorem conditions_shift (p : AbcParam L) (θ : ℝ) :
    let q := p.shift θ
    (q.InitStable ↔ p.InitStable) ∧ (q.BodyStable ↔ p.BodyStable) ∧
    (q.LogitStable ↔ p.LogitStable) ∧ (q.Pseudostable ↔ p.Pseudostable) ∧
    (q.ReadoutTight ↔ p.ReadoutTight) ∧ (∀ j, q.MaxUpdated j ↔ p.MaxUpdated j) ∧
    (q.ReadoutMaxUpdate ↔ p.ReadoutMaxUpdate) ∧ (q.ReadoutMaxInit ↔ p.ReadoutMaxInit) ∧
    (q.UniformBody ↔ p.UniformBody) ∧ (q.CriticalReadoutInit ↔ p.CriticalReadoutInit) ∧
    (q.FullyMaximal ↔ p.FullyMaximal) ∧ (q.UniformMaximal ↔ p.UniformMaximal) := by
  dsimp only
  obtain ⟨hInit, hStep⟩ := costs_shift p θ
  obtain ⟨hLayer, hRate⟩ := rates_shift p θ
  have hInitStable : (p.shift θ).InitStable ↔ p.InitStable := by
    unfold InitStable
    rw [← hInit]
  have hBodyStable : (p.shift θ).BodyStable ↔ p.BodyStable := by
    unfold BodyStable
    rw [hRate]
  have hLogitStable : (p.shift θ).LogitStable ↔ p.LogitStable := by
    unfold LogitStable
    rw [← hInit, ← hStep, hRate]
  have hStable : (p.shift θ).Pseudostable ↔ p.Pseudostable := by
    simp only [Pseudostable, hInitStable, hBodyStable, hLogitStable]
  have hReadoutUpdate : (p.shift θ).ReadoutMaxUpdate ↔ p.ReadoutMaxUpdate := by
    unfold ReadoutMaxUpdate
    rw [← hStep]
  have hReadoutInit : (p.shift θ).ReadoutMaxInit ↔ p.ReadoutMaxInit := by
    unfold ReadoutMaxInit
    rw [← hInit, hRate]
  have hMaxUpdated : ∀ j, (p.shift θ).MaxUpdated j ↔ p.MaxUpdated j := by
    intro j
    unfold MaxUpdated
    rw [propext hReadoutUpdate, hLayer]
  have hUniform : (p.shift θ).UniformBody ↔ p.UniformBody := by
    unfold UniformBody
    rw [hLayer, hRate]
  refine ⟨hInitStable, hBodyStable, hLogitStable, hStable, ?_, hMaxUpdated,
    hReadoutUpdate, hReadoutInit, hUniform, ?_, ?_, ?_⟩
  · simp only [ReadoutTight, hReadoutInit, hReadoutUpdate]
  · unfold CriticalReadoutInit
    rw [← hInit]
  · simp only [FullyMaximal, hStable, hMaxUpdated, hReadoutInit]
  · simp only [UniformMaximal, hStable, hUniform, hReadoutUpdate, hReadoutInit]

end AbcParam
end TensorEngine.TP4Class
