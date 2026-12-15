/- The limit of the ideal program of a pair (Fs, Gs) of outer functions: limit parameters `thStar`, limit G-var row
   `uStar ξ`, stored limit moments `mStar` (among them μ*_t, f*_t, τ*_t), limit events `zStar ξ` and limit rows
   `PhiF t ξ`, `PhiG t ξ`. The pair is CONSISTENT when Fs t a = E QF(a, PhiF t) and Gs t b = E QG(b, PhiG t). The
   consistent pair (`Fstar`, `Gstar`) is the net's `Ostar` (`NetBridge.lean`). -/
import TensorEngine.Proofs.NormAdam.Outer
import TensorEngine.Proofs.Programs.Adam.Consistent

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX Limits AdamMlp

/-! ### The limit of the ideal program of a pair -/

section Pair

variable (c : Cfg) (T : ℕ) (Fs Gs : OuterFns)

def thStar : GenX.ParG (K T) :=
  GenX.thetaStarG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) (K T)

def uStar (ξ : Fin (K T) → ℝ) : ℕ → ℝ :=
  eg (GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (K T) (thStar c T Fs Gs) ξ)

def mStar : ℕ → ℝ := fun b => GenX.pg (thStar c T Fs Gs) 4 b b

def zStar (ξ : Fin (K T) → ℝ) : ℕ → ℝ := idealZ c Fs Gs (uStar c T Fs Gs ξ) (mStar c T Fs Gs)

def PhiF (t : ℕ) (ξ : Fin (K T) → ℝ) : Fin (t + t + 1) → ℝ := rowF c t (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)
def PhiG (t : ℕ) (ξ : Fin (K T) → ℝ) : Fin (t + t + 1) → ℝ := rowG c t (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)

/-- The limit of the forward outer average: E[Uf(a ⊙ X1_(<t)) X1_t]. -/
def Fform (t : ℕ) (a : Fin t → ℝ) : ℝ :=
  Outer.outerLim (stdPi (K T)) (PhiF c T Fs Gs t) (QF c.adam t) (embA t a)

/-- The limit of the transposed outer average: E[Uf(Δ_(<t) ⊙ b) Δ_t]. -/
def Gform (t : ℕ) (b : Fin t → ℝ) : ℝ :=
  Outer.outerLim (stdPi (K T)) (PhiG c T Fs Gs t) (QG c.adam t) (embB t b)

def Consistent : Prop := (∀ t a, Fs t a = Fform c T Fs Gs t a) ∧ (∀ t b, Gs t b = Gform c T Fs Gs t b)

end Pair

/-- **The no-atom hypothesis**: e has no atom along the limit pre-activations h1*_r (r < T, read by h1_(r+1)) and
    h2*_t (t ≤ T, read by δh2_t) of the ideal program of (Fs, Gs). -/
def KinkFree (c : Cfg) (T : ℕ) (e : NonSmooth.PExpr 1) (Fs Gs : OuterFns) : Prop :=
  (∀ r < T, e.NoKinkAtom (stdPi (K T)) fun ξ => ![h1 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) r]) ∧
    ∀ t ≤ T, e.NoKinkAtom (stdPi (K T)) fun ξ => ![h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t]

end TensorEngine.Programs.NormAdamExec
