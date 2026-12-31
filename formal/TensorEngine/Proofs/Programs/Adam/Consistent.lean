/- The limit of the ideal program of a pair of outer functions, and consistency.

   For a pair (Fs, Gs) of outer functions, the ideal program (`idealPhi`, `idealPsi`) has the NETSOR⊤+ limit
   parameters `thStar`, limit G-var row `uStar ξ` (ξ ~ N(0, I_K)), stored limit moments `mStar`, limit events
   `zStar ξ` and limit rows `PhiF t ξ`, `PhiG t ξ`. The pair is CONSISTENT when, for every step t ≤ T the program reads,
   Fs t, Gs t are the limits of the outer averages under this limit law: Fs t a = E QF(a, PhiF t) and
   Gs t b = E QG(b, PhiG t) (`Outer.outerLim`, `Fform`, `Gform`). The consistent pair (`Fstar`, `Gstar`) is the batch
   MLP's at B = 1 (`NetBridge.lean`). -/
import TensorEngine.Proofs.Programs.Adam.OuterDefs
import TensorEngine.Proofs.Programs.Degenerate.FrozenRows

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX Limits

/-! ### The limit of the ideal program of a pair -/

section Pair

variable (c : Cfg) (T : ℕ) (Fs Gs : OuterFns)

/-- The limit parameters of the ideal program. -/
def thStar : GenX.ParG (K T) :=
  GenX.thetaStarG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) (K T)

/-- The limit G-var row (by index) at the Gaussian row ξ. -/
def uStar (ξ : Fin (K T) → ℝ) : ℕ → ℝ :=
  eg (GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (K T) (thStar c T Fs Gs) ξ)

/-- The stored limit moments (by index). -/
def mStar : ℕ → ℝ := fun b => GenX.pg (thStar c T Fs Gs) 4 b b

/-- The limit events at ξ. -/
def zStar (ξ : Fin (K T) → ℝ) : ℕ → ℝ := idealZ c Fs Gs (uStar c T Fs Gs ξ) (mStar c T Fs Gs)

/-- The limit forward / transposed rows of step t. -/
def PhiF (t : ℕ) (ξ : Fin (K T) → ℝ) : Fin (t + t + 1) → ℝ := rowF c t (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)
def PhiG (t : ℕ) (ξ : Fin (K T) → ℝ) : Fin (t + t + 1) → ℝ := rowG c t (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)

/-- Embeddings of a history into the outer row coordinates read by QF (first block) and QG (middle block). -/
def embA (t : ℕ) (a : Fin t → ℝ) : Fin (t + t + 1) → ℝ := fun d => if h : (d : ℕ) < t then a ⟨d, h⟩ else 0
def embB (t : ℕ) (b : Fin t → ℝ) : Fin (t + t + 1) → ℝ := fun d =>
  if h : t ≤ (d : ℕ) ∧ (d : ℕ) < t + t then b ⟨d - t, by omega⟩ else 0

/-- The limit of the forward outer average: E[Uf(a ⊙ X1_(<t)) X1_t]. -/
def Fform (t : ℕ) (a : Fin t → ℝ) : ℝ := Outer.outerLim (stdPi (K T)) (PhiF c T Fs Gs t) (QF c t) (embA t a)

/-- The limit of the transposed outer average: E[Uf(Δ_(<t) ⊙ b) Δ_t]. -/
def Gform (t : ℕ) (b : Fin t → ℝ) : ℝ := Outer.outerLim (stdPi (K T)) (PhiG c T Fs Gs t) (QG c t) (embB t b)

/-- The pair is consistent: at every step t ≤ T, each outer function is the limit of its outer average under the
    limit law of the ideal program it defines. -/
def Consistent : Prop :=
  (∀ t ≤ T, ∀ a, Fs t a = Fform c T Fs Gs t a) ∧ ∀ t ≤ T, ∀ b, Gs t b = Gform c T Fs Gs t b

end Pair

lemma embA_iA (t : ℕ) (a : Fin t → ℝ) (s : Fin t) : embA t a (iA t s) = a s := by
  unfold embA iA; simp [s.isLt]

lemma embB_iB (t : ℕ) (b : Fin t → ℝ) (s : Fin t) : embB t b (iB t s) = b s := by
  unfold embB iB; simp

section Reg

variable {c : Cfg} (hc : Reg c) (T : ℕ) {Fs Gs : OuterFns} (hF : OuterPL Fs) (hG : OuterPL Gs)
include hc hF hG

lemma plx_uStar (b : ℕ) : Plx fun ξ => uStar c T Fs Gs ξ b :=
  plx_eg_zG (aMat T) aTr (fun _ => 1) (jointPL_idealPhi hc hF hG) _ b

lemma plx_zStar (e : ℕ) : Plx fun ξ => zStar c T Fs Gs ξ e :=
  plx_idealZ hc hF hG (U := uStar c T Fs Gs) (M := fun _ => mStar c T Fs Gs) (plx_uStar hc T hF hG)
    (fun b => plx_const _) e

end Reg

end TensorEngine.Programs.AdamMlp
