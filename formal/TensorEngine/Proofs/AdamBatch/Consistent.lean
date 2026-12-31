/- The limit outer functions of the batch Adam program: consistency.

   For a pair (Fs, Gs) of outer functions, the ideal program (`idealPhi`, `idealPsi`) has the NETSOR⊤+ limit
   parameters `thStar`, limit G-var row `uStar ξ` (ξ ~ N(0, I_K)), stored limit moments `mStar`, limit events
   `zStar ξ` and limit rows `PhiF t b ξ`, `PhiG t b ξ`. The pair is CONSISTENT when Fs t b, Gs t b are the limits of
   the outer averages under this limit law: Fs t b a = E QF(a, PhiF t b) and Gs t b a = E QG(a, PhiG t b)
   (`Outer.outerLim`, `Fform`, `Gform`). The consistent pair (`Fstar`, `Gstar`) is the net's `Ostar` (`NetBridge.lean`). -/
import TensorEngine.Proofs.AdamBatch.OuterDefs

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX Limits

variable {d : ℕ}

/-! ### Regularity -/

/-- Regularity of the configuration: act, act', ℓ'_b (b < B) Lipschitz, act and act' bounded, 0 < β₂ < 1, ε > 0. -/
structure Reg (c : Cfg d) : Prop where
  act : Lip c.act
  dact : Lip c.dact
  dl : ∀ b < c.B, Lip (c.dl b)
  actB : ∃ B, ∀ x, |c.act x| ≤ B
  dactB : ∃ B, ∀ x, |c.dact x| ≤ B
  β₂pos : 0 < c.β₂
  β₂lt : c.β₂ < 1
  εpos : 0 < c.ε

/-- The limit outer functions are Lipschitz (pseudo-Lipschitz of degree 0, sup norm), for the slots of the batch. -/
def OuterPL {B : ℕ} (Fs : OuterFns B) : Prop := ∀ t b, b < B → ∃ L, PseudoLipschitz (Fs t b) L 0

section Regularity

variable {c : Cfg d}

/-- Regularity of the act-generic limit: act, ℓ'_b (b < B) Lipschitz, 0 < β₂ < 1, ε > 0 (act' is a piecewise
    expression). -/
structure RegA (c : Cfg d) : Prop where
  act : Lip c.act
  dl : ∀ b < c.B, Lip (c.dl b)
  β₂pos : 0 < c.β₂
  β₂lt : c.β₂ < 1
  εpos : 0 < c.ε

lemma Reg.regA (hc : Reg c) : RegA c := ⟨hc.act, hc.dl, hc.β₂pos, hc.β₂lt, hc.εpos⟩

lemma RegA.ad (hc : RegA c) : AdamMlp.RegA c.ad :=
  ⟨hc.act, ⟨0, le_rfl, fun x y => by simp [Cfg.ad]⟩, hc.β₂pos, hc.β₂lt, hc.εpos⟩

lemma adS_pl (hc : RegA c) (t : ℕ) : ∃ L, PseudoLipschitz (fun g : Fin t → ℝ => adS c g) L 0 :=
  AdamMlp.adS_pl hc.ad t

end Regularity

/-! ### The limit of the ideal program of a pair -/

section Pair

variable (c : Cfg d) (T : ℕ) (Fs Gs : OuterFns c.B)

/-- The limit parameters of the ideal program. -/
def thStar : GenX.ParG (K c.B d T) :=
  GenX.thetaStarG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K c.B d T) (K c.B d T)

/-- The limit G-var row (by index) at the Gaussian row ξ. -/
def uStar (ξ : Fin (K c.B d T) → ℝ) : ℕ → ℝ :=
  eg (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (K c.B d T) (thStar c T Fs Gs) ξ)

/-- The stored limit moments (by index). -/
def mStar : ℕ → ℝ := fun b => GenX.pg (thStar c T Fs Gs) 4 b b

/-- The limit events at ξ. -/
def zStar (ξ : Fin (K c.B d T) → ℝ) : ℕ → ℝ := idealZ c Fs Gs (uStar c T Fs Gs ξ) (mStar c T Fs Gs)

/-- The limit forward / transposed rows of slot (t, b). -/
def PhiF (t b : ℕ) (ξ : Fin (K c.B d T) → ℝ) : Fin (t * c.B + t * c.B + 1) → ℝ :=
  rowF c t b (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)
def PhiG (t b : ℕ) (ξ : Fin (K c.B d T) → ℝ) : Fin (t * c.B + t * c.B + 1) → ℝ :=
  rowG c t b (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)

/-- Embeddings of a (flat) history into the outer row coordinates read by QF (first block) and QG (middle block). -/
def embA (t : ℕ) (a : Fin (t * c.B) → ℝ) : Fin (t * c.B + t * c.B + 1) → ℝ := fun e =>
  if h : (e : ℕ) < t * c.B then a ⟨e, h⟩ else 0
def embB (t : ℕ) (b : Fin (t * c.B) → ℝ) : Fin (t * c.B + t * c.B + 1) → ℝ := fun e =>
  if h : t * c.B ≤ (e : ℕ) ∧ (e : ℕ) < t * c.B + t * c.B then b ⟨e - t * c.B, by omega⟩ else 0

/-- The limit of the forward outer average: E[Uf(P(a, X1_(<t))) X1_(t,b)]. -/
def Fform (t b : ℕ) (a : Fin (t * c.B) → ℝ) : ℝ :=
  Outer.outerLim (stdPi (K c.B d T)) (PhiF c T Fs Gs t b) (QF c t) (embA c t a)

/-- The limit of the transposed outer average: E[Uf(P(Δ_(<t), b)) Δ_(t,b)]. -/
def Gform (t b : ℕ) (a : Fin (t * c.B) → ℝ) : ℝ :=
  Outer.outerLim (stdPi (K c.B d T)) (PhiG c T Fs Gs t b) (QG c t) (embB c t a)

/-- The pair is consistent: each outer function is the limit of its outer average under the limit law of the
    ideal program it defines. -/
def Consistent : Prop :=
  (∀ t b, b < c.B → ∀ a, Fs t b a = Fform c T Fs Gs t b a) ∧ (∀ t b, b < c.B → ∀ a, Gs t b a = Gform c T Fs Gs t b a)

end Pair

section Emb

variable {c : Cfg d}

lemma embA_iA (t : ℕ) (a : Fin (t * c.B) → ℝ) (s : Fin t) (b' : Fin c.B) :
    embA c t a (iA c.B t s b') = a ⟨s * c.B + b', by have := slot_lt (B := c.B) (r := s) (t := t) (b := b') s.isLt b'.isLt; omega⟩ := by
  have := slot_lt (B := c.B) (r := s) (t := t) (b := b') s.isLt b'.isLt
  unfold embA iA
  simp [this]

lemma embB_iB (t : ℕ) (a : Fin (t * c.B) → ℝ) (s : Fin t) (b' : Fin c.B) :
    embB c t a (iB c.B t s b') = a ⟨s * c.B + b', by have := slot_lt (B := c.B) (r := s) (t := t) (b := b') s.isLt b'.isLt; omega⟩ := by
  have := slot_lt (B := c.B) (r := s) (t := t) (b := b') s.isLt b'.isLt
  unfold embB iB
  have h1 : t * c.B ≤ t * c.B + (s * c.B + b') := by omega
  have h2 : t * c.B + (s * c.B + b') < t * c.B + t * c.B := by omega
  simp only [h1, h2, and_self, dite_eq_left]
  congr 2
  omega

end Emb

/-- **The no-atom hypothesis**: e has no atom along the limit pre-activations h1*_(r,b) (r < T) and
    h2*_(t,b) (t ≤ T, read by δh2_(t,b)) of the ideal program of (Fs, Gs). -/
def KinkFree (c : Cfg d) (T : ℕ) (e : NonSmooth.PExpr 1) (Fs Gs : OuterFns c.B) : Prop :=
  ∀ b < c.B,
    (∀ r < T, e.NoKinkAtom (stdPi (K c.B d T)) fun ξ => ![h1 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) r b]) ∧
    ∀ t ≤ T, e.NoKinkAtom (stdPi (K c.B d T)) fun ξ => ![h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t b]

end TensorEngine.Programs.AdamBatch
