/- The row functionals of the limit theorems: a class `C` of row functionals closed under the operations of the row
   calculus (`RowClass`), whose kernel operation `p ∘ q` (a piecewise kernel expression, relu' included) needs the
   kernel to have no atom along the limit of q (`Kk p q`). The instance is the functionals piecewise at a point of the
   limit rows (`PwAt`, `pwClass`); with the zero measure every kernel site is fine (`PW` with `noKinkAtom_zero`).
   `RE.Sites S` is the one recursion over a row expression that collects its kernel sites (a kernel `p` applied to a
   sub-expression `e`): the limit theorems assume them once (`Net.NoAtom`, `IdealProg.lean`). -/
import TensorEngine.Proofs.AdamNet.Defs
import TensorEngine.Proofs.Programs.NonSmooth.FrozenRowsPW

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX GenX.NonSmooth
open Limits (PseudoLipschitz)

variable {Tag Mat Vec : Type}

/-! ### Kernel sites -/

namespace RE

/-- Every kernel site (a kernel `p` applied to the sub-expression `e`) of the expression satisfies `S`. -/
def Sites (S : PExpr 1 → RE Tag Vec → Prop) : RE Tag Vec → Prop
  | row _ => True
  | vpar _ => True
  | cst _ => True
  | sum es => ∀ i, (es i).Sites S
  | scl _ _ e => e.Sites S
  | lip _ e => e.Sites S
  | bmul p e e' => S p e ∧ e.Sites S ∧ e'.Sites S
  | vmul _ e => e.Sites S

variable {S S' : PExpr 1 → RE Tag Vec → Prop}

lemma Sites.mono (h : ∀ p e, S p e → S' p e) : ∀ e : RE Tag Vec, e.Sites S → e.Sites S'
  | row _, _ | vpar _, _ | cst _, _ => trivial
  | sum es, hs => fun i => Sites.mono h (es i) (hs i)
  | scl _ _ e, hs => Sites.mono h e hs
  | lip _ e, hs => Sites.mono h e hs
  | bmul p e e', hs => ⟨h p e hs.1, Sites.mono h e hs.2.1, Sites.mono h e' hs.2.2⟩
  | vmul _ e, hs => Sites.mono h e hs

/-- The sites of an expression reading only tags in P are fine when the sites reading only tags in P are. -/
lemma Sites.mono_reads {P : Tag → Prop} (h : ∀ p e, e.Reads P → S p e → S' p e) :
    ∀ e : RE Tag Vec, e.Reads P → e.Sites S → e.Sites S'
  | row _, _, _ | vpar _, _, _ | cst _, _, _ => trivial
  | sum es, hr, hs => fun i => Sites.mono_reads h (es i) (hr i) (hs i)
  | scl _ _ e, hr, hs => Sites.mono_reads h e hr.2 hs
  | lip _ e, hr, hs => Sites.mono_reads h e hr hs
  | bmul p e e', hr, hs =>
      ⟨h p e hr.1 hs.1, Sites.mono_reads h e hr.1 hs.2.1, Sites.mono_reads h e' hr.2 hs.2.2⟩
  | vmul _ e, hr, hs => Sites.mono_reads h e hr hs

lemma Reads.mono {P P' : Tag → Prop} (h : ∀ b, P b → P' b) : ∀ e : RE Tag Vec, e.Reads P → e.Reads P'
  | row _, hr => h _ hr
  | vpar _, _ | cst _, _ => trivial
  | sum es, hr => fun i => Reads.mono h (es i) (hr i)
  | scl _ _ e, hr => ⟨fun j => h _ (hr.1 j), Reads.mono h e hr.2⟩
  | lip _ e, hr => Reads.mono h e hr
  | bmul _ e e', hr => ⟨Reads.mono h e hr.1, Reads.mono h e' hr.2⟩
  | vmul _ e, hr => Reads.mono h e hr

/-- The kernel sites of a regular expression satisfy any `S` holding for Lipschitz-well-formed kernels in `ker`. -/
lemma RegWith.sites {ker : PExpr 1 → Prop} {bdd : Vec → Prop} (hS : ∀ p e, p.LipWF → ker p → S p e) :
    ∀ e : RE Tag Vec, e.RegWith ker bdd → e.Sites S
  | row _, _ | vpar _, _ | cst _, _ => trivial
  | sum es, h => fun i => RegWith.sites hS (es i) (h i)
  | scl _ _ e, h => RegWith.sites hS e h.2
  | lip _ e, h => RegWith.sites hS e h.2
  | bmul p e e', h => ⟨hS p e h.2.1 h.2.2.1, RegWith.sites hS e h.2.2.2.1, RegWith.sites hS e' h.2.2.2.2⟩
  | vmul _ e, h => RegWith.sites hS e h.2

end RE

/-- The kernel sites of the expressions of an instruction. -/
def Ins.Sites (S : PExpr 1 → RE Tag Vec → Prop) : Ins Tag Mat Vec → Prop
  | fwd _ e => e.Sites S
  | bwd _ e => e.Sites S
  | row e => e.Sites S
  | mom e e' => e.Sites S ∧ e'.Sites S

lemma Ins.Sites.mono {S S' : PExpr 1 → RE Tag Vec → Prop} (h : ∀ p e, S p e → S' p e) :
    ∀ i : Ins Tag Mat Vec, i.Sites S → i.Sites S'
  | .fwd _ e, hs | .bwd _ e, hs | .row e, hs => RE.Sites.mono h e hs
  | .mom e e', hs => ⟨RE.Sites.mono h e hs.1, RE.Sites.mono h e' hs.2⟩

lemma Ins.Sites.mono_reads {S S' : PExpr 1 → RE Tag Vec → Prop} {P : Tag → Prop}
    (h : ∀ p e, e.Reads P → S p e → S' p e) :
    ∀ i : Ins Tag Mat Vec, i.Reads P → i.Sites S → i.Sites S'
  | .fwd _ e, hr, hs | .bwd _ e, hr, hs | .row e, hr, hs => RE.Sites.mono_reads h e hr hs
  | .mom e e', hr, hs => ⟨RE.Sites.mono_reads h e hr.1 hs.1, RE.Sites.mono_reads h e' hr.2 hs.2⟩

/-- The kernel sites of the factors of a gradient. -/
def Outer.Sites (S : PExpr 1 → RE Tag Vec → Prop) (g : Outer Tag Vec) : Prop :=
  ∀ p, (g.l p).Sites S ∧ (g.r p).Sites S

/-- Every kernel site of the instructions of the net satisfies `S`. -/
def Net.InsSites [Fintype Tag] (net : Net Tag Mat Vec) (S : PExpr 1 → RE Tag Vec → Prop) : Prop :=
  ∀ a, (net.ins a).Sites S

/-- Every kernel site of the gradients of the net satisfies `S`. -/
def Net.GradSites [Fintype Tag] (net : Net Tag Mat Vec) (S : PExpr 1 → RE Tag Vec → Prop) : Prop :=
  (∀ k, (net.mgrad k).Sites S) ∧ ∀ v, (net.vgrad v).Sites S

namespace Ins

lemma RegWith.sites {S : PExpr 1 → RE Tag Vec → Prop} {ker : PExpr 1 → Prop} {bdd : Vec → Prop}
    (hS : ∀ p e, p.LipWF → ker p → S p e) : ∀ i : Ins Tag Mat Vec, i.RegWith ker bdd → i.Sites S
  | .fwd _ e, h | .bwd _ e, h | .row e, h => RE.RegWith.sites hS e h
  | .mom e e', h => ⟨RE.RegWith.sites hS e h.1, RE.RegWith.sites hS e' h.2⟩

end Ins

lemma Net.RegWith.insSites [Fintype Tag] {net : Net Tag Mat Vec} {S : PExpr 1 → RE Tag Vec → Prop}
    {ker : PExpr 1 → Prop} (hS : ∀ p e, p.LipWF → ker p → S p e) (hreg : net.RegWith ker) : net.InsSites S :=
  fun a => Ins.RegWith.sites hS _ (hreg.ins a)

lemma Net.RegWith.gradSites [Fintype Tag] {net : Net Tag Mat Vec} {S : PExpr 1 → RE Tag Vec → Prop}
    {ker : PExpr 1 → Prop} (hS : ∀ p e, p.LipWF → ker p → S p e) (hreg : net.RegWith ker) : net.GradSites S :=
  ⟨fun k p => ⟨RE.RegWith.sites hS _ (hreg.mgrad k p).1, RE.RegWith.sites hS _ (hreg.mgrad k p).2⟩,
    fun v p => ⟨RE.RegWith.sites hS _ (hreg.vgrad v p).1, RE.RegWith.sites hS _ (hreg.vgrad v p).2⟩⟩

/-! ### The row class -/

/-- A class `C` of row functionals closed under the operations of the row calculus. A kernel expression of a member q
    is a member when `Kk p q`. -/
structure RowClass (C : RowFn → Prop) (Kk : PExpr 1 → RowFn → Prop) : Prop where
  const : ∀ a : ℝ, C fun _ _ => a
  col : ∀ s, C fun u _ => u s
  mul : ∀ {q r : RowFn}, C q → C r → C fun u z => q u z * r u z
  sub : ∀ {q r : RowFn}, C q → C r → C fun u z => q u z - r u z
  fn : ∀ {q : RowFn} {g : ℝ → ℝ}, C q → Lip g → C fun u z => g (q u z)
  fsum : ∀ {ι : Type} [Fintype ι] {Q : ι → RowFn}, (∀ i, C (Q i)) → C fun u z => ∑ i, Q i u z
  vec : ∀ {t : ℕ} {Q : Fin t → RowFn}, (∀ r, C (Q r)) → ∀ {ψ : (Fin t → ℝ) → ℝ} {L : ℝ} {p : ℕ},
    PseudoLipschitz ψ L p → C fun u z => ψ fun r => Q r u z
  expr : ∀ {q : RowFn} {p : PExpr 1}, C q → p.WF → Kk p q → C fun u z => p.eval ![q u z]

/-! ### The piecewise class at a point of the limit rows -/

section Pw

variable {Ω : Type*} [MeasurableSpace Ω] {a : ℕ}

/-- The row functional q is piecewise at the point pt (variables: moments and row), its events `Ev` read at the
    moments. -/
def PwAt (μ : Measure Ω) (pt : Ω → Fin (a + a) → ℝ) (Ev : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ) (q : RowFn) : Prop :=
  PW μ pt fun v => q (rowV v) (Ev (rowV v) (momV v))

/-- The kernel p has no kink atom along q at the point pt. -/
def NoAtomAt (μ : Measure Ω) (pt : Ω → Fin (a + a) → ℝ) (Ev : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ) (p : PExpr 1)
    (q : RowFn) : Prop :=
  NoKinkAlong μ pt p fun v => q (rowV v) (Ev (rowV v) (momV v))

/-- **The functionals piecewise at a point form a row class**, kernels off their atoms. -/
theorem pwClass (μ : Measure Ω) (pt : Ω → Fin (a + a) → ℝ) (Ev : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ) :
    RowClass (PwAt μ pt Ev) (NoAtomAt μ pt Ev) where
  const c := PW.const c
  col s := by
    unfold PwAt
    by_cases hs : s < a
    · exact (PW.var (Fin.natAdd a ⟨s, hs⟩)).congr fun v => by simp [rowV, eg, hs]
    · exact (PW.const 0).congr fun v => by simp [rowV, eg, hs]
  mul hq hr := PW.mul hq hr
  sub hq hr := PW.sub hq hr
  fn hq hg := PW.fn hg hq
  fsum {ι} _ Q hQ := by
    unfold PwAt at hQ ⊢
    classical
    exact (PW.sum (F := fun i : Fin (Fintype.card ι) => fun v => Q ((Fintype.equivFin ι).symm i) (rowV v)
      (Ev (rowV v) (momV v))) fun i => hQ _).congr fun v => Fintype.sum_equiv (Fintype.equivFin ι).symm _ _ fun _ => rfl
  vec {_} {_} hQ {_} {_} {_} hψ := PW.comp ⟨_, _, hψ⟩ hQ
  expr hq hp hk := PW.expr hp hq hk

end Pw

/-- Pseudo-Lipschitz row functionals form a row class, kernels Lipschitz. -/
theorem genPLClass : RowClass GenPL fun p _ => Lip fun x => p.eval ![x] where
  const := genPL_const
  col := genPL_col
  mul := genPL_mul
  sub := GenPL.sub
  fn hq hg := genPL_comp hq hg
  fsum {_} _ _ hQ := GenPL.fsum _ fun i _ => hQ i
  vec {_} {_} hQ {_} {_} {_} hψ := GenPL.vec hQ hψ
  expr hq _ hk := genPL_comp hq hk

end TensorEngine.Programs.AdamNet
