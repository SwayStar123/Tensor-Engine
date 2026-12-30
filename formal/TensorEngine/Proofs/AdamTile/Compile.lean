/- Lower rectangular Adam instructions to AdamNet. A source instruction names
   one output channel of a dense use (or a row or moment as in AdamNet). The
   contraction hides no cross-channel dependency: it reads ALL input channels.
   A source matrix has one shared set of rates and one list of outer factors. -/
import TensorEngine.Proofs.AdamNet.ProductRows
import TensorEngine.Proofs.AttentionLimit.Classes

noncomputable section

namespace TensorEngine.Programs.AdamTile

open AdamNet GenX

variable {Tag Mat Vec G : Type} {p q : Mat → ℕ}

def rename (f : Tag → G) : RE Tag Vec → RE G Vec
  | .row a => .row (f a)
  | .vpar v => .vpar v
  | .cst c => .cst c
  | .sum es => .sum fun i => rename f (es i)
  | .scl σ ms e => .scl σ (f ∘ ms) (rename f e)
  | .lip g e => .lip g (rename f e)
  | .bmul k e e' => .bmul k (rename f e) (rename f e')
  | .vmul v e => .vmul v (rename f e)

lemma rename_eval (f : Tag → G) (u m : G → ℝ) (w : Vec → ℝ) (e : RE Tag Vec) :
    (rename f e).eval u m w = e.eval (u ∘ f) (m ∘ f) w := by
  induction e <;> simp_all only [rename, RE.eval, Function.comp_apply]

private lemma rename_reads (f : Tag → G) {P : Tag → Prop} {Q : G → Prop}
    (h : ∀ a, P a → Q (f a)) (e : RE Tag Vec) : e.Reads P → (rename f e).Reads Q := by
  induction e with
  | row a => exact h a
  | vpar | cst => exact id
  | sum es ih => exact fun he j => ih j (he j)
  | scl σ ms e ih => exact fun he => ⟨fun j => h _ (he.1 j), ih he.2⟩
  | lip _ _ ih | vmul _ _ ih => exact ih
  | bmul _ _ _ ih ih' => exact fun he => ⟨ih he.1, ih' he.2⟩

private lemma rename_reg (f : Tag → G) (ker : NonSmooth.PExpr 1 → Prop) (bdd : Vec → Prop)
    (e : RE Tag Vec) : e.RegWith ker bdd → (rename f e).RegWith ker bdd := by
  induction e with
  | row | vpar | cst => exact id
  | sum es ih => exact fun h j => ih j (h j)
  | scl _ _ _ ih | lip _ _ ih | vmul _ _ ih => exact fun h => ⟨h.1, ih h.2⟩
  | bmul _ _ _ ih ih' => exact fun h =>
    ⟨h.1, h.2.1, h.2.2.1, ih h.2.2.2.1, ih' h.2.2.2.2⟩

lemma rename_poly (f : Tag → G) (e : RE Tag Vec) : e.Poly → (rename f e).Poly := by
  induction e with
  | row | vpar | cst => exact id
  | sum es ih => exact fun h j => ih j (h j)
  | scl _ _ _ ih | lip _ _ ih => exact fun h => ⟨h.1, ih h.2⟩
  | bmul _ _ _ ih ih' => exact fun h => ⟨h.1, ih h.2.1, ih' h.2.2⟩
  | vmul _ _ ih => exact ih

abbrev Block (p q : Mat → ℕ) := Σ k, Fin (p k) × Fin (q k)

inductive Instr (p q : Mat → ℕ) (Tag Vec : Type)
  | fwd (k : Mat) (a : Fin (p k)) (x : Fin (q k) → RE Tag Vec)
  | bwd (k : Mat) (b : Fin (q k)) (x : Fin (p k) → RE Tag Vec)
  | row (e : RE Tag Vec)
  | mom (e e' : RE Tag Vec)

namespace Instr

def All (P : RE Tag Vec → Prop) : Instr p q Tag Vec → Prop
  | .fwd _ _ x | .bwd _ _ x => ∀ j, P (x j)
  | .row e => P e
  | .mom e e' => P e ∧ P e'

def arity : Instr p q Tag Vec → ℕ
  | .fwd k _ _ => q k
  | .bwd k _ _ => p k
  | .row _ | .mom _ _ => 0

/-- Some j: square call j. None: the final result, named by the source tag. -/
def lower (c : Mat → ℝ) (f : Tag → G) : (i : Instr p q Tag Vec) →
    (Option (Fin i.arity) → G) → Option (Fin i.arity) → Ins G (Block p q) Vec
  | .fwd k a x, _, some b => .fwd ⟨k, a, b⟩ (rename f (x b))
  | .bwd k b x, _, some a => .bwd ⟨k, a, b⟩ (rename f (x a))
  | .fwd k _ _, t, none | .bwd k _ _, t, none =>
    .row (.smul (c k) (.sum fun j => .row (t (some j))))
  | .row e, _, _ => .row (rename f e)
  | .mom e e', _, _ => .mom (rename f e) (rename f e')

end Instr

/-- Left and right factors at all positions, before the gain and 1/(n√n). -/
structure Factors (Tag Vec : Type) (o i : ℕ) where
  P : ℕ
  l : Fin P → Fin o → RE Tag Vec
  r : Fin P → Fin i → RE Tag Vec

structure Rect (p q : Mat → ℕ) (Tag Vec : Type) where
  rk : Tag → ℕ
  ins : Tag → Instr p q Tag Vec
  gain : Mat → ℝ
  mgrad : (k : Mat) → Factors Tag Vec (p k) (q k)
  vgrad : Vec → AdamNet.Outer Tag Vec
  vinit : Vec → Option ℝ
  β₁ : ℝ
  β₂ : ℝ
  mlr : Mat → ℝ
  meps : Mat → ℝ
  vlr : Vec → ℝ
  veps : Vec → ℝ

namespace Rect

variable (R : Rect p q Tag Vec)

abbrev Label := Σ a : Tag, Option (Fin (R.ins a).arity)

def bundle (a : Tag) (j : Option (Fin (R.ins a).arity)) : R.Label := ⟨a, j⟩

def main (a : Tag) : R.Label := ⟨a, none⟩

def rank (b : R.Label) := 2 * R.rk b.1 + (if b.2.isSome then 0 else 1)

def WF : Prop := ∀ a, (R.ins a).All fun e => e.Reads fun b => R.rk b < R.rk a

/-- The same row checks as AdamNet on all dense operands, without testing
    any generated instructions. -/
structure Regular (P : RE Tag Vec → Prop) : Prop where
  β₂pos : 0 < R.β₂
  β₂lt : R.β₂ < 1
  meps : ∀ k, 0 < R.meps k
  veps : ∀ v, 0 < R.veps v
  ins : ∀ a, (R.ins a).All P
  mgrad : ∀ k s, (∀ a, P ((R.mgrad k).l s a)) ∧ ∀ b, P ((R.mgrad k).r s b)
  vgrad : ∀ v s, P ((R.vgrad v).l s) ∧ P ((R.vgrad v).r s)

abbrev RegWith (ker : NonSmooth.PExpr 1 → Prop) :=
  R.Regular (RE.RegWith ker (fun v => (R.vinit v).isSome))

abbrev RegPW := R.RegWith (fun _ => True)

def Poly := 0 ≤ R.β₁ ∧ R.β₁ < 1 ∧ R.Regular RE.Poly

variable [Fintype Tag]

def compile : Net R.Label (Block p q) Vec where
  N := AttnNet.Numbering.ofRank R.rank
  ins := fun ⟨a, j⟩ => (R.ins a).lower R.gain R.main (R.bundle a) j
  mgrad := fun ⟨k, a, b⟩ =>
    ⟨(R.mgrad k).P, fun s => .smul (R.gain k) (rename R.main ((R.mgrad k).l s a)),
      fun s => rename R.main ((R.mgrad k).r s b)⟩
  vgrad := fun v =>
    ⟨(R.vgrad v).P, fun s => rename R.main ((R.vgrad v).l s), fun s => rename R.main ((R.vgrad v).r s)⟩
  vinit := R.vinit
  β₁ := R.β₁
  β₂ := R.β₂
  mlr := fun k => R.mlr k.1
  meps := fun k => R.meps k.1
  vlr := R.vlr
  veps := R.veps

omit [Fintype Tag] in
private lemma lower_reads (i : Instr p q Tag Vec) (t : Option (Fin i.arity) → G)
    (c : Mat → ℝ) (f : Tag → G) (j : Option (Fin i.arity)) {P : Tag → Prop} {Q : G → Prop}
    (h : i.All (fun e => e.Reads P)) (hf : ∀ a, P a → Q (f a))
    (ht : j = none → ∀ s, Q (t (some s))) : (i.lower c f t j).Reads Q := by
  cases i with
  | fwd | bwd =>
    cases j with
    | none => exact ht rfl
    | some s => exact rename_reads f hf _ (h s)
  | row => exact rename_reads f hf _ h
  | mom => exact ⟨rename_reads f hf _ h.1, rename_reads f hf _ h.2⟩

variable {R}

theorem compile_wf (h : R.WF) : R.compile.WF := by
  rintro ⟨a, j⟩
  refine lower_reads (R.ins a) (R.bundle a) R.gain R.main j (h a)
    (Q := fun b => R.rank b < R.rank ⟨a, j⟩) ?_ ?_
  · intro b hb
    cases j <;> simp [rank, main] <;> omega
  · rintro rfl s
    simp [rank, bundle]

omit [Fintype Tag] in
private lemma lower_reg (i : Instr p q Tag Vec) (t : Option (Fin i.arity) → G)
    (c : Mat → ℝ) (f : Tag → G) (j : Option (Fin i.arity)) {ker : NonSmooth.PExpr 1 → Prop} {bdd : Vec → Prop}
    (h : i.All (RE.RegWith ker bdd)) : (i.lower c f t j).RegWith ker bdd := by
  cases i with
  | fwd | bwd =>
    cases j with
    | none => exact ⟨lip_const_mul _, fun _ => trivial⟩
    | some s => exact rename_reg f ker bdd _ (h s)
  | row => exact rename_reg f ker bdd _ h
  | mom => exact ⟨rename_reg f ker bdd _ h.1, rename_reg f ker bdd _ h.2⟩

theorem compile_reg {ker : NonSmooth.PExpr 1 → Prop} (h : R.RegWith ker) : R.compile.RegWith ker :=
  ⟨h.β₂pos, h.β₂lt, fun k => h.meps k.1, h.veps,
    fun ⟨a, j⟩ => lower_reg (R.ins a) (R.bundle a) R.gain R.main j (h.ins a),
    fun ⟨k, a, b⟩ s => ⟨⟨lip_const_mul _, rename_reg R.main _ _ _ ((h.mgrad k s).1 a)⟩,
      rename_reg R.main _ _ _ ((h.mgrad k s).2 b)⟩,
    fun v s => ⟨rename_reg R.main _ _ _ (h.vgrad v s).1, rename_reg R.main _ _ _ (h.vgrad v s).2⟩⟩

theorem compile_regPW (h : R.RegPW) : R.compile.RegPW := compile_reg h

omit [Fintype Tag] in
private lemma lower_poly (i : Instr p q Tag Vec) (t : Option (Fin i.arity) → G)
    (c : Mat → ℝ) (f : Tag → G) (j : Option (Fin i.arity)) (h : i.All RE.Poly) :
    (i.lower c f t j).Poly := by
  cases i with
  | fwd | bwd =>
    cases j with
    | none => exact ⟨lip_const_mul _, fun _ => trivial⟩
    | some s => exact rename_poly f _ (h s)
  | row => exact rename_poly f _ h
  | mom => exact ⟨rename_poly f _ h.1, rename_poly f _ h.2⟩

theorem compile_poly (h : R.Poly) : R.compile.Poly := by
  obtain ⟨h₀, h₁, hr⟩ := h
  exact ⟨h₀, h₁, hr.β₂pos, hr.β₂lt, fun k => hr.meps k.1, hr.veps,
    fun ⟨a, j⟩ => lower_poly (R.ins a) (R.bundle a) R.gain R.main j (hr.ins a),
    fun ⟨k, a, b⟩ s => ⟨⟨lip_const_mul _, rename_poly R.main _ ((hr.mgrad k s).1 a)⟩,
      rename_poly R.main _ ((hr.mgrad k s).2 b)⟩,
    fun v s => ⟨rename_poly R.main _ (hr.vgrad v s).1, rename_poly R.main _ (hr.vgrad v s).2⟩⟩

end Rect
end TensorEngine.Programs.AdamTile
