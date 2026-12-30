/- Extract templates from the constructor derivation. For an input
   coordinate the template is the finite sum of root cotangents times
   compiled basis derivatives. The sum over all other rows vanishes. -/
import TensorEngine.Proofs.Core.AdamLinkLocal
import TensorEngine.Proofs.Core.AdamLinkPanel

noncomputable section
namespace TensorEngine.Core.AdamCompile.Link
open Term Finset
open Programs.AdamNet.LocalHead (Template)
variable {S : ℕ} {k : Kernel} {f : Floor} {t : Valued} {ε : ℝ}

def env (p : At S) (X : Data) (k : Kernel) (t : Valued) (ε τ : ℝ) : Term.Env ℝ :=
  ⟨ext p k,X.input,fun j _ => match t.val j with | .factor => τ | _ => ε, fun _ _ => 0⟩

def col (p : At S) (k : Kernel) (e : Option Bool) (a : ℕ) :=
  Dir.single (match e with | none => 2 | some b => b.toNat) (index p (k.shape e) p.t a)

def signal (t : Valued) (X : Data) (c : Coord) := X.dy ((t.labelsOf t.term.root).map c)

/-- Physical SSA semantics. Only the unsupported real-node cases use
    the extended jet semantics; stock VJPs are Valued.vjpInput itself. -/
def run (p : At S) (X : Data) (k : Kernel) (ε τ : ℝ) (t : Valued) (e : Option Bool) (a : ℕ) :=
  let E := env p X k t ε τ
  let ls := t.labelsOf t.term.root
  let F := Jet.read t E (col p k e a) t.term.root
  match e with
  | none =>
    let c := loc p k.layout.2 ls p.t a
    if t.evaluable then t.eval E c else (F c).x
  | some g =>
    if t.evaluable then t.vjpInput E (signal t X) g.toNat (index p (k.shape e) p.t a)
    else pair E.ext ls (signal t X) fun c => (F c).d

variable (P : Program k f t) (he : Uses f ε) (τ : ℝ)

include P in
lemma Program.fitsInput {b : Bool} {i ls} (hi : i < t.term.nodes.size) (h : t.nd i = .input b.toNat ls) :
    fits k (k.shape (some b)) ls := by
  have H := Program.rule k f t i P hi
  rw [h] at H
  generalize hh : P.grade i = d at H
  generalize he : b.toNat = u at H
  cases H with
  | @input c _ hk =>
    have heq : b = c := by cases b <;> cases c <;> simp_all
    exact heq.symm ▸ hk

include P in
lemma Program.back (p : At S) (X : Data) (b : Bool) (a : ℕ)
    (ha : a < (k.shape (some b)).channels S) :
    run p X k ε τ t (some b) a = pair (ext p k) (t.labelsOf t.term.root) (signal t X)
      (fun c => (Jet.read t (env p X k t ε τ) (col p k (some b) a) t.term.root c).d) := by
  unfold run
  dsimp only
  split
  · rename_i ht
    obtain ⟨i,hi,ls,h⟩ := P.slots b (by intro eq; rw [eq] at ha; exact Nat.not_lt_zero _ ha)
    have nd := P.distinct hi
    simp only [Valued.labelsOf,h,Node.labels] at nd
    obtain ⟨h1,h2⟩ := loc_ok p (P.fitsInput hi h) nd p.t ⟨a,ha⟩
    have H := Jet.column t (env p X k t ε τ) ht
      (Reads.ofMap _ X.dy) hi h (c' := loc p (k.shape (some b)) ls p.t a) h2
    rw [h1] at H
    exact H
  · rfl

def pick (p : At S) (X : Data) (k : Kernel) (z : Slot) : ℝ :=
  match z.1 with
  | none => X.dy (index p k.layout.2 z.2.1 z.2.2)
  | some b => X.input b.toNat (index p (k.shape (some b)) z.2.1 z.2.2)

lemma pick_ok (p : At S) (X : Data) (k : Kernel) :
    Slice p X k (pick p X k) := by
  intro e t a _ _
  cases e <;> rfl

include P he

private theorem atOutput (q : Query k S) (u : Fin S) (a : Fin (k.layout.2.channels S)) :
    Reg (fun w : World q => values t ε τ w t.term.root
      (loc w.p k.layout.2 (t.labelsOf t.term.root) u a)) :=
  (P.local he τ P.root _ (loc_aligned P.output (P.distinct P.root) u a)).reg P.regular

theorem Program.forward (u : Fin S) (a : Fin (k.layout.2.channels S)) :
    ∃ c : Local, ∀ (p : At S) X V, p.t = u → Slice p X k V →
      c.value V = run p X k ε τ t none a := by
  let q : Query k S := ⟨none,u,a,a.isLt⟩
  obtain ⟨c,hc⟩ := (atOutput P he τ q u a).val
  refine ⟨c,fun p X V hu hv => ?_⟩
  subst u
  let w : World (⟨none,p.t,a,a.isLt⟩ : Query k S) := ⟨p,p.b,p.i,X,V,hv⟩
  refine (hc w).trans ?_
  unfold run
  dsimp only
  split
  · rename_i ht
    simp only [values,Jet.read,ht,ite_true]
    rfl
  · rfl

private theorem column_sum (q : Query k S) :
    ∃ c : Local, ∀ (p : At S) X V, p.t = q.time → Slice p X k V →
    c.value V = pair (ext p k) (t.labelsOf t.term.root) (signal t X)
      (fun z => (Jet.read t (env p X k t ε τ) (col p k q.edge q.channel) t.term.root z).d) := by
  let Z := t.labelsOf t.term.root
  let out := k.layout.2
  have hd := fun (u : Fin S) (a : Fin (out.channels S)) => (atOutput P he τ q u a).der
  unfold D at hd
  choose e h using hd
  let c : Local := Programs.AdamNet.LocalHead.total fun u : Fin S =>
    Programs.AdamNet.LocalHead.total fun a : Fin (out.channels S) =>
      Programs.AdamNet.LocalHead.vec (none,u.val,a.val) * e u a
  refine ⟨c,fun p X V hu hv => ?_⟩
  let F := fun z => (Jet.read t (env p X k t ε τ) (col p k q.edge q.channel) t.term.root z).d
  let r := fun u a => V (none,(u : Fin S).val,(a : Fin (out.channels S)).val) * (e u a).value V
  have eq (b : Fin p.batches) (u : Fin S) (i : Fin p.rows) (a : Fin (out.channels S)) :
      let z := loc (p.atRow b i) out Z u a
      signal t X z * F z = if b = p.b then if i = p.i then r u a else 0 else 0 := by
    intro z
    have rel (L : Slot → ℝ) (hL : Slice (p.atRow b i) X k L) :
        F z = if b = p.b ∧ i = p.i then (e u a).value L else 0 := by
      let w : World q := ⟨p.atRow b i,p.b,p.i,X,L,hL⟩
      have hh := h u a w
      dsimp only [values,Scope.active,World.dir,World.target,At.atRow,w] at hh
      unfold F col
      rw [hu]
      simpa only [decide_eq_true_eq] using! hh.symm
    by_cases hbi : b = p.b ∧ i = p.i
    · obtain ⟨rfl,rfl⟩ := hbi
      rw [rel V hv]
      have heq : X.dy (Z.map z) = V (none,u,a) := by
        change X.dy ((t.labelsOf t.term.root).map (loc p k.layout.2 (t.labelsOf t.term.root) u a)) = _
        rw [(loc_ok p P.output (P.distinct P.root) u a).1]
        exact (hv none _ _ u.isLt a.isLt).symm
      simp only [signal,show t.labelsOf t.term.root = Z from rfl,heq,r,ite_true,and_self]
    · rw [rel _ (pick_ok _ _ _),ite_eq_right hbi,mul_zero]
      split_ifs <;> simp_all
  rw [pair,box_panel p P.output]
  change c.value V = ∑ b : Fin p.batches, ∑ u : Fin S, ∑ i : Fin p.rows, ∑ a : Fin (out.channels S), signal t X (loc (p.atRow b i) out Z u a) *
      F (loc (p.atRow b i) out Z u a)
  simp_rw [eq]
  simp [c,Template.value,r]

theorem Program.template (e : Option Bool) (u : Fin S) (a : ℕ)
    (ha : a < (k.shape e).channels S) :
    ∃ c : Local, ∀ (p : At S) X V, p.t = u → Slice p X k V →
      c.value V = run p X k ε τ t e a := by
  cases e with
  | none => exact P.forward he τ u ⟨a,ha⟩
  | some b =>
    obtain ⟨c,hc⟩ := column_sum P he τ (⟨some b,u,a,ha⟩ : Query k S)
    exact ⟨c,fun p X V hu hv => (hc p X V hu hv).trans (P.back τ p X b a ha).symm⟩

end TensorEngine.Core.AdamCompile.Link
