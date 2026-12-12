/- The generated network of a forward network is well formed and regular (`FNet.net_wf`, `FNet.net_reg`): the
   backward reads only lower ranks (a pushed cotangent reads nothing of an expression that does not contain the row),
   and every map it uses is a regular forward map, its recorded derivative, or built from them and the loss partials. -/
import TensorEngine.Proofs.AdamNet.Fwd

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX
open Limits (PseudoLipschitz)

variable {Tag Mat Vec G H : Type}

namespace FE

/-- Every row and moment tag read is in P. -/
def Reads (P : Tag → Prop) : FE Tag Vec → Prop
  | row a => P a
  | vpar _ => True
  | cst _ => True
  | sum es => ∀ i, (es i).Reads P
  | scl _ _ ms e => (∀ j, P (ms j)) ∧ e.Reads P
  | lip _ _ e => e.Reads P
  | vmul _ e => e.Reads P

/-- The maps are regular: σ and its partials pseudo-Lipschitz, g Lipschitz with bounded Lipschitz derivative kernel p
    in `ker`. -/
def RegWith (ker : NonSmooth.PExpr 1 → Prop) (bdd : Vec → Prop) : FE Tag Vec → Prop
  | row _ => True
  | vpar _ => True
  | cst _ => True
  | sum es => ∀ i, (es i).RegWith ker bdd
  | scl σ dσ _ e => (∃ L p, PseudoLipschitz σ L p) ∧ (∀ j, ∃ L p, PseudoLipschitz (dσ j) L p) ∧ e.RegWith ker bdd
  | lip g p e => Lip g ∧ (∃ B, ∀ x, |p.eval ![x]| ≤ B) ∧ p.LipWF ∧ ker p ∧ e.RegWith ker bdd
  | vmul v e => bdd v ∧ e.RegWith ker bdd

/-- Regular with step-free derivative kernels. -/
abbrev Reg (bdd : Vec → Prop) (e : FE Tag Vec) : Prop := e.RegWith NonSmooth.PExpr.StepFree bdd

lemma reads_mono {P Q : Tag → Prop} (hP : ∀ b, P b → Q b) : ∀ e : FE Tag Vec, e.Reads P → e.Reads Q
  | row a, h => hP a h
  | vpar _, _ => trivial
  | cst _, _ => trivial
  | sum es, h => fun i => reads_mono hP (es i) (h i)
  | scl _ _ _ e, h => ⟨fun j => hP _ (h.1 j), reads_mono hP e h.2⟩
  | lip _ _ e, h => reads_mono hP e h
  | vmul _ e, h => reads_mono hP e h

variable [DecidableEq Tag] [DecidableEq Vec] (f : Tag → G)

omit [DecidableEq Tag] [DecidableEq Vec] in
lemma toRE_reads {P : Tag → Prop} {Q : G → Prop} (hf : ∀ b, P b → Q (f b)) :
    ∀ e : FE Tag Vec, e.Reads P → (e.toRE f).Reads Q
  | row a, h => hf a h
  | vpar _, _ => trivial
  | cst _, _ => trivial
  | sum es, h => fun i => toRE_reads hf (es i) (h i)
  | scl _ _ _ e, h => ⟨fun j => hf _ (h.1 j), toRE_reads hf e h.2⟩
  | lip _ _ e, h => toRE_reads hf e h
  | vmul _ e, h => toRE_reads hf e h

omit [DecidableEq Tag] [DecidableEq Vec] in
lemma toRE_reg {ker : NonSmooth.PExpr 1 → Prop} {bdd : Vec → Prop} :
    ∀ e : FE Tag Vec, e.RegWith ker bdd → (e.toRE f).RegWith ker bdd
  | row _, _ => trivial
  | vpar _, _ => trivial
  | cst _, _ => trivial
  | sum es, h => fun i => toRE_reg (es i) (h i)
  | scl _ _ _ e, h => ⟨h.1, toRE_reg e h.2.2⟩
  | lip _ _ e, h => ⟨h.1, toRE_reg e h.2.2.2.2⟩
  | vmul _ e, h => ⟨h.1, toRE_reg e h.2⟩

omit [DecidableEq Tag] [DecidableEq Vec] in
/-- The tags read by e, all of which are rows or moments of any rank, satisfy `fun _ => True`. -/
lemma reads_true : ∀ e : FE Tag Vec, e.Reads fun _ => True
  | row _ => trivial
  | vpar _ => trivial
  | cst _ => trivial
  | sum es => fun i => reads_true (es i)
  | scl _ _ _ e => ⟨fun _ => trivial, reads_true e⟩
  | lip _ _ e => reads_true e
  | vmul _ e => reads_true e

omit [DecidableEq Tag] [DecidableEq Vec] in
lemma toRE_reads_all {Q : G → Prop} (hf : ∀ b, Q (f b)) (e : FE Tag Vec) : (e.toRE f).Reads Q :=
  toRE_reads f (fun b _ => hf b) e (reads_true e)

variable {f}

omit [DecidableEq Vec] in
/-- An expression without the row a pushes nothing to a. -/
lemma vjpRow_reads_of_not {a : Tag} (Q : G → Prop) :
    ∀ (e : FE Tag Vec) (ē : RE G Vec), e.Reads (· ≠ a) → (e.vjpRow f a ē).Reads Q
  | row b, ē, h => by
      simp only [vjpRow, eq_false (show b ≠ a from h), ite_false]
      trivial
  | vpar _, _, _ => trivial
  | cst _, _, _ => trivial
  | sum es, ē, h => fun i => vjpRow_reads_of_not Q (es i) ē (h i)
  | scl σ _ ms e, ē, h => vjpRow_reads_of_not Q e (.scl σ (f ∘ ms) ē) h.2
  | lip _ p e, ē, h => vjpRow_reads_of_not Q e (.bmul p (e.toRE f) ē) h
  | vmul v e, ē, h => vjpRow_reads_of_not Q e (.vmul v ē) h

omit [DecidableEq Vec] in
/-- The push of ē reads what ē reads and the forward rows. -/
lemma vjpRow_reads {Q : G → Prop} (hf : ∀ b, Q (f b)) (a : Tag) :
    ∀ (e : FE Tag Vec) (ē : RE G Vec), ē.Reads Q → (e.vjpRow f a ē).Reads Q
  | row b, ē, h => by
      unfold vjpRow
      split_ifs
      exacts [h, trivial]
  | vpar _, _, _ => trivial
  | cst _, _, _ => trivial
  | sum es, ē, h => fun i => vjpRow_reads hf a (es i) ē h
  | scl σ _ ms e, ē, h => vjpRow_reads hf a e (.scl σ (f ∘ ms) ē) ⟨fun j => hf _, h⟩
  | lip _ p e, ē, h => vjpRow_reads hf a e (.bmul p (e.toRE f) ē) ⟨toRE_reads_all f hf e, h⟩
  | vmul v e, ē, h => vjpRow_reads hf a e (.vmul v ē) h

omit [DecidableEq Vec] in
lemma vjpRow_reg {ker : NonSmooth.PExpr 1 → Prop} {bdd : Vec → Prop} (a : Tag) :
    ∀ (e : FE Tag Vec) (ē : RE G Vec), e.RegWith ker bdd → ē.RegWith ker bdd → (e.vjpRow f a ē).RegWith ker bdd
  | row b, ē, _, h => by
      unfold vjpRow
      split_ifs
      exacts [h, trivial]
  | vpar _, _, _, _ => trivial
  | cst _, _, _, _ => trivial
  | sum es, ē, h, hē => fun i => vjpRow_reg a (es i) ē (h i) hē
  | scl σ _ ms e, ē, h, hē => vjpRow_reg a e (.scl σ (f ∘ ms) ē) h.2.2 ⟨h.1, hē⟩
  | lip _ p e, ē, h, hē => vjpRow_reg a e (.bmul p (e.toRE f) ē) h.2.2.2.2
      ⟨h.2.1, h.2.2.1, h.2.2.2.1, toRE_reg f e h.2.2.2.2, hē⟩
  | vmul v e, ē, h, hē => vjpRow_reg a e (.vmul v ē) h.2 ⟨h.1, hē⟩

omit [DecidableEq Tag] in
lemma vjpVec_reg {ker : NonSmooth.PExpr 1 → Prop} {bdd : Vec → Prop} (v : Vec) :
    ∀ (e : FE Tag Vec) (ē : RE G Vec), e.RegWith ker bdd → ē.RegWith ker bdd →
      ∀ q ∈ e.vjpVec f v ē, q.1.RegWith ker bdd ∧ q.2.RegWith ker bdd
  | row _, _, _, _, q, hq => by simp [vjpVec] at hq
  | vpar v', ē, _, hē, q, hq => by
      unfold vjpVec at hq
      split_ifs at hq
      · obtain rfl := List.mem_singleton.1 hq
        exact ⟨hē, trivial⟩
      · simp at hq
  | cst _, _, _, _, q, hq => by simp [vjpVec] at hq
  | sum es, ē, h, hē, q, hq => by
      obtain ⟨l, hl, hq⟩ := List.mem_flatten.1 hq
      obtain ⟨i, rfl⟩ := List.mem_ofFn.1 hl
      exact vjpVec_reg v (es i) ē (h i) hē q hq
  | scl σ _ ms e, ē, h, hē, q, hq => vjpVec_reg v e (.scl σ (f ∘ ms) ē) h.2.2 ⟨h.1, hē⟩ q hq
  | lip _ p e, ē, h, hē, q, hq => vjpVec_reg v e (.bmul p (e.toRE f) ē) h.2.2.2.2
      ⟨h.2.1, h.2.2.1, h.2.2.2.1, toRE_reg f e h.2.2.2.2, hē⟩ q hq
  | vmul v' e, ē, h, hē, q, hq => by
      rcases List.mem_append.1 hq with hq | hq
      · split_ifs at hq
        · obtain rfl := List.mem_singleton.1 hq
          exact ⟨hē, toRE_reg f e h.2⟩
        · simp at hq
      · exact vjpVec_reg v e (.vmul v' ē) h.2 ⟨h.1, hē⟩ q hq

omit [DecidableEq Tag] [DecidableEq Vec] in
/-- The terms of a push read the forward rows and what ē reads, and their tags are read by e. -/
lemma vjpMom_reads {Q : G → Prop} (hf : ∀ b, Q (f b)) :
    ∀ (e : FE Tag Vec) (ē : RE G Vec), ē.Reads Q → ∀ t ∈ e.vjpMom f ē, t.l.Reads Q ∧ t.r.Reads Q
  | row _, _, _, t, ht => by simp [vjpMom] at ht
  | vpar _, _, _, t, ht => by simp [vjpMom] at ht
  | cst _, _, _, t, ht => by simp [vjpMom] at ht
  | sum es, ē, h, t, ht => by
      obtain ⟨l, hl, ht⟩ := List.mem_flatten.1 ht
      obtain ⟨i, rfl⟩ := List.mem_ofFn.1 hl
      exact vjpMom_reads hf (es i) ē h t ht
  | scl σ dσ ms e, ē, h, t, ht => by
      rcases List.mem_append.1 ht with ht | ht
      · obtain ⟨j, rfl⟩ := List.mem_ofFn.1 ht
        exact ⟨toRE_reads_all f hf e, h⟩
      · exact vjpMom_reads hf e (.scl σ (f ∘ ms) ē) ⟨fun j => hf _, h⟩ t ht
  | lip _ p e, ē, h, t, ht => vjpMom_reads hf e (.bmul p (e.toRE f) ē) ⟨toRE_reads_all f hf e, h⟩ t ht
  | vmul v e, ē, h, t, ht => vjpMom_reads hf e (.vmul v ē) h t ht

omit [DecidableEq Tag] [DecidableEq Vec] in
lemma vjpMom_tag {P : Tag → Prop} :
    ∀ (e : FE Tag Vec) (ē : RE G Vec), e.Reads P → ∀ t ∈ e.vjpMom f ē, P t.b
  | row _, _, _, t, ht => by simp [vjpMom] at ht
  | vpar _, _, _, t, ht => by simp [vjpMom] at ht
  | cst _, _, _, t, ht => by simp [vjpMom] at ht
  | sum es, ē, h, t, ht => by
      obtain ⟨l, hl, ht⟩ := List.mem_flatten.1 ht
      obtain ⟨i, rfl⟩ := List.mem_ofFn.1 hl
      exact vjpMom_tag (es i) ē (h i) t ht
  | scl σ dσ ms e, ē, h, t, ht => by
      rcases List.mem_append.1 ht with ht | ht
      · obtain ⟨j, rfl⟩ := List.mem_ofFn.1 ht
        exact h.1 j
      · exact vjpMom_tag e (.scl σ (f ∘ ms) ē) h.2 t ht
  | lip _ p e, ē, h, t, ht => vjpMom_tag e (.bmul p (e.toRE f) ē) h t ht
  | vmul v e, ē, h, t, ht => vjpMom_tag e (.vmul v ē) h t ht

omit [DecidableEq Tag] [DecidableEq Vec] in
lemma vjpMom_reg {ker : NonSmooth.PExpr 1 → Prop} {bdd : Vec → Prop} :
    ∀ (e : FE Tag Vec) (ē : RE G Vec), e.RegWith ker bdd → ē.RegWith ker bdd →
      ∀ t ∈ e.vjpMom f ē, (∃ L p, PseudoLipschitz t.c L p) ∧ t.l.RegWith ker bdd ∧ t.r.RegWith ker bdd
  | row _, _, _, _, t, ht => by simp [vjpMom] at ht
  | vpar _, _, _, _, t, ht => by simp [vjpMom] at ht
  | cst _, _, _, _, t, ht => by simp [vjpMom] at ht
  | sum es, ē, h, hē, t, ht => by
      obtain ⟨l, hl, ht⟩ := List.mem_flatten.1 ht
      obtain ⟨i, rfl⟩ := List.mem_ofFn.1 hl
      exact vjpMom_reg (es i) ē (h i) hē t ht
  | scl σ dσ ms e, ē, h, hē, t, ht => by
      rcases List.mem_append.1 ht with ht | ht
      · obtain ⟨j, rfl⟩ := List.mem_ofFn.1 ht
        exact ⟨h.2.1 j, toRE_reg f e h.2.2, hē⟩
      · exact vjpMom_reg e (.scl σ (f ∘ ms) ē) h.2.2 ⟨h.1, hē⟩ t ht
  | lip _ p e, ē, h, hē, t, ht => vjpMom_reg e (.bmul p (e.toRE f) ē) h.2.2.2.2
      ⟨h.2.1, h.2.2.1, h.2.2.2.1, toRE_reg f e h.2.2.2.2, hē⟩ t ht
  | vmul v e, ē, h, hē, t, ht => vjpMom_reg e (.vmul v ē) h.2 ⟨h.1, hē⟩ t ht

end FE

namespace RE

lemma reads_map {P : G → Prop} {Q : H → Prop} (f : G → H) (hf : ∀ b, P b → Q (f b)) :
    ∀ e : RE G Vec, e.Reads P → (e.map f).Reads Q
  | .row a, h => hf a h
  | .vpar _, _ => trivial
  | .cst _, _ => trivial
  | .sum es, h => fun i => reads_map f hf (es i) (h i)
  | .scl _ _ e, h => ⟨fun j => hf _ (h.1 j), reads_map f hf e h.2⟩
  | .lip _ e, h => reads_map f hf e h
  | .bmul _ e e', h => ⟨reads_map f hf e h.1, reads_map f hf e' h.2⟩
  | .vmul _ e, h => reads_map f hf e h

lemma reg_map {ker : NonSmooth.PExpr 1 → Prop} {bdd : Vec → Prop} (f : G → H) :
    ∀ e : RE G Vec, e.RegWith ker bdd → (e.map f).RegWith ker bdd
  | .row _, _ => trivial
  | .vpar _, _ => trivial
  | .cst _, _ => trivial
  | .sum es, h => fun i => reg_map f (es i) (h i)
  | .scl _ _ e, h => ⟨h.1, reg_map f e h.2⟩
  | .lip _ e, h => ⟨h.1, reg_map f e h.2⟩
  | .bmul _ e e', h => ⟨h.1, h.2.1, h.2.2.1, reg_map f e h.2.2.2.1, reg_map f e' h.2.2.2.2⟩
  | .vmul _ e, h => ⟨h.1, reg_map f e h.2⟩

end RE

namespace FIns

/-- Every tag read is in P. -/
def Reads (P : Tag → Prop) : FIns Tag Mat Vec → Prop
  | fwd _ e => e.Reads P
  | row e => e.Reads P
  | mom e e' => e.Reads P ∧ e'.Reads P

/-- Both expressions are regular. -/
def RegWith (ker : NonSmooth.PExpr 1 → Prop) (bdd : Vec → Prop) : FIns Tag Mat Vec → Prop
  | fwd _ e => e.RegWith ker bdd
  | row e => e.RegWith ker bdd
  | mom e e' => e.RegWith ker bdd ∧ e'.RegWith ker bdd

end FIns

namespace FNet

variable [Fintype Tag] [DecidableEq Tag] [DecidableEq Vec] (F : FNet Tag Mat Vec)

/-- Every instruction reads forward tags of strictly smaller rank only. -/
def WF : Prop := ∀ a, (F.ins a).Reads fun b => F.N.rk b < F.N.rk a

/-- The vector parameters with a constant init. -/
def Bdd (v : Vec) : Prop := (F.vinit v).isSome

/-- The regularity hypotheses of `Net.RegWith ker`, on the forward network and the loss partials. -/
structure RegWith (ker : NonSmooth.PExpr 1 → Prop) : Prop where
  β₂pos : 0 < F.β₂
  β₂lt : F.β₂ < 1
  meps : ∀ k, 0 < F.meps k
  veps : ∀ v, 0 < F.veps v
  ins : ∀ a, (F.ins a).RegWith ker F.Bdd
  dℓ : ∀ i, ∃ L p, PseudoLipschitz (F.dℓ i) L p

/-- Regular with step-free derivative kernels. -/
abbrev Reg : Prop := F.RegWith NonSmooth.PExpr.StepFree

variable {F} {ker : NonSmooth.PExpr 1 → Prop}

omit [DecidableEq Tag] [DecidableEq Vec] in
/-- Regularity does not involve the lrs. -/
lemma RegWith.scaleLr (h : F.RegWith ker) (η : ℝ) : (F.scaleLr η).RegWith ker :=
  ⟨h.β₂pos, h.β₂lt, h.meps, h.veps, h.ins, h.dℓ⟩

omit [DecidableEq Tag] [DecidableEq Vec] in
lemma rk_lt_R (a : Tag) : F.N.rk a < F.R := Nat.lt_succ_of_le (le_sup (f := F.N.rk) (mem_univ a))

omit [DecidableEq Tag] [DecidableEq Vec] in
lemma cots_reads {c : Tag} {P Q : Tag → Prop} (hP : ∀ b, P b → Q b) (h : (F.ins c).Reads P) :
    ∀ p ∈ F.cots c, p.1.Reads Q := by
  intro p hp
  unfold cots at hp
  rcases hi : F.ins c with ⟨k, e⟩ | e | ⟨e, e'⟩ <;> rw [hi] at h hp <;> simp only [FIns.Reads] at h
  · obtain rfl := List.mem_singleton.1 hp
    exact FE.reads_mono hP e h
  · obtain rfl := List.mem_singleton.1 hp
    exact FE.reads_mono hP e h
  · rcases List.mem_cons.1 hp with rfl | hp
    · exact FE.reads_mono hP e h.1
    · obtain rfl := List.mem_singleton.1 hp
      exact FE.reads_mono hP e' h.2

omit [DecidableEq Tag] [DecidableEq Vec] in
lemma cots_reg {c : Tag} (h : (F.ins c).RegWith ker F.Bdd) :
    ∀ p ∈ F.cots c, p.1.RegWith ker F.Bdd ∧ p.2.RegWith ker F.Bdd := by
  have hu : ∃ L p, PseudoLipschitz (fun u : Fin 1 → ℝ => u 0) L p := (plx_coord (m := 1) 0).pl
  intro p hp
  unfold cots at hp
  rcases hi : F.ins c with ⟨k, e⟩ | e | ⟨e, e'⟩ <;> rw [hi] at h hp <;> simp only [FIns.RegWith] at h
  · obtain rfl := List.mem_singleton.1 hp
    exact ⟨h, trivial⟩
  · obtain rfl := List.mem_singleton.1 hp
    exact ⟨h, trivial⟩
  · rcases List.mem_cons.1 hp with rfl | hp
    · exact ⟨h.1, hu, FE.toRE_reg _ e' h.2⟩
    · obtain rfl := List.mem_singleton.1 hp
      exact ⟨h.2, hu, FE.toRE_reg _ e h.1⟩

omit [DecidableEq Tag] [DecidableEq Vec] in
/-- The cotangents pushed by c read only the backward tags below rank n, once n is above c's transposed use. -/
lemma cots_cot {c : Tag} {n : ℕ} (hn : F.R + 3 * (F.R - F.N.rk c) + 1 < n) :
    ∀ p ∈ F.cots c, p.2.Reads fun b : BTag Tag => F.grk (.inl b) < n := by
  intro p hp
  unfold cots at hp
  rcases hi : F.ins c with ⟨k, e⟩ | e | ⟨e, e'⟩ <;> rw [hi] at hp
  · obtain rfl := List.mem_singleton.1 hp
    exact show F.R + 3 * (F.R - F.N.rk c) + 1 < n from hn
  · obtain rfl := List.mem_singleton.1 hp
    exact show F.R + 3 * (F.R - F.N.rk c) < n by omega
  · have h1 : ∀ e : FE Tag Vec, (RE.scl (fun u : Fin 1 → ℝ => u 0) (fun _ => BTag.ad c) (e.toRE BTag.fw)).Reads
        fun b : BTag Tag => F.grk (.inl b) < n := fun e =>
      ⟨fun _ => show F.R + 3 * (F.R - F.N.rk c) < n by omega,
        FE.toRE_reads_all _ (fun b => show F.N.rk b < n by have := rk_lt_R (F := F) b; omega) e⟩
    rcases List.mem_cons.1 hp with rfl | hp
    · exact h1 e'
    · obtain rfl := List.mem_singleton.1 hp
      exact h1 e

omit [DecidableEq Tag] [DecidableEq Vec] in
lemma mem_momTerms {c : Tag} {t : MomTerm (BTag Tag) Tag Vec} (h : t ∈ F.momTerms c) :
    ∃ p ∈ F.cots c, t ∈ p.1.vjpMom BTag.fw p.2 := by
  obtain ⟨l, hl, ht⟩ := List.mem_flatten.1 h
  obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hl
  exact ⟨p, hp, ht⟩

omit [DecidableEq Tag] [DecidableEq Vec] in
lemma momTerms_tag (hF : F.WF) {c : Tag} {t : MomTerm (BTag Tag) Tag Vec} (h : t ∈ F.momTerms c) :
    F.N.rk t.b < F.N.rk c := by
  obtain ⟨p, hp, ht⟩ := mem_momTerms h
  exact FE.vjpMom_tag p.1 p.2 (cots_reads (fun _ => id) (hF c) p hp) t ht

omit [DecidableEq Tag] [DecidableEq Vec] in
lemma momTerms_reads {c : Tag} {n : ℕ} (hn : F.R + 3 * (F.R - F.N.rk c) + 1 < n) {t : MomTerm (BTag Tag) Tag Vec}
    (h : t ∈ F.momTerms c) :
    t.l.Reads (fun b : BTag Tag => F.grk (.inl b) < n) ∧ t.r.Reads (fun b : BTag Tag => F.grk (.inl b) < n) := by
  obtain ⟨p, hp, ht⟩ := mem_momTerms h
  exact FE.vjpMom_reads (fun b => show F.N.rk b < n by have := rk_lt_R (F := F) b; omega) p.1 p.2
    (cots_cot hn p hp) t ht

omit [DecidableEq Tag] [DecidableEq Vec] in
lemma momTerms_reg (hF : F.RegWith ker) {c : Tag} {t : MomTerm (BTag Tag) Tag Vec} (h : t ∈ F.momTerms c) :
    (∃ L p, PseudoLipschitz t.c L p) ∧ t.l.RegWith ker F.Bdd ∧ t.r.RegWith ker F.Bdd := by
  obtain ⟨p, hp, ht⟩ := mem_momTerms h
  have := cots_reg (hF.ins c) p hp
  exact FE.vjpMom_reg p.1 p.2 this.1 this.2 t ht

omit [DecidableEq Vec] in
/-- The push of a cotangent of c to the row a reads only backward tags of rank below a's adjoint. -/
lemma push_reads (hF : F.WF) (a c : Tag) {p : FE Tag Vec × RE (BTag Tag) Vec} (hp : p ∈ F.cots c) :
    (p.1.vjpRow F.fw a (p.2.map Sum.inl)).Reads fun g => F.grk g < F.R + 3 * (F.R - F.N.rk a) := by
  have hc := rk_lt_R (F := F) c
  by_cases hca : F.N.rk c ≤ F.N.rk a
  · exact FE.vjpRow_reads_of_not _ _ _ (cots_reads (fun b hb h => by subst h; omega) (hF c) p hp)
  · exact FE.vjpRow_reads (fun b => show F.N.rk b < _ by have := rk_lt_R (F := F) b; omega) a p.1 _
      (RE.reads_map Sum.inl (fun b hb => hb) _ (cots_cot (n := F.R + 3 * (F.R - F.N.rk a)) (by omega) p hp))

omit [DecidableEq Vec] in
lemma adRow_reads (hF : F.WF) (a : Tag) : (F.adRow a).Reads fun g => F.grk g < F.R + 3 * (F.R - F.N.rk a) := by
  simp only [adRow, RE.Reads]
  intro c i
  exact push_reads hF a _ (List.get_mem _ _)

omit [DecidableEq Vec] in
lemma adMom_reads (hF : F.WF) (b : Tag) : (F.adMom b).Reads fun g => F.grk g < F.R + 3 * (F.R - F.N.rk b) := by
  have hR := rk_lt_R (F := F)
  simp only [adMom, RE.Reads]
  refine Fin.forall_fin_two.2 ⟨?_, ?_⟩
  · simp only [Matrix.cons_val_zero, RE.Reads, and_true]
    exact fun j => show F.N.rk _ < _ by have := hR (F.loss j); omega
  · simp only [Matrix.cons_val_one]
    intro c j
    dsimp only
    split_ifs with h
    · simp only [RE.Reads, and_true, Fin.forall_fin_succ', Fin.snoc_castSucc, Fin.snoc_last]
      have ht := momTerms_tag hF (List.get_mem (F.momTerms ((Fintype.equivFin Tag).symm c)) j)
      have := hR ((Fintype.equivFin Tag).symm c)
      refine ⟨fun i => show F.N.rk _ < _ by have := hR (((F.term _ j).ms) i); omega, ?_⟩
      show F.R + 3 * (F.R - F.N.rk _) + 2 < _
      have : F.N.rk b < F.N.rk ((Fintype.equivFin Tag).symm c) := h ▸ ht
      omega
    · trivial

variable [DecidableEq Mat]

theorem net_wf (hF : F.WF) : F.net.WF := by
  have hR := rk_lt_R (F := F)
  intro g
  rcases g with (a | a | a) | ⟨c, j⟩
  · have ha := hF a
    show (F.gins (.inl (.fw a))).Reads fun g => F.grk g < F.N.rk a
    rcases hi : F.ins a with ⟨k, e⟩ | e | ⟨e, e'⟩ <;> rw [hi] at ha <;>
      simp only [gins, hi, Ins.Reads, FIns.Reads] at ha ⊢
    · exact FE.toRE_reads F.fw (fun b hb => hb) e ha
    · exact FE.toRE_reads F.fw (fun b hb => hb) e ha
    · exact ⟨FE.toRE_reads F.fw (fun b hb => hb) e ha.1, FE.toRE_reads F.fw (fun b hb => hb) e' ha.2⟩
  · show (F.gins (.inl (.ad a))).Reads fun g => F.grk g < F.R + 3 * (F.R - F.N.rk a)
    rcases hi : F.ins a with ⟨k, e⟩ | e | ⟨e, e'⟩ <;> simp only [gins, hi, Ins.Reads]
    · exact adRow_reads hF a
    · exact adRow_reads hF a
    · exact ⟨trivial, adMom_reads hF a⟩
  · show (F.gins (.inl (.tu a))).Reads fun g => F.grk g < F.R + 3 * (F.R - F.N.rk a) + 1
    rcases hi : F.ins a with ⟨k, e⟩ | e | ⟨e, e'⟩ <;> simp only [gins, hi, Ins.Reads, RE.Reads]
    · show F.R + 3 * (F.R - F.N.rk a) < _
      omega
  · show (F.gins (.inr ⟨c, j⟩)).Reads fun g => F.grk g < F.R + 3 * (F.R - F.N.rk c) + 2
    have := momTerms_reads (n := F.R + 3 * (F.R - F.N.rk c) + 2) (by omega) (List.get_mem (F.momTerms c) j)
    exact ⟨RE.reads_map Sum.inl (fun b hb => hb) _ this.1, RE.reads_map Sum.inl (fun b hb => hb) _ this.2⟩

/-- The product of a pseudo-Lipschitz function of the first k coordinates with the last coordinate. -/
lemma pl_mulLast {k : ℕ} {c : (Fin k → ℝ) → ℝ} (h : ∃ L p, PseudoLipschitz c L p) :
    ∃ L p, PseudoLipschitz (fun u : Fin (k + 1) → ℝ => c (fun i => u i.castSucc) * u (Fin.last k)) L p := by
  obtain ⟨L, p, hc⟩ := h
  have h : Plx fun u : Fin (k + 1) → ℝ => c fun i => u i.castSucc :=
    LocPL.comp_pl hc (F := fun j (_ : ℝ) (u : Fin (k + 1) → ℝ) => u j.castSucc) fun j => plx_coord j.castSucc
  exact (h.mul (plx_coord (Fin.last k))).pl

omit [DecidableEq Vec] [DecidableEq Mat] in
lemma pl_loss (hF : F.RegWith ker) (b : Tag) :
    ∃ L p, PseudoLipschitz (fun u : Fin F.K → ℝ => ∑ i, if F.loss i = b then F.dℓ i u else 0) L p := by
  have h : Plx fun u : Fin F.K → ℝ => ∑ i, if F.loss i = b then F.dℓ i u else 0 :=
    LocPL.finset_sum univ
      (F := fun i (_ : ℝ) (u : Fin F.K → ℝ) => if F.loss i = b then F.dℓ i u else 0) fun i _ => by
      obtain ⟨L, p, h⟩ := hF.dℓ i
      exact LocPL.ite_const _ (LocPL.of_pl h)
  exact h.pl

omit [DecidableEq Mat] [DecidableEq Vec] in
lemma adRow_reg (hF : F.RegWith ker) (a : Tag) : (F.adRow a).RegWith ker F.Bdd := by
  simp only [adRow, RE.RegWith]
  intro c i
  have h := cots_reg (hF.ins _) _ (List.get_mem (F.cots ((Fintype.equivFin Tag).symm c)) i)
  exact FE.vjpRow_reg a _ _ h.1 (RE.reg_map _ _ h.2)

omit [DecidableEq Mat] [DecidableEq Vec] in
lemma adMom_reg (hF : F.RegWith ker) (b : Tag) : (F.adMom b).RegWith ker F.Bdd := by
  simp only [adMom, RE.RegWith]
  refine Fin.forall_fin_two.2 ⟨?_, ?_⟩
  · simpa only [Matrix.cons_val_zero, RE.RegWith, and_true] using pl_loss hF b
  · simp only [Matrix.cons_val_one]
    intro c j
    dsimp only
    split_ifs
    · exact ⟨pl_mulLast (momTerms_reg hF (List.get_mem (F.momTerms ((Fintype.equivFin Tag).symm c)) j)).1, trivial⟩
    · trivial

omit [DecidableEq Mat] [DecidableEq Tag] in
lemma vpairs_reg (hF : F.RegWith ker) (v : Vec) : ∀ q ∈ F.vpairs v, q.1.RegWith ker F.Bdd ∧ q.2.RegWith ker F.Bdd := by
  intro q hq
  obtain ⟨l₁, hl₁, hq⟩ := List.mem_flatten.1 hq
  obtain ⟨c, -, rfl⟩ := List.mem_map.1 hl₁
  obtain ⟨l₂, hl₂, hq⟩ := List.mem_flatten.1 hq
  obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hl₂
  have h := cots_reg (hF.ins _) p hp
  exact FE.vjpVec_reg v p.1 _ h.1 (RE.reg_map _ _ h.2) q hq

theorem net_reg (hF : F.RegWith ker) : F.net.RegWith ker where
  β₂pos := hF.β₂pos
  β₂lt := hF.β₂lt
  meps := hF.meps
  veps := hF.veps
  ins g := by
    rcases g with (a | a | a) | ⟨c, j⟩
    · have ha := hF.ins a
      show (F.gins (.inl (.fw a))).RegWith ker F.Bdd
      rcases hi : F.ins a with ⟨k, e⟩ | e | ⟨e, e'⟩ <;> rw [hi] at ha <;>
        simp only [gins, hi, Ins.RegWith, FIns.RegWith] at ha ⊢
      · exact FE.toRE_reg F.fw e ha
      · exact FE.toRE_reg F.fw e ha
      · exact ⟨FE.toRE_reg F.fw e ha.1, FE.toRE_reg F.fw e' ha.2⟩
    · show (F.gins (.inl (.ad a))).RegWith ker F.Bdd
      rcases hi : F.ins a with ⟨k, e⟩ | e | ⟨e, e'⟩ <;> simp only [gins, hi, Ins.RegWith]
      · exact adRow_reg hF a
      · exact adRow_reg hF a
      · exact ⟨trivial, adMom_reg hF a⟩
    · show (F.gins (.inl (.tu a))).RegWith ker F.Bdd
      rcases hi : F.ins a with ⟨k, e⟩ | e | ⟨e, e'⟩ <;> simp only [gins, hi, Ins.RegWith, RE.RegWith]
    · show (F.gins (.inr ⟨c, j⟩)).RegWith ker F.Bdd
      have h := momTerms_reg hF (List.get_mem (F.momTerms c) j)
      exact ⟨RE.reg_map _ _ h.2.1, RE.reg_map _ _ h.2.2⟩
  mgrad k p := by
    have h := hF.ins ((Fintype.equivFin Tag).symm p)
    change RE.RegWith ker F.Bdd ((F.gmgrad k).l p) ∧ RE.RegWith ker F.Bdd ((F.gmgrad k).r p)
    simp only [gmgrad]
    rcases hi : F.ins ((Fintype.equivFin Tag).symm p) with ⟨k', e⟩ | e | ⟨e, e'⟩ <;> rw [hi] at h <;> simp only
    · exact ⟨by split_ifs <;> trivial, FE.toRE_reg F.fw e h⟩
    all_goals exact ⟨trivial, trivial⟩
  vgrad v p := vpairs_reg hF v _ (List.get_mem _ _)

end FNet

end TensorEngine.Programs.AdamNet
