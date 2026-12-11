/- Values of the generated network of a forward network, as sums over the instruction tags (`FNet.reW_ad`, `momW_ad`,
   `mOuterW_eq`, `vOuterW_eq`), and the pushes of an expression that does not read the target are zero. An instance
   evaluates its adjoints by summing over its own tag type and dropping the non-consumers with the zero lemmas. -/
import TensorEngine.Proofs.AdamNet.FwdGrad

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

variable {Tag Mat Vec G : Type}

namespace FE

/-- The vector parameter v is not read. -/
def NoVpar (v : Vec) : FE Tag Vec → Prop
  | row _ => True
  | vpar v' => v' ≠ v
  | cst _ => True
  | sum es => ∀ i, NoVpar v (es i)
  | scl _ _ _ e => NoVpar v e
  | lip _ _ e => NoVpar v e
  | vmul v' e => v' ≠ v ∧ NoVpar v e

/-- No moment map occurs. -/
def NoScl : FE Tag Vec → Prop
  | row _ => True
  | vpar _ => True
  | cst _ => True
  | sum es => ∀ i, (es i).NoScl
  | scl .. => False
  | lip _ _ e => e.NoScl
  | vmul _ e => e.NoScl

variable [DecidableEq Tag] [DecidableEq Vec] {f : Tag → G}

omit [DecidableEq Vec] in
/-- An expression that does not read the row a pushes the value 0 to it. -/
lemma vjpRow_eval_of_not {a : Tag} (u m : G → ℝ) (w : Vec → ℝ) :
    ∀ (e : FE Tag Vec) (ē : RE G Vec), e.Reads (· ≠ a) → (e.vjpRow f a ē).eval u m w = 0
  | row b, ē, h => by simp [vjpRow, eq_false (show b ≠ a from h), RE.eval]
  | vpar _, _, _ => rfl
  | cst _, _, _ => rfl
  | sum es, ē, h => by simp [vjpRow, RE.eval, vjpRow_eval_of_not u m w (es _) ē (h _)]
  | scl σ _ ms e, ē, h => vjpRow_eval_of_not u m w e (.scl σ (f ∘ ms) ē) h.2
  | lip _ g' e, ē, h => vjpRow_eval_of_not u m w e (.bmul g' (e.toRE f) ē) h
  | vmul v e, ē, h => vjpRow_eval_of_not u m w e (.vmul v ē) h

omit [DecidableEq Tag] in
/-- An expression that does not read the vector parameter v pushes nothing to it. -/
lemma vjpVec_of_not {v : Vec} : ∀ (e : FE Tag Vec) (ē : RE G Vec), NoVpar v e → e.vjpVec f v ē = []
  | row _, _, _ => rfl
  | vpar v', _, h => by simp [vjpVec, show v' ≠ v from h]
  | cst _, _, _ => rfl
  | sum es, ē, h => by simp [vjpVec, vjpVec_of_not (es _) ē (h _)]
  | scl σ _ ms e, ē, h => vjpVec_of_not e (.scl σ (f ∘ ms) ē) h
  | lip _ g' e, ē, h => vjpVec_of_not e (.bmul g' (e.toRE f) ē) h
  | vmul v' e, ē, h => by simp [vjpVec, h.1, vjpVec_of_not e (.vmul v' ē) h.2]

omit [DecidableEq Tag] [DecidableEq Vec] in
/-- An expression without moment maps pushes nothing to the moments. -/
lemma vjpMom_of_not : ∀ (e : FE Tag Vec) (ē : RE G Vec), e.NoScl → e.vjpMom f ē = []
  | row _, _, _ => rfl
  | vpar _, _, _ => rfl
  | cst _, _, _ => rfl
  | sum es, ē, h => by simp [vjpMom, vjpMom_of_not (es _) ē (h _)]
  | scl .., _, h => h.elim
  | lip _ g' e, ē, h => vjpMom_of_not e (.bmul g' (e.toRE f) ē) h
  | vmul v e, ē, h => vjpMom_of_not e (.vmul v ē) h

end FE

lemma Net.reW_lip {T : Type} [Fintype T] (N : Net T Mat Vec) {n : ℕ} (W : Mat → Fin n → Fin n → ℝ)
    (w : Vec → Fin n → ℝ) (g : ℝ → ℝ) (e : RE T Vec) (i : Fin n) : N.reW W w (.lip g e) i = g (N.reW W w e i) := rfl

namespace FNet

variable [Fintype Tag] [DecidableEq Tag] [DecidableEq Vec] [DecidableEq Mat] [Fintype Vec] [Fintype Mat]
  {F : FNet Tag Mat Vec} {n : ℕ} (W : Mat → Fin n → Fin n → ℝ) (w : Vec → Fin n → ℝ)

omit [Fintype Vec] [Fintype Mat] in
/-- The adjoint row of a non-moment instruction: the pushes of every instruction's cotangents to it. -/
lemma reW_ad (hwf : F.WF) {a : Tag} (h : ∀ e e', F.ins a ≠ .mom e e') (i : Fin n) :
    F.net.reW W w (.row (.inl (.ad a))) i =
      ∑ c, ((F.cots c).map fun p => F.net.reW W w (p.1.vjpRow F.fw a (p.2.map Sum.inl)) i).sum := by
  have h0 := val_adRow (L := (⟨W, 0, w, 0⟩ : Line Mat Vec n)) (F := F) a i 0
  simp only [val_zero] at h0
  rcases h' : F.ins a with ⟨k, e⟩ | e | ⟨e, e'⟩
  · rw [Net.reW_row_row _ _ (net_wf hwf) (ins_ad_fwd h')]
    exact h0
  · rw [Net.reW_row_row _ _ (net_wf hwf) (ins_ad_row h')]
    exact h0
  · exact absurd h' (h e e')

omit [Fintype Vec] [Fintype Mat] in
/-- The transposed use of a forward use applies Wᵀ/√n to its adjoint. -/
lemma reW_tu (hwf : F.WF) {a : Tag} {k : Mat} {e : FE Tag Vec} (h : F.ins a = .fwd k e) :
    F.net.reW W w (.row (.inl (.tu a))) =
      Ops.linearT (1 / Real.sqrt n) (W k) (F.net.reW W w (.row (.inl (.ad a)))) :=
  Net.reW_row_bwd _ _ (net_wf hwf) (ins_tu_fwd h)

omit [Fintype Vec] [Fintype Mat] in
/-- The adjoint of a moment: its loss partial plus the coefficients of its terms times their pair moments. -/
lemma momW_ad (hwf : F.WF) (hn : 0 < n) {b : Tag} {e e' : FE Tag Vec} (h : F.ins b = .mom e e') :
    F.net.momW W w (.inl (.ad b)) =
      (∑ q, if F.loss q = b then F.dℓ q (fun r => F.net.momW W w (F.fw (F.loss r))) else 0) +
        ∑ c, ∑ j : Fin (F.nmt c), if (F.term c j).b = b then
          (F.term c j).c (fun r => F.net.momW W w (F.fw ((F.term c j).ms r))) *
            F.net.momW W w (.inr ⟨c, j⟩) else 0 := by
  have h0 := yV_mom (L := (⟨W, 0, w, 0⟩ : Line Mat Vec n)) hwf hn h
  simp only [yV, adMomV, mval_zero] at h0
  exact h0

omit [Fintype Vec] [Fintype Mat] in
/-- The pair moment of a moment term: ⟨l, r⟩_n. -/
lemma momW_pm (hwf : F.WF) (c : Tag) (j : Fin (F.nmt c)) :
    F.net.momW W w (.inr ⟨c, j⟩) = (∑ i, F.net.reW W w (F.term c j).l i * F.net.reW W w (F.term c j).r i) / n :=
  Net.momW_mom _ _ (net_wf hwf) (rfl : F.net.ins (.inr ⟨c, j⟩) = .mom (F.term c j).l (F.term c j).r)

omit [Fintype Vec] [Fintype Mat] in
/-- n√n times matrix k's gradient: the sum over its forward uses c of ad_c ⊗ input_c. -/
lemma mOuterW_eq (k : Mat) (i j : Fin n) :
    F.net.mOuterW W w k i j = ∑ c, match F.ins c with
      | .fwd k' e => if k' = k then F.net.reW W w (.row (.inl (.ad c))) i * F.net.reW W w (e.toRE F.fw) j else 0
      | _ => 0 := by
  refine (mOuter_eq (L := (⟨W, 0, w, 0⟩ : Line Mat Vec n)) k i j).trans (Finset.sum_congr rfl fun c _ => ?_)
  rcases h : F.ins c with ⟨k', e⟩ | e | ⟨e, e'⟩ <;> simp [mterm, h, adV, val_zero]

omit [Fintype Vec] [Fintype Mat] in
/-- n times vector parameter v's gradient: the pairs pushed to v by every instruction's cotangents. -/
lemma vOuterW_eq (v : Vec) (i : Fin n) :
    F.net.vOuterW W w v i = ∑ c, ((F.cots c).map fun p => ((p.1.vjpVec F.fw v (p.2.map Sum.inl)).map
      fun q => F.net.reW W w q.1 i * F.net.reW W w q.2 i).sum).sum :=
  (vOuter_eq (L := (⟨W, 0, w, 0⟩ : Line Mat Vec n)) v i).trans (by simp only [Yc, val_zero])

omit [Fintype Vec] [Fintype Mat] in
/-- The adjoint of a moment: its loss partial plus the coefficients of its terms times their pair moments. -/
lemma momW_ad_list (hwf : F.WF) (hn : 0 < n) {b : Tag} {e e' : FE Tag Vec} (h : F.ins b = .mom e e') :
    F.net.momW W w (.inl (.ad b)) =
      (∑ q, if F.loss q = b then F.dℓ q (fun r => F.net.momW W w (F.fw (F.loss r))) else 0) +
        ∑ c, ((F.momTerms c).map fun t => if t.b = b then
          t.c (fun r => F.net.momW W w (F.fw (t.ms r))) *
            ((∑ i, F.net.reW W w (t.l.map Sum.inl) i * F.net.reW W w (t.r.map Sum.inl) i) / n) else 0).sum := by
  rw [momW_ad W w hwf hn h]
  congr 1
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [← Fin.sum_univ_fun_getElem (F.momTerms c)]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [momW_pm W w hwf]
  rfl

end FNet

end TensorEngine.Programs.AdamNet
