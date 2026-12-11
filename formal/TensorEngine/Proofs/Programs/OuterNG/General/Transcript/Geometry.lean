import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.History

open MeasureTheory
open scoped Matrix

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d n K : ℕ}

def blockInputs (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (x₀ : Inputs V n)
    (S : Rows n K) (w : Fin M) (t : Bool) : Matrix (Fin n) (Fin K) ℝ :=
  fun i k =>
    match P.step k with
    | .matMul u s _ => if u = w ∧ s = t then inputColumn P c x₀ S k i else 0
    | _ => 0

def spanProjection (A : Matrix (Fin n) (Fin K) ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  projection ⟨fun k _ i => if h : k < K then A i ⟨k, h⟩ else 0, fun k => measurable_const⟩
    () K 0

/-- Orthogonal projection onto a given family of columns, also for singular families. -/
lemma spanProjection_spec (A : Matrix (Fin n) (Fin K) ℝ) :
    let P := spanProjection A
    P.transpose = P ∧ P*P = P ∧ ∀ v : Fin n → ℝ, P.mulVec v = 0 ↔
      ∀ j : Fin K, dotProduct (fun i => A i j) v = 0 := by
  have h := projection_spec
    (⟨fun k (_ : Unit × (Fin k → ℝ)) i => if hk : k < K then A i ⟨k,hk⟩ else 0,
     fun k => measurable_const⟩ : Queries (Fin n) Unit)
    () K 0
  refine ⟨h.1,h.2.1,fun v => (h.2.2 v).trans ?_⟩
  constructor
  · intro hv j
    simpa only [dif_pos j.isLt] using hv j
  · intro hv j
    simpa only [dif_pos j.isLt] using hv j

private lemma fixed_input_column (A : Matrix (Fin n) (Fin K) ℝ) (j : Fin K) :
    (spanProjection A).mulVec (fun i => A i j) = fun i => A i j := by
  let P := spanProjection A
  let v := fun i => A i j
  let d := v - P.mulVec v
  have h := spanProjection_spec A
  have hs : P.transpose = P := h.1
  have hp : P*P = P := h.2.1
  have hPd : P.mulVec d = 0 := by simp [d,Matrix.mulVec_sub,hp]
  have hdv : dotProduct v d = 0 := (h.2.2 d).1 hPd j
  have hdd : dotProduct d d = 0 := by
    rw [dotProduct_comm d d, show d = v - P.mulVec v from rfl,sub_dotProduct,
      ← dot_comm_mulVec hs,hPd,hdv,dotProduct_zero,sub_self]
  exact (sub_eq_zero.1 (dotProduct_self_eq_zero.1 hdd)).symm

private lemma complement_input (A : Matrix (Fin n) (Fin K) ℝ) :
    (1 - spanProjection A)*A = 0 := by
  ext i j
  change ((1 - spanProjection A).mulVec (fun i => A i j)) i = _
  rw [Matrix.sub_mulVec, Matrix.one_mulVec, fixed_input_column, sub_self]
  rfl

private lemma q_left_acts_ident {B : Matrix (Fin n) (Fin K) ℝ} {H : Matrix (Fin n) (Fin n) ℝ}
    (h : H.transpose*B = 0) : (1 - spanProjection B)*H = H := by
  ext i j
  have hV : (spanProjection B).mulVec (fun k => H k j) = 0 :=
    ((spanProjection_spec B).2.2 _).2 fun l => by
      rw [dotProduct_comm]
      exact congrArg (fun g : Matrix (Fin n) (Fin K) ℝ => g j l) h
  change ((1 - spanProjection B).mulVec (fun k => H k j)) i = _
  rw [Matrix.sub_mulVec,Matrix.one_mulVec,hV,sub_zero]

private lemma q_right_acts_ident {B : Matrix (Fin n) (Fin K) ℝ} {H : Matrix (Fin n) (Fin n) ℝ}
    (h : H*B = 0) : H*(1 - spanProjection B) = H := by
  have hs : (1 - spanProjection B).transpose = 1 - spanProjection B := by simp [(spanProjection_spec B).1]
  apply Matrix.transpose_injective
  rw [Matrix.transpose_mul,hs]
  exact q_left_acts_ident (by simpa using h)

private lemma query_replay (P : PrimitiveProgram M V d) (c : Fin d → ℝ)
    (x : Inputs V n) (S : Rows n K) (r : Fin (K*n)) :
    let k := (finProdFinEquiv.symm r).1
    let T : Rows n K := historyRows (flattenHistory S ∘ Fin.castLE r.isLt.le)
    wFreeRows P K c x T k = wFreeRows P K c x S k := by
  let p := finProdFinEquiv.symm r
  have hp : p.2.val + n * p.1.val = r.val := congrArg Fin.val (finProdFinEquiv.apply_symm_apply r)
  refine replay_prefix _ _ _ _ _ _ fun i l hl => ?_
  have hl' : (finProdFinEquiv (l,i)).val < r.val := by
    change i.val + n * l.val < r.val
    have hm := Nat.mul_le_mul_left n (show l.val+1 ≤ p.1.val from hl)
    rw [Nat.mul_succ] at hm
    omega
  rw [historyRows,dif_pos hl']
  change S (finProdFinEquiv.symm (finProdFinEquiv (l,i))).2 (finProdFinEquiv.symm (finProdFinEquiv (l,i))).1 = _
  rw [Equiv.symm_apply_apply]

private lemma query_value_full (P : PrimitiveProgram M V d) (c : Fin d → ℝ)
    (x : Inputs V n) (S : Rows n K) (r : Fin (K*n)) (H : Entries M n) :
    let p := finProdFinEquiv.symm r
    let v := inputColumn P c x S p.1
    dotProduct ((programQueries P K n c).coeff r (x, flattenHistory S ∘ Fin.castLE r.isLt.le)) H =
      match P.step p.1 with
      | .matMul w true _ => Ops.linearT (1 / Real.sqrt n) (blk H w) v p.2
      | .matMul w false _ => Ops.linear (1 / Real.sqrt n) (blk H w) v p.2
      | _ => 0 := by
  let p := finProdFinEquiv.symm r
  let T : Rows n K := historyRows (flattenHistory S ∘ Fin.castLE r.isLt.le)
  have he := query_replay P c x S r
  have hEq : inputColumn P c x T p.1 = inputColumn P c x S p.1 := by
    unfold inputColumn
    rw [he]
  simp only [programQueries,programCoeff,dif_pos r.isLt]
  change dotProduct (match P.step p.1 with
    | .matMul w true _ => fun e => if e.1 = w ∧ e.2.2 = p.2 then
        inputColumn P c x T p.1 e.2.1 / Real.sqrt n else 0
    | .matMul w false _ => fun e => if e.1 = w ∧ e.2.1 = p.2 then
        inputColumn P c x T p.1 e.2.2 / Real.sqrt n else 0
    | _ => 0) H = _
  rw [hEq]
  cases hs : P.step p.1 with
  | register => simp [hs]
  | input v => simp [hs]
  | matMul w t b =>
    cases t
    · simpa only [hs,Bool.false_eq_true,↓reduceIte] using
        dot_query (inputColumn P c x S p.1) H w p.2 false
    · simpa only [hs,Bool.true_eq,↓reduceIte] using
        dot_query (inputColumn P c x S p.1) H w p.2 true

private def blockMat (H : Entries M n) (w : Fin M) : Matrix (Fin n) (Fin n) ℝ :=
  blk H w

private lemma query_kernel_blocks (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (x : Inputs V n)
    (S : Rows n K) (H : Entries M n) :
    (observedProjection P c x S).mulVec H = 0 ↔ ∀ w,
      blockMat H w * blockInputs P c x S w false = 0 ∧
      (blockMat H w).transpose * blockInputs P c x S w true = 0 := by
  rw [show (observedProjection P c x S).mulVec H = 0 ↔ _ from
    (projection_spec (programQueries P K n c) x (K*n) (flattenHistory S)).2.2 H]
  constructor
  · intro h w
    constructor <;> ext i k
    · have hs := h (finProdFinEquiv (k,i))
      rw [query_value_full] at hs
      rw [finProdFinEquiv.symm_apply_apply] at hs
      rw [Matrix.mul_apply, Matrix.zero_apply]
      cases hl : P.step k with
      | register => simp [blockInputs,hl]
      | input l => simp [blockInputs,hl]
      | matMul v t b =>
        by_cases hv : v = w ∧ t = false
        · rcases hv with ⟨rfl,rfl⟩
          simp only [hl,Ops.linear,Ops.dot,Ops.sumFin_eq_sum] at hs
          have h0 := (mul_eq_zero.1 hs).resolve_right (by
            have hn : (0 : ℝ) < n := by exact_mod_cast (Nat.zero_lt_of_lt i.isLt)
            positivity)
          simpa only [blockInputs,hl,eq_self,and_self,if_true,blockMat] using h0
        · simp [blockInputs,hl,hv]
    · have hs := h (finProdFinEquiv (k,i))
      rw [query_value_full] at hs
      rw [finProdFinEquiv.symm_apply_apply] at hs
      rw [Matrix.mul_apply, Matrix.zero_apply]
      cases hl : P.step k with
      | register => simp [blockInputs,hl]
      | input l => simp [blockInputs,hl]
      | matMul v t b =>
        by_cases hv : v = w ∧ t = true
        · rcases hv with ⟨rfl,rfl⟩
          simp only [hl,Ops.linearT,Ops.dot,Ops.sumFin_eq_sum] at hs
          have h0 := (mul_eq_zero.1 hs).resolve_right (by
            have hn : (0 : ℝ) < n := by exact_mod_cast (Nat.zero_lt_of_lt i.isLt)
            positivity)
          change (∑ j, blk H v j i * blockInputs P c x S v true j k) = _
          simpa only [blockInputs,hl,eq_self,and_self,if_true,mul_comm] using h0
        · simp [blockInputs,hl,hv]
  · intro h r
    rw [query_value_full]
    let p := finProdFinEquiv.symm r
    change (match P.step p.1 with
      | .matMul w true _ => Ops.linearT (1 / Real.sqrt n) (blk H w) (inputColumn P c x S p.1) p.2
      | .matMul w false _ => Ops.linear (1 / Real.sqrt n) (blk H w) (inputColumn P c x S p.1) p.2
      | _ => 0) = 0
    cases hl : P.step p.1 with
    | register => simp [hl]
    | input l => simp [hl]
    | matMul w t b =>
      cases t
      · have h0 := congrArg (fun A : Matrix (Fin n) (Fin K) ℝ => A p.2 p.1) (h w).1
        change (blockMat H w * blockInputs P c x S w false) p.2 p.1 = 0 at h0
        rw [Matrix.mul_apply] at h0
        simp only [blockInputs,hl,eq_self,and_self,if_true,blockMat] at h0
        simp only [hl,Ops.linear,Ops.dot,Ops.sumFin_eq_sum,h0,zero_mul]
      · have h0 := congrArg (fun A : Matrix (Fin n) (Fin K) ℝ => A p.2 p.1) (h w).2
        change (∑ j, blk H w j p.2 * blockInputs P c x S w true j p.1) = 0 at h0
        simp only [blockInputs,hl,eq_self,and_self,if_true,mul_comm] at h0
        simp only [hl,Ops.linearT,Ops.dot,Ops.sumFin_eq_sum]
        exact mul_eq_zero_of_left (by simpa only [mul_comm] using h0) _


private def blockProjector (P : PrimitiveProgram M V d) (c : Fin d → ℝ)
    (x : Inputs V n) (S : Rows n K) : Matrix (Idx M n) (Idx M n) ℝ :=
  fun e f => if e.1 = f.1 then
    (1 - spanProjection (blockInputs P c x S e.1 true)) e.2.1 f.2.1 *
      (1 - spanProjection (blockInputs P c x S e.1 false)) f.2.2 e.2.2 else 0

private lemma blockProjector_symm (P : PrimitiveProgram M V d) (c : Fin d → ℝ)
    (x : Inputs V n) (S : Rows n K) :
    (blockProjector P c x S).transpose = blockProjector P c x S := by
  ext e f
  rcases e with ⟨w,i,j⟩
  rcases f with ⟨v,k,l⟩
  by_cases he : w = v
  · subst v
    have ht (t : Bool) : (1 - spanProjection (blockInputs P c x S w t)).transpose =
        1 - spanProjection (blockInputs P c x S w t) := by simp [(spanProjection_spec _).1]
    change _ = _
    simp only [Matrix.transpose_apply, blockProjector,if_pos rfl]
    rw [← congrArg (fun A : Matrix (Fin n) (Fin n) ℝ => A i k) (ht true),
      ← congrArg (fun A : Matrix (Fin n) (Fin n) ℝ => A l j) (ht false)]
    rfl
  · simp [blockProjector,Matrix.transpose_apply,he,Ne.symm he]

private lemma blockProjector_apply (P : PrimitiveProgram M V d) (c : Fin d → ℝ)
    (x : Inputs V n) (S : Rows n K) (H : Entries M n) (w : Fin M) :
    blockMat ((blockProjector P c x S).mulVec H) w =
      (1 - spanProjection (blockInputs P c x S w true)) * blockMat H w *
        (1 - spanProjection (blockInputs P c x S w false)) := by
  ext i j
  simp_rw [Matrix.mul_apply, Finset.sum_mul]
  simp only [blockMat,blk,Matrix.mulVec,dotProduct,Fintype.sum_prod_type,blockProjector,
    ite_mul,zero_mul,Finset.sum_ite_irrel,Finset.sum_const_zero,Finset.sum_ite_eq',Finset.sum_ite_eq,
    Finset.mem_univ,if_true]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun k _ => ?_
  ring

private lemma blockProjector_eq_residual (P : PrimitiveProgram M V d) (c : Fin d → ℝ)
    (x : Inputs V n) (S : Rows n K) :
    blockProjector P c x S = 1 - observedProjection P c x S := by
  let T := observedProjection P c x S
  let R := blockProjector P c x S
  have hT := projection_spec (programQueries P K n c) x (K*n) (flattenHistory S)
  have hs : T.transpose = T := hT.1
  have hi : T*T=T := hT.2.1
  have hTR : T * R = 0 := by
    apply Matrix.mulVec_injective
    funext H
    rw [← Matrix.mulVec_mulVec, Matrix.zero_mulVec]
    change (observedProjection P c x S).mulVec (R.mulVec H) = 0
    rw [query_kernel_blocks]
    intro w
    change (blockMat ((blockProjector P c x S).mulVec H) w * blockInputs P c x S w false = 0) ∧ _
    rw [blockProjector_apply]
    constructor
    · rw [Matrix.mul_assoc,Matrix.mul_assoc,complement_input,Matrix.mul_zero,Matrix.mul_zero]
    · have hU : (1-spanProjection (blockInputs P c x S w true)).transpose =
          1-spanProjection (blockInputs P c x S w true) := by simp [(spanProjection_spec _).1]
      rw [Matrix.transpose_mul,Matrix.transpose_mul,hU,Matrix.mul_assoc,Matrix.mul_assoc,
        complement_input,Matrix.mul_zero,Matrix.mul_zero]
  have hRT : R*T = 0 := by
    have he := congrArg Matrix.transpose hTR
    rwa [Matrix.transpose_mul,hs,show R.transpose = R from blockProjector_symm P c x S,Matrix.transpose_zero] at he
  have hRQ : R * (1-T) = 1-T := by
    apply Matrix.mulVec_injective
    funext H
    rw [← Matrix.mulVec_mulVec]
    let L := (1-T).mulVec H
    have hTL : T.mulVec L = 0 := by
      dsimp only [L]
      rw [Matrix.sub_mulVec,Matrix.one_mulVec,Matrix.mulVec_sub,Matrix.mulVec_mulVec,hi,sub_self]
    have hL := (query_kernel_blocks P c x S L).1 hTL
    funext e
    rcases e with ⟨w,i,j⟩
    change blockMat (R.mulVec L) w i j = blockMat L w i j
    rw [show R = blockProjector P c x S from rfl,blockProjector_apply,Matrix.mul_assoc,
      q_right_acts_ident (hL w).1,q_left_acts_ident (hL w).2]
  simpa only [Matrix.mul_sub,Matrix.mul_one,hRT,sub_zero] using hRQ

/-- The Frobenius residual projection is the two commuting orthogonal projections on each matrix block. -/
lemma residual_two_sided (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (x : PrimitiveDraw M V n)
    (K : ℕ) (H : Entries M n) (w : Fin M) :
    let S := matMulOutputs P K c x
    let QX := 1 - spanProjection (blockInputs P c x.1 S w false)
    let QU := 1 - spanProjection (blockInputs P c x.1 S w true)
    let R : Matrix (Fin n) (Fin n) ℝ := QU * Matrix.of (blk H w) * QX
    ∀ i j, blk ((1 - observedProjection P c x.1 S).mulVec H) w i j = R i j := by
  intro S QX QU R i j
  have hR := blockProjector_eq_residual P c x.1 S
  change blockMat ((1 - observedProjection P c x.1 S).mulVec H) w i j = R i j
  rw [← hR, blockProjector_apply]
  rfl

private lemma projection_diagonal {I : Type*} [Fintype I] [DecidableEq I]
    (P : Matrix I I ℝ) (hs : P.transpose = P) (hi : P*P=P) (i : I) :
    let u := P.mulVec (Pi.single i 1)
    dotProduct u u = P i i := by
  change dotProduct (P.mulVec (Pi.single i 1)) (P.mulVec (Pi.single i 1)) = _
  rw [← dot_comm_mulVec hs,Matrix.mulVec_mulVec,hi,single_dotProduct,one_mul,Matrix.mulVec_single_one]
  rfl

lemma leverage_le_diagonals (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (x : PrimitiveDraw M V n)
    (K : ℕ) (e : Idx M n) :
    let S := matMulOutputs P K c x
    leverage P c x.1 S e ≤
      spanProjection (blockInputs P c x.1 S e.1 true) e.2.1 e.2.1 +
      spanProjection (blockInputs P c x.1 S e.1 false) e.2.2 e.2.2 := by
  intro S
  let L := observedProjection P c x.1 S
  have hL := projection_spec (programQueries P K n c) x.1 (K*n) (flattenHistory S)
  have hdiag : leverage P c x.1 S e = L e e := projection_diagonal L hL.1 hL.2.1 e
  let U := spanProjection (blockInputs P c x.1 S e.1 true)
  let X := spanProjection (blockInputs P c x.1 S e.1 false)
  have hU := spanProjection_spec (blockInputs P c x.1 S e.1 true)
  have hX := spanProjection_spec (blockInputs P c x.1 S e.1 false)
  have hu : 0 ≤ U e.2.1 e.2.1 := by
    rw [← projection_diagonal U hU.1 hU.2.1]
    exact Finset.sum_nonneg fun i _ => mul_self_nonneg _
  have hx : 0 ≤ X e.2.2 e.2.2 := by
    rw [← projection_diagonal X hX.1 hX.2.1]
    exact Finset.sum_nonneg fun i _ => mul_self_nonneg _
  have he := congrArg (fun R : Matrix (Idx M n) (Idx M n) ℝ => R e e)
    (blockProjector_eq_residual P c x.1 S)
  simp only [blockProjector,if_pos rfl] at he
  change (1-U) e.2.1 e.2.1 * (1-X) e.2.2 e.2.2 = (1-L) e e at he
  simp only [Matrix.sub_apply, Matrix.one_apply_eq] at he
  rw [hdiag]
  change L e e ≤ U e.2.1 e.2.1 + X e.2.2 e.2.2
  nlinarith [mul_nonneg hu hx]

end TensorEngine.Programs.OuterNG.Transcript
