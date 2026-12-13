import TensorEngine.Proofs.Gaussian.AdaptiveQueries.Sandwich
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.History

/-! Block decomposition of the query kernel and two-sided residual projection. -/

open MeasureTheory
open scoped Matrix

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open TensorEngine.Gaussian.AdaptiveQueries

open OuterAS OuterRate

variable {M V d n K : ℕ}

def blockInputs (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (x₀ : Inputs V n)
    (S : Rows n K) (w : Fin M) (t : Bool) : Matrix (Fin n) (Fin K) ℝ :=
  fun i k =>
    match P.step k with
    | .matMul u s _ => if u = w ∧ s = t then inputColumn P c x₀ S k i else 0
    | _ => 0

/-- Orthogonal projection onto the columns of the realized input matrix. -/
abbrev columnProjection (A : Matrix (Fin n) (Fin K) ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  spanProjection (fun j i => A i j)

lemma columnProjection_spec (A : Matrix (Fin n) (Fin K) ℝ) :
    ProjectsOnto (columnProjection A) (fun j i => A i j) :=
  spanProjection_spec (fun j i => A i j)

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


private def liftBlock (w : Fin M) (z : Fin n × Fin n → ℝ) : Entries M n :=
  fun e => if e.1 = w then z e.2 else 0

private def blockRead (w : Fin M) (H : Entries M n) : Fin n × Fin n → ℝ :=
  fun ij => H (w, ij)

private lemma restrict_mulVec (Q : Matrix (Idx M n) (Idx M n) ℝ) (w : Fin M)
    (z : Fin n × Fin n → ℝ) :
    (Q.submatrix (fun ij => (w,ij)) (fun ij => (w,ij))).mulVec z =
      blockRead w (Q.mulVec (liftBlock w z)) := by
  funext ij
  change (∑ kl, Q (w,ij) (w,kl) * z kl) =
    ∑ e, Q (w,ij) e * (if e.1 = w then z e.2 else 0)
  rw [Fintype.sum_prod_type (fun e : Idx M n =>
    Q (w,ij) e * (if e.1 = w then z e.2 else 0))]
  calc
    _ = ∑ u : Fin M, if u = w then ∑ kl, Q (w,ij) (w,kl) * z kl else 0 := by simp
    _ = _ := by
      apply Finset.sum_congr rfl
      intro u _
      by_cases hu : u = w <;> simp [hu]

private lemma mask_commutes (P : PrimitiveProgram M V d) (c : Fin d → ℝ)
    (x : Inputs V n) (S : Rows n K) (w : Fin M) (H : Entries M n) :
    blockRead w ((1 - observedProjection P c x S).mulVec H) =
      blockRead w ((1 - observedProjection P c x S).mulVec (liftBlock w (blockRead w H))) := by
  let L := observedProjection P c x S
  let Q := 1 - L
  let D : Matrix (Idx M n) (Idx M n) ℝ := Matrix.diagonal fun e => if e.1 = w then 1 else 0
  have hL := projection_spec (programQueries P K n c) x (K*n) (flattenHistory S)
  have hQ : Q.transpose = Q := by simp [Q,L,observedProjection,hL.1]
  have hD : D.transpose = D := by simp [D]
  have hkill (Z : Entries M n) : L.mulVec (Q.mulVec Z) = 0 := by
    change L.mulVec ((1-L).mulVec Z) = 0
    rw [Matrix.sub_mulVec,Matrix.one_mulVec,Matrix.mulVec_sub,Matrix.mulVec_mulVec,
      show L*L = L from hL.2.1,sub_self]
  have hd (Z : Entries M n) : D.mulVec Z = liftBlock w (blockRead w Z) := by
    funext e
    change (Matrix.diagonal (fun e : Idx M n => if e.1=w then 1 else 0)).mulVec Z e = _
    rw [Matrix.mulVec_diagonal]
    rcases e with ⟨u,ij⟩
    by_cases hu : u=w <;> simp [liftBlock,blockRead,hu]
  have hpres (Z : Entries M n) (hZ : L.mulVec Z = 0) : L.mulVec (D.mulVec Z) = 0 := by
    rw [hd]
    apply (query_kernel_blocks P c x S _).2
    intro u
    by_cases hu : u=w
    · subst u
      have he : blockMat (liftBlock w (blockRead w Z)) w = blockMat Z w := by
        ext i j
        simp [blockMat,blk,liftBlock,blockRead]
      rw [he]
      exact (query_kernel_blocks P c x S Z).1 hZ w
    · have he : blockMat (liftBlock w (blockRead w Z)) u = 0 := by
        ext i j
        simp [blockMat,blk,liftBlock,hu]
      rw [he,Matrix.transpose_zero,Matrix.zero_mul,Matrix.zero_mul]
      exact ⟨rfl,rfl⟩
  have hDQL : Q*D*Q = D*Q := by
    apply Matrix.mulVec_injective
    funext Z
    simp only [← Matrix.mulVec_mulVec]
    exact (complement_mulVec_eq_self (P := L) _).2 (hpres _ (hkill Z))
  have ht : Q*D*Q = Q*D := by
    have ht := congrArg Matrix.transpose hDQL
    simpa only [Matrix.transpose_mul,hQ,hD,Matrix.mul_assoc] using ht
  have hc := congrArg (fun C : Matrix (Idx M n) (Idx M n) ℝ => C.mulVec H)
    (hDQL.symm.trans ht)
  rw [← Matrix.mulVec_mulVec,← Matrix.mulVec_mulVec,hd,hd] at hc
  exact funext fun ij => by simpa [liftBlock,blockRead] using congrFun hc (w,ij)

private lemma block_residual (P : PrimitiveProgram M V d) (c : Fin d → ℝ)
    (x : Inputs V n) (S : Rows n K) (H : Entries M n) (w : Fin M) :
    blockMat ((1 - observedProjection P c x S).mulVec H) w =
      (1 - columnProjection (blockInputs P c x S w true)) * blockMat H w *
        (1 - columnProjection (blockInputs P c x S w false)) := by
  let L := observedProjection P c x S
  let Q := 1-L
  let T := Q.submatrix (fun ij : Fin n × Fin n => (w,ij)) (fun ij => (w,ij))
  let U := blockInputs P c x S w false
  let V := blockInputs P c x S w true
  have hL := projection_spec (programQueries P K n c) x (K*n) (flattenHistory S)
  have hQ : Q.transpose = Q := by simp [Q,L,observedProjection,hL.1]
  have hT : T.transpose = T := by
    ext i j
    exact congrFun (congrFun hQ (w,i)) (w,j)
  have hzero (Z : Entries M n) : L.mulVec (Q.mulVec Z) = 0 := by
    change L.mulVec ((1-L).mulVec Z) = 0
    rw [Matrix.sub_mulVec,Matrix.one_mulVec,Matrix.mulVec_sub,Matrix.mulVec_mulVec,
      show L*L = L from hL.2.1,sub_self]
  let A := fun i : Fin K => fun j : Fin n => U j i
  let B := fun i : Fin K => fun j : Fin n => V j i
  have he (W : Matrix (Fin n) (Fin n) ℝ) :
      (W * U = 0 ∧ W.transpose * V = 0) ↔
        ∀ i, W.mulVec (A i) = 0 ∧ W.transpose.mulVec (B i) = 0 := by
    constructor
    · rintro ⟨h₁,h₂⟩ i
      exact ⟨funext fun j => congrFun (congrFun h₁ j) i, funext fun j => congrFun (congrFun h₂ j) i⟩
    · intro h
      exact ⟨funext fun j => funext fun i => congrFun (h i).1 j,
        funext fun j => funext fun i => congrFun (h i).2 j⟩
  have hr (z : Fin n × Fin n → ℝ) :
      ∀ i, (ofFlat (T.mulVec z)).mulVec (A i) = 0 ∧
        (ofFlat (T.mulVec z)).transpose.mulVec (B i) = 0 := by
    rw [show T.mulVec z = blockRead w (Q.mulVec (liftBlock w z)) from restrict_mulVec Q w z]
    exact (he _).1 ((query_kernel_blocks P c x S _).1 (hzero _) w)
  have hfix (z : Fin n × Fin n → ℝ) : T.mulVec z = z ↔
      ∀ i, (ofFlat z).mulVec (A i) = 0 ∧ (ofFlat z).transpose.mulVec (B i) = 0 := by
    constructor
    · intro hz
      simpa only [hz] using hr z
    · intro hz
      have hlift : L.mulVec (liftBlock w z) = 0 := by
        apply (query_kernel_blocks P c x S _).2
        intro u
        by_cases hu : u=w
        · subst u
          have hh : blockMat (liftBlock w z) w = ofFlat z := by
            ext i j
            simp [blockMat,blk,liftBlock,ofFlat]
          rw [hh]
          exact (he _).2 hz
        · have hh : blockMat (liftBlock w z) u = 0 := by
            ext i j
            simp [blockMat,blk,liftBlock,hu]
          rw [hh,Matrix.transpose_zero,Matrix.zero_mul,Matrix.zero_mul]
          exact ⟨rfl,rfl⟩
      rw [show T.mulVec z = blockRead w (Q.mulVec (liftBlock w z)) from restrict_mulVec Q w z,
        show Q.mulVec (liftBlock w z) = liftBlock w z from (complement_mulVec_eq_self (P := L) _).2 hlift]
      funext ij
      simp [blockRead,liftBlock]
  have heval : T.mulVec (blockRead w H) = blockRead w (Q.mulVec H) :=
    (restrict_mulVec Q w _).trans (mask_commutes P c x S w H).symm
  have h := sandwich_of_projects (spanProjection_spec A) (spanProjection_spec B) T hT hfix
    (fun z => (hfix _).2 (hr z)) (blockRead w H)
  rw [heval] at h
  exact h

/-- The Frobenius residual projection is the two commuting orthogonal projections on each matrix block. -/
lemma residual_two_sided (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (x : PrimitiveDraw M V n)
    (K : ℕ) (H : Entries M n) (w : Fin M) :
    let S := matMulOutputs P K c x
    let QX := 1 - columnProjection (blockInputs P c x.1 S w false)
    let QU := 1 - columnProjection (blockInputs P c x.1 S w true)
    let R : Matrix (Fin n) (Fin n) ℝ := QU * Matrix.of (blk H w) * QX
    ∀ i j, blk ((1 - observedProjection P c x.1 S).mulVec H) w i j = R i j := by
  intro S QX QU R i j
  exact congrFun (congrFun (block_residual P c x.1 S H w) i) j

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
      columnProjection (blockInputs P c x.1 S e.1 true) e.2.1 e.2.1 +
      columnProjection (blockInputs P c x.1 S e.1 false) e.2.2 e.2.2 := by
  intro S
  let L := observedProjection P c x.1 S
  have hL := projection_spec (programQueries P K n c) x.1 (K*n) (flattenHistory S)
  have hdiag : leverage P c x.1 S e = L e e := projection_diagonal L hL.1 hL.2.1 e
  let U := columnProjection (blockInputs P c x.1 S e.1 true)
  let X := columnProjection (blockInputs P c x.1 S e.1 false)
  have hU := columnProjection_spec (blockInputs P c x.1 S e.1 true)
  have hX := columnProjection_spec (blockInputs P c x.1 S e.1 false)
  have hu : 0 ≤ U e.2.1 e.2.1 := by
    rw [← projection_diagonal U hU.1 hU.2.1]
    exact Finset.sum_nonneg fun i _ => mul_self_nonneg _
  have hx : 0 ≤ X e.2.2 e.2.2 := by
    rw [← projection_diagonal X hX.1 hX.2.1]
    exact Finset.sum_nonneg fun i _ => mul_self_nonneg _
  have hsingle : Matrix.of (blk (Pi.single e (1 : ℝ)) e.1) =
      Matrix.vecMulVec (Pi.single e.2.1 1) (Pi.single e.2.2 1) := by
    ext i j
    rcases e with ⟨w,i₀,j₀⟩
    by_cases hi : i = i₀ <;> by_cases hj : j = j₀ <;>
      simp [blk, Matrix.vecMulVec_apply, Prod.ext_iff, hi, hj]
  have he := residual_two_sided P c x K (Pi.single e 1) e.1 e.2.1 e.2.2
  change ((1-L).mulVec (Pi.single e 1)) e =
    ((1-U) * Matrix.of (blk (Pi.single e 1) e.1) * (1-X)) e.2.1 e.2.2 at he
  rw [hsingle,Matrix.mul_vecMulVec,Matrix.vecMulVec_mul,Matrix.vecMulVec_apply,
    Matrix.mulVec_single_one,Matrix.single_one_vecMul,Matrix.mulVec_single_one] at he
  change (1-L) e e = (1-U) e.2.1 e.2.1 * (1-X) e.2.2 e.2.2 at he
  simp only [Matrix.sub_apply, Matrix.one_apply_eq] at he
  rw [hdiag]
  change L e e ≤ U e.2.1 e.2.1 + X e.2.2 e.2.2
  nlinarith [mul_nonneg hu hx]

end TensorEngine.Programs.OuterNG.Transcript
