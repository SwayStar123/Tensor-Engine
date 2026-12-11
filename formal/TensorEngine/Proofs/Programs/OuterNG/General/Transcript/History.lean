import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Adaptive
import TensorEngine.Proofs.Programs.OuterNG.General.Perturb

open MeasureTheory ProbabilityTheory
open scoped Matrix ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d n K : ℕ}

abbrev Inputs (V n : ℕ) := Fin n → Fin V → ℝ
abbrev Entries (M n : ℕ) := Idx M n → ℝ
abbrev History (n K : ℕ) := Fin (K * n) → ℝ

def flattenHistory (S : Rows n K) : History n K :=
  fun j => S (finProdFinEquiv.symm j).2 (finProdFinEquiv.symm j).1

def historyRows {j : ℕ} (s : Fin j → ℝ) : Rows n K :=
  fun i k =>
    if h : (finProdFinEquiv (k, i)).val < j then s ⟨_, h⟩ else 0

/-- A scaled input evaluated from the mark and the responses before the current line. -/
def inputColumn (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (x₀ : Inputs V n)
    (S : Rows n K) (k : ℕ) : Fin n → ℝ :=
  match P.step k with
  | .matMul _ _ a => a • (P.line k).reg c (wFreeRows P K c x₀ S k)
  | _ => 0

def programCoeff (P : PrimitiveProgram M V d) (K n : ℕ) (c : Fin d → ℝ) (j : ℕ)
    (z : Inputs V n × (Fin j → ℝ)) : Entries M n :=
  if hj : j < K * n then
    let (k, i) := finProdFinEquiv.symm (⟨j, hj⟩ : Fin (K * n))
    let v := inputColumn P c z.1 (historyRows (K := K) z.2) k
    match P.step k with
    | .matMul w true _ =>
      fun e => if e.1 = w ∧ e.2.2 = i then v e.2.1 / Real.sqrt n else 0
    | .matMul w false _ =>
      fun e => if e.1 = w ∧ e.2.1 = i then v e.2.2 / Real.sqrt n else 0
    | _ => 0
  else 0

private lemma measurable_historyRows (j n K : ℕ) :
    Measurable (historyRows : (Fin j → ℝ) → Rows n K) := by
  refine measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun k => ?_
  dsimp only [historyRows]
  split
  · exact measurable_pi_apply _
  · exact measurable_const

lemma measurable_inputColumn (P : PrimitiveProgram M V d) (K n : ℕ) (c : Fin d → ℝ) (k : ℕ) :
    Measurable fun z : Inputs V n × Rows n K => inputColumn P c z.1 z.2 k := by
  cases h : P.step k with
  | matMul w t b =>
    refine measurable_pi_iff.2 fun i => ?_
    simp only [inputColumn,h,Pi.smul_apply,smul_eq_mul]
    exact (((continuous_line_reg (P.line k) c n i).measurable).comp
      (measurable_wFreeRows P K c n k)).const_mul b
  | register => simpa only [inputColumn,h] using measurable_const
  | input l => simpa only [inputColumn,h] using measurable_const

/-- A replay up to line k depends only on columns strictly before k. -/
lemma replay_prefix (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (x : Inputs V n)
    (S T : Rows n K) (k : ℕ)
    (h : ∀ i (j : Fin K), j.val < k → S i j = T i j) :
    wFreeRows P K c x S k = wFreeRows P K c x T k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have he := ih (fun i j hj => h i j (hj.trans (Nat.lt_succ_self k)))
    simp only [wFreeRows,he]
    congr 1
    funext i
    split
    · exact h i _ (Nat.lt_succ_self _)
    · rfl

lemma dot_query (v : Fin n → ℝ) (W : Entries M n) (w : Fin M) (i : Fin n) (t : Bool) :
    (dotProduct (fun e : Idx M n =>
      if e.1 = w ∧ (if t then e.2.2 else e.2.1) = i then
        v (if t then e.2.1 else e.2.2) / Real.sqrt n else 0) W) =
      if t then Ops.linearT (1 / Real.sqrt n) (blk W w) v i else
        Ops.linear (1 / Real.sqrt n) (blk W w) v i := by
  simp only [dotProduct]
  rw [Fintype.sum_prod_type]
  cases t <;>
    simp only [Bool.false_eq_true, ↓reduceIte, ite_true, ite_mul, zero_mul, ite_and,
      Fintype.sum_prod_type, Finset.sum_ite_irrel, Finset.sum_const_zero, Finset.sum_ite_eq', Finset.mem_univ,
      Ops.linear, Ops.linearT, Ops.dot, Ops.sumFin_eq_sum, div_eq_mul_inv, one_mul, blk] <;>
    rw [Finset.sum_mul] <;>
    apply Finset.sum_congr rfl <;> intro j _ <;> ring

set_option maxHeartbeats 800000 in
lemma measurable_programCoeff (P : PrimitiveProgram M V d) (K n : ℕ) (c : Fin d → ℝ) (j : ℕ) :
    Measurable (programCoeff P K n c j) := by
  change Measurable (fun z => programCoeff P K n c j z)
  by_cases hj : j < K*n
  · simp only [programCoeff,dif_pos hj]
    generalize finProdFinEquiv.symm (⟨j,hj⟩ : Fin (K*n)) = q
    rcases q with ⟨k,i⟩
    have hp : Measurable fun z : Inputs V n × (Fin j → ℝ) =>
        (z.1, historyRows (n := n) (K := K) z.2) :=
      measurable_fst.prodMk ((measurable_historyRows j n K).comp measurable_snd)
    have hcol : Measurable fun z : Inputs V n × (Fin j → ℝ) =>
        inputColumn P c z.1 (historyRows (K := K) z.2) k :=
      (measurable_inputColumn P K n c k).comp hp
    cases hs : P.step k with
    | register => simpa only [hs] using measurable_const
    | input v => simpa only [hs] using measurable_const
    | matMul w t b =>
      cases t <;> simp only [hs]
      all_goals
        refine measurable_pi_iff.2 fun e => ?_
        split
        · exact ((measurable_pi_apply _).comp hcol).div_const _
        · exact measurable_const
  · simp only [programCoeff,dif_neg hj]
    exact measurable_const

def programQueries (P : PrimitiveProgram M V d) (K n : ℕ) (c : Fin d → ℝ) :
    Queries (Idx M n) (Inputs V n) :=
  ⟨programCoeff P K n c, measurable_programCoeff P K n c⟩

private lemma output_eq_step (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ)
    (x : PrimitiveDraw M V n) (i : Fin n) (k : Fin K) {w t b}
    (hs : P.step k = .matMul w t b) :
    matMulOutputs P K c x i k =
      stepValue (.matMul w t b) x ((P.line k).reg c (P.rows k c x)) i := by
  have h := congrFun (congrFun (wFreeRows_matMulOutputs P K c x k.isLt :
    wFreeRows P K c x.1 (matMulOutputs P K c x) (k.val+1) = P.rows (k.val+1) c x) i)
    (Fin.castAdd (k.val+1) (Fin.last k.val))
  have hs' : (P.line k).step = .matMul w t b := hs
  rw [wFreeRows, rows_succ, next_last_gvar, hs'] at h
  simpa only [Line.nextWFree,Fin.append_left,Fin.snoc_last,dif_pos k.isLt,wFreeStepValue,hs'] using h

lemma observe_program (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (x : PrimitiveDraw M V n) :
    observe (programQueries P K n c) x.1 x.2 (K * n) =
      flattenHistory (matMulOutputs P K c x) := by
  let S := matMulOutputs P K c x
  have h : ∀ j, ∀ hj : j ≤ K*n,
      observe (programQueries P K n c) x.1 x.2 j = flattenHistory S ∘ Fin.castLE hj := by
    intro j
    induction j with
    | zero =>
      intro hj
      funext i
      exact Fin.elim0 i
    | succ j ih =>
      intro hj
      have hj' : j < K*n := hj
      have hpre := ih hj'.le
      let p := finProdFinEquiv.symm (⟨j,hj'⟩ : Fin (K*n))
      have hp : finProdFinEquiv p = (⟨j,hj'⟩ : Fin (K*n)) := Equiv.apply_symm_apply _ _
      have hjval : p.2.val + n*p.1.val = j := congrArg Fin.val hp
      have hcols (i : Fin n) (l : Fin K) (hl : l.val < p.1.val) :
          historyRows (observe (programQueries P K n c) x.1 x.2 j) i l = S i l := by
        have hs : (finProdFinEquiv (l,i)).val < j := by
          change i.val + n*l.val < j
          have hmul := Nat.mul_le_mul_left n (show l.val+1 ≤ p.1.val from hl)
          rw [Nat.mul_succ] at hmul
          omega
        rw [historyRows,dif_pos hs,hpre]
        change S (finProdFinEquiv.symm (finProdFinEquiv (l,i))).2 (finProdFinEquiv.symm (finProdFinEquiv (l,i))).1 = _
        rw [Equiv.symm_apply_apply]
      have hreg := replay_prefix P c x.1 (historyRows (observe (programQueries P K n c) x.1 x.2 j))
        S p.1 hcols
      funext ell
      refine Fin.lastCases ?_ (fun i => ?_) ell
      · simp only [observe,Fin.snoc_last,Function.comp_apply]
        change dotProduct (programCoeff P K n c j (x.1, observe (programQueries P K n c) x.1 x.2 j)) x.2 =
          S p.2 p.1
        rw [programCoeff,dif_pos hj']
        change dotProduct (match P.step p.1 with
          | .matMul w true _ => fun e => if e.1=w ∧ e.2.2=p.2 then
              inputColumn P c x.1 (historyRows (observe (programQueries P K n c) x.1 x.2 j)) p.1 e.2.1 / Real.sqrt n else 0
          | .matMul w false _ => fun e => if e.1=w ∧ e.2.1=p.2 then
              inputColumn P c x.1 (historyRows (observe (programQueries P K n c) x.1 x.2 j)) p.1 e.2.2 / Real.sqrt n else 0
          | _ => 0) x.2 = _
        cases hs : P.step p.1 with
        | register => simp [hs,S,matMulOutputs]
        | input v => simp [hs,S,matMulOutputs]
        | matMul w t b =>
          have hout := output_eq_step P K c x p.2 p.1 hs
          change _ = matMulOutputs P K c x p.2 p.1
          rw [hout]
          have hreg' : wFreeRows P K c x.1
              (historyRows (observe (programQueries P K n c) x.1 x.2 j)) p.1 =
            P.rows p.1 c x := hreg.trans (wFreeRows_matMulOutputs P K c x p.1.isLt.le)
          cases t
          · simp only [hs,inputColumn,hreg']
            simpa only [Bool.false_eq_true, ↓reduceIte, stepValue, Pi.smul_apply, smul_eq_mul] using
              dot_query (fun j => b * (P.line p.1).reg c (P.rows p.1 c x) j) x.2 w p.2 false
          · simp only [hs,inputColumn,hreg']
            simpa only [Bool.true_eq, ↓reduceIte, stepValue, Pi.smul_apply, smul_eq_mul] using
              dot_query (fun j => b * (P.line p.1).reg c (P.rows p.1 c x) j) x.2 w p.2 true
      · simp only [observe,Fin.snoc_castSucc]
        exact congrFun hpre i
  exact (h _ le_rfl).trans (by rfl)

def observedProjection (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (x₀ : Inputs V n) (S : Rows n K) :
    Matrix (Idx M n) (Idx M n) ℝ :=
  projection (programQueries P K n c) x₀ (K * n) (flattenHistory S)

def leverage (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (x₀ : Inputs V n)
    (S : Rows n K) (e : Idx M n) : ℝ :=
  let v := (observedProjection P c x₀ S).mulVec (Pi.single e 1)
  dotProduct v v

def residualEntry (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ)
    (x : PrimitiveDraw M V n) (e : Idx M n) : Entries M n :=
  (1 - observedProjection P c x.1 (matMulOutputs P K c x)).mulVec (Pi.single e 1)

lemma measurable_observedProjection (P : PrimitiveProgram M V d) (K n : ℕ) (c : Fin d → ℝ) :
    Measurable fun (z : Inputs V n × Rows n K) (i j : Idx M n) => observedProjection P c z.1 z.2 i j := by
  have hs : Measurable (flattenHistory : Rows n K → History n K) :=
    measurable_pi_iff.2 fun i => (measurable_pi_apply _).comp (measurable_pi_apply _)
  exact (measurable_projection (programQueries P K n c) (K*n)).comp
    (measurable_fst.prodMk (hs.comp measurable_snd))

/-- The observation order is only a measurable reindexing of the transcript. -/
private def historyEquiv (n K : ℕ) : Rows n K ≃ᵐ History n K where
  toFun := flattenHistory
  invFun h i k := h (finProdFinEquiv (k,i))
  left_inv S := by
    funext i k
    simp [flattenHistory]
  right_inv h := by
    funext i
    exact congrArg h (finProdFinEquiv.apply_symm_apply i)
  measurable_toFun := by
    change Measurable (fun S : Rows n K => flattenHistory S)
    exact measurable_pi_iff.2 fun j =>
      (measurable_pi_apply (finProdFinEquiv.symm j).1).comp (measurable_pi_apply (finProdFinEquiv.symm j).2)
  measurable_invFun :=
    measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun k => measurable_pi_apply _

private lemma measurable_program_posterior_map (P : PrimitiveProgram M V d) (K n : ℕ)
    (c : Fin d → ℝ) (a b : ℝ) :
    Measurable fun z : (Inputs V n × Entries M n × Rows n K) × Entries M n =>
      measuredPart (programQueries P K n c) z.1.1 (a • z.1.2.1) b (K*n) (flattenHistory z.1.2.2) +
        (1 - observedProjection P c z.1.1 z.1.2.2).mulVec z.2 := by
  have hf : Measurable (flattenHistory : Rows n K → History n K) :=
    measurable_pi_iff.2 fun j =>
      (measurable_pi_apply (finProdFinEquiv.symm j).1).comp (measurable_pi_apply (finProdFinEquiv.symm j).2)
  have hx : Measurable fun z : (Inputs V n × Entries M n × Rows n K) × Entries M n => z.1.1 :=
    measurable_fst.comp measurable_fst
  have ht : Measurable fun z : (Inputs V n × Entries M n × Rows n K) × Entries M n => z.1.2.1 :=
    measurable_fst.comp (measurable_snd.comp measurable_fst)
  have hs : Measurable fun z : (Inputs V n × Entries M n × Rows n K) × Entries M n => z.1.2.2 :=
    measurable_snd.comp (measurable_snd.comp measurable_fst)
  have hmean := (measurable_measuredPart (programQueries P K n c) b (K*n)).comp
    (hx.prodMk ((ht.const_smul a).prodMk (hf.comp hs)))
  have hRes (i j : Idx M n) : Measurable fun z : (Inputs V n × Entries M n × Rows n K) × Entries M n =>
      (1 - observedProjection P c z.1.1 z.1.2.2) i j :=
    measurable_const.sub (((measurable_pi_apply j).comp ((measurable_pi_apply i).comp
      (measurable_observedProjection P K n c))).comp (hx.prodMk hs))
  exact hmean.add (measurable_mv hRes measurable_snd)

/-- The law of G given (x₀,T,S) on a product experiment; P has no dependence on T apart from S. -/
lemma program_gaussian_posterior (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ)
    (μ : Measure (Inputs V n × Entries M n)) [IsProbabilityMeasure μ] (a : ℝ) {b : ℝ} (hb : 0 < b) :
    let ν := μ.prod (stdG (Idx M n))
    let obs := fun z : (Inputs V n × Entries M n) × Entries M n =>
      (z.1.1, z.1.2, matMulOutputs P K c (z.1.1, a • z.1.2 + b • z.2))
    ∀ᵐ s ∂ν.map obs, condDistrib Prod.snd obs ν s =
      (stdG (Idx M n)).map fun Z =>
        measuredPart (programQueries P K n c) s.1 (a • s.2.1) b (K * n) (flattenHistory s.2.2) +
          (1 - observedProjection P c s.1 s.2.2).mulVec Z := by
  let U := Inputs V n × Entries M n
  let V' := Rows n K
  let W := Entries M n
  let G := stdG (Idx M n)
  let ν := μ.prod G
  let r : U × W → V' := fun z => matMulOutputs P K c (z.1.1, a • z.1.2 + b • z.2)
  let ph : (U × V') → Inputs V n × Entries M n × Rows n K := fun z => (z.1.1,z.1.2,z.2)
  have hph : Measurable ph :=
    (measurable_fst.comp measurable_fst).prodMk ((measurable_snd.comp measurable_fst).prodMk measurable_snd)
  have hr : Measurable r := (measurable_matMulOutputs P K c n).comp
    ((measurable_fst.comp measurable_fst).prodMk
      (((measurable_snd.comp measurable_fst).const_smul a).add (measurable_snd.const_smul b)))
  let F : (Inputs V n × Entries M n × Rows n K) × W → W := fun z =>
      measuredPart (programQueries P K n c) z.1.1 (a • z.1.2.1) b (K*n) (flattenHistory z.1.2.2) +
        (1 - observedProjection P c z.1.1 z.1.2.2).mulVec z.2
  have hF : Measurable F := measurable_program_posterior_map P K n c a b
  let η := mapParam (Kernel.const _ G) F
  have : IsMarkovKernel η := mapParam_markov _ hF
  let η₀ := η.comap ph hph
  let κ := Kernel.const U G
  -- Work with the conditional distribution of the second projection, given the mark.
  have hprior : HasCondDistrib Prod.snd Prod.fst κ ν := by
    refine ⟨(measurable_fst.prodMk measurable_snd).aemeasurable, ?_⟩
    have hz : ν.map Prod.fst = μ := (measurePreserving_fst (μ := μ) (ν := G)).map_eq
    rw [hz, Measure.compProd_const]
    exact Measure.map_id
  let nr : U × W → U × V' := fun z => (z.1,r z)
  have hn : Measurable nr := measurable_fst.prodMk hr
  have hstep (u : U) : HasCondDistrib id (fun w => r (u,w))
      (η₀.comap (Prod.mk u) measurable_prodMk_left) G := by
    let flat := historyEquiv n K
    let κ' := (η₀.comap (Prod.mk u) measurable_prodMk_left).comap flat.symm flat.symm.measurable
    let obs := fun w => observe (programQueries P K n c) u.1 (a • u.2 + b • w) (K*n)
    have hobs : obs = flat ∘ fun w => r (u,w) := by
      funext w
      change _ = flattenHistory (matMulOutputs P K c (u.1,a • u.2 + b • w))
      exact observe_program P K c (u.1,a • u.2 + b • w)
    have hk (s : History n K) : κ' s = G.map (fun Z =>
        measuredPart (programQueries P K n c) u.1 (a • u.2) b (K*n) s +
          (residual (programQueries P K n c) u.1 (K*n) s).mulVec Z) := by
      change η (u.1,u.2,flat.symm s) = _
      rw [show η = mapParam (Kernel.const _ G) F from rfl, mapParam_apply _ hF, Kernel.const_apply]
      have he : flattenHistory (flat.symm s) = s := by
        change flat (flat.symm s) = s
        exact flat.apply_symm_apply s
      simp only [F,observedProjection,residual,he]
      rfl
    have he := adaptive_gaussian (programQueries P K n c) u.1 (a • u.2) hb (K*n)
    have hcond : condDistrib id (flat ∘ fun w => r (u,w)) G =ᵐ[G.map (flat ∘ fun w => r (u,w))] κ' := by
      change ∀ᵐ s ∂G.map (flat ∘ fun w => r (u,w)), _ = _
      rw [← hobs]
      filter_upwards [he] with s hs
      exact hs.trans (hk s).symm
    have hflat : Measurable (flat ∘ fun w => r (u,w)) := flat.measurable.comp (hr.comp measurable_prodMk_left)
    have hh : HasCondDistrib id (flat ∘ fun w => r (u,w)) κ' G :=
      ⟨(hflat.prodMk measurable_id).aemeasurable,
        (condDistrib_ae_eq_iff_measure_eq_compProd hflat.aemeasurable aemeasurable_id κ').1 hcond⟩
    simpa only [Function.comp_def,MeasurableEquiv.symm_apply_apply] using
      hh.comp_right (hf := flat.symm.measurable)
  have hnr : HasCondDistrib Prod.snd nr η₀ ν :=
    parameter_update_joint ν measurable_fst measurable_snd κ hr η₀ hprior.map_eq
      (fun u => by rw [Kernel.const_apply]; exact (hstep u).map_eq)
  have hobs : HasCondDistrib Prod.snd (ph ∘ nr) η ν := hnr.comp_right (hf := hph)
  have hfinal := condDistrib_ae_eq_of_measure_eq_compProd_of_measurable (hph.comp hn) measurable_snd hobs.map_eq
  filter_upwards [hfinal] with s hs
  exact hs.trans (by rw [show η = mapParam (Kernel.const _ G) F from rfl, mapParam_apply _ hF, Kernel.const_apply])

end TensorEngine.Programs.OuterNG.Transcript
