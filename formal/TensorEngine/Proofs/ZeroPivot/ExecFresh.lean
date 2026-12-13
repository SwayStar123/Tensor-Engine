import Mathlib.Algebra.Order.Star.Real
import TensorEngine.Proofs.Programs.General.X.Step
import TensorEngine.Proofs.Programs.Stability.Tail

open Finset MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.GenX

variable {M n : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : InMap)

lemma card_zero_rows_le {k : ℕ} (G : Fin n → Fin k → ℝ) (c : Fin (2 * M)) :
    (univ.filter fun i : Fin n => ∀ l, piPerp (cls mat tr) X G c i l = 0).card ≤ k := by
  classical
  let U : Finset (Fin k) := univ.filter fun s => cls mat tr s = c
  let q : Fin k → Fin n → ℝ := fun s => qd (cls mat tr) X G s
  let Z := univ.filter fun i : Fin n => ∀ l, piPerp (cls mat tr) X G c i l = 0
  have hmem (i : Fin n) (hi : i ∈ Z) :
      (Pi.single i 1 : Fin n → ℝ) ∈ Submodule.span ℝ (q '' (U : Set (Fin k))) := by
    have hl := (mem_filter.1 hi).2
    have heq : (Pi.single i 1 : Fin n → ℝ) = ∑ s ∈ U, q s i • q s := by
      funext l
      have h0 : (if i = l then (1:ℝ) else 0) = ∑ s : Fin k, if cls mat tr s = c then q s i * q s l else 0 := by
        have := hl l
        unfold piPerp at this
        linarith
      rw [Pi.single_apply, Finset.sum_apply]
      simp only [Pi.smul_apply, smul_eq_mul, U, sum_filter]
      rw [← h0]
      simp only [eq_comm]
    rw [heq]
    exact Submodule.sum_mem _ fun s hs => Submodule.smul_mem _ _ (Submodule.subset_span ⟨s, hs, rfl⟩)
  have hb : LinearIndependent ℝ (fun i : Fin n => (Pi.single i 1 : Fin n → ℝ)) := by
    have he : (⇑(Pi.basisFun ℝ (Fin n))) = fun i => (Pi.single i 1 : Fin n → ℝ) :=
      funext fun i => Pi.basisFun_apply ℝ (Fin n) i
    rw [← he]
    exact (Pi.basisFun ℝ (Fin n)).linearIndependent
  have hli : LinearIndependent ℝ (fun i : Z => (Pi.single (i : Fin n) 1 : Fin n → ℝ)) :=
    hb.comp _ Subtype.val_injective
  have hli' : LinearIndependent ℝ (fun i : Z =>
      (⟨Pi.single (i : Fin n) 1, hmem i i.2⟩ : Submodule.span ℝ (q '' (U : Set (Fin k))))) :=
    LinearIndependent.of_comp (Submodule.span ℝ (q '' (U : Set (Fin k)))).subtype hli
  have h1 := hli'.fintype_card_le_finrank
  have h2 : Module.finrank ℝ (Submodule.span ℝ (q '' (U : Set (Fin k)))) ≤ k := by
    rw [← Finset.coe_image]
    exact (finrank_span_finset_le_card _).trans
      (card_image_le.trans ((card_le_univ U).trans (by simp)))
  simpa using h1.trans h2

/-- A projected Gaussian column meets a fixed target in at most k rows, almost surely. -/
lemma fresh_count {k : ℕ} (G : Fin n → Fin k → ℝ) (c : Fin (2 * M)) (p β : Fin n → ℝ) {L : ℝ}
    (hL : L ≠ 0) :
    ∀ᵐ e ∂stdPi n, (univ.filter fun i : Fin n => p i + L * projOut mat tr X G c k e i = β i).card ≤ k := by
  classical
  have hae : ∀ᵐ e ∂stdPi n, ∀ i, ¬ (∀ l, piPerp (cls mat tr) X G c i l = 0) →
      p i + L * projOut mat tr X G c k e i ≠ β i := by
    rw [ae_all_iff]
    intro i
    by_cases hi : ∀ l, piPerp (cls mat tr) X G c i l = 0
    · exact Filter.Eventually.of_forall fun e h => absurd hi h
    · simp only [hi, not_false_eq_true, true_implies]
      obtain ⟨l, hl⟩ := not_forall.1 hi
      have hpos : 0 < ∑ l, piPerp (cls mat tr) X G c i l ^ 2 :=
        Finset.sum_pos' (fun _ _ => sq_nonneg _) ⟨l, mem_univ _, sq_pos_of_ne_zero hl⟩
      let a : Fin n → ℝ := fun l => piPerp (cls mat tr) X G c i l
      let f : (Fin n → ℝ) → ℝ := fun e => ∑ l, e l * a l
      have hf : Measurable f := Finset.measurable_sum _ fun l _ => (measurable_pi_apply l).mul_const _
      have hlaw : (stdPi n).map f = gaussianReal 0 (∑ l, a l ^ 2).toNNReal := Stab.map_sum_gaussian a
      let _ : NullSingletonClass (gaussianReal 0 (∑ l, a l ^ 2).toNNReal) :=
        nullSingletonClass_gaussianReal (Real.toNNReal_pos.2 hpos).ne'
      apply ae_iff.2
      have hset : {e | ¬ p i + L * projOut mat tr X G c k e i ≠ β i} = f ⁻¹' {(β i - p i) / L} := by
        ext e
        have hcomm : ∑ l, piPerp (cls mat tr) X G c i l * e l = f e :=
          Finset.sum_congr rfl fun l _ => mul_comm _ _
        simp only [Set.mem_ofPred_eq, not_not, Set.mem_preimage, Set.mem_singleton_iff,
          projOut_eq_piPerp, hcomm, eq_div_iff hL]
        constructor <;> intro h <;> linarith
      rw [hset, ← Measure.map_apply hf (measurableSet_singleton _), hlaw, measure_singleton]
  filter_upwards [hae] with e he
  refine (card_le_card fun i hi => ?_).trans (card_zero_rows_le mat tr X G c)
  exact mem_filter.2 ⟨mem_univ _, by_contra fun hz => he i hz (mem_filter.1 hi).2⟩

/-- The fresh answer enters the new coordinate only through its own revealed column. -/
lemma newCoord_answer_split {k : ℕ} (G : Fin n → Fin k → ℝ) (a : ℕ → Fin n → ℝ) :
    newCoord mat tr X G a = newCoord mat tr X G (Function.update a k 0) +
      cholRec (cls mat tr) (empGram X G) k k • a k := by
  unfold newCoord
  rw [Fin.sum_univ_castSucc, Fin.sum_univ_castSucc]
  have hlt (s : Fin k) : gam mat tr X G a s.castSucc = gam mat tr X G (Function.update a k 0) s.castSucc := by
    unfold gam
    simp only [Fin.val_castSucc]
    congr 1
    · rw [Function.update_of_ne s.isLt.ne]
    · refine Finset.sum_congr rfl fun t _ => ?_
      have ht : (t : ℕ) ≠ k := (t.isLt.trans s.isLt).ne
      rw [Function.update_of_ne ht]
  have hlast : gam mat tr X G a k = gam mat tr X G (Function.update a k 0) k + a k := by
    unfold gam
    simp only [Function.update_self, zero_add]
    have : ∀ t : Fin k, (Function.update a k 0) t = a t := fun t => Function.update_of_ne t.isLt.ne _ _
    simp only [this]
    abel
  simp only [hlt, hlast, Fin.val_last, smul_add]
  abel

/-- The new G-var of the resampled program: a past-measurable part plus the scaled fresh projected column. -/
lemma resGen_last_eq {k : ℕ} (E : Fin n → Fin (k + 1) → ℝ) (i : Fin n) :
    resGen mat tr X (k + 1) E i (Fin.last k) =
      newCoord mat tr X (resGen mat tr X k (initCol E)) (colOf (ansS mat tr X k (initCol E))) i +
      cholRec (cls mat tr) (empGram X (resGen mat tr X k (initCol E))) k k *
        (if gsNrm (cls mat tr) (xin X (resGen mat tr X k (initCol E))) k = 0 then 0
         else projOut mat tr X (resGen mat tr X k (initCol E)) (oppClass mat tr k) k (lastCol E) i) := by
  have hcol : colOf E k = lastCol E := by
    funext i
    simp only [colOf, dite_eq_left (Nat.lt_succ_self k)]
    rfl
  have hupd : Function.update (colOf (ansS mat tr X (k + 1) E)) k 0 = colOf (ansS mat tr X k (initCol E)) := by
    funext s
    rcases lt_trichotomy s k with hs | rfl | hs
    · rw [Function.update_of_ne hs.ne, ansS_succ, colOf_snoc_lt _ _ hs]
    · rw [Function.update_self]
      funext i
      simp [colOf]
    · rw [Function.update_of_ne hs.ne']
      funext i
      simp [colOf, not_lt.2 (Nat.succ_le_of_lt hs), not_lt.2 hs.le]
  rw [resGen_succ]
  beta_reduce
  rw [Fin.snoc_last, newCoord_answer_split, hupd, answer_at mat tr X le_rfl, hcol]
  split_ifs <;> simp

/-- The number of agreeing coordinates of two measurable vector maps is measurable. -/
lemma measurable_card_agree {Ω : Type*} [MeasurableSpace Ω] {f g : Ω → Fin n → ℝ}
    (hf : ∀ i, Measurable fun ω => f ω i) (hg : ∀ i, Measurable fun ω => g ω i) :
    Measurable fun ω => (univ.filter fun i : Fin n => f ω i = g ω i).card := by
  simp only [Finset.card_filter]
  exact Finset.measurable_sum _ fun i _ =>
    Measurable.ite (measurableSet_eq_fun (hf i) (hg i)) measurable_const measurable_const

/-- Resampled program: a nonzero fresh scale gives at most k rows equal to any past-measurable target. -/
lemma resGen_count_ae (hX : Meas X) {k : ℕ} (β : (Fin n → Fin k → ℝ) → Fin n → ℝ)
    (hβ : ∀ i, Measurable fun G => β G i) :
    ∀ᵐ E ∂Limits.weightLaw n (k + 1),
      gsNrm (cls mat tr) (xin X (resGen mat tr X k (initCol E))) k ≠ 0 →
        (univ.filter fun i : Fin n =>
          resGen mat tr X (k + 1) E i (Fin.last k) = β (resGen mat tr X k (initCol E)) i).card ≤ k := by
  have hG : Measurable fun E : Fin n → Fin (k + 1) → ℝ => resGen mat tr X k (initCol E) :=
    (measurable_resGen mat tr X hX k).comp (measurable_initCol n k)
  have hR : ∀ i, Measurable fun E : Fin n → Fin (k + 1) → ℝ => resGen mat tr X (k + 1) E i (Fin.last k) :=
    fun i => (measurable_pi_apply _).comp ((measurable_pi_apply i).comp (measurable_resGen mat tr X hX (k + 1)))
  have hset : MeasurableSet {E : Fin n → Fin (k + 1) → ℝ |
      gsNrm (cls mat tr) (xin X (resGen mat tr X k (initCol E))) k ≠ 0 →
        (univ.filter fun i : Fin n =>
          resGen mat tr X (k + 1) E i (Fin.last k) = β (resGen mat tr X k (initCol E)) i).card ≤ k} := by
    refine MeasurableSet.imp ?_ ?_
    · exact (measurableSet_singleton (0 : ℝ)).compl.preimage (measurable_gsNrm_of mat tr X hX hG)
    · exact measurableSet_le (measurable_card_agree hR fun i => (hβ i).comp hG) measurable_const
  rw [weightLaw_eq_snocCol, ae_map_iff (measurable_snocCol n k).aemeasurable hset]
  refine (Measure.ae_prod_iff_ae_ae (hset.preimage (measurable_snocCol n k))).2
    (Filter.Eventually.of_forall fun E' => ?_)
  by_cases hs : gsNrm (cls mat tr) (xin X (resGen mat tr X k E')) k = 0
  · refine Filter.Eventually.of_forall fun e hne => ?_
    simp only [initCol_snocCol] at hne
    exact absurd hs hne
  · have hL : cholRec (cls mat tr) (empGram X (resGen mat tr X k E')) k k ≠ 0 := by
      have h2 : gsNrm (cls mat tr) (xin X (resGen mat tr X k E')) k =
          cholRec (cls mat tr) (empGram X (resGen mat tr X k E')) k k :=
        (gs_chol (cls mat tr) (xin X (resGen mat tr X k E')) k).2
      exact h2 ▸ hs
    filter_upwards [fresh_count mat tr X (resGen mat tr X k E') (oppClass mat tr k)
      (newCoord mat tr X (resGen mat tr X k E') (colOf (ansS mat tr X k E')))
      (β (resGen mat tr X k E')) hL] with e he _
    have hlast : lastCol (snocCol (E', e)) = e := by
      funext i
      simp [lastCol, snocCol]
    simp only [resGen_last_eq, initCol_snocCol, hs, ite_false, hlast]
    exact he

lemma initCol_resGen_succ {k : ℕ} (E : Fin n → Fin (k + 1) → ℝ) :
    initCol (resGen mat tr X (k + 1) E) = resGen mat tr X k (initCol E) := by
  funext i
  rw [resGen_succ]
  exact Fin.init_snoc _ _

lemma initCol_gvarsT_succ {k : ℕ} (W : Idx M n → ℝ) :
    initCol (gvarsT mat tr X n (k + 1) W) = gvarsT mat tr X n k W := by
  funext i
  exact Fin.init_snoc _ _

/-- Executed program: a nonzero fresh scale gives at most k rows equal to any past-measurable target, almost surely. -/
lemma gvarsT_count_ae (hX : Meas X) (k : ℕ) (β : (Fin n → Fin k → ℝ) → Fin n → ℝ)
    (hβ : ∀ i, Measurable fun G => β G i) :
    ∀ᵐ W ∂matsLaw M n, gsNrm (cls mat tr) (xin X (gvarsT mat tr X n k W)) k ≠ 0 →
      (univ.filter fun i : Fin n =>
        gvarsT mat tr X n (k + 1) W i (Fin.last k) = β (gvarsT mat tr X n k W) i).card ≤ k := by
  let q : (Fin n → Fin (k + 1) → ℝ) → Prop := fun G =>
    gsNrm (cls mat tr) (xin X (initCol G)) k ≠ 0 →
      (univ.filter fun i : Fin n => G i (Fin.last k) = β (initCol G) i).card ≤ k
  have hG : Measurable fun G : Fin n → Fin (k + 1) → ℝ => initCol G := measurable_initCol n k
  have hq : MeasurableSet {G | q G} := by
    refine MeasurableSet.imp ?_ ?_
    · exact (measurableSet_singleton (0 : ℝ)).compl.preimage (measurable_gsNrm_of mat tr X hX hG)
    · exact measurableSet_le (measurable_card_agree (fun i => (measurable_pi_apply _).comp
        (measurable_pi_apply i)) fun i => (hβ i).comp hG) measurable_const
  have h1 := resGen_count_ae mat tr X hX β hβ
  have h2 : ∀ᵐ G ∂(Limits.weightLaw n (k + 1)).map (resGen mat tr X (k + 1)), q G := by
    rw [ae_map_iff (measurable_resGen mat tr X hX (k + 1)).aemeasurable hq]
    filter_upwards [h1] with E hE
    simp only [q, initCol_resGen_succ]
    exact hE
  rw [← resampleGen_law mat tr X hX (k + 1), ae_map_iff (measurable_gvarsX mat tr hX (k + 1)).aemeasurable hq] at h2
  filter_upwards [h2] with W hW
  simpa only [q, initCol_gvarsT_succ] using hW

end TensorEngine.BorelFeedback
