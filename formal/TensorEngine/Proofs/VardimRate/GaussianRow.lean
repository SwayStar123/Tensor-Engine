/- TP1's Gaussian limit row Z^c = (μ^c, 0) + Bξ with Gaussian inputs, `eqn:extendedMuSigmaCDC` [L:3806]
   (`limitRow`, `limitRow_cov`, gap G5a): the ratio-free limit of the encoded VarDim forward program is E ψ(Z^c)
   (`realLimit_encoded_eq`), read off its class-c reference row through the affine decoder. -/
import TensorEngine.Proofs.Programs.Initial.BPLike
import TensorEngine.Proofs.TPCor.GaussianInnovation
import TensorEngine.Proofs.VardimRate.BorelLimit
import TensorEngine.Proofs.VardimRate.Initial

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.VardimReal

open Programs Programs.Measurable

namespace Forward

lemma limStage_false {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) :
    ∀ k, limStage (cls mat fun _ => false) σ φ k = limStage mat σ φ k
  | 0 => funext fun a => a.elim0
  | k + 1 => by
    funext a t
    simp only [limStage, limStage_false mat σ φ k, cholRec_false]

lemma cls_false_ne_oppClass {M : ℕ} (mat : ℕ → Fin M) (s t : ℕ) :
    cls mat (fun _ => false) s ≠ oppClass mat (fun _ => false) t := fun h =>
  absurd (congrArg Fin.val h) (by simp [cls, oppClass, bClass]; omega)

variable {C : Type} [Fintype C] [DecidableEq C] (S : Spec C) {T : ℕ} (P : MeasProgram S T)
  {Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop} (hT : TestClass S.mat (fun _ => false) (fun _ => 1) (rowGate S T) 1 Tc)
include P hT

local notation "𝒁" => zRow S.mat (fun _ => false) (fun _ => 1) (rowGate S T) 1 T

/-- The regression law is the law of the reference row L_T ξ, ξ ~ N(0, I) (P76 (2.4) is [L:466] here). -/
theorem limLaw_eq_map_refFactor :
    limLaw S.mat (fun _ => false) (fun _ => 1) (rowGate S T) 1 T = (stdPi T).map (mv (refFactor S T T)) := by
  have hm := measurable_rowGate S P
  have h : ∀ k, limLaw S.mat (fun _ => false) (fun _ => 1) (rowGate S T) 1 k =
      TPCor.choleskyLaw S.mat (fun _ => false) (fun _ => 1) (rowGate S T) k := fun k => by
    induction k using Nat.strong_induction_on with
    | _ k ih =>
      exact TPCor.regression_law_eq_cholesky _ _ _ _ hm k (fun j hj t _ => ih j hj ▸ hT.memLp_inp (k := j) hm t)
        fun j _ t ht => absurd (mem_retained_iff.1 ht).2.1 (cls_false_ne_oppClass S.mat t j)
  rw [h, TPCor.choleskyLaw, limStage_false]

/-- Reference-row expectations are limit-row expectations: both rows have the regression law. -/
lemma integral_refFactor_eq {F : (Fin T → ℝ) → ℝ} (hF : Measurable F) :
    ∫ ξ, F (mv (refFactor S T T) ξ) ∂stdPi T = ∫ ξ, F (𝒁 ξ) ∂stdPi T := by
  have hm := measurable_rowGate S P
  rw [← integral_map (continuous_mv _).measurable.aemeasurable hF.aestronglyMeasurable,
    ← limLaw_eq_map_refFactor S P hT, limLaw_eq_map_zRow hm T,
    integral_map (measurable_zRow hm T).aemeasurable hF.aestronglyMeasurable]

/-- E[(L_T ξ)_a (L_T ξ)_b] is the limit Gram entry within a matrix and 0 across matrices. -/
lemma integral_refFactor_mul (a b : Fin T) :
    ∫ ξ, mv (refFactor S T T) ξ a * mv (refFactor S T T) ξ b ∂stdPi T =
      if S.mat a = S.mat b then refGram S T T a b else 0 := by
  have hm := measurable_rowGate S P
  have hz (ξ) (a : Fin T) : 𝒁 ξ a = zHat S.mat (fun _ => false) (fun _ => 1) (rowGate S T) 1 T a ξ := by
    obtain ⟨b, hb⟩ := zRow_eq_zHat_add hm hT a
    rw [hb ξ, Fintype.sum_eq_zero _ fun t : oppIdx S.mat (fun _ => false) a =>
      absurd t.2 (cls_false_ne_oppClass S.mat t a), add_zero]
  rw [refGram, limGram, integral_refFactor_eq S P hT (F := fun u => u a * u b) ((measurable_pi_apply a).mul (measurable_pi_apply b)),
    integral_refFactor_eq S P hT (F := fun u => inp (fun _ => 1) (rowGate S T) T a u * inp (fun _ => 1) (rowGate S T) T b u)
      ((measurable_inp hm T a).mul (measurable_inp hm T b))]
  simp only [hz]
  exact (integral_zHat_mul hm hT a b).trans (if_congr (cls_false_iff S.mat) rfl rfl)

/-- Class-c tests of the class are integrable on the reference row. -/
lemma integrable_classTest (c : C) {ψ : (Fin T → ℝ) → ℝ} (hψm : Measurable ψ) (hψ : Tc T (classTest S c ψ)) :
    Integrable (fun ξ => classTest S c ψ (mv (refFactor S T T) ξ)) (stdPi T) := by
  have h := hT.integrable (measurable_classTest S c hψm) hψ
  rwa [limLaw_eq_map_refFactor S P hT, integrable_map_measure (measurable_classTest S c hψm).aestronglyMeasurable
      (continuous_mv _).measurable.aemeasurable] at h

/-- The ratio-free limit is the reference mean E ψ_c(L_T ξ), ξ ~ N(0, I). -/
theorem realLimit_eq_referenceMean (hf : S.Forward T) (c : C) {ψ : (Fin T → ℝ) → ℝ}
    (hψ : Measurable ψ) : S.realLimit (fun _ => 1) c ψ = referenceMean S c ψ := by
  rw [← integral_limLaw_one_eq_realLimit S (fun k hk => (hf k hk).symm) P hT c hψ, limLaw_eq_map_refFactor S P hT,
    integral_map (continuous_mv _).measurable.aemeasurable (measurable_classTest S c hψ).aestronglyMeasurable]
  rfl

end Forward

namespace GaussianInputs

variable {C : Type} [DecidableEq C] (I : GaussianInputs C) (S : Spec C)
  (φ : (k : ℕ) → (Fin (I.d + k) → ℝ) → ℝ) (T : ℕ)

/-- TP1's limit row Z^c = (v, g^(<T)) of class c [L:3806] as a function of ξ ~ N(0, I): the encoded program's
    reference row, masked to class c and decoded (0 off class c). -/
def limitRow (c : C) (ξ : Fin (I.d + T) → ℝ) : Fin (I.d + T) → ℝ :=
  I.decode c (fun t => if (I.encoded S φ).outputClass t = c then
    mv (Forward.refFactor (I.encoded S φ) (I.d + T) (I.d + T)) ξ t else 0) T

variable {T}

lemma encoded_mat_seed (j : Fin I.d) : (I.encoded S φ).mat j = Fin.natAdd S.M j :=
  IV.encMat_lt S.mat j.isLt

lemma encoded_mat_add (t : ℕ) : (I.encoded S φ).mat (I.d + t) = Fin.castAdd I.d (S.mat t) := by
  change IV.encMat S.mat I.d (I.d + t) = _
  rw [IV.encMat_ge S.mat (Nat.le_add_right _ _), Nat.add_sub_cancel_left]

lemma encoded_outputClass_seed (j : Fin I.d) : (I.encoded S φ).outputClass j = I.cls j := by
  simp only [Spec.outputClass, encoded, IV.encTr_lt S.tr j.isLt, Bool.false_eq_true, ↓reduceIte,
    IV.encMat_lt S.mat j.isLt]
  exact Fin.addCases_right (motive := fun _ => C) _

lemma encoded_outputClass_add (t : ℕ) : (I.encoded S φ).outputClass (I.d + t) = S.outputClass t := by
  simp only [Spec.outputClass, encoded, IV.encTr_ge S.tr (Nat.le_add_right _ _), IV.encMat_ge S.mat
    (Nat.le_add_right _ _), Nat.add_sub_cancel_left, Fin.addCases_left]

lemma encoded_inputClass_add (t : ℕ) : (I.encoded S φ).inputClass (I.d + t) = S.inputClass t := by
  simp only [Spec.inputClass, encoded, IV.encTr_ge S.tr (Nat.le_add_right _ _), IV.encMat_ge S.mat
    (Nat.le_add_right _ _), Nat.add_sub_cancel_left, Fin.addCases_left]

local notation "L" => Forward.refFactor (I.encoded S φ) (I.d + T) (I.d + T)

lemma limitRow_input (c : C) (ξ : Fin (I.d + T) → ℝ) (j : Fin I.d) :
    I.limitRow S φ T c ξ (Fin.castAdd T j) =
      I.classMean c j + ∑ l, I.classLoading c j l * mv L ξ (Fin.castAdd T l) := by
  simp only [limitRow, decode, IV.encRow, Fin.val_castAdd, j.isLt, ↓reduceDIte]
  congr 1
  refine sum_congr rfl fun l _ => ?_
  by_cases hl : I.cls l = c
  · have hj : (l : ℕ) < I.d + T := by omega
    simp only [eg, hj, ↓reduceDIte, encoded_outputClass_seed, hl, ↓reduceIte]
    rfl
  · simp [classLoading, hl]

lemma limitRow_gvar (c : C) (ξ : Fin (I.d + T) → ℝ) (t : Fin T) :
    I.limitRow S φ T c ξ (Fin.natAdd I.d t) = if S.outputClass t = c then mv L ξ (Fin.natAdd I.d t) else 0 := by
  have h : ¬ (I.d + (t : ℕ) < I.d) := by omega
  have ht : I.d + (t : ℕ) < I.d + T := by omega
  simp only [limitRow, decode, IV.encRow, Fin.val_natAdd, h, ht, ↓reduceDIte, eg, encoded_outputClass_add]
  rfl

/-- The fresh seed instructions read the constant input 1. -/
lemma inp_seed (j : Fin I.d) (u : Fin (I.d + T) → ℝ) :
    inp (fun _ => 1) (Forward.rowGate (I.encoded S φ) (I.d + T)) (I.d + T) j u = 1 := by
  have h1 : (j : ℕ) ≤ I.d + T := by omega
  have h2 : (j : ℕ) < I.d + T := by omega
  have h3 : ¬ I.d ≤ (j : ℕ) := by omega
  simp only [inp, h1, h2, ↓reduceDIte, ↓reduceIte, one_mul, Forward.rowGate, Spec.rowInput]
  change IV.encSig S.σ I.d j * (if I.d ≤ (j : ℕ) then _ else 1) = 1
  rw [ite_eq_right h3, IV.encSig, ite_eq_left j.isLt, mul_one]

/-- Instruction d + s reads σ_s φ_s of the source-class limit row. -/
lemma inp_gvar (s : Fin T) (ξ : Fin (I.d + T) → ℝ) :
    inp (fun _ => 1) (Forward.rowGate (I.encoded S φ) (I.d + T)) (I.d + T) (I.d + s) (mv L ξ) =
      S.σ s * φ s fun i => I.limitRow S φ T (S.inputClass s) ξ (Fin.castLE (Nat.add_le_add_left s.isLt.le I.d) i) := by
  have h1 : I.d + (s : ℕ) ≤ I.d + T := by omega
  have h2 : I.d + (s : ℕ) < I.d + T := by omega
  simp only [inp, h1, h2, ↓reduceDIte, ↓reduceIte, one_mul, Forward.rowGate, Spec.rowInput, encoded_inputClass_add]
  have hσ : (I.encoded S φ).σ (I.d + s) = S.σ s := IV.encSig_add S.σ s
  have hgate (u : Fin (I.d + s) → ℝ) : (I.encoded S φ).φ (I.d + s) 0 u = φ s (I.decode (S.inputClass s) u s) := by
    change (if I.d ≤ I.d + s then (fun b => φ b (I.decode (S.inputClass b) u b)) (I.d + s - I.d) else 1) = _
    rw [ite_eq_left (Nat.le_add_right I.d s), Nat.add_sub_cancel_left]
  rw [hσ, hgate]
  unfold limitRow decode
  rw [← IV.encRow_castLE]
  simp only [Fin.is_lt, ↓reduceDIte, Fin.eta]
  rfl

/-- Z^c is affine in ξ with mean (μ^c, 0). -/
theorem limitRow_affine (c : C) :
    ∃ B : Fin (I.d + T) → Fin (I.d + T) → ℝ, ∀ ξ, I.limitRow S φ T c ξ = Fin.append (I.classMean c) 0 + mv B ξ := by
  refine ⟨fun a b => if h : (a : ℕ) < I.d then ∑ l, I.classLoading c ⟨a, h⟩ l * L (Fin.castAdd T l) b
    else if (I.encoded S φ).outputClass a = c then L a b else 0, fun ξ => funext fun a => ?_⟩
  refine Fin.addCases (fun j => ?_) (fun t => ?_) a
  · rw [limitRow_input, Pi.add_apply, Fin.append_left]
    congr 1
    simp only [mv, Fin.val_castAdd, j.isLt, ↓reduceDIte, Fin.eta, mul_sum, sum_mul]
    rw [sum_comm]
    exact sum_congr rfl fun b _ => sum_congr rfl fun l _ => by ring
  · have h : ¬ (I.d + (t : ℕ) < I.d) := by omega
    rw [limitRow_gvar, Pi.add_apply, Fin.append_right, Pi.zero_apply, zero_add]
    simp only [mv, Fin.val_natAdd, h, ↓reduceDIte, encoded_outputClass_add]
    split_ifs <;> simp

variable [Fintype C] {S φ} {Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
  (hT : TestClass (I.encoded S φ).mat (fun _ => false) (fun _ => 1) (Forward.rowGate (I.encoded S φ) (I.d + T)) 1 Tc)
  (P : Forward.MeasProgram (I.encoded S φ) (I.d + T))
include hT P

/-- `eqn:extendedMuSigmaCDC` [L:3806] for Z^c: Cov(v) = Σ^c, v uncorrelated with the G-vars, and
    E Z^c_s Z^c_t = σ_s σ_t E φ_s φ_t(Z^(c')) for two class-c uses of one matrix (c' its source class), else 0. -/
theorem limitRow_cov (hf : S.Forward T) :
    (∀ (c : C) (i j : Fin I.d), ∫ ξ, (I.limitRow S φ T c ξ (Fin.castAdd T i) - I.classMean c i) *
      (I.limitRow S φ T c ξ (Fin.castAdd T j) - I.classMean c j) ∂stdPi (I.d + T) =
        ∑ l, I.classLoading c i l * I.classLoading c j l) ∧
    (∀ (c : C) (i : Fin I.d) (t : Fin T), ∫ ξ, (I.limitRow S φ T c ξ (Fin.castAdd T i) - I.classMean c i) *
      I.limitRow S φ T c ξ (Fin.natAdd I.d t) ∂stdPi (I.d + T) = 0) ∧
    ∀ (c : C) (s t : Fin T), ∫ ξ, I.limitRow S φ T c ξ (Fin.natAdd I.d s) * I.limitRow S φ T c ξ (Fin.natAdd I.d t)
      ∂stdPi (I.d + T) = if S.outputClass s = c ∧ S.mat s = S.mat t then S.σ s * S.σ t *
        ∫ ξ, φ s (fun i => I.limitRow S φ T (S.inputClass s) ξ (Fin.castLE (Nat.add_le_add_left s.isLt.le I.d) i)) *
          φ t (fun i => I.limitRow S φ T (S.inputClass t) ξ (Fin.castLE (Nat.add_le_add_left t.isLt.le I.d) i))
          ∂stdPi (I.d + T) else 0 := by
  have hK := Forward.integral_refFactor_mul _ P hT
  have hin (l l' : Fin I.d) : ∫ ξ, mv L ξ (Fin.castAdd T l) * mv L ξ (Fin.castAdd T l') ∂stdPi (I.d + T) =
      if l = l' then 1 else 0 := by
    rw [hK]
    by_cases h : l = l'
    · subst h
      simp [Forward.refGram, limGram, inp_seed]
    · rw [ite_eq_right h, ite_eq_right fun hc => h ((Fin.natAdd_inj S.M).1 ?_)]
      simp only [Fin.val_castAdd, encoded_mat_seed] at hc
      exact hc
  have hx (l : Fin I.d) (t : Fin T) :
      ∫ ξ, mv L ξ (Fin.castAdd T l) * mv L ξ (Fin.natAdd I.d t) ∂stdPi (I.d + T) = 0 := by
    rw [hK, ite_eq_right fun hc => IV.natAdd_ne_castAdd l (S.mat t) ?_]
    simp only [Fin.val_castAdd, Fin.val_natAdd, encoded_mat_seed, encoded_mat_add] at hc
    exact hc
  refine ⟨fun c i j => ?_, fun c i t => ?_, fun c s t => ?_⟩
  · simp only [limitRow_input, add_sub_cancel_left]
    rw [Gram.integral_sum_mul_sum _ _ _ _ fun _ _ => IV.integrable_mv_mul _ _ _]
    simp only [hin, mul_ite, mul_one, mul_zero, sum_ite_eq, mem_univ, ite_true]
  · simp only [limitRow_input, add_sub_cancel_left, limitRow_gvar, mul_ite, mul_zero]
    split_ifs
    · rw [IV.integral_sum_mul _ _ _ fun _ => IV.integrable_mv_mul _ _ _]
      exact sum_eq_zero fun l _ => by rw [hx, mul_zero]
    · exact integral_zero _ _
  · simp only [limitRow_gvar]
    have hout (h : S.mat s = S.mat t) : S.outputClass t = S.outputClass s := by
      simp only [Spec.outputClass, hf s s.isLt, hf t t.isLt, h, Bool.false_eq_true, ↓reduceIte]
    by_cases hst : S.outputClass s = c ∧ S.outputClass t = c
    · simp only [hst.1, hst.2, ↓reduceIte, true_and]
      have hmat : (I.encoded S φ).mat (Fin.natAdd I.d s) = (I.encoded S φ).mat (Fin.natAdd I.d t) ↔
          S.mat s = S.mat t := by
        simp only [Fin.val_natAdd, encoded_mat_add]
        exact (Fin.castAdd_injective _ _).eq_iff
      rw [hK, if_congr hmat rfl rfl]
      split_ifs
      · rw [Forward.refGram, limGram, ← integral_const_mul]
        refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
        simp only [Fin.val_natAdd, inp_gvar]
        ring
      · rfl
    · rw [ite_eq_right fun h => hst ⟨h.1, (hout h.2).trans h.1⟩]
      rcases not_and_or.1 hst with h | h <;> simp [h]

/-- The ratio-free limit of the encoded program is TP1's expectation E ψ(Z^c). -/
theorem realLimit_encoded_eq (hf : S.Forward T) (c : C) {ψ : (Fin (I.d + T) → ℝ) → ℝ} (hψ : Measurable ψ) :
    (I.encoded S φ).realLimit (fun _ => 1) c (I.encodedTest c ψ) = ∫ ξ, ψ (I.limitRow S φ T c ξ) ∂stdPi (I.d + T) :=
  Forward.realLimit_eq_referenceMean _ P hT (I.encoded_forward S φ hf) c (I.measurable_encodedTest c hψ)

/-- Tests whose class-c encoding lies in the test class are integrable against Z^c. -/
theorem integrable_limitRow (c : C) {ψ : (Fin (I.d + T) → ℝ) → ℝ} (hψm : Measurable ψ)
    (hψ : Tc (I.d + T) (Forward.classTest (I.encoded S φ) c (I.encodedTest c ψ))) :
    Integrable (fun ξ => ψ (I.limitRow S φ T c ξ)) (stdPi (I.d + T)) :=
  Forward.integrable_classTest _ P hT c (I.measurable_encodedTest c hψm) hψ

end GaussianInputs

end TensorEngine.VardimReal
