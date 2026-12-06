/- The activated hidden Gram and the cross-expert output Gram at initialization. -/
import Mathlib.Probability.ProductMeasure
import TensorEngine.Proofs.TopKLimit.MoeTopkInit.GaussianRows
import TensorEngine.Proofs.TopKLimit.MoeTopkInit.Stream
import TensorEngine.Proofs.TopKLimit.MoeTopkInit.RoutedGram

open MeasureTheory ProbabilityTheory Filter Topology Matrix
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.TopKLimit

open Programs

variable {N B n : ℕ}

private abbrev ExpertW (N n : ℕ) := Fin N → Fin n → Fin n → ℝ
private abbrev PastW (N n : ℕ) := (Fin n → Fin 2 → ℝ) × ExpertW N n

private def expertLaw (N n : ℕ) : Measure (ExpertW N n) :=
  Measure.pi fun _ : Fin N => Limits.weightLaw n n

private instance : IsProbabilityMeasure (expertLaw N n) := by
  unfold expertLaw
  infer_instance

private def pastLaw (N n : ℕ) : Measure (PastW N n) :=
  (Limits.weightLaw n 2).prod (expertLaw N n)

private instance : IsProbabilityMeasure (pastLaw N n) := by
  unfold pastLaw
  infer_instance

private lemma map_past_output (N n : ℕ) :
    (moeLaw N n).map (fun θ => ((wU θ, wW θ), wW2 θ)) = (pastLaw N n).prod (expertLaw N n) := by
  let U := Limits.weightLaw n 2
  let Q := Limits.weightLaw N n
  let W := expertLaw N n
  let V := stdPi n
  have ht : (W.prod (W.prod V)).map (Prod.map id Prod.fst) = W.prod W := by
    rw [← Measure.map_prod_map _ _ measurable_id measurable_fst, Measure.map_id, Measure.map_fst_prod,
      measure_univ, one_smul]
  have hq : (Q.prod (W.prod (W.prod V))).map ((Prod.map id Prod.fst) ∘ Prod.snd) = W.prod W := by
    rw [← Measure.map_map (measurable_id.prodMap measurable_fst) measurable_snd, Measure.map_snd_prod,
      measure_univ, one_smul, ht]
  have hp := measurePreserving_prodAssoc U W W
  change (U.prod (Q.prod (W.prod (W.prod V)))).map
    (MeasurableEquiv.prodAssoc.symm ∘ Prod.map id ((Prod.map id Prod.fst) ∘ Prod.snd)) = _
  rw [← Measure.map_map MeasurableEquiv.prodAssoc.symm.measurable
    (measurable_id.prodMap ((measurable_id.prodMap measurable_fst).comp measurable_snd)),
    ← Measure.map_prod_map _ _ measurable_id ((measurable_id.prodMap measurable_fst).comp measurable_snd),
    Measure.map_id, hq]
  exact hp.symm.map_eq

private lemma map_input_expert (e : Fin N) :
    (pastLaw N n).map (fun q => (q.1, q.2 e)) =
      (Limits.weightLaw n 2).prod (Limits.weightLaw n n) := by
  change ((Limits.weightLaw n 2).prod (expertLaw N n)).map
    (Prod.map id (fun W : ExpertW N n => W e)) = _
  rw [← Measure.map_prod_map _ _ measurable_id (measurable_pi_apply e), Measure.map_id]
  exact congrArg ((Limits.weightLaw n 2).prod) (measurePreserving_eval _ e).map_eq

private lemma stdG_curry {I J : Type*} [Fintype I] [Fintype J] :
    (stdG (I × J)).map (MeasurableEquiv.curry I J ℝ) =
      Measure.pi (fun _ : I => stdG J) := by
  simpa only [Measure.infinitePi_eq_pi, stdG] using
    (Measure.infinitePi_map_curry (fun (_ : I) (_ : J) => gaussianReal 0 1))

/-- Turn fresh output-row noise into the original expert-major organization of the weights. -/
private def expertLayout (z : Fin n → (Fin N × Fin n → ℝ)) : ExpertW N n :=
  fun e i j => z i (e, j)

private lemma map_expertLayout (N n : ℕ) :
    (Measure.pi fun _ : Fin n => stdG (Fin N × Fin n)).map expertLayout = expertLaw N n := by
  let a := MeasurableEquiv.curry (Fin n) (Fin N × Fin n) ℝ
  let b := MeasurableEquiv.curry (Fin N) (Fin n × Fin n) ℝ
  let c := MeasurableEquiv.curry (Fin n) (Fin n) ℝ
  let e : (Fin N × (Fin n × Fin n)) ≃ (Fin n × (Fin N × Fin n)) :=
    ⟨fun p => (p.2.1, p.1, p.2.2), fun p => (p.2.1, p.1, p.2.2), fun _ => rfl, fun _ => rfl⟩
  let reindex := MeasurableEquiv.piCongrLeft (fun _ => ℝ) e.symm
  have hr : (stdG (Fin n × (Fin N × Fin n))).map reindex = stdG (Fin N × (Fin n × Fin n)) :=
    (measurePreserving_piCongrLeft (fun _ => gaussianReal 0 1) e.symm).map_eq
  have hm : Measurable (expertLayout (N := N) (n := n)) := by unfold expertLayout; fun_prop
  have hcm : Measurable (fun p : Fin N → Fin n × Fin n → ℝ => fun i => c (p i)) :=
    measurable_pi_iff.mpr fun i => c.measurable.comp (measurable_pi_apply i)
  have hfun : expertLayout ∘ a =
      ((fun p : Fin N → Fin n × Fin n → ℝ => fun i => c (p i)) ∘ b) ∘ reindex := rfl
  rw [← stdG_curry, Measure.map_map hm a.measurable, hfun,
    ← Measure.map_map (hcm.comp b.measurable) reindex.measurable, hr,
    ← Measure.map_map hcm b.measurable, stdG_curry,
    Measure.pi_map_pi (fun _ => c.measurable.aemeasurable)]
  simp_rw [show (stdG (Fin n × Fin n)).map c = Limits.weightLaw n n from stdG_curry]
  rfl

private def inputProj (act : ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ) (U : Fin n → Fin 2 → ℝ) :
    Matrix (Fin B) (Fin n) ℝ :=
  Matrix.of fun b i => act (∑ l, U i l * xs b l) / Real.sqrt n

private def hidden (act : ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ) (q : PastW N n)
    (e : Fin N) (b : Fin B) (i : Fin n) : ℝ :=
  act ((inputProj act xs q.1 *ᵥ q.2 e i) b)

private lemma hidden_eq (act : ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ) (θ : MoeW N n)
    (e : Fin N) (b : Fin B) (i : Fin n) :
    hidden act xs (wU θ, wW θ) e b i = act (moeH2 act θ (xs b) e i) := by
  unfold hidden inputProj moeH2 moeH moeH1
  simp only [Ops.linear, Ops.dot_eq, mul_one, Matrix.mulVec, dotProduct, Matrix.of_apply,
    Finset.sum_mul, one_div]
  congr 1
  apply Finset.sum_congr rfl
  intro j _
  ring

private lemma pl_act_coord {act : ℝ → ℝ} {L : NNReal} (hact : LipschitzWith L act) (b : Fin B) :
    Limits.PseudoLipschitz (fun z : Fin B → ℝ => act (z b)) (L : ℝ) 0 := by
  intro z y
  simp only [pow_zero, mul_one]
  have h := hact.dist_le_mul (z b) (y b)
  rw [Real.dist_eq, Real.dist_eq] at h
  exact h.trans (mul_le_mul_of_nonneg_left
    (by simpa [Real.norm_eq_abs] using norm_le_pi_norm (z - y) b) L.coe_nonneg)

private lemma inputProj_gram_cvp {act : ℝ → ℝ} {L : NNReal} (hact : LipschitzWith L act)
    (xs : Fin B → Fin 2 → ℝ) (R : Fin B → Fin B → ℝ)
    (hR : ∀ b b', streamKer act xs b b' = ∑ l, R b l * R b' l) (i j : Fin B) :
    CvP (fun n => Limits.weightLaw n 2)
      (fun n U => (inputProj act xs U * (inputProj act xs U).transpose) i j)
      ((Matrix.of R * (Matrix.of R).transpose) i j) := by
  change CvP (fun n => Limits.weightLaw n 2) _ (∑ l, R i l * R j l)
  have h : CvP (fun n => Limits.weightLaw n 2)
      (fun n U => (1 / (n : ℝ)) * ∑ a,
        act (∑ l, U a l * xs i l) * act (∑ l, U a l * xs j l))
      (streamKer act xs i j) := streamGram_input_inProb hact xs i j
  rw [← hR i j]
  refine CvP.congr (fun n U => ?_) h
  simp only [inputProj, Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply,
    div_mul_div_comm, Real.mul_self_sqrt (Nat.cast_nonneg n), ← Finset.sum_div]
  ring

private theorem hiddenGram_cvp {act : ℝ → ℝ} {L : NNReal} (hact : LipschitzWith L act)
    (xs : Fin B → Fin 2 → ℝ) (R : Fin B → Fin B → ℝ)
    (hR : ∀ b b', streamKer act xs b b' = ∑ l, R b l * R b' l) (e : Fin N) (b b' : Fin B) :
    CvP (pastLaw N) (fun n q => (∑ i, hidden act xs q e b i * hidden act xs q e b' i) / n)
      (memberKer act R b b') := by
  have hc := hact.continuous
  have hA (n : ℕ) : Measurable (inputProj act xs (n := n)) := by
    refine measurable_pi_iff.mpr fun b => measurable_pi_iff.mpr fun i => ?_
    simp only [inputProj, Matrix.of_apply]
    fun_prop
  have hψ := PseudoLipschitz.mul' (pl_act_coord hact b) (pl_act_coord hact b')
  have h := gaussianRows_cvp (Ω := fun n => Fin n → Fin 2 → ℝ) (α := Fin)
    (P := fun n => Limits.weightLaw n 2) (fun n => inputProj act xs (n := n)) hA (Matrix.of R)
    (inputProj_gram_cvp hact xs R hR) hψ
  have hx (n : ℕ) : Measurable (fun q : PastW N n => (q.1, q.2 e)) :=
    measurable_fst.prodMk ((measurable_pi_apply e).comp measurable_snd)
  have he := CvP.transport (μ' := pastLaw N) (f := fun n (q : PastW N n) => (q.1, q.2 e))
    hx (fun n => map_input_expert (n := n) e) h
  exact he

private def outputProj (act : ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ)
    (tag : Fin 2 → Fin N × Fin B) (q : PastW N n) : Matrix (Fin 2) (Fin N × Fin n) ℝ :=
  Matrix.of fun b a => if a.1 = (tag b).1 then hidden act xs q a.1 (tag b).2 a.2 / Real.sqrt n else 0

private lemma outputProj_apply (act : ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ)
    (tag : Fin 2 → Fin N × Fin B) (q : PastW N n) (z : Fin N × Fin n → ℝ) (b : Fin 2) :
    (outputProj act xs tag q *ᵥ z) b =
      ∑ i, (hidden act xs q (tag b).1 (tag b).2 i / Real.sqrt n) * z ((tag b).1, i) := by
  simp only [outputProj, Matrix.of_apply, Matrix.mulVec, dotProduct, Fintype.sum_prod_type, ite_mul, zero_mul]
  rw [Finset.sum_eq_single (tag b).1]
  · simp
  · intro j _ hj
    simp [hj]
  · simp

private lemma outputProj_gram (act : ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ)
    (tag : Fin 2 → Fin N × Fin B) (q : PastW N n) (i j : Fin 2) :
    (outputProj act xs tag q * (outputProj act xs tag q).transpose) i j =
      if (tag i).1 = (tag j).1 then
        (∑ l, hidden act xs q (tag i).1 (tag i).2 l * hidden act xs q (tag i).1 (tag j).2 l) / n
      else 0 := by
  simp only [outputProj, Matrix.mul_apply, Matrix.of_apply, Matrix.transpose_apply, Fintype.sum_prod_type,
    ite_mul, mul_ite, mul_zero, zero_mul]
  rw [Finset.sum_eq_single (tag i).1]
  · by_cases h : (tag i).1 = (tag j).1
    · simp [h, div_mul_div_comm, Real.mul_self_sqrt (Nat.cast_nonneg n), ← Finset.sum_div]
    · simp [h]
  · intro u _ hu
    simp [hu]
  · simp

/-- Member output Gram entries converge to a diagonal-in-expert kernel. -/
theorem expertGram_inProb {act : ℝ → ℝ} {L : NNReal} (hact : LipschitzWith L act)
    (xs : Fin B → Fin 2 → ℝ) (R : Fin B → Fin B → ℝ)
    (hR : ∀ b b', streamKer act xs b b' = ∑ l, R b l * R b' l)
    (b b' : Fin B) (e f : Fin N) :
    Programs.CvP (moeLaw N) (fun _ θ => expertGram act xs b b' θ e f)
      (if e = f then memberKer act R b b' else 0) := by
  let tag : Fin 2 → Fin N × Fin B := ![(e,b), (f,b')]
  let A (n : ℕ) := outputProj act xs (n := n) tag
  let K : Matrix (Fin 2) (Fin 2) ℝ := Matrix.of fun i j =>
    if (tag i).1 = (tag j).1 then memberKer act R (tag i).2 (tag j).2 else 0
  have hc := hact.continuous
  have hA (n : ℕ) : Measurable (A n) := by
    refine measurable_pi_iff.mpr fun i => measurable_pi_iff.mpr fun a => ?_
    by_cases h : a.1 = (tag i).1
    · simp only [A, outputProj, Matrix.of_apply, if_pos h, hidden, inputProj, Matrix.mulVec, dotProduct]
      fun_prop
    · simp only [A, outputProj, Matrix.of_apply, if_neg h]
      exact measurable_const
  have hv (i j : Fin 2) : CvP (pastLaw N) (fun n q => (A n q * (A n q).transpose) i j) (K i j) := by
    by_cases h : (tag i).1 = (tag j).1
    · simp only [K, Matrix.of_apply, if_pos h]
      refine CvP.congr (fun n q => ?_) (hiddenGram_cvp hact xs R hR (tag i).1 (tag i).2 (tag j).2)
      simp [A, outputProj_gram, h]
    · simp only [K, Matrix.of_apply, if_neg h]
      refine CvP.congr (fun n q => ?_) (CvP.const 0)
      simp [A, outputProj_gram, h]
  have hK := CLT.gram_limit_posSemidef A hv
  let T := CFC.sqrt K
  have hT : T * T.transpose = K := CLT.sqrt_mul_transpose hK
  have hψ := PseudoLipschitz.mul' (pseudoLipschitz_coord (0 : Fin 2)) (pseudoLipschitz_coord (1 : Fin 2))
  have hlaw := gaussianRows_cvp A hA T (fun i j => by rw [hT]; exact hv i j) hψ
  have hmean : ∫ z, (T *ᵥ z) 0 * (T *ᵥ z) 1 ∂stdPi 2 = K 0 1 := by
    change (∫ z, (fun v : Fin 2 → ℝ => v 0 * v 1) (T *ᵥ z) ∂stdG (Fin 2)) = _
    have ht := Blocks.integral_mulVec_stdG T (fun v : Fin 2 → ℝ => v 0 * v 1)
      hψ.continuous.measurable
    rw [hT] at ht
    refine ht.trans ?_
    have hm (i : Fin 2) : (∫ x, x i ∂multivariateGaussian 0 K) = 0 := by
      change (∫ x, (EuclideanSpace.proj (𝕜 := ℝ) i) x ∂multivariateGaussian 0 K) = _
      rw [(EuclideanSpace.proj (𝕜 := ℝ) i).integral_comp_id_comm
        (IsGaussian.integrable_id (μ := multivariateGaussian 0 K)), integral_id_multivariateGaussian]
      simp
    have hLp (i : Fin 2) : MemLp (fun x : EuclideanSpace ℝ (Fin 2) => x i) 2 (multivariateGaussian 0 K) :=
      IsGaussian.memLp_dual _ (EuclideanSpace.proj i) 2 (by norm_num)
    have h := covariance_eval_multivariateGaussian (μ := 0) hK (0 : Fin 2) (1 : Fin 2)
    rw [covariance_eq_sub (hLp 0) (hLp 1), hm 0, hm 1, zero_mul, sub_zero] at h
    exact h
  rw [hmean] at hlaw
  let obs n (q : PastW N n × ExpertW N n) :=
    (∑ i : Fin n,
      (A n q.1 *ᵥ fun a => q.2 a.1 i a.2) 0 * (A n q.1 *ᵥ fun a => q.2 a.1 i a.2) 1) / n
  have hm n : Measurable (obs n) := by
    unfold obs Matrix.mulVec dotProduct
    fun_prop
  have hpush n : ((pastLaw N n).prod (Measure.pi fun _ : Fin n => stdG (Fin N × Fin n))).map
      (Prod.map id expertLayout) = (pastLaw N n).prod (expertLaw N n) := by
    rw [← Measure.map_prod_map _ _ measurable_id (by unfold expertLayout; fun_prop), Measure.map_id, map_expertLayout]
  have hpast : CvP (fun n => (pastLaw N n).prod (expertLaw N n)) obs (K 0 1) := by
    intro ε hε
    refine (hlaw ε hε).congr fun n => ?_
    let S := {q | ε ≤ |obs n q - K 0 1|}
    have hs : MeasurableSet S := measurableSet_le measurable_const (((hm n).sub_const (K 0 1)).abs)
    have hmap : Measurable (Prod.map (id : PastW N n → PastW N n) (expertLayout (N := N) (n := n))) :=
      measurable_id.prodMap (by unfold expertLayout; fun_prop)
    change ((pastLaw N n).prod (Measure.pi fun _ : Fin n => stdG (Fin N × Fin n)))
      (Prod.map id expertLayout ⁻¹' S) = ((pastLaw N n).prod (expertLaw N n)) S
    rw [← Measure.map_apply hmap hs, hpush n]
  have hfin := CvP.transport (μ' := moeLaw N) (f := fun _ θ => ((wU θ, wW θ), wW2 θ))
    (fun _ => by unfold wU wW wW2; fun_prop) (map_past_output N) hpast
  change CvP (moeLaw N) _ (K 0 1)
  refine CvP.congr (fun n θ => ?_) hfin
  have hex (g : Fin N) (t : Fin B) (i : Fin n) :
      moeU act θ (xs t) g i =
        ∑ l, (hidden act xs (wU θ, wW θ) g t l / Real.sqrt n) * wW2 θ g i l := by
    simp only [hidden_eq, moeU, Ops.linear, Ops.dot_eq, Finset.sum_mul, one_div, div_eq_mul_inv]
    exact Finset.sum_congr rfl fun _ _ => by ring
  simp only [obs, expertGram, A, outputProj_apply, tag, Matrix.cons_val_zero, Matrix.cons_val_one,
    hex, div_eq_inv_mul, one_mul, mul_one]

end TensorEngine.TopKLimit
