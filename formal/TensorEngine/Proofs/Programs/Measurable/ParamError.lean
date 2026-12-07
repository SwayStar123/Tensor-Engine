/- The parameter error of the smoothing split (P76 (5.33)–(5.34); gap G5a).

   The coefficients a = (c, d) are one function of two Gram functions: Γ (inputs × inputs) and the cross Gram Ξ
   (G-vars × inputs): c = (Γ|_SX)⁻¹Γ_·k and d = (Γ|_SU)⁻¹(Ξ_·k − Σ_j c_j Ξ_·j) (`coefF`). Empirically
   a_n = coefF(Γ_n, w Ξ_n) with w the weight of the opposite-class inputs (`regCoefN_eq_coefF`), in the population
   a_* = coefF(Γ_*, θ_k Ξ_*) (`regCoef_star_eq_coefF`): the scalar multiplies the right-hand side of the d-solve.
   coefF and √q are continuous at the population Grams, so seed tests within some δ > 0 on the same-class and on
   the (opposite class of k) × (class of k) pairs give ‖a_n − a_*‖ < ε′ and |√q_n − √q_*| < ε′ (`exists_param_tol`,
   continuity in place of Lemma 3.1's explicit constants). -/
import TensorEngine.Proofs.Programs.Measurable.ParamSplit
import TensorEngine.Proofs.Programs.Measurable.SeedGood
import TensorEngine.Proofs.Programs.Measurable.TestClass

open Finset Matrix MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

/-- **ε–δ in two Gram functions**, each read below K. -/
theorem exists_delta_of_continuousAt₂ {E : Type*} [PseudoMetricSpace E] {K : ℕ}
    {F : (ℕ → ℕ → ℝ) → (ℕ → ℕ → ℝ) → E}
    (hF : ∀ Γ Γ' Ξ Ξ', (∀ a < K, ∀ b < K, Γ a b = Γ' a b ∧ Ξ a b = Ξ' a b) → F Γ Ξ = F Γ' Ξ')
    {Γ₀ Ξ₀ : ℕ → ℕ → ℝ}
    (hc : ContinuousAt (fun p => F p.1 p.2) (gramExt K (gramRestr K Γ₀), gramExt K (gramRestr K Ξ₀)))
    {ε : ℝ} (hε : 0 < ε) :
    ∃ δ > 0, ∀ Γ Ξ, (∀ a < K, ∀ b < K, |Γ a b - Γ₀ a b| < δ ∧ |Ξ a b - Ξ₀ a b| < δ) →
      dist (F Γ Ξ) (F Γ₀ Ξ₀) < ε := by
  have hext : ∀ Γ Ξ, F (gramExt K (gramRestr K Γ)) (gramExt K (gramRestr K Ξ)) = F Γ Ξ := fun Γ Ξ =>
    hF _ _ _ _ fun a ha b hb => ⟨gramExt_restr K ha hb, gramExt_restr K ha hb⟩
  have hc' : ContinuousAt ((fun p : (ℕ → ℕ → ℝ) × (ℕ → ℕ → ℝ) => F p.1 p.2) ∘ Prod.map (gramExt K) (gramExt K))
      (gramRestr K Γ₀, gramRestr K Ξ₀) :=
    ContinuousAt.comp (x := (gramRestr K Γ₀, gramRestr K Ξ₀)) hc
      ((continuous_gramExt K).prodMap (continuous_gramExt K)).continuousAt
  obtain ⟨δ, hδ, h⟩ := Metric.continuousAt_iff.1 hc' ε hε
  refine ⟨δ, hδ, fun Γ Ξ hΓ => ?_⟩
  have hd : dist (gramRestr K Γ, gramRestr K Ξ) (gramRestr K Γ₀, gramRestr K Ξ₀) < δ := by
    rw [Prod.dist_eq, max_lt_iff]
    exact ⟨(dist_pi_lt_iff hδ).2 fun p => by simpa [gramRestr, Real.dist_eq] using (hΓ p.1 p.1.2 p.2 p.2.2).1,
      (dist_pi_lt_iff hδ).2 fun p => by simpa [gramRestr, Real.dist_eq] using (hΓ p.1 p.1.2 p.2 p.2.2).2⟩
  have := h hd
  simp only [Function.comp_apply, Prod.map] at this
  rwa [hext, hext] at this

/-- solveMat depends only on the Gram entries on S and on b on S. -/
lemma solveMat_congr {S : Finset ℕ} {Γ Γ' : ℕ → ℕ → ℝ} {b b' : ℕ → ℝ} (hΓ : ∀ a ∈ S, ∀ c ∈ S, Γ a c = Γ' a c)
    (hb : ∀ i ∈ S, b i = b' i) : solveMat Γ S b = solveMat Γ' S b' := funext fun j => by
  unfold solveMat
  split_ifs
  · congr 1
    · exact congrArg _ (Matrix.ext fun a c => hΓ _ a.2 _ c.2)
    · exact funext fun i => hb _ i.2
  · rfl

/-- solveMat is linear in the right-hand side. -/
lemma solveMat_mul (Γ : ℕ → ℕ → ℝ) (S : Finset ℕ) (c : ℝ) (b : ℕ → ℝ) (j : ℕ) :
    solveMat Γ S (fun i => c * b i) j = c * solveMat Γ S b j := by
  unfold solveMat
  split_ifs
  · rw [show (fun i : S => c * b i) = c • fun i : S => b i from rfl, mulVec_smul]
    rfl
  · rw [mul_zero]

/-- solveMat is continuous in (Γ, b) where Γ|_S is invertible. -/
lemma continuousAt_solveMat_of {X : Type*} [TopologicalSpace X] {S : Finset ℕ} {Γ : X → ℕ → ℕ → ℝ}
    {b : X → ℕ → ℝ} {x₀ : X} (hΓ : ContinuousAt Γ x₀) (h : detF S (Γ x₀) ≠ 0)
    (hb : ∀ i, ContinuousAt (fun x => b x i) x₀) (j : ℕ) :
    ContinuousAt (fun x => solveMat (Γ x) S (b x) j) x₀ := by
  unfold solveMat
  by_cases hj : j ∈ S
  · simp only [hj, dite_true, mulVec, dotProduct]
    refine tendsto_finsetSum (f := fun (i : S) x => (gramMat (Γ x) S)⁻¹ ⟨j, hj⟩ i * b x i) _ fun i _ => ?_
    exact (((continuous_apply i).comp (continuous_apply ⟨j, hj⟩)).continuousAt.comp
      ((continuousAt_gramMat_inv S h).comp hΓ)).mul (hb i)
  · simp only [hj, dite_false]
    exact continuousAt_const

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) {k : ℕ}
  (ν : Measure (Fin k → ℝ))

/-- The population cross Gram Ξ_*(t, a) = E[G_t x_a]. -/
def crossGram (t a : ℕ) : ℝ := ∫ u, eg u t * inp σ φ k a u ∂ν

/-- d(Γ, Ξ) = (Γ|_SU)⁻¹(Ξ_·k − Σ_(j<k) c_j(Γ) Ξ_·j). -/
def dF (SX SU : Finset ℕ) (k : ℕ) (Γ Ξ : ℕ → ℕ → ℝ) : ℕ → ℝ :=
  solveMat Γ SU fun t => Ξ t k - ∑ j ∈ range k, solveMat Γ SX (fun i => Γ i k) j * Ξ t j

/-- The coefficients a(Γ, Ξ) = (c(Γ), d(Γ, Ξ)) on the retained bases. -/
def coefF (Γ Ξ : ℕ → ℕ → ℝ) : EuclideanSpace ℝ (RegIdx mat tr σ φ ν) :=
  regCoef mat tr σ φ ν (solveMat Γ (retained mat tr σ φ ν (cls mat tr k)) fun i => Γ i k)
    (dF (retained mat tr σ φ ν (cls mat tr k)) (retained mat tr σ φ ν (oppClass mat tr k)) k Γ Ξ)

variable {mat tr σ φ ν}

lemma coefF_congr {Γ Γ' Ξ Ξ' : ℕ → ℕ → ℝ} (h : ∀ a < k + 1, ∀ b < k + 1, Γ a b = Γ' a b ∧ Ξ a b = Ξ' a b) :
    coefF mat tr σ φ ν Γ Ξ = coefF mat tr σ φ ν Γ' Ξ' := by
  have hr : ∀ w, ∀ j ∈ retained mat tr σ φ ν w, j < k + 1 := fun w j hj =>
    Nat.lt_succ_of_lt (mem_range.1 (retained_subset_range w hj))
  have hc : solveMat Γ (retained mat tr σ φ ν (cls mat tr k)) (fun i => Γ i k)
      = solveMat Γ' (retained mat tr σ φ ν (cls mat tr k)) fun i => Γ' i k :=
    solveMat_congr (fun a ha c hc => (h a (hr _ a ha) c (hr _ c hc)).1)
      fun i hi => (h i (hr _ i hi) k k.lt_succ_self).1
  unfold coefF dF
  rw [hc, solveMat_congr (fun a ha c hc => (h a (hr _ a ha) c (hr _ c hc)).1) fun t ht => ?_]
  rw [(h t (hr _ t ht) k k.lt_succ_self).2]
  exact congrArg _ (sum_congr rfl fun j hj =>
    by rw [(h t (hr _ t ht) j (Nat.lt_succ_of_lt (mem_range.1 hj))).2])

lemma continuous_regCoef_of {X : Type*} [TopologicalSpace X] {c d : X → ℕ → ℝ} {x₀ : X}
    (hc : ∀ j, ContinuousAt (fun x => c x j) x₀) (hd : ∀ t, ContinuousAt (fun x => d x t) x₀) :
    ContinuousAt (fun x => regCoef mat tr σ φ ν (c x) (d x)) x₀ := by
  unfold regCoef
  refine (PiLp.continuous_toLp 2 _).continuousAt.comp (continuousAt_pi.2 fun i => ?_)
  cases i with
  | inl j => exact hc j
  | inr t => exact hd t

lemma continuousAt_coefF {Γ₀ Ξ₀ : ℕ → ℕ → ℝ} (hX : detF (retained mat tr σ φ ν (cls mat tr k)) Γ₀ ≠ 0)
    (hU : detF (retained mat tr σ φ ν (oppClass mat tr k)) Γ₀ ≠ 0) :
    ContinuousAt (fun p : (ℕ → ℕ → ℝ) × (ℕ → ℕ → ℝ) => coefF mat tr σ φ ν p.1 p.2) (Γ₀, Ξ₀) := by
  have hfst : ContinuousAt (fun p : (ℕ → ℕ → ℝ) × (ℕ → ℕ → ℝ) => p.1) (Γ₀, Ξ₀) := continuousAt_fst
  have hentry : ∀ a b, ContinuousAt (fun p : (ℕ → ℕ → ℝ) × (ℕ → ℕ → ℝ) => p.1 a b) (Γ₀, Ξ₀) := fun a b =>
    (continuous_entry a b).continuousAt.comp hfst
  have hΞ : ∀ a b, ContinuousAt (fun p : (ℕ → ℕ → ℝ) × (ℕ → ℕ → ℝ) => p.2 a b) (Γ₀, Ξ₀) := fun a b =>
    (continuous_entry a b).continuousAt.comp continuousAt_snd
  have hc : ∀ j, ContinuousAt (fun p : (ℕ → ℕ → ℝ) × (ℕ → ℕ → ℝ) =>
      solveMat p.1 (retained mat tr σ φ ν (cls mat tr k)) (fun i => p.1 i k) j) (Γ₀, Ξ₀) := fun j =>
    continuousAt_solveMat_of hfst hX (fun i => hentry i k) j
  refine continuous_regCoef_of hc fun t => continuousAt_solveMat_of hfst hU (fun i => ?_) t
  exact (hΞ i k).sub (tendsto_finsetSum _ fun j _ => (hc j).mul (hΞ i j))

variable {θ : ℕ → ℝ} {T : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop} (hφm : ∀ a, Measurable (φ a))
  (hT : TestClass mat tr σ φ θ T)
include hφm hT

/-- a_* = coefF(Γ_*, θ_k Ξ_*). -/
lemma regCoef_star_eq_coefF (k : ℕ) :
    regCoef mat tr σ φ (limLaw mat tr σ φ θ k) (cStar mat tr σ φ (limLaw mat tr σ φ θ k))
      (dStar mat tr σ φ θ (limLaw mat tr σ φ θ k)) =
      coefF mat tr σ φ (limLaw mat tr σ φ θ k) (popGram σ φ (limLaw mat tr σ φ θ k))
        (fun t a => θ k * crossGram σ φ (limLaw mat tr σ φ θ k) t a) := by
  set ν := limLaw mat tr σ φ θ k
  set SX := retained mat tr σ φ ν (cls mat tr k)
  have hint : ∀ t a, Integrable (fun u => eg u t * inp σ φ k a u) ν := fun t a =>
    hT.integrable ((measurable_eg k t).mul (measurable_inp hφm k a)) (hT.mul_mem (hT.eg_mem t) (hT.inp_mem a))
  have hb : (fun t => ∫ u, eg u t * resStar mat tr σ φ ν u ∂ν) = fun t =>
      crossGram σ φ ν t k - ∑ j ∈ range k, cStar mat tr σ φ ν j * crossGram σ φ ν t j := funext fun t => by
    have hsum : ∑ j ∈ range k, cStar mat tr σ φ ν j * crossGram σ φ ν t j
        = ∑ j ∈ SX, cStar mat tr σ φ ν j * crossGram σ φ ν t j :=
      (sum_subset (retained_subset_range _) fun j _ hj => by rw [cStar, solveMat_of_not_mem hj, zero_mul]).symm
    simp only [resStar, mul_sub, Finset.mul_sum]
    rw [integral_sub (hint t k) (integrable_finsetSum _ fun j _ => (hint t j).const_mul _ |>.congr
      (Eventually.of_forall fun u => by ring)), integral_finsetSum _ fun j _ => (hint t j).const_mul _ |>.congr
      (Eventually.of_forall fun u => by ring), hsum]
    refine congrArg _ (sum_congr rfl fun j _ => ?_)
    rw [crossGram, ← integral_const_mul]
    exact integral_congr_ae (Eventually.of_forall fun u => by ring)
  rw [coefF, dF, dStar]
  congr 1
  funext j
  refine congrArg (fun b => solveMat _ _ b j) (funext fun t => ?_)
  rw [congrFun hb t, mul_sub, mul_sum]
  exact congrArg _ (sum_congr rfl fun i _ => by
    unfold cStar
    ring)

omit hφm hT

/-- a_n = coefF(Γ_n, w Ξ_n) with the empirical Gram and cross Gram of the prefix. -/
lemma regCoefN_eq_coefF {n : ℕ} {X : GenX.InMap} (w : ℝ) (f : Fin n → Fin k → ℝ) :
    regCoefN mat tr σ φ ν X w f = coefF mat tr σ φ ν
      (fun a b => ip (GenX.xin X (GenX.resGen mat tr X k f) a) (GenX.xin X (GenX.resGen mat tr X k f) b))
      (fun t a => w * ip (GenX.colOf (GenX.resGen mat tr X k f) t) (GenX.xin X (GenX.resGen mat tr X k f) a)) := by
  rw [regCoefN, coefF, dF]
  congr 1
  funext t
  unfold dReg solveOn
  rw [← solveMat_mul]
  refine congrArg (fun b => solveMat _ _ b t) (funext fun s => ?_)
  have hsub : ∀ w a b : Fin n → ℝ, ip w (a - b) = ip w a - ip w b := fun w a b => (ip_sub_right w a b).symm
  rw [hsub, ip_sum_right, mul_sub, mul_sum]
  simp only [ip_smul_right]
  exact congrArg _ (sum_congr rfl fun i _ => by ring)

variable (mat tr k) in
/-- The seed cross Gram of M1: Ξ on (opposite class of k) × (class of k), Ξ₀ elsewhere. -/
def blockCross (Ξ Ξ₀ : ℕ → ℕ → ℝ) (t a : ℕ) : ℝ :=
  if cls mat tr t = oppClass mat tr k ∧ cls mat tr a = cls mat tr k then Ξ t a else Ξ₀ t a

/-- The coefficients read only the same-class Gram pairs and the cross pairs of `blockCross`. -/
lemma coefF_block (Γ Ξ Ξ₀ : ℕ → ℕ → ℝ) :
    coefF mat tr σ φ ν (blockGram mat tr σ φ ν Γ) (blockCross mat tr k Ξ Ξ₀) = coefF mat tr σ φ ν Γ Ξ := by
  set SX := retained mat tr σ φ ν (cls mat tr k)
  set SU := retained mat tr σ φ ν (oppClass mat tr k)
  have hb : ∀ {w} {a b}, a ∈ retained mat tr σ φ ν w → b ∈ retained mat tr σ φ ν w →
      blockGram mat tr σ φ ν Γ a b = Γ a b := fun ha hb =>
    if_pos ((mem_retained_iff.1 ha).2.1.trans (mem_retained_iff.1 hb).2.1.symm)
  have hc : solveMat (blockGram mat tr σ φ ν Γ) SX (fun i => blockGram mat tr σ φ ν Γ i k)
      = solveMat Γ SX fun i => Γ i k :=
    solveMat_congr (fun a ha c hc => hb ha hc) fun i hi => if_pos (mem_retained_iff.1 hi).2.1
  unfold coefF dF
  rw [hc, solveMat_congr (fun a ha c hc => hb ha hc) fun t ht => ?_]
  have htU := (mem_retained_iff.1 ht).2.1
  rw [blockCross, if_pos ⟨htU, rfl⟩]
  refine congrArg _ (sum_congr rfl fun j _ => ?_)
  by_cases hj : j ∈ SX
  · rw [blockCross, if_pos ⟨htU, (mem_retained_iff.1 hj).2.1⟩]
  · rw [solveMat_of_not_mem hj, zero_mul, zero_mul]

include hφm hT in
/-- **The parameter tolerance** (P76 (5.33), by continuity): same-class Grams within some δ > 0 of the population
    ones and (opposite class of k) × (class of k) cross Grams within δ of θ_k times the population ones, below k + 1,
    give ‖a(Γ, Ξ) − a_*‖ < ε′ and |√q(Γ) − √q_*| < ε′. -/
theorem exists_param_tol (k : ℕ) {ε' : ℝ} (hε' : 0 < ε') :
    ∃ δ > 0, ∀ Γ Ξ : ℕ → ℕ → ℝ,
      (∀ a < k + 1, ∀ b < k + 1, cls mat tr a = cls mat tr b →
        |Γ a b - popGram σ φ (limLaw mat tr σ φ θ k) a b| < δ) →
      (∀ t < k + 1, ∀ a < k + 1, cls mat tr t = oppClass mat tr k → cls mat tr a = cls mat tr k →
        |Ξ t a - θ k * crossGram σ φ (limLaw mat tr σ φ θ k) t a| < δ) →
      ‖coefF mat tr σ φ (limLaw mat tr σ φ θ k) Γ Ξ - regCoef mat tr σ φ (limLaw mat tr σ φ θ k)
        (cStar mat tr σ φ (limLaw mat tr σ φ θ k)) (dStar mat tr σ φ θ (limLaw mat tr σ φ θ k))‖ < ε' ∧
      |√(qF (retained mat tr σ φ (limLaw mat tr σ φ θ k) (cls mat tr k)) k Γ)
        - √(qStar mat tr σ φ (limLaw mat tr σ φ θ k))| < ε' := by
  set ν := limLaw mat tr σ φ θ k
  set SX := retained mat tr σ φ ν (cls mat tr k)
  have hL2 := hT.memLp_inp (k := k) hφm
  have hk : ∀ w, retained mat tr σ φ ν w ⊆ range (k + 1) := fun w =>
    (retained_subset_range w).trans (range_subset_range.2 k.le_succ)
  have hdet : ∀ w, detF (retained mat tr σ φ ν w) (gramExt (k + 1) (gramRestr (k + 1) (popGram σ φ ν))) ≠ 0 :=
    fun w => by
      rw [detF, gramMat_ext_restr _ (hk w)]
      exact (isUnit_det_gramMat_retained hL2 subset_rfl).ne_zero
  obtain ⟨δ₁, hδ₁, h₁⟩ := exists_delta_of_continuousAt₂ (K := k + 1) (F := coefF mat tr σ φ ν)
    (fun _ _ _ _ h => coefF_congr h) (continuousAt_coefF (hdet _) (hdet _)) hε'
  obtain ⟨δ₂, hδ₂, h₂⟩ := exists_delta_of_continuousAt (K := k + 1) (F := fun Γ => √(qF SX k Γ))
    (fun Γ Γ' h => congrArg Real.sqrt (readsBelow_qF SX (retained_subset_range _) Γ Γ' h))
    (Real.continuous_sqrt.continuousAt.comp (continuousAt_qF SX (hdet _) k)) hε'
  refine ⟨min δ₁ δ₂, lt_min hδ₁ hδ₂, fun Γ Ξ hΓ hΞ => ?_⟩
  -- the pairs the coefficients and q do not read enter at their population values
  set Ξ₀ : ℕ → ℕ → ℝ := fun t a => θ k * crossGram σ φ ν t a
  have hblk : ∀ a < k + 1, ∀ b < k + 1, |blockGram mat tr σ φ ν Γ a b - popGram σ φ ν a b| < min δ₁ δ₂ ∧
      |blockCross mat tr k Ξ Ξ₀ a b - Ξ₀ a b| < min δ₁ δ₂ := fun a ha b hb => by
    refine ⟨?_, ?_⟩
    · by_cases hc : cls mat tr a = cls mat tr b
      · simpa only [blockGram, hc, ite_true] using hΓ a ha b hb hc
      · simpa only [blockGram, hc, ite_false, sub_self, abs_zero] using lt_min hδ₁ hδ₂
    · by_cases hc : cls mat tr a = oppClass mat tr k ∧ cls mat tr b = cls mat tr k
      · simpa only [blockCross, hc, and_self, ite_true] using hΞ a ha b hb hc.1 hc.2
      · simpa only [blockCross, hc, ite_false, sub_self, abs_zero] using lt_min hδ₁ hδ₂
  refine ⟨?_, ?_⟩
  · rw [regCoef_star_eq_coefF hφm hT k, ← dist_eq_norm, ← coefF_block Γ Ξ Ξ₀]
    exact h₁ _ _ fun a ha b hb => ⟨(hblk a ha b hb).1.trans_le (min_le_left _ _),
      (hblk a ha b hb).2.trans_le (min_le_left _ _)⟩
  · rw [qStar_eq_qF hL2, ← qF_blockGram Γ]
    exact h₂ _ fun a ha b hb => (hblk a ha b hb).1.trans_le (min_le_right _ _)

end TensorEngine.Programs.Measurable
