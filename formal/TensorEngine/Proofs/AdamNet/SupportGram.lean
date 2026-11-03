/- Gram positivity in the frozen limit: the tools of the init-structure argument
   (step-0 gradient Grams of the transformer: `Transformer/InitPos.lean`).

   * `gram_pos_of_corr`: Σ_pq E[L_p L_q] E[R_p R_q] > 0 as soon as L correlates with a unit-variance g and the
     correlation vector b = E[L g] gives E[(Σ_p b_p R_p)²] > 0 (E[LLᵀ] ⪰ b bᵀ, and E[LLᵀ] − b bᵀ, E[RRᵀ] are PSD).
   * Gaussian second moments: positive for a pseudo-Lipschitz function that is not constant (`integral_sq_pos_of_ne`),
     not decreased by an uncorrelated term (`integral_sq_le_add`).
   * GenX: `pivot_ne_of_span`: the limit pivot of a use is nonzero when its limit input is L²-far from the span of the
     inputs of the earlier uses of its class (Gram-Schmidt in L², `pivot_sq_eq`, `dir_mem_span`);
     `integral_mul_zG_eq_zero`: a use with no earlier opposite-class use is a combination of its class's coordinates
     (Ẑ, `zG_decomp`), so it is uncorrelated with every function that does not read them.
   * AdamNet, step-0 uses of one matrix: the limit input of a slot is its row function (`inpM_star`); a forward use with
     no earlier transposed use is uncorrelated with what the forward uses do not move (`integral_mul_use0`); a nonzero
     combination of a nonconstant function of distinct G-vars of nonzero pivot moves (`exists_ne_sum_uStar`); pivots
     from L² independence of the inputs (`pivot_use0_ne`). -/
import TensorEngine.Proofs.AdamNet.Support
import TensorEngine.Proofs.Programs.General.X.MLinPivot

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open Limits (PseudoLipschitz)

/-! ### Gram positivity from a correlation -/

section Corr

variable {α : Type*} [MeasurableSpace α] {μ : Measure α} [IsProbabilityMeasure μ] {P : ℕ} {L R : α → Fin P → ℝ}

omit [IsProbabilityMeasure μ] in
lemma integral_sq_sum_mul (hR : L2Vec μ R) (b : Fin P → ℝ) :
    ∫ ξ, (∑ p, b p * R ξ p) ^ 2 ∂μ = ∑ p, ∑ q, b p * b q * ∫ ξ, R ξ p * R ξ q ∂μ := by
  have e : ∀ ξ, (∑ p, b p * R ξ p) ^ 2 = ∑ p, ∑ q, b p * b q * (R ξ p * R ξ q) := fun ξ => by
    rw [sq, sum_mul_sum]
    exact sum_congr rfl fun p _ => sum_congr rfl fun q _ => by ring
  simp_rw [e]
  rw [integral_finsetSum _ fun p _ => integrable_finsetSum _ fun q _ => (hR.integrable_mul p q).const_mul _]
  refine sum_congr rfl fun p _ => ?_
  rw [integral_finsetSum _ fun q _ => (hR.integrable_mul p q).const_mul _]
  exact sum_congr rfl fun q _ => integral_const_mul _ _

/-- **Gram positivity from a correlation.** If g has unit second moment and b_p = E[L_p g], then
    Σ_pq E[L_p L_q] E[R_p R_q] ≥ E[(Σ_p b_p R_p)²]; so it is positive when the latter is. -/
theorem gram_pos_of_corr (hL : L2Vec μ L) (hR : L2Vec μ R) {g : α → ℝ} (hgm : Measurable g) (hg : MemLp g 2 μ)
    (hg1 : ∫ ξ, g ξ * g ξ ∂μ = 1) (hpos : 0 < ∫ ξ, (∑ p, (∫ ξ', L ξ' p * g ξ' ∂μ) * R ξ p) ^ 2 ∂μ) :
    0 < ∑ p, ∑ q, (∫ ξ, L ξ p * L ξ q ∂μ) * ∫ ξ, R ξ p * R ξ q ∂μ := by
  set b : Fin P → ℝ := fun p => ∫ ξ', L ξ' p * g ξ' ∂μ with hb
  set L' : α → Fin P → ℝ := fun ξ p => L ξ p - b p * g ξ with hL'def
  have hL' : L2Vec μ L' :=
    ⟨measurable_pi_iff.2 fun p => (hL.measurable_coord p).sub (hgm.const_mul _),
      fun p => (hL.memLp p).sub (hg.const_mul _)⟩
  have hLg : ∀ p, Integrable (fun ξ => L ξ p * g ξ) μ := fun p => (hL.memLp p).integrable_mul hg
  have hgg : Integrable (fun ξ => g ξ * g ξ) μ := hg.integrable_mul hg
  have hcov : ∀ p q, ∫ ξ, L' ξ p * L' ξ q ∂μ = (∫ ξ, L ξ p * L ξ q ∂μ) - b p * b q := by
    intro p q
    have e : ∀ ξ, L' ξ p * L' ξ q = L ξ p * L ξ q - b q * (L ξ p * g ξ) - b p * (L ξ q * g ξ)
        + b p * b q * (g ξ * g ξ) := fun ξ => by
      simp only [hL'def]
      ring
    simp_rw [e]
    have i1 : Integrable (fun ξ => L ξ p * L ξ q - b q * (L ξ p * g ξ)) μ :=
      (hL.integrable_mul p q).sub ((hLg p).const_mul _)
    have i2 : Integrable (fun ξ => L ξ p * L ξ q - b q * (L ξ p * g ξ) - b p * (L ξ q * g ξ)) μ :=
      i1.sub ((hLg q).const_mul _)
    rw [integral_add i2 (hgg.const_mul _), integral_sub i1 ((hLg q).const_mul _),
      integral_sub (hL.integrable_mul p q) ((hLg p).const_mul _), integral_const_mul, integral_const_mul,
      integral_const_mul, hg1]
    simp only [hb]
    ring
  have hnn : 0 ≤ ∑ p, ∑ q, (∫ ξ, L' ξ p * L' ξ q ∂μ) * ∫ ξ, R ξ p * R ξ q ∂μ := by
    rw [← integral_pairing_sq hL' hR]
    exact integral_nonneg fun z => sq_nonneg _
  rw [integral_sq_sum_mul hR] at hpos
  have e : ∑ p, ∑ q, (∫ ξ, L ξ p * L ξ q ∂μ) * ∫ ξ, R ξ p * R ξ q ∂μ
      = ∑ p, ∑ q, (∫ ξ, L' ξ p * L' ξ q ∂μ) * (∫ ξ, R ξ p * R ξ q ∂μ)
        + ∑ p, ∑ q, b p * b q * ∫ ξ, R ξ p * R ξ q ∂μ := by
    rw [← sum_add_distrib]
    refine sum_congr rfl fun p _ => ?_
    rw [← sum_add_distrib]
    refine sum_congr rfl fun q _ => ?_
    rw [hcov]
    ring
  rw [e]
  exact add_pos_of_nonneg_of_pos hnn hpos

omit [IsProbabilityMeasure μ] in
/-- **A Gram product dominates a diagonal of the left Gram**: if E[(Σ_p w_p R_p)²] ≥ Σ_p σ_p w_p² for every w, then
    Σ_pq E[L_p L_q] E[R_p R_q] ≥ Σ_p σ_p E[L_p²]. -/
theorem gram_ge_diag (hL : L2Vec μ L) (hR : L2Vec μ R) {σ : Fin P → ℝ}
    (hgram : ∀ w : Fin P → ℝ, ∑ p, σ p * w p ^ 2 ≤ ∫ ξ, (∑ p, w p * R ξ p) ^ 2 ∂μ) :
    ∑ p, σ p * ∫ ξ, L ξ p ^ 2 ∂μ ≤ ∑ p, ∑ q, (∫ ξ, L ξ p * L ξ q ∂μ) * ∫ ξ, R ξ p * R ξ q ∂μ := by
  have hpt : ∀ ξ, ∑ p, σ p * L ξ p ^ 2 ≤ ∑ p, ∑ q, (∫ ξ', R ξ' p * R ξ' q ∂μ) * (L ξ p * L ξ q) := fun ξ => by
    refine (hgram (L ξ)).trans_eq ?_
    rw [integral_sq_sum_mul hR]
    exact sum_congr rfl fun p _ => sum_congr rfl fun q _ => by ring
  have i1 : Integrable (fun ξ => ∑ p, σ p * L ξ p ^ 2) μ :=
    integrable_finsetSum _ fun p _ => (hL.memLp p).integrable_sq.const_mul _
  have i2 : Integrable (fun ξ => ∑ p, ∑ q, (∫ ξ', R ξ' p * R ξ' q ∂μ) * (L ξ p * L ξ q)) μ :=
    integrable_finsetSum _ fun p _ => integrable_finsetSum _ fun q _ => (hL.integrable_mul p q).const_mul _
  calc ∑ p, σ p * ∫ ξ, L ξ p ^ 2 ∂μ = ∫ ξ, ∑ p, σ p * L ξ p ^ 2 ∂μ := by
        rw [integral_finsetSum _ fun p _ => (hL.memLp p).integrable_sq.const_mul _]
        exact sum_congr rfl fun p _ => (integral_const_mul _ _).symm
    _ ≤ ∫ ξ, ∑ p, ∑ q, (∫ ξ', R ξ' p * R ξ' q ∂μ) * (L ξ p * L ξ q) ∂μ := integral_mono i1 i2 hpt
    _ = _ := by
        rw [integral_finsetSum _ fun p _ => integrable_finsetSum _ fun q _ => (hL.integrable_mul p q).const_mul _]
        refine sum_congr rfl fun p _ => ?_
        rw [integral_finsetSum _ fun q _ => (hL.integrable_mul p q).const_mul _]
        exact sum_congr rfl fun q _ => by rw [integral_const_mul, mul_comm]

end Corr

/-- Adding an uncorrelated term does not decrease the second moment: E[F²] ≤ E[(F + r D)²] when E[F D] = 0. -/
lemma integral_sq_le_add {k : ℕ} {F D : (Fin k → ℝ) → ℝ} (hF : GenX.Plx F) (hD : GenX.Plx D)
    (h0 : ∫ ξ, F ξ * D ξ ∂(stdPi k) = 0) (r : ℝ) :
    ∫ ξ, F ξ ^ 2 ∂(stdPi k) ≤ ∫ ξ, (F ξ + r * D ξ) ^ 2 ∂(stdPi k) := by
  have iFF := GenX.integrable_mul_plx hF hF
  have iFD := GenX.integrable_mul_plx hF hD
  have iDD := GenX.integrable_mul_plx hD hD
  have e : ∀ ξ, (F ξ + r * D ξ) ^ 2 = F ξ * F ξ + 2 * r * (F ξ * D ξ) + r ^ 2 * (D ξ * D ξ) := fun ξ => by ring
  simp_rw [e, sq]
  have i1 : Integrable (fun ξ => F ξ * F ξ + 2 * r * (F ξ * D ξ)) (stdPi k) := iFF.add (iFD.const_mul _)
  rw [integral_add i1 (iDD.const_mul _), integral_add iFF (iFD.const_mul _), integral_const_mul, h0,
    integral_const_mul, mul_zero, add_zero]
  exact le_add_of_nonneg_right (mul_nonneg (mul_self_nonneg r) (integral_nonneg fun ξ => mul_self_nonneg _))

/-- E[F Σ_i w_i f_i] = 0 when every E[F f_i] = 0. -/
lemma integral_mul_wsum_eq_zero {k : ℕ} {ι : Type*} [Fintype ι] {F : (Fin k → ℝ) → ℝ}
    {f : ι → (Fin k → ℝ) → ℝ} (hint : ∀ i, Integrable (fun ξ => F ξ * f i ξ) (stdPi k))
    (h0 : ∀ i, ∫ ξ, F ξ * f i ξ ∂(stdPi k) = 0) (w : ι → ℝ) :
    ∫ ξ, F ξ * ∑ i, w i * f i ξ ∂(stdPi k) = 0 := by
  have e : ∀ ξ, F ξ * ∑ i, w i * f i ξ = ∑ i, w i * (F ξ * f i ξ) := fun ξ => by
    rw [mul_sum]
    exact sum_congr rfl fun i _ => by ring
  simp_rw [e]
  rw [integral_finsetSum _ fun i _ => (hint i).const_mul _]
  exact sum_eq_zero fun i _ => by rw [integral_const_mul, h0 i, mul_zero]

/-- A pseudo-Lipschitz function nonzero at one point has a positive Gaussian second moment. -/
lemma integral_sq_pos_of_ne {k : ℕ} {F : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hF : PseudoLipschitz F L p)
    {x : Fin k → ℝ} (hx : F x ≠ 0) : 0 < ∫ ξ, F ξ ^ 2 ∂(stdPi k) := by
  have := Programs.isOpenPosMeasure_stdPi k
  simp_rw [sq]
  exact integral_pos_of_integrable_nonneg_nonzero (hF.continuous.mul hF.continuous) (GenX.integrable_sq_of_pl hF)
    (fun ξ => mul_self_nonneg _) (mul_ne_zero hx hx)

/-- A pseudo-Lipschitz function taking two values has a positive Gaussian second moment. -/
lemma integral_sq_pos_of_ne_pair {k : ℕ} {F : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hF : PseudoLipschitz F L p)
    {x y : Fin k → ℝ} (hxy : F x ≠ F y) : 0 < ∫ ξ, F ξ ^ 2 ∂(stdPi k) := by
  by_cases hx : F x = 0
  · exact integral_sq_pos_of_ne hF (fun hy => hxy (hx.trans hy.symm))
  · exact integral_sq_pos_of_ne hF hx

/-- **A function moving linearly with a coordinate is not a.e. zero**: if F is continuous,
    F(ξ with ξ_j := x) = F ξ + (x − ξ_j) s ξ and s ≠ 0 somewhere, F is not a.e. zero. -/
lemma not_ae_zero_of_update {k : ℕ} {F s : (Fin k → ℝ) → ℝ} (hF : Continuous F) (j : Fin k)
    (hupd : ∀ ξ x, F (Function.update ξ j x) = F ξ + (x - ξ j) * s ξ) (hs : ∃ ξ, s ξ ≠ 0) :
    ¬ ∀ᵐ ξ ∂(stdPi k), F ξ = 0 := fun hae => by
  have := Programs.isOpenPosMeasure_stdPi k
  have h0 := congrFun ((hF.ae_eq_iff_eq (stdPi k) continuous_const).1 hae)
  obtain ⟨ξ, hξ⟩ := hs
  have h1 := hupd ξ (ξ j + 1)
  rw [h0, h0, add_sub_cancel_left, one_mul, zero_add] at h1
  exact hξ h1.symm

end TensorEngine.Programs.AdamNet

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
  (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- The limit input of slot s on the horizon-K row ζ. -/
abbrev xStar (K s : ℕ) (ζ : Fin K → ℝ) : ℝ :=
  inpM σ φ (thetaStarG mat tr σ φ ψ K K) K s (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ζ)

/-- **Pivots from L² independence.** If the limit input of every use k ≤ u of u's class is L²-far from the span of the
    limit inputs of the earlier uses of the class, the limit pivot of u is nonzero. -/
theorem pivot_ne_of_span (hφ : JointPL φ) {K u : ℕ} (hu : u < K)
    (hind : ∀ k ≤ u, cls mat tr k = cls mat tr u →
      ∀ g ∈ Submodule.span ℝ {f | ∃ s < k, cls mat tr s = cls mat tr k ∧ f = xStar mat tr σ ψ (φ := φ) K s},
        0 < ∫ ζ, (xStar mat tr σ ψ (φ := φ) K k ζ - g ζ) ^ 2 ∂(stdPi K)) :
    pg (thetaStarG mat tr σ φ ψ K K) 0 u u ≠ 0 := by
  set θ := thetaStarG mat tr σ φ ψ K K with hθ
  -- the stage-K pivot of s is the stage-k one for s ≤ k
  have hstage : ∀ {s k : ℕ}, s ≤ k → k < K →
      cholRec (cls mat tr) (gramG mat tr σ φ K θ) s s
        = cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) s s := fun hsk hk =>
    cholRec_congr (cls mat tr) _ (fun c d hc hd =>
      gramGM_stage mat tr σ hφ hk.le (hc.trans hsk) (hd.trans hsk)) _
  suffices h : ∀ k ≤ u, cls mat tr k = cls mat tr u → pg θ 0 k k ≠ 0 from h u le_rfl rfl
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
  intro hku hcu
  have hk : k < K := lt_of_le_of_lt hku hu
  rw [pg_star_chol mat tr σ ψ hφ hk le_rfl, hstage le_rfl hk]
  intro h0
  have hprev : ∀ s < k, cls mat tr s = cls mat tr k →
      cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) s s ≠ 0 := fun s hs hcs => by
    rw [← hstage hs.le hk, ← pg_star_chol mat tr σ ψ hφ (hs.trans hk) le_rfl]
    exact ih s hs (hs.le.trans hku) (hcs.trans hcu)
  have hsq := pivot_sq_eq mat tr σ ψ hφ hk hprev
  rw [h0, zero_pow two_ne_zero] at hsq
  -- the residual at stage K: the input minus a combination of the earlier inputs of the class
  obtain ⟨Lr, pr, hpl⟩ := locPL_resStar mat tr σ ψ hφ K k
  have hres : ∫ ζ, resU mat tr σ φ ψ K K k ζ ^ 2 ∂(stdPi K) = 0 := by
    have hc : Continuous fun ξ => resStar mat tr σ φ ψ K k ξ * resStar mat tr σ φ ψ K k ξ :=
      hpl.continuous.mul hpl.continuous
    rw [← hsq, ← integral_restr hk.le hc]
    exact integral_congr_ae (Filter.Eventually.of_forall fun ζ => by
      simp only [sq, resU_eq_resStar mat tr σ φ ψ hφ hk ζ])
  set V := Submodule.span ℝ {f | ∃ s < k, cls mat tr s = cls mat tr k ∧ f = xStar mat tr σ ψ (φ := φ) K s}
  have hdir : ∀ s : Fin k, cls mat tr s = cls mat tr k →
      (fun ζ => sg (stG mat tr σ φ K θ ζ) 1 s) ∈ V := by
    intro s hs
    refine Submodule.span_le.2 ?_ (dir_mem_span mat tr σ θ s (s.isLt.trans hk))
    rintro f ⟨t, ht, htc, rfl⟩
    exact Submodule.subset_span ⟨t, lt_of_le_of_lt ht s.isLt, htc.trans hs, rfl⟩
  have hg : (fun ζ => ∑ s : Fin k, if cls mat tr s = cls mat tr k then
      pg θ 0 k s * sg (stG mat tr σ φ K θ ζ) 1 s else 0) ∈ V := by
    have e : (fun ζ => ∑ s : Fin k, if cls mat tr s = cls mat tr k then
        pg θ 0 k s * sg (stG mat tr σ φ K θ ζ) 1 s else 0)
        = ∑ s : Fin k, if cls mat tr s = cls mat tr k then
          pg θ 0 k s • (fun ζ => sg (stG mat tr σ φ K θ ζ) 1 s) else 0 := by
      funext ζ
      simp only [Finset.sum_apply]
      refine sum_congr rfl fun s _ => ?_
      split_ifs <;> simp
    rw [e]
    refine Submodule.sum_mem _ fun s _ => ?_
    split_ifs with hc
    · exact Submodule.smul_mem _ _ (hdir s hc)
    · exact Submodule.zero_mem _
  have hpos := hind k hku hcu _ hg
  have heq : ∫ ζ, (xStar mat tr σ ψ (φ := φ) K k ζ - ∑ s : Fin k, if cls mat tr s = cls mat tr k then
      pg θ 0 k s * sg (stG mat tr σ φ K θ ζ) 1 s else 0) ^ 2 ∂(stdPi K)
      = ∫ ζ, resU mat tr σ φ ψ K K k ζ ^ 2 ∂(stdPi K) :=
    integral_congr_ae (Filter.Eventually.of_forall fun ζ => by simp only [resU, hθ])
  rw [heq, hres] at hpos
  exact lt_irrefl _ hpos

/-- **A use with no earlier opposite-class use is uncorrelated with what its class does not move**: its limit G-var
    is a combination of the coordinates of its class at or below it (Ẑ), so it is uncorrelated with every
    pseudo-Lipschitz function that does not read those coordinates. -/
theorem integral_mul_zG_eq_zero (hφ : JointPL φ) {K k : ℕ} (hk : k < K)
    (hopp : ∀ t < k, cls mat tr t ≠ oppClass mat tr k) {F : (Fin K → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hF : PseudoLipschitz F L p)
    (hupd : ∀ s (hs : s ≤ k), cls mat tr s = cls mat tr k → ∀ ζ x,
      F (Function.update ζ ⟨s, lt_of_le_of_lt hs hk⟩ x) = F ζ) :
    ∫ ζ, F ζ * zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ζ ⟨k, hk⟩ ∂(stdPi K) = 0 := by
  have hcoord : ∀ s : ℕ, s ≤ k → cls mat tr s = cls mat tr k → ∫ ζ, F ζ * eg ζ s ∂(stdPi K) = 0 := by
    intro s hs hc
    have hsK : s < K := lt_of_le_of_lt hs hk
    have := integral_coord_mul_eq_zero (⟨s, hsK⟩ : Fin K) hF (hupd s hs hc)
    simpa only [eg, hsK, ↓reduceDIte, mul_comm] using this
  have hint : ∀ s : ℕ, Integrable (fun ζ => F ζ * eg ζ s) (stdPi K) := fun s => by
    unfold eg
    by_cases hsK : s < K
    · simp only [hsK, ↓reduceDIte]
      simpa only [mul_comm] using integrable_coord_mul_pl (⟨s, hsK⟩ : Fin K) hF
    · simp only [hsK, ↓reduceDIte, mul_zero]
      exact integrable_zero _ _ _
  have e : ∀ ζ, F ζ * zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ζ ⟨k, hk⟩
      = (∑ s : Fin k, if cls mat tr s = cls mat tr k then
          pg (thetaStarG mat tr σ φ ψ K K) 0 k s * (F ζ * eg ζ s) else 0)
        + pg (thetaStarG mat tr σ φ ψ K K) 0 k k * (F ζ * eg ζ k) := fun ζ => by
    rw [zG_decomp mat tr σ φ ψ hφ le_rfl hk ζ]
    have h0 : (∑ t : Fin k, if cls mat tr t = oppClass mat tr k then cxU mat tr σ φ ψ K K k t
        * sg (stG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ζ) 1 t else 0) = 0 :=
      sum_eq_zero fun t _ => by simp only [hopp t t.isLt, ↓reduceIte]
    rw [h0, add_zero, mul_add, mul_sum]
    congr 1
    · refine sum_congr rfl fun s _ => ?_
      split_ifs <;> ring
    · ring
  simp_rw [e]
  have hsum : Integrable (fun ζ => ∑ s : Fin k, if cls mat tr s = cls mat tr k then
      pg (thetaStarG mat tr σ φ ψ K K) 0 k s * (F ζ * eg ζ s) else 0) (stdPi K) :=
    integrable_finsetSum _ fun s _ => by
      split_ifs
      · exact (hint s).const_mul _
      · exact integrable_zero _ _ _
  rw [integral_add hsum ((hint k).const_mul _), integral_finsetSum _ fun s _ => by
      split_ifs
      · exact (hint s).const_mul _
      · exact integrable_zero _ _ _,
    integral_const_mul, hcoord k le_rfl rfl, mul_zero, add_zero]
  refine sum_eq_zero fun s _ => ?_
  split_ifs with hc
  · rw [integral_const_mul, hcoord s s.isLt.le hc, mul_zero]
  · exact integral_zero _ _

end TensorEngine.Programs.GenX

namespace TensorEngine.Programs.AdamNet.Net

open GenX
open Limits (PseudoLipschitz)

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat] {net : Net Tag Mat Vec} {T : ℕ}
  {Of : net.OuterFns}

/-- **The limit input of a slot is its row function on the limit rows.** -/
lemma inpM_star (hwf : net.WF) {k : ℕ} (hk : k < net.K T) (ζ : Fin (net.K T) → ℝ) :
    xStar (net.pMat T) net.pTr (fun _ => 1) (net.idealPsi Of) (φ := net.idealPhi Of) (net.K T) k ζ
      = net.phiR (net.uStar T Of ζ) (net.zStar T Of ζ) k := by
  have hu : ∀ i < k, eg (fun c : Fin k => GenX.zG (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.K T)
      (net.thStar T Of) ζ (Fin.castLE hk.le c)) i = net.uStar T Of ζ i := fun i hi => by
    simp only [eg, hi, lt_of_lt_of_le hi hk.le, ↓reduceDIte, uStar]
    rfl
  have hm : ∀ i < k, eg (fun b : Fin k => GenX.pg (net.thStar T Of) 4 b b) i = net.mStar T Of i := fun i hi => by
    simp only [eg, hi, ↓reduceDIte, mStar]
  show inpM (fun _ => 1) (net.idealPhi Of) (net.thStar T Of) (net.K T) k
    (GenX.zG (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.K T) (net.thStar T Of) ζ) = _
  unfold inpM
  simp only [hk.le, ↓reduceDIte, one_mul]
  exact phiR_congr hwf hu fun i hi => idealZ_congr i (fun i' hi' => hu i' (hi'.trans hi))
    fun i' hi' => hm i' (lt_of_le_of_lt hi' hi)


lemma uStar_eq_zG {j : ℕ} (hj : j < net.K T) (ζ : Fin (net.K T) → ℝ) :
    net.uStar T Of ζ j = GenX.zG (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.K T) (net.thStar T Of) ζ
      ⟨j, hj⟩ := by
  simp only [uStar, eg, hj, ↓reduceDIte]

/-! ### Step-0 uses of one matrix -/

section Uses

variable (hreg : net.Reg) (hO : net.OuterPL Of)
include hreg hO

/-- **A forward use with no earlier transposed use is uncorrelated with what its forward uses do not move**
    (step 0, `GenX.integral_mul_zG_eq_zero`). -/
theorem integral_mul_use0 {b : Tag} {k : Mat} {e : RE Tag Vec} (hb : net.ins b = .fwd k e)
    (hopp : ∀ b' e', net.ins b' = .bwd k e' → net.N.idx b < net.N.idx b')
    {F : (Fin (net.K T) → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hF : PseudoLipschitz F L p)
    (hupd : ∀ b' e', net.ins b' = .fwd k e' → ∀ ζ x,
      F (Function.update ζ ⟨net.slot b' 0, slot_lt_K (Nat.zero_le T) b'⟩ x) = F ζ) :
    ∫ ζ, F ζ * net.uStar T Of ζ (net.slot b 0) ∂(stdPi (net.K T)) = 0 := by
  have hK := slot_lt_K (net := net) (Nat.zero_le T) b
  have hφ := jointPL_idealPhi hreg hO
  simp_rw [uStar_eq_zG hK]
  refine integral_mul_zG_eq_zero (net.pMat T) net.pTr (fun _ => 1) (net.idealPsi Of) hφ hK (fun t ht hc => ?_) hF
    (fun s hs hc ζ x => ?_)
  · obtain ⟨hm, htr⟩ := (cls_eq_opp_iff _ _).1 hc
    obtain ⟨a, e', rfl, hidx, ha⟩ := cls_use_below ht (ht.trans hK) (hm.trans (pMat_fwd T hb))
    rcases ha with ⟨-, hat⟩ | ⟨ha, -⟩
    · exact htr (hat.trans (pTr_fwd hb).symm)
    · exact absurd (hopp a e' ha) (by omega)
  · rcases hs.lt_or_eq with hs | rfl
    · obtain ⟨hm, htr⟩ := (cls_eq_iff _ _).1 hc
      obtain ⟨a, e', rfl, -, ha⟩ := cls_use_below hs (hs.trans hK) (hm.trans (pMat_fwd T hb))
      rcases ha with ⟨ha, -⟩ | ⟨-, hat⟩
      · exact hupd a e' ha ζ x
      · exact absurd (htr.symm.trans hat) (by simp [pTr_fwd hb])
    · exact hupd b e hb ζ x

omit hreg hO in
/-- **A combination of a function of distinct G-vars moves**: for distinct slots of nonzero pivot, a nonzero
    coefficient vector d and a nonconstant g, ζ ↦ Σ_i d_i g(G-var_i(ζ)) is not constant (move the coordinate of the
    last slot with d_i ≠ 0). -/
theorem exists_ne_sum_uStar {ι : Type*} [Fintype ι] {s : ι → ℕ} (hs : Function.Injective s)
    (hsK : ∀ i, s i < net.K T) (hpiv : ∀ i, GenX.pg (net.thStar T Of) 0 (s i) (s i) ≠ 0) {d : ι → ℝ}
    (hd : ∃ i, d i ≠ 0) {g : ℝ → ℝ} (hg : ∀ y, ∃ y', g y' ≠ g y) :
    ∃ ζ ζ' : Fin (net.K T) → ℝ, ∑ i, d i * g (net.uStar T Of ζ (s i)) ≠ ∑ i, d i * g (net.uStar T Of ζ' (s i)) := by
  classical
  obtain ⟨i₁, hi₁⟩ := hd
  obtain ⟨i₀, hi₀, hmax⟩ := Finset.exists_max_image (univ.filter fun i => d i ≠ 0) s ⟨i₁, by simp [hi₁]⟩
  have hd₀ : d i₀ ≠ 0 := (Finset.mem_filter.1 hi₀).2
  set j : Fin (net.K T) := ⟨s i₀, hsK i₀⟩
  set ζ : Fin (net.K T) → ℝ := 0
  set y₀ := net.uStar T Of ζ (s i₀)
  obtain ⟨y', hy'⟩ := hg y₀
  set x := ζ j + (y' - y₀) / GenX.pg (net.thStar T Of) 0 (s i₀) (s i₀)
  set ζ' := Function.update ζ j x
  have hnew : net.uStar T Of ζ' (s i₀) = y' := by
    rw [uStar_eq_zG (hsK i₀), zG_update_self, ← uStar_eq_zG (hsK i₀)]
    simp only [x, y₀, add_sub_cancel_left]
    field_simp [hpiv i₀]
    ring
  have hold : ∀ i, d i ≠ 0 → i ≠ i₀ → net.uStar T Of ζ' (s i) = net.uStar T Of ζ (s i) := fun i hi hne => by
    have hle := hmax i (Finset.mem_filter.2 ⟨mem_univ _, hi⟩)
    have hlt : s i < s i₀ := lt_of_le_of_ne hle fun h => hne (hs h)
    refine uStar_prefix (fun c hc => ?_) hlt
    show Function.update ζ j x c = ζ c
    rw [Function.update_of_ne (Fin.ne_of_val_ne hc.ne)]
  refine ⟨ζ', ζ, fun h => ?_⟩
  have hsub : ∑ i, d i * g (net.uStar T Of ζ' (s i)) - ∑ i, d i * g (net.uStar T Of ζ (s i))
      = d i₀ * (g y' - g y₀) := by
    rw [← sum_sub_distrib, sum_eq_single i₀ (fun i _ hne => ?_) (by simp), hnew]
    · ring
    · by_cases hi : d i = 0
      · rw [hi, zero_mul, zero_mul, sub_self]
      · rw [hold i hi hne, sub_self]
  rw [h, sub_self] at hsub
  exact mul_ne_zero hd₀ (sub_ne_zero.2 hy') hsub.symm

/-- **Pivots of a family of forward uses from L² independence of their inputs**: if the step-0 forward uses of k
    are F i on the inputs G i and every combination of the inputs with coefficient 1 at i has positive second moment,
    the pivot of F i is nonzero. -/
theorem pivot_use0_ne (hwf : net.WF) {k : Mat} {ι : Type*} [Fintype ι] {F : ι → Tag} {G : ι → RE Tag Vec}
    (hF : ∀ i, net.ins (F i) = .fwd k (G i)) (hcls : ∀ b e, net.ins b = .fwd k e → ∃ i, b = F i)
    (hind : ∀ i (w : ι → ℝ), w i = 1 → 0 < ∫ ζ, (∑ j, w j * net.reR (net.uStar T Of ζ) (net.zStar T Of ζ) 0 (G j))
      ^ 2 ∂(stdPi (net.K T))) (i : ι) :
    GenX.pg (net.thStar T Of) 0 (net.slot (F i) 0) (net.slot (F i) 0) ≠ 0 := by
  classical
  have hφ := jointPL_idealPhi hreg hO
  have hK := slot_lt_K (net := net) (Nat.zero_le T) (F i)
  set X : ι → (Fin (net.K T) → ℝ) → ℝ := fun j ζ => net.reR (net.uStar T Of ζ) (net.zStar T Of ζ) 0 (G j)
  have hx : ∀ j, xStar (net.pMat T) net.pTr (fun _ => 1) (net.idealPsi Of) (φ := net.idealPhi Of) (net.K T)
      (net.slot (F j) 0) = X j := fun j => funext fun ζ => by
    rw [inpM_star hwf (slot_lt_K (Nat.zero_le T) _), phiR_fwd (hF j)]
  -- the class members below a member are members
  have hmem : ∀ {k' : ℕ}, k' ≤ net.slot (F i) 0 → cls (net.pMat T) net.pTr k' =
      cls (net.pMat T) net.pTr (net.slot (F i) 0) → ∃ j, k' = net.slot (F j) 0 := fun {k'} hk hc => by
    rcases hk.lt_or_eq with hk | rfl
    · obtain ⟨hm, htr⟩ := (cls_eq_iff _ _).1 hc
      obtain ⟨a, e', rfl, -, ha⟩ := cls_use_below hk (hk.trans hK) (hm.trans (pMat_fwd T (hF i)))
      rcases ha with ⟨ha, -⟩ | ⟨-, hat⟩
      · obtain ⟨j, rfl⟩ := hcls a e' ha
        exact ⟨j, rfl⟩
      · exact absurd (htr.symm.trans hat) (by simp [pTr_fwd (hF i)])
    · exact ⟨i, rfl⟩
  refine pivot_ne_of_span (net.pMat T) net.pTr (fun _ => 1) (net.idealPsi Of) hφ hK fun k' hk hc g hg => ?_
  obtain ⟨j, rfl⟩ := hmem hk hc
  -- the span of the earlier inputs: combinations with coefficient 0 at j
  have hspan : ∀ g ∈ Submodule.span ℝ {f | ∃ s < net.slot (F j) 0, cls (net.pMat T) net.pTr s =
      cls (net.pMat T) net.pTr (net.slot (F j) 0) ∧ f = xStar (net.pMat T) net.pTr (fun _ => 1) (net.idealPsi Of)
        (φ := net.idealPhi Of) (net.K T) s}, ∃ w : ι → ℝ, w j = 0 ∧ g = ∑ j', w j' • X j' := by
    intro g hg
    induction hg using Submodule.span_induction with
    | mem f hf =>
        obtain ⟨s, hs, hcs, rfl⟩ := hf
        obtain ⟨j', rfl⟩ := hmem (hs.le.trans hk) (hcs.trans hc)
        refine ⟨Pi.single j' 1, ?_, ?_⟩
        · have hne : j ≠ j' := by
            rintro rfl
            exact lt_irrefl _ hs
          simp [hne]
        · rw [hx j']
          simp [Pi.single_apply]
    | zero => exact ⟨0, rfl, by simp⟩
    | add f f' _ _ hf hf' =>
        obtain ⟨w, hw, rfl⟩ := hf
        obtain ⟨w', hw', rfl⟩ := hf'
        exact ⟨w + w', by simp [hw, hw'], by simp [add_smul, sum_add_distrib]⟩
    | smul a f _ hf =>
        obtain ⟨w, hw, rfl⟩ := hf
        exact ⟨a • w, by simp [hw], by simp [smul_sum, smul_smul]⟩
  obtain ⟨w, hw, rfl⟩ := hspan g hg
  have hpos := hind j (Pi.single j 1 - w) (by simp [hw])
  refine hpos.trans_eq (integral_congr_ae (Filter.Eventually.of_forall fun ζ => ?_))
  rw [hx j]
  simp only [Pi.sub_apply, sub_mul, sum_sub_distrib, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, X,
    Pi.single_apply, ite_mul, one_mul, zero_mul, sum_ite_eq', mem_univ, ↓reduceIte]

end Uses

end TensorEngine.Programs.AdamNet.Net
