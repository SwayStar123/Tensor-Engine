/- Gram positivity in the frozen limit: the tools of the init-structure argument (plan §3.4 E).

   * `gram_pos_of_corr`: Σ_pq E[L_p L_q] E[R_p R_q] > 0 as soon as L correlates with a unit-variance g and the
     correlation vector b = E[L g] gives E[(Σ_p b_p R_p)²] > 0 (E[LLᵀ] ⪰ b bᵀ, and E[LLᵀ] − b bᵀ, E[RRᵀ] are PSD).
   * `integral_sq_pos_of_ne`: a pseudo-Lipschitz function nonzero somewhere has a positive Gaussian second moment.
   * GenX: `pivot_ne_of_span`: the limit pivot of a use is nonzero when its limit input is L²-far from the span of the
     inputs of the earlier uses of its class (Gram-Schmidt in L², `pivot_sq_eq`, `dir_mem_span`);
     `integral_mul_zG_eq_zero`: a use whose class starts at or after slot m and has no earlier opposite-class use is
     uncorrelated with every function of the coordinates below m (its G-var is Ẑ, `zG_decomp`).
   * AdamNet: the limit input of a slot is its row function on the limit rows (`inpM_star`). -/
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

end Corr

/-- A pseudo-Lipschitz function nonzero at one point has a positive Gaussian second moment. -/
lemma integral_sq_pos_of_ne {k : ℕ} {F : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hF : PseudoLipschitz F L p)
    {x : Fin k → ℝ} (hx : F x ≠ 0) : 0 < ∫ ξ, F ξ ^ 2 ∂(stdPi k) := by
  have := GenX.isOpenPosMeasure_stdPi k
  simp_rw [sq]
  exact integral_pos_of_integrable_nonneg_nonzero (hF.continuous.mul hF.continuous) (GenX.integrable_sq_of_pl hF)
    (fun ξ => mul_self_nonneg _) (mul_ne_zero hx hx)

/-- A pseudo-Lipschitz function taking two values has a positive Gaussian second moment. -/
lemma integral_sq_pos_of_ne_pair {k : ℕ} {F : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hF : PseudoLipschitz F L p)
    {x y : Fin k → ℝ} (hxy : F x ≠ F y) : 0 < ∫ ξ, F ξ ^ 2 ∂(stdPi k) := by
  by_cases hx : F x = 0
  · exact integral_sq_pos_of_ne hF (fun hy => hxy (hx.trans hy.symm))
  · exact integral_sq_pos_of_ne hF hx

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

end TensorEngine.Programs.AdamNet.Net
