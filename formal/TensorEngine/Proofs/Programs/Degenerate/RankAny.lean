/- Rank and zero stability for any vectors (TP3 `thm:rankstabilitymain`, TP1/TP2 `lemma:zerofunStability`), exact at
   every width, for programs whose degenerate uses do not read the moments: every executed G-var row is a value of the
   limit row map (`rows_mem_range`), and a continuous function of the row that vanishes at almost every limit row
   vanishes at every limit row (the Gaussian charges open sets). -/
import TensorEngine.Proofs.Programs.Degenerate.Bridge

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}

/-- The limit row map is continuous. -/
lemma continuous_zG (hφ : JointPL φ) {K : ℕ} (θ : ParG K) : Continuous (zG mat tr σ φ K θ) :=
  continuous_pi fun c => by
    obtain ⟨L, p, h⟩ := (locPL_comp_zGM mat tr σ φ hφ θ (Programs.pseudoLipschitz_coord c)).pl_at
    exact h.continuous

/-- **A nonnegative test with vanishing averages vanishes on the limit rows.** Under rank stability, if f ≥ 0 is
    pseudo-Lipschitz and its average over the executed rows tends to 0 in probability, then E f(Z) = 0 (master
    theorem), so f vanishes at every value of the limit row map (f ∘ zG is continuous). -/
theorem limit_zero_of_avg (hφ : JointPL φ) (hψ : JointPL ψ) {K : ℕ} (hRS : RankStableG mat tr σ φ ψ K)
    {f : (Fin K → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) (h0 : ∀ x, 0 ≤ f x)
    (havg : ∀ ε > 0, Tendsto (fun n => matsLaw M n
      {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n|}) atTop (𝓝 0))
    (ξ : Fin K → ℝ) : f (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) = 0 := by
  set θ := thetaStarG mat tr σ φ ψ K K
  set c := ∫ ξ, f (zG mat tr σ φ K θ ξ) ∂(stdPi K) with hc
  have hm := netsorGenM_master_deg mat tr σ hφ hψ le_rfl (pivotsOK_of_rankStable mat tr σ hRS K) f L p hf
  have hI : c = 0 := by
    by_contra hne
    have hε : 0 < |c| / 2 := by positivity
    have hsum := (hm _ hε).add (havg _ hε)
    rw [add_zero] at hsum
    refine one_ne_zero (le_antisymm (ge_of_tendsto' hsum fun n => ?_) zero_le_one)
    rw [← measure_univ (μ := matsLaw M n)]
    refine (measure_mono fun Ws _ => ?_).trans (measure_union_le _ _)
    by_contra hWs
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hWs
    obtain ⟨h1, h2⟩ := hWs
    have h1' : |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n - c| < |c| / 2 := h1
    have h3 := abs_sub_abs_le_abs_sub c ((∑ i, f (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n)
    rw [abs_sub_comm] at h3
    linarith
  obtain ⟨Lz, pz, hz⟩ := (locPL_comp_zGM mat tr σ φ hφ θ hf).pl_at
  have := isOpenPosMeasure_stdPi K
  have hint : Integrable (fun ξ => f (zG mat tr σ φ K θ ξ)) (stdPi K) :=
    Programs.integrable_stdPi_of_growth hz.continuous.aestronglyMeasurable fun ξ => hz.growth ξ
  have hae := (integral_eq_zero_iff_of_nonneg (fun ξ => h0 _) hint).1 hI
  exact congrFun ((Continuous.ae_eq_iff_eq (stdPi K) hz.continuous continuous_const).1 hae) ξ

/-- **Every executed row is a value of the limit row map** (stage K, degenerate uses moment-free): the zero-pivot uses
    are exact (`exact_of_momentFree`), so their G-vars satisfy the same linear relation at every width and, by
    `limit_zero_of_avg` applied to the squared residual, at every limit row; then `rowmap_surj`. -/
theorem rows_mem_range (hφ : JointPL φ) (hψ : JointPL ψ) {K : ℕ} (hMF : DegMomentFree mat tr σ φ ψ K) (n : ℕ)
    (Ws : Idx M n → ℝ) (j : Fin n) :
    ∃ ξ, zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ = gvarsT mat tr (xM σ φ ψ) n K Ws j := by
  classical
  set θ := thetaStarG mat tr σ φ ψ K K with hθ
  have hRS := rankStableG_of_degMomentFree mat tr σ hφ hψ K hMF
  have hpg : ∀ k < K, pg θ 0 k k
      = cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k := by
    intro k hk
    rw [hθ, pg_star_chol mat tr σ ψ hφ hk le_rfl]
    exact cholRec_congr (cls mat tr) k (fun c d hc hd => gramGM_stage mat tr σ hφ hk.le hc hd) k
  have hβ : ∀ k < K, pg θ 0 k k = 0 → ∃ β : ℕ → ℝ,
      (∀ ξ, eg (zG mat tr σ φ K θ ξ) k
        = ∑ s : Fin k, if cls mat tr s = cls mat tr k then β s * eg (zG mat tr σ φ K θ ξ) s else 0) ∧
      (∀ n (Ws : Idx M n → ℝ) (j : Fin n), eg (gvarsT mat tr (xM σ φ ψ) n K Ws j) k
        = ∑ s : Fin k, if cls mat tr s = cls mat tr k then
            β s * eg (gvarsT mat tr (xM σ φ ψ) n K Ws j) s else 0) := by
    intro k hk hk0
    rw [hpg k hk] at hk0
    obtain ⟨β, hβk⟩ := exact_of_momentFree mat tr σ hφ hψ hMF k hk hk0
    have hG : ∀ n (Ws : Idx M n → ℝ) (j : Fin n), eg (gvarsT mat tr (xM σ φ ψ) n K Ws j) k
        = ∑ s : Fin k, if cls mat tr s = cls mat tr k then
            β s * eg (gvarsT mat tr (xM σ φ ψ) n K Ws j) s else 0 := fun n Ws j =>
      gvar_rel_of_input_rel mat tr (xM σ φ ψ) hk Ws β (hβk n Ws) j
    set ℓ : (Fin K → ℝ) → ℝ := fun z => eg z k
      - ∑ s : Fin k, if cls mat tr s = cls mat tr k then β s * eg z s else 0 with hℓdef
    have hℓ : Plx ℓ := by
      refine LocPL.sub (locPL_eg k) (LocPL.finset_sum (F := fun (s : Fin k) (_ : ℝ) (z : Fin K → ℝ) =>
        if cls mat tr s = cls mat tr k then β s * eg z s else 0) _ fun s _ => ?_)
      by_cases hc : cls mat tr s = cls mat tr k
      · simp only [hc, ite_true]
        exact LocPL.mul (LocPL.const (β s)) (locPL_eg s)
      · simp only [hc, ite_false]
        exact LocPL.const 0
    obtain ⟨Lf, pf, hf⟩ := (hℓ.mul hℓ).pl
    have hzero : ∀ n (Ws : Idx M n → ℝ) (i : Fin n), ℓ (gvarsT mat tr (xM σ φ ψ) n K Ws i) = 0 :=
      fun n Ws i => sub_eq_zero.2 (hG n Ws i)
    have havg : ∀ ε > 0, Tendsto (fun n => matsLaw M n
        {Ws | ε ≤ |(∑ i, ℓ (gvarsT mat tr (xM σ φ ψ) n K Ws i) * ℓ (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n|})
        atTop (𝓝 0) := fun ε hε => by
      have he : ∀ n, {Ws : Idx M n → ℝ | ε ≤ |(∑ i, ℓ (gvarsT mat tr (xM σ φ ψ) n K Ws i)
          * ℓ (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n|} = ∅ := fun n => by
        ext Ws
        simp [hzero n Ws, hε.not_ge]
      simp_rw [he, measure_empty]
      exact tendsto_const_nhds
    refine ⟨β, fun ξ => sub_eq_zero.1 (mul_self_eq_zero.1 ?_), hG⟩
    exact limit_zero_of_avg mat tr σ hφ hψ hRS hf (fun z => mul_self_nonneg (ℓ z)) havg ξ
  let B : ℕ → ℕ → ℝ := fun k => if h : k < K ∧ pg θ 0 k k = 0 then (hβ k h.1 h.2).choose else fun _ => 0
  have hB : ∀ k (h : k < K ∧ pg θ 0 k k = 0), B k = (hβ k h.1 h.2).choose := fun k h => by
    simp [B, h]
  exact rowmap_surj mat tr σ φ θ B
    (fun k hk hk0 ξ => by rw [hB k ⟨hk, hk0⟩]; exact (hβ k hk hk0).choose_spec.1 ξ)
    (gvarsT mat tr (xM σ φ ψ) n K Ws j)
    (fun k hk hk0 => by rw [hB k ⟨hk, hk0⟩]; exact (hβ k hk hk0).choose_spec.2 n Ws j)

/-- **Zero stability, exact at every width** (TP1/TP2 `lemma:zerofunStability` with the in-probability hypothesis):
    f ≥ 0 pseudo-Lipschitz with averages → 0 in probability vanishes at every executed row. -/
theorem zero_stability (hφ : JointPL φ) (hψ : JointPL ψ) {K : ℕ} (hMF : DegMomentFree mat tr σ φ ψ K)
    {f : (Fin K → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) (h0 : ∀ x, 0 ≤ f x)
    (havg : ∀ ε > 0, Tendsto (fun n => matsLaw M n
      {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n|}) atTop (𝓝 0))
    (n : ℕ) (Ws : Idx M n → ℝ) (j : Fin n) : f (gvarsT mat tr (xM σ φ ψ) n K Ws j) = 0 := by
  obtain ⟨ξ, hξ⟩ := rows_mem_range mat tr σ hφ hψ hMF n Ws j
  rw [← hξ]
  exact limit_zero_of_avg mat tr σ hφ hψ (rankStableG_of_degMomentFree mat tr σ hφ hψ K hMF) hf h0 havg ξ

/-- **Rank stability for any vectors, exact at every width** (TP3 `thm:rankstabilitymain`): for continuous functions
    y, f_i of the G-var row, Z^y = Σ b_i Z^(f_i) almost surely implies y = Σ b_i f_i at every executed row. -/
theorem rank_stability_any (hφ : JointPL φ) (hψ : JointPL ψ) {K m : ℕ} (hMF : DegMomentFree mat tr σ φ ψ K)
    (y : (Fin K → ℝ) → ℝ) (f : Fin m → (Fin K → ℝ) → ℝ) (b : Fin m → ℝ) (hy : Continuous y)
    (hf : ∀ i, Continuous (f i))
    (hZ : ∀ᵐ ξ ∂(stdPi K), y (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ)
      = ∑ i, b i * f i (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ))
    (n : ℕ) (Ws : Idx M n → ℝ) (j : Fin n) :
    y (gvarsT mat tr (xM σ φ ψ) n K Ws j) = ∑ i, b i * f i (gvarsT mat tr (xM σ φ ψ) n K Ws j) := by
  have hz := continuous_zG mat tr σ hφ (thetaStarG mat tr σ φ ψ K K)
  have := isOpenPosMeasure_stdPi K
  have heq := (Continuous.ae_eq_iff_eq (stdPi K) (hy.comp hz)
    (continuous_finsetSum _ fun i _ => continuous_const.mul ((hf i).comp hz))).1 hZ
  obtain ⟨ξ, hξ⟩ := rows_mem_range mat tr σ hφ hψ hMF n Ws j
  rw [← hξ]
  exact congrFun heq ξ

end TensorEngine.Programs.GenX

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-- Rank stability for any vectors of a general NETSOR⊤ program, exact at every width. -/
theorem netsorGen_rank_stability (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p) {K m : ℕ}
    (y : (Fin K → ℝ) → ℝ) (f : Fin m → (Fin K → ℝ) → ℝ) (b : Fin m → ℝ) (hy : Continuous y)
    (hf : ∀ i, Continuous (f i))
    (hZ : ∀ᵐ ξ ∂(stdPi K), y (zG mat tr σ φ K (thetaStarG mat tr σ φ K K) ξ)
      = ∑ i, b i * f i (zG mat tr σ φ K (thetaStarG mat tr σ φ K K) ξ))
    (n : ℕ) (Ws : Idx M n → ℝ) (j : Fin n) :
    y (gvarsT mat tr σ φ n K Ws j) = ∑ i, b i * f i (gvarsT mat tr σ φ n K Ws j) := by
  rw [zG_eq_genX mat tr σ φ K] at hZ
  rw [gvarsT_eq_genX mat tr σ φ n]
  exact GenX.rank_stability_any mat tr σ (jointPL_phiMF φ hφ) jointPL_psi0
    (GenX.degMomentFree_of_momentFree mat tr σ _ _ (momentFree_phiMF φ) K) y f b hy hf hZ n Ws j

/-- Zero stability of a general NETSOR⊤ program, exact at every width. -/
theorem netsorGen_zero_stability (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p) {K : ℕ}
    {f : (Fin K → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) (h0 : ∀ x, 0 ≤ f x)
    (havg : ∀ ε > 0, Tendsto (fun n => matsLaw M n
      {Ws | ε ≤ |(∑ i, f (gvarsT mat tr σ φ n K Ws i)) / n|}) atTop (𝓝 0))
    (n : ℕ) (Ws : Idx M n → ℝ) (j : Fin n) : f (gvarsT mat tr σ φ n K Ws j) = 0 := by
  simp_rw [gvarsT_eq_genX mat tr σ φ] at havg ⊢
  exact GenX.zero_stability mat tr σ (jointPL_phiMF φ hφ) jointPL_psi0
    (GenX.degMomentFree_of_momentFree mat tr σ _ _ (momentFree_phiMF φ) K) hf h0 havg n Ws j

end TensorEngine.Programs
