import TensorEngine.Proofs.BorelFeedback.VarDim.FirstColumn

open Set Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable

lemma last_integral {M L K k : ℕ} {P : Program (Fin 2) M L} {p : Scales}
    (hB : P.jointBorel K) (hk : k < K)
    [IsProbabilityMeasure (P.pop p k).law] {a v : ℝ}
    (hm : ∀ u, meanStar P.mat P.tr p.σ (P.freeze p) p.γ (P.pop p k).law u = a)
    (hv : P.pivot p k = v) {g : ℝ → ℝ} (hg : Measurable g) :
    (∫ u, g (u (Fin.last k)) ∂(P.pop p (k+1)).law) = ∫ z, g (a+√v*z) ∂gaussianReal 0 1 := by
  have h : Measurable (fun u : Row (k+1) => g (u (Fin.last k))) := hg.comp (measurable_pi_apply _)
  rw [population_step_law,integral_map (measurable_population_step hB hk).aemeasurable
    h.aestronglyMeasurable]
  unfold Program.pivot at hv
  simp only [stepRow,Fin.snoc_last,hm,hv]
  simpa only [probReal_univ,one_smul] using (integral_fun_snd (μ := (P.pop p k).law) (ν := gaussianReal 0 1)
    (fun z => g (a+√v*z)))

lemma single_stein {M L K k j : ℕ} {P : Program (Fin 2) M L} {p : Scales}
    (hB : P.jointBorel K) (hg : ∀ i < K, PolyBounded (P.freeze p i)) (hk : k < K)
    (hs : P.keep p k (oppClass P.mat P.tr k) = {j}) :
    popGram p.σ (P.freeze p) (P.pop p k).law j j * P.stein p k j =
      p.γ k * ∫ u, eg u j * resStar P.mat P.tr p.σ (P.freeze p) (P.pop p k).law u ∂(P.pop p k).law := by
  let S := P.keep p k (oppClass P.mat P.tr k)
  have hj : j ∈ S := by
    rw [show S = {j} from hs]
    exact Finset.mem_singleton_self _
  have hdet := isUnit_det_gramMat_retained (fun i => population_inp_memLp hB hg hk i)
    (show S ⊆ retained P.mat P.tr p.σ (P.freeze p) (P.pop p k).law (oppClass P.mat P.tr k) from subset_rfl)
  have hh := sum_mul_solveMat hdet (fun i => p.γ k *
    ∫ u, eg u i * resStar P.mat P.tr p.σ (P.freeze p) (P.pop p k).law u ∂(P.pop p k).law) hj
  change (∑ i ∈ S, popGram p.σ (P.freeze p) (P.pop p k).law j i * P.stein p k i) = _ at hh
  rw [show S = {j} from hs,Finset.sum_singleton] at hh
  exact hh

/-- The first opposite read of a unit Gaussian column feeding a second class frozen at g(z): the second pivot is
σ₁² E g(Z)² and the opposite mean is γ₁ σ₁ E[Z g(Z)]. -/
lemma unit_return_gate {M L K : ℕ} {P : Program (Fin 2) M L} {p : Scales} {g : ℝ → ℝ}
    (hB : P.jointBorel K) (hg : ∀ i < K, PolyBounded (P.freeze p i)) (hk : 1 < K)
    (hopp : cls P.mat P.tr 0 = oppClass P.mat P.tr 1)
    (hf0 : ∀ u, P.freeze p 0 u = 1) (hf1 : ∀ u, P.freeze p 1 u = g (u 0)) (hgm : Measurable g)
    (hs : p.σ 0 = 1) :
    0 < P.pivot p 0 ∧ P.pivot p 1 = p.σ 1 ^ 2 * ∫ z, g z ^ 2 ∂gaussianReal 0 1 ∧
    (∀ u, meanStar P.mat P.tr p.σ (P.freeze p) p.γ (P.pop p 1).law u =
      p.γ 1 * p.σ 1 * ∫ z, z * g z ∂gaussianReal 0 1) := by
  have : IsProbabilityMeasure (P.pop p 1).law := population_probability hB hk.le
  have hp0 : 0 < P.pivot p 0 := by
    change 0 < qStar P.mat P.tr p.σ (P.freeze p) (Measure.dirac Fin.elim0)
    simp [qStar,resStar,retained,inp,hf0,hs]
  have hn : P.keep p 1 (cls P.mat P.tr 1) = ∅ := by
    apply Finset.eq_empty_of_forall_notMem
    intro i hi
    obtain ⟨hl,he,_⟩ := mem_retained_iff.1 hi
    have hi0 : i = 0 := by omega
    subst i
    exact ((cls_eq_opp_iff P.mat P.tr).1 hopp).2 ((cls_eq_iff P.mat P.tr).1 he).2
  have hS : P.keep p 1 (oppClass P.mat P.tr 1) = {0} := by
    ext j
    rw [mem_keep_iff_positive hB hg hk,Finset.mem_singleton]
    refine ⟨fun h => by omega,?_⟩
    rintro rfl
    exact ⟨by decide,hopp,hp0⟩
  have h0 (u : Row 1) : inp p.σ (P.freeze p) 1 0 u = 1 := by
    simp [inp,hf0,hs]
  have h1 (u : Row 1) :
      resStar P.mat P.tr p.σ (P.freeze p) (P.pop p 1).law u = p.σ 1 * g (u 0) := by
    change inp p.σ (P.freeze p) 1 1 u -
      ∑ i ∈ P.keep p 1 (cls P.mat P.tr 1), P.coef p 1 i * inp p.σ (P.freeze p) 1 i u = _
    rw [hn,Finset.sum_empty,sub_zero]
    change p.σ 1 * P.freeze p 1 u = _
    rw [hf1]
  have hm0 : Measurable fun u : Row 1 => u 0 := measurable_pi_apply 0
  have hq : P.pivot p 1 = p.σ 1 ^ 2 * ∫ z, g z ^ 2 ∂gaussianReal 0 1 := by
    change qStar P.mat P.tr p.σ (P.freeze p) (P.pop p 1).law = _
    simp only [qStar,h1,mul_pow,integral_const_mul]
    exact congrArg _ (first_unit_integral P p hf0 hs (g := fun u : Row 1 => g (u 0) ^ 2)
      ((hgm.comp hm0).pow_const 2))
  have hd : P.stein p 1 0 = p.γ 1 * p.σ 1 * ∫ z, z * g z ∂gaussianReal 0 1 := by
    have hh := single_stein hB hg hk hS
    have he (u : Row 1) : eg u 0 * (p.σ 1 * g (u 0)) = p.σ 1 * (u 0 * g (u 0)) := by
      change u 0 * _ = _
      ring
    simp only [popGram,h0,one_mul,integral_const,probReal_univ,one_smul,h1,he,integral_const_mul] at hh
    rw [hh, mul_assoc]
    exact congrArg _ (congrArg _ (first_unit_integral P p hf0 hs (g := fun u : Row 1 => u 0 * g (u 0))
      (hm0.mul (hgm.comp hm0))))
  refine ⟨hp0,hq,fun u => ?_⟩
  change (∑ i ∈ P.keep p 1 (cls P.mat P.tr 1), P.coef p 1 i * eg u i) +
    (∑ i ∈ P.keep p 1 (oppClass P.mat P.tr 1), P.stein p 1 i * inp p.σ (P.freeze p) 1 i u) = _
  rw [hn,Finset.sum_empty,zero_add,hS,Finset.sum_singleton,hd,h0,mul_one]

/-- The first opposite read of a unit Gaussian column has both mean and variance equal to ρ. -/
lemma unit_return {M L K : ℕ} {P : Program (Fin 2) M L} {p : Scales} {ρ : ℝ}
    (hB : P.jointBorel K) (hg : ∀ i < K, PolyBounded (P.freeze p i)) (hk : 1 < K)
    (hopp : cls P.mat P.tr 0 = oppClass P.mat P.tr 1)
    (hf0 : ∀ u, P.freeze p 0 u = 1) (hf1 : ∀ u, P.freeze p 1 u = u 0)
    (hρ : 0 < ρ) (hs : p.σ 0 = 1) (hs' : p.σ 1 = √ρ) (ht : p.γ 1 = √ρ) :
    0 < P.pivot p 0 ∧ P.pivot p 1 = ρ ∧
    (∀ u, meanStar P.mat P.tr p.σ (P.freeze p) p.γ (P.pop p 1).law u = ρ) ∧
    (∫ u : Row 2, u 1 ∂(P.pop p 2).law) = ρ := by
  obtain ⟨hp0,hq,hm⟩ := unit_return_gate (g := id) hB hg hk hopp hf0 hf1 measurable_id hs
  have h2 : (∫ z : ℝ, id z ^ 2 ∂gaussianReal 0 1) = 1 := integral_sq_std
  have h2' : (∫ z : ℝ, z * id z ∂gaussianReal 0 1) = 1 := by
    simp only [id, ← sq]
    exact integral_sq_std
  have hq' : P.pivot p 1 = ρ := by rw [hq,hs',Real.sq_sqrt hρ.le,h2,mul_one]
  have hm' (u : Row 1) : meanStar P.mat P.tr p.σ (P.freeze p) p.γ (P.pop p 1).law u = ρ := by
    rw [hm u,hs',ht,h2',mul_one,Real.mul_self_sqrt hρ.le]
  have : IsProbabilityMeasure (P.pop p 1).law := population_probability hB hk.le
  refine ⟨hp0,hq',hm',?_⟩
  refine (last_integral hB hk hm' hq' measurable_id).trans ?_
  change (∫ z, ρ + √ρ*z ∂gaussianReal 0 1) = _
  have hint : Integrable (fun z : ℝ => z) (gaussianReal 0 1) :=
    (memLp_id_gaussianReal' (μ := 0) (v := 1) 2 (by simp)).integrable (by norm_num)
  rw [integral_add (integrable_const _) (hint.const_mul _),
    integral_const_mul,integral_id_gaussianReal,mul_zero,add_zero,integral_const,probReal_univ,one_smul]

end TensorEngine.BorelFeedback.VarDim
