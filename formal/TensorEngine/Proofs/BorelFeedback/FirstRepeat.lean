import TensorEngine.Proofs.BorelFeedback.FrozenPopulation
import TensorEngine.Proofs.BorelFeedback.ReducedRowGeometry

open Finset Filter MeasureTheory ProbabilityTheory
open scoped Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (popGram retained resStar qStar)

variable {M L K : ℕ} {P : Program M L}

/-- A repeated constant population input has coefficient one and zero innovation. -/
lemma first_repeat_geometry (hs : Standing P K) (hK : 2 ≤ K)
    (hclass : cls P.mat P.tr 0 = cls P.mat P.tr 1)
    (hpos : 0 < P.pivot 0) (h₀ : ∀ u, P.freeze 0 u = 1) (h₁ : ∀ u, P.freeze 1 u = 1) :
    P.same 1 = {0} ∧ P.coef 1 0 = 1 ∧ P.pivot 1 = 0 ∧
      ∀ᵐ u ∂(P.pop 2).law, u 1 = u 0 := by
  have hlt : 1 < K := by omega
  have hS : P.same 1 = {0} := by
    ext a
    rw [Program.same, mem_retained_population hs hlt]
    simp only [Finset.mem_singleton]
    exact ⟨fun h => by omega, fun h => h ▸ ⟨by decide, hclass, hpos⟩⟩
  let Γ := popGram 1 P.freeze (P.pop 1).law
  letI := (probability_moments_pop hs 1 hlt.le).1
  have h00 : Γ 0 0 = 1 := by simp [Γ, popGram, inp, h₀]
  have h01 : Γ 0 1 = 1 := by simp [Γ, popGram, inp, h₀, h₁]
  have hdet : IsUnit (Programs.Measurable.gramMat Γ (P.same 1)).det :=
    Programs.Measurable.isUnit_det_gramMat_retained (memLp_population_inp hs 1 hlt) subset_rfl
  have hmem : 0 ∈ P.same 1 := by simp [hS]
  have hC : P.coef 1 0 = 1 := by
    have he := Programs.Measurable.sum_mul_solveMat hdet (fun a => Γ a 1) hmem
    change (∑ a ∈ P.same 1, Γ 0 a * P.coef 1 a) = Γ 0 1 at he
    simpa only [hS, sum_singleton, h00, h01, one_mul] using he
  have hq : P.pivot 1 = 0 := by
    have hr (u : Row 1) : resStar P.mat P.tr 1 P.freeze (P.pop 1).law u = 0 := by
      change inp 1 P.freeze 1 1 u - ∑ j ∈ P.same 1, P.coef 1 j * inp 1 P.freeze 1 j u = 0
      simp [hS, hC, inp, h₀, h₁]
    simp only [Program.pivot, qStar, hr, zero_pow (by decide : (2 : ℕ) ≠ 0), integral_zero]
  refine ⟨hS,hC,hq,?_⟩
  have hm₀ : (0 : Fin 2) ∈ P.pos 2 := by simp [Program.pos, hpos]
  have hm₁ : (1 : Fin 2) ∉ P.pos 2 := by simp [Program.pos, hq]
  have hd : (1 : Fin 2) ∉ P.deadAt ∅ 2 := by simp [Program.deadAt]
  filter_upwards [population_row_frozen_ae hs 2 hK] with u hu
  change P.frozenEmbed 2 (pick (P.pos 2) u) = u at hu
  have hu₁ := congrFun hu (1 : Fin 2)
  have he : P.frozenEmbed 2 (pick (P.pos 2) u) 1 = u 0 := by
    simp only [Program.frozenEmbed, Program.embed, hm₁, hd, if_false, hS, sum_singleton, hC, one_mul,
      Fin.val_one]
    exact picked_pick_of_mem _ _ _ hm₀
  exact hu₁.symm.trans he

/-- With only the constant first input retained, a nonconstant frozen input has positive pivot. -/
lemma pivot_pos_of_nonconstant (hs : Standing P K) {k : ℕ} (hk : k < K)
    (hS : P.same k ⊆ {0}) (h₀ : ∀ u, P.freeze 0 u = 1)
    (hne : ∀ b : ℝ, ¬ ∀ᵐ u ∂(P.pop k).law, P.freeze k u = b) : 0 < P.pivot k := by
  by_contra! hn
  have hq : P.pivot k = 0 := le_antisymm hn (integral_nonneg fun _ => sq_nonneg _)
  let b := ∑ a ∈ P.same k, P.coef k a
  apply hne b
  have hr (u : Row k) : resStar P.mat P.tr 1 P.freeze (P.pop k).law u = P.freeze k u - b := by
    change inp 1 P.freeze k k u - ∑ a ∈ P.same k, P.coef k a * inp 1 P.freeze k a u = _
    simp only [inp, dite_eq_left le_rfl, Pi.one_apply, one_mul]
    congr 1
    refine sum_congr rfl fun a ha => ?_
    have ha₀ : a = 0 := mem_singleton.1 (hS ha)
    subst a
    simp [h₀]
  filter_upwards [Programs.Measurable.resStar_ae_zero (population_resStar_sq_integrable hs hk) hq]
    with u hu
  exact sub_eq_zero.mp ((hr u).symm.trans hu)

/-- A nonconstant affine perturbation of a constant population input obstructs hybrid exactness. -/
lemma no_hybrid_first_affine {j : Fin L} (hj : (P.pop 1).θ j = 0)
    (hpos : 0 < P.pivot 0) (hS : P.same 1 = {0}) (hq : P.pivot 1 = 0) (hK : 1 < K)
    (h₀ : ∀ u t, P.input 0 u t = 1)
    (h₁ : ∀ u t, 0 < t j → P.input 1 u t = 1 + t j * u 0)
    (hnc : ∀ b : ℝ, ¬ ∀ᵐ u ∂(P.pop 1).law, u 0 = b) :
    ¬ ∃ c : Coefficients L, HybridHyp P K ∅ c := by
  rintro ⟨c,h⟩
  obtain ⟨r,hr,N,hNm,hN,he⟩ := h.exact 1 hK hq (by simp)
  let t := (P.pop 1).θ + Pi.single j r
  have htj : t j = r := by simp [t, hj]
  have htr : ‖t - (P.pop 1).θ‖ ≤ r := by
    rw [show t - (P.pop 1).θ = Pi.single j r by simp [t]]
    exact (pi_norm_le_iff_of_nonneg hr.le).2 fun a => by
      by_cases ha : a = j <;> simp [Pi.single_apply, ha, abs_of_pos hr, hr.le]
  have hp : (0 : Fin 1) ∈ P.pos 1 := by simp [Program.pos, hpos]
  let b := (c 1 t 0 - 1) / r
  apply hnc b
  have hμ : (P.pop 1).law (pick (P.pos 1) ⁻¹' N) = 0 := by
    rw [← Measure.map_apply (measurable_pick _) hNm]
    exact hN
  have hNae : ∀ᵐ u ∂(P.pop 1).law, pick (P.pos 1) u ∉ N := by
    apply ae_iff.2
    rw [show {u | ¬ pick (P.pos 1) u ∉ N} = pick (P.pos 1) ⁻¹' N by ext u; simp]
    exact hμ
  filter_upwards [hNae] with u hu
  have hw := he _ hu 0 t htr
  dsimp only at hw
  rw [h₁ _ _ (htj.symm ▸ hr), htj, hS, sum_singleton] at hw
  have h₀' : P.inputAt 0 (P.embed ∅ c 1 t (pick (P.pos 1) u) 0) t = 1 := by
    simp [Program.inputAt, h₀]
  rw [h₀', mul_one] at hw
  have hEmb : P.embed ∅ c 1 t (pick (P.pos 1) u) 0 0 = u 0 := by
    simp only [Program.embed, hp, if_true]
    exact picked_pick_of_mem _ _ _ hp
  rw [hEmb] at hw
  apply (eq_div_iff hr.ne').2
  linarith

/-- A nonzero multiple of the first population output in a two-step prefix is not constant. -/
lemma prefix_two_nonconstant (hs : Standing P K) (hK : 2 ≤ K)
    (hfirst : ∀ b : ℝ, ¬ ∀ᵐ u ∂(P.pop 1).law, u 0 = b)
    {F : Row 2 → ℝ} {q : ℝ} (hq : q ≠ 0) (hF : ∀ᵐ u ∂(P.pop 2).law, F u = q * u 0) :
    ∀ b : ℝ, ¬ ∀ᵐ u ∂(P.pop 2).law, F u = b := by
  intro b hb
  apply hfirst (b / q)
  rw [← population_law_restrRow hs (show 1 ≤ 2 by decide) hK]
  apply (ae_map_iff (GenX.measurable_restrRow (show 1 ≤ 2 by decide)).aemeasurable
    (measurableSet_eq_fun (measurable_pi_apply (0 : Fin 1)) measurable_const)).2
  filter_upwards [hb,hF] with u hu hv
  change u 0 = b / q
  exact (eq_div_iff hq).2 ((mul_comm (u 0) q).trans (hv.symm.trans hu))

/-- For a nonconstant first output, an affine input lies in the constant span exactly at zero slope. -/
lemma first_affine_inSpan_iff {n k : ℕ} {G : Fin n → Row k} {z : Row n} {a : ℝ}
    (hS : P.same 1 = {0}) (h₀ : GenX.xin P.X G 0 = 1)
    (h₁ : GenX.xin P.X G 1 = fun i => 1 + a * z i) (hnc : ∃ i j, z i ≠ z j) :
    P.inSpan G 1 ↔ a = 0 := by
  unfold Program.inSpan
  simp only [hS, sum_singleton, h₀, h₁]
  constructor
  · rintro ⟨b,hb⟩
    obtain ⟨i,j,hij⟩ := hnc
    have hi : 1 + a * z i = b 0 := by simpa using congrFun hb i
    have hj : 1 + a * z j = b 0 := by simpa using congrFun hb j
    have h : a * (z i - z j) = 0 := by linarith [mul_sub a (z i) (z j)]
    exact (mul_eq_zero.1 h).resolve_right (sub_ne_zero.2 hij)
  · intro h
    exact ⟨fun _ => 1, by funext i; simp [h]⟩

end TensorEngine.BorelFeedback
