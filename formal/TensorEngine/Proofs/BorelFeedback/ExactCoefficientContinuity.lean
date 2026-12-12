-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.LiftedInputH1
import TensorEngine.Proofs.BorelFeedback.HybridCenter
import TensorEngine.Proofs.BorelFeedback.EnvelopeAlgebra
import TensorEngine.Proofs.Programs.Measurable.ParamError

open Filter Finset MeasureTheory
open scoped Topology Matrix

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable

variable {M L K : ℕ} {P : Program M L} {c : Coefficients L}

/-- The continuous local normal-equation solution is the unique exact coefficient. -/
lemma continuous_exact_coeff_aux (h : HybridHyp P K ∅ c) (k : ℕ) (hk : k < K) (hz : P.pivot k = 0) :
    ∀ a ∈ P.same k, c k (P.pop k).θ a = P.coef k a ∧
      ContinuousAt (fun t => c k t a) (P.pop k).θ := by
  classical
  let ν := P.reducedLaw k
  let θ := (P.pop k).θ
  let S := P.same k
  let J := insert k S
  let F (a : ℕ) : Row (Fintype.card ↑(P.pos k)) × Row L → ℝ :=
    P.comp c (k := k) (fun x => P.inputAt a x.1 x.2)
  let Γ (t : Row L) (a b : ℕ) := ∫ u, F a (u,t)*F b (u,t) ∂ν
  let b (t : Row L) (a : ℕ) := Γ t a k
  have hν := (reduced_probability_moments h.standing k hk.le).2
  have hF (a : ℕ) : H1 ν θ (F a) := by
    by_cases ha : a ≤ k
    · exact h1_lifted_exact_input h hk.le ha (ha.trans_lt hk)
    · have he : F a = fun _ => 0 := by
        funext x
        simp [F, Program.comp, Program.inputAt, ha]
      rw [he]
      exact h1_const ν θ 0
  have hProd (a b : ℕ) : H1 ν θ (fun x => F a x * F b x) := h1_product hν (hF a) (hF b)
  have hΓ : ContinuousAt Γ θ :=
    continuousAt_pi.2 fun a => continuousAt_pi.2 fun j => continuousAt_integral_h1 hν (hProd a j)
  have hb (a : ℕ) : ContinuousAt (fun t => b t a) θ := continuousAt_integral_h1 hν (hProd a k)
  have hEmbed (u : Row (Fintype.card ↑(P.pos k))) :
      P.embed ∅ c k θ u 0 = P.frozenEmbed k u := by
    have hz (v : Row (Fintype.card ↑(P.deadAt (∅ : Set ℕ) k))) : v = 0 := by
      have hd : Fintype.card ↑(P.deadAt (∅ : Set ℕ) k) = 0 := by simp [Program.deadAt]
      letI : Subsingleton (Row (Fintype.card ↑(P.deadAt (∅ : Set ℕ) k))) := by
        rw [hd]
        infer_instance
      exact Subsingleton.elim _ _
    have he := hybrid_embed_center_of_coefficients (dead := (∅ : Set ℕ)) h.causal hk.le
      (fun a ha hzero _ => hybrid_exact_coeff_center h a (ha.trans hk) hzero (by simp)) u
    rw [hz (P.surrogate ∅ k u)] at he
    exact he
  have hΓ₀ (a b : ℕ) (ha : a ≤ k) (hb : b ≤ k) : Γ θ a b =
      popGram 1 P.freeze (P.pop k).law a b := by
    let G (w : Row k) := inp 1 P.freeze k a w * inp 1 P.freeze k b w
    have hM (j : ℕ) : Measurable (inp 1 P.freeze k j) := by
      rw [← inp_clipFrozen_eq hk j]
      exact measurable_inp (measurable_clipFrozen h.standing) k j
    have hG : Measurable G := (hM a).mul (hM b)
    change (∫ u, P.inputAt a (P.embed ∅ c k θ u 0) θ *
      P.inputAt b (P.embed ∅ c k θ u 0) θ ∂ν) = _
    have hA (u : Row (Fintype.card ↑(P.pos k))) :
        P.inputAt a (P.embed ∅ c k θ u 0) θ = inp 1 P.freeze k a (P.frozenEmbed k u) := by
      rw [hEmbed]
      exact inputAt_population P ha _
    have hB (u : Row (Fintype.card ↑(P.pos k))) :
        P.inputAt b (P.embed ∅ c k θ u 0) θ = inp 1 P.freeze k b (P.frozenEmbed k u) := by
      rw [hEmbed]
      exact inputAt_population P hb _
    simp_rw [hA, hB]
    change (∫ u, G (P.frozenEmbed k u) ∂ν) = ∫ w, G w ∂(P.pop k).law
    rw [← integral_map (measurable_frozenEmbed_aux P k).aemeasurable hG.aestronglyMeasurable,
      reduced_frozen_pushforward h.standing k hk.le]
  have hdet : IsUnit (gramMat (Γ θ) S).det := by
    have he : gramMat (Γ θ) S = gramMat (popGram 1 P.freeze (P.pop k).law) S :=
      Matrix.ext fun i j => hΓ₀ i.val j.val (mem_retained_iff.1 i.property).1.le
        (mem_retained_iff.1 j.property).1.le
    rw [he]
    exact isUnit_det_gramMat_retained (memLp_population_inp h.standing k hk) subset_rfl
  have hdetN : ∀ᶠ t in 𝓝 θ, IsUnit (gramMat (Γ t) S).det := by
    have hh := (continuous_detF S).continuousAt.comp hΓ
    have hOpen : IsOpen (({0} : Set ℝ)ᶜ) := isClosed_singleton.isOpen_compl
    have hN : {z : ℝ | z ≠ 0} ∈ 𝓝 (detF S (Γ θ)) := hOpen.mem_nhds hdet.ne_zero
    have hNN : ∀ᶠ t in 𝓝 θ, detF S (Γ t) ≠ 0 := hh hN
    exact hNN.mono fun x hx => isUnit_iff_ne_zero.2 hx
  have hInt (i j : J) : ∀ᶠ t in 𝓝 θ, Integrable (fun u => F i.val (u,t)*F j.val (u,t)) ν := by
    obtain ⟨hm,r,hr,C,p,hg⟩ := (hProd i.val j.val).1
    filter_upwards [Metric.ball_mem_nhds θ hr] with t ht
    have ht' : ‖t-θ‖ ≤ r := by simpa only [Metric.mem_ball,dist_eq_norm] using (show dist t θ < r from ht).le
    exact hν.integrable (hm.comp (measurable_id.prodMk measurable_const)).aestronglyMeasurable
      ⟨C,p,fun u => hg u t ht'⟩
  have hIntN := Filter.eventually_all.2 (fun i : J => Filter.eventually_all.2 (hInt i))
  obtain ⟨r,hr,N,hmN,hN,hExact⟩ := h.exact k hk hz (by simp)
  have hNear : ∀ᶠ t in 𝓝 θ, ‖t-θ‖ ≤ r := by
    filter_upwards [Metric.ball_mem_nhds θ hr] with t ht
    simpa only [dist_eq_norm] using (show dist t θ < r from ht).le
  have hNormal : ∀ᶠ t in 𝓝 θ, ∀ j ∈ S, c k t j = solveMat (Γ t) S (b t) j := by
    filter_upwards [hdetN, hIntN, hNear] with t hdet hI hDist
    have hAE : ∀ᵐ u ∂ν, F k (u,t) = ∑ j ∈ S, c k t j * F j (u,t) := by
      have hAE : ∀ᵐ u ∂ν, u ∉ N := by
        rw [ae_iff]
        have hSet : {u | ¬ u ∉ N} = N := Set.ext fun u => by simp
        rw [hSet]
        exact hN
      filter_upwards [hAE] with u hu
      have hh := hExact u hu 0 t hDist
      have hSelf (w : Row k) : GenX.restrRow (le_rfl : k ≤ k) w = w := rfl
      simpa only [F,Program.comp,Program.inputAt,dite_eq_left le_rfl,hSelf] using hh
    let C (j : S) := c k t j.val
    have hG : (gramMat (Γ t) S) *ᵥ C = fun i : S => b t i.val := by
      funext i
      change (∑ j : S, Γ t i.val j.val * c k t j.val) = Γ t i.val k
      rw [Finset.sum_coe_sort S (fun j => Γ t i.val j * c k t j)]
      let G (j : ℕ) (u : Row (Fintype.card ↑(P.pos k))) := c k t j * (F i.val (u,t) * F j (u,t))
      have hGm (j : ℕ) (hj : j ∈ S) : Integrable (G j) ν :=
        (hI ⟨i.val,mem_insert_of_mem i.property⟩ ⟨j,mem_insert_of_mem hj⟩).const_mul _
      have he (j : ℕ) : Γ t i.val j * c k t j = ∫ u, G j u ∂ν := by
        dsimp only [Γ,G]
        rw [integral_const_mul,mul_comm]
      simp_rw [he]
      rw [← integral_finset_sum _ hGm]
      apply integral_congr_ae
      filter_upwards [hAE] with u hu
      dsimp only [G]
      rw [hu,Finset.mul_sum]
      exact Finset.sum_congr rfl fun _ _ => by ring
    have hC := congrArg (fun z => (gramMat (Γ t) S)⁻¹ *ᵥ z) hG
    rw [Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul _ hdet, Matrix.one_mulVec] at hC
    intro j hj
    simpa only [C,solveMat,dite_eq_left hj] using congrFun hC ⟨j,hj⟩
  intro a ha
  refine ⟨hybrid_exact_coeff_center h k hk hz (by simp) a ha,?_⟩
  exact (continuousAt_solveMat_of hΓ hdet.ne_zero hb a).congr
    (hNormal.mono fun t ht => (ht a ha).symm)

end TensorEngine.BorelFeedback
