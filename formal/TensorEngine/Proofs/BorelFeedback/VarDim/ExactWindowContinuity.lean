import TensorEngine.Proofs.BorelFeedback.VarDim.LiftedWindowTests
import TensorEngine.Proofs.BorelFeedback.VarDim.PopulationWindowEvidence

open Finset Filter MeasureTheory
open scoped Matrix Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable

/-- On the surrogate graph only the scalar argument can oscillate. -/
lemma h1_surrogate {d e L : ℕ} {ν : Measure (Row d)} {A : Row d →L[ℝ] Row e}
    {θ : Row L} {f : (Row d × Row e) × Row L → ℝ} (h : H2b ν A θ f) :
    H1 ν θ (fun x => f ((x.1,A x.1),x.2)) := by
  obtain ⟨r,C,p,N,D,h⟩ := h
  refine ⟨⟨h.measurable.comp ((measurable_fst.prodMk
    (A.continuous.measurable.comp measurable_fst)).prodMk measurable_snd),
    r,h.envelope.positive,|C| * (1+‖A‖)^p,p,?_⟩,r,D,h.envelope,N,h.nullMeas,h.null,?_⟩
  · intro u t ht
    refine (h.growth u (A u) t ht).trans ?_
    rw [mul_assoc, ← mul_pow]
    exact mul_le_mul (le_abs_self _) (pow_le_pow_left₀ (by positivity)
      (by nlinarith [A.le_opNorm u,norm_nonneg A]) p) (by positivity) (abs_nonneg _)
  · intro s hs hsr u hu t ht
    exact h.osc s hs hsr u hu (A u) t (by simpa using hs.le) ht

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L k K : ℕ}
  {P : Program C M L} {p : Scales} {dead : Set ℕ} {b : Coefficients L}

/-- A live zero pivot has continuous exact coefficients even when other zero rows are free. -/
lemma continuous_window_coeff (h : Valid P p (.hybrid dead b) K)
    (hk : k < K) (hz : P.pivot p k = 0) (hd : k ∉ dead) :
    ∀ a ∈ P.keep p k (cls P.mat P.tr k), ContinuousAt (fun t => b k t a) (P.pop p k).θ := by
  let J := P.keep p k (cls P.mat P.tr k)
  let θ := (P.pop p k).θ
  let ν := P.reducedLaw p k
  let A := P.surrogate p dead k
  let w (u : Row (Fintype.card ↑(P.pos p k))) (t : Row L) := P.embed p dead b k t u (A u)
  let Y (a : ℕ) (x : Row (Fintype.card ↑(P.pos p k)) × Row L) :=
    p.σ a * gateAt P a (w x.1 x.2,x.2)
  have hν := valid_reduced_moments h hk.le
  have hY (a : ℕ) : H1 ν θ (Y a) := by
    have hg : P.osc p dead b (gateAt P a (k := k)) := lifted_window_gate_admitted h hk a
    exact h1_product hν (h1_const ν θ (p.σ a)) (h1_surrogate hg.2)
  have hc (u) : w u θ = P.frozenEmbed p k u :=
    hybrid_window_embed_at_center h.1.causal hk.le (fun j hj =>
      ((hybrid_population_window_data h j (hj.trans hk).le).2 (hj.trans hk)).2) u
  have he (a : ℕ) (u) : Y a (u,θ) = inp p.σ (P.freeze p) k a (P.frozenEmbed p k u) := by
    by_cases ha : a ≤ k
    · simp only [Y,gateAt,dite_eq_left ha,hc,frozen_window_inputAt p ha,θ]
    · simp only [Y,gateAt,dite_eq_right ha,inp,mul_zero]
  have hB := valid_jointBorel h
  have hm (a : ℕ) : Measurable (inp p.σ (P.freeze p) k a) := by
    unfold inp
    split_ifs with ha
    · exact ((hB.1.1 a (ha.trans_lt hk)).comp
        ((GenX.measurable_restrRow ha).prodMk measurable_const)).const_mul _
    · exact measurable_const
  have hPush := scaled_reduced_frozen_pushforward_of_memLp hB
    (fun _ hj => valid_population_inp_memLp h hj) hk.le
  have hGram : (fun i j => ∫ u, Y i (u,θ)*Y j (u,θ) ∂ν) =
      popGram p.σ (P.freeze p) (P.pop p k).law := by
    funext i j
    simp only [he]
    have hi := integral_map (μ := ν) (measurable_frozenEmbed (P := P) (p := p) (k := k)).aemeasurable
      ((hm i).mul (hm j)).aestronglyMeasurable
    change ν.map (P.frozenEmbed p k) = _ at hPush
    rw [hPush] at hi
    exact hi.symm
  apply continuous_exact_solution hν Y hY J k
  · rw [hGram]
    exact isUnit_det_gramMat_retained (valid_population_inp_memLp h hk) subset_rfl
  · obtain ⟨r,hr,N,_,hN,⟨σ,_,hσ⟩,hex⟩ := h.1.exact k hk hz hd
    filter_upwards [Metric.closedBall_mem_nhds θ hr] with t ht
    have hnull : ∀ᵐ u ∂ν, u ∉ N := by
      rw [ae_iff]
      rw [show {u | ¬ u ∉ N} = N from Set.ext fun u => by simp]
      exact hN
    filter_upwards [hnull] with u hu
    have hgate := hex u hu (A u) t (by simpa only [Metric.mem_closedBall,dist_eq_norm] using ht)
    change P.gate k (w u t) t = ∑ a ∈ J, b k t a * gateAt P a (w u t,t) at hgate
    have hself : gateAt P k (w u t,t) = P.gate k (w u t) t := by
      rw [gateAt,dite_eq_left le_rfl]
      rfl
    unfold Y
    rw [hself,hgate,Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro a ha
    have hscale : p.σ a = p.σ k := by
      have hs (j : ℕ) (hj : j ≤ k) : p.σ j = σ (cls P.mat P.tr j) := congrFun hσ ⟨j,Nat.lt_succ_of_le hj⟩
      rw [hs a (mem_retained_iff.1 ha).1.le,hs k le_rfl,(mem_retained_iff.1 ha).2.1]
    rw [hscale,mul_left_comm]

end TensorEngine.BorelFeedback.VarDim
