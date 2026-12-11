-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.PopulationScalars
import TensorEngine.Proofs.BorelFeedback.ReducedRowGeometry

open Filter MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L K k : ℕ} {P : Program M L}

/-- Removing not-yet-visible parameters does not increase the distance between scalar vectors. -/
lemma norm_clipScalars_sub_le (P : Program M L) (a : ℕ) (t s : Row L) :
    ‖clipScalars P a t - clipScalars P a s‖ ≤ ‖t-s‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun j => ?_
  by_cases hj : P.time j ≤ a
  · simpa only [Pi.sub_apply,clipScalars,hj,if_true] using norm_le_pi_norm (t-s) j
  · simp [clipScalars,hj,norm_nonneg]

/-- An input is unchanged by deleting the parameters hidden from it. -/
lemma input_clipScalars (P : Program M L) (a : ℕ) (u : Row a) (t : Row L) :
    P.input a u (clipScalars P a t) = P.input a u t := by
  unfold Program.input
  apply congrArg (fun v => P.φ a (u,v))
  funext j
  simp [clipScalars,j.property]

private lemma norm_restrRow_le {j k : ℕ} (hj : j ≤ k) (u : Row k) :
    ‖GenX.restrRow hj u‖ ≤ ‖u‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun i => norm_le_pi_norm u _

/-- In the restricted branch the admitted old inputs grow polynomially in the full row
    throughout a common neighborhood of the frozen visible parameters. -/
lemma restricted_inputAt_growth (h : P.integrands K (fun _ F => P.osc F))
    (hk : k < K) (a : ℕ) (ha : a ≤ k) :
    ∃ r > 0, ∃ C : ℝ, 0 ≤ C ∧ ∃ p : ℕ, ∀ (u : Row k) (t : Row L),
      ‖t-(P.pop k).θ‖ ≤ r → |P.inputAt a u t| ≤ C*(1+‖u‖)^p := by
  obtain ⟨r,C,p,N,D,ho⟩ := h.1 a (ha.trans_lt hk)
  have hC : 0 ≤ C := by
    have h := ho.growth 0 0 (P.pop a).θ (by simpa using ho.envelope.positive.le)
    simp only [norm_zero,add_zero,one_pow,mul_one] at h
    exact (abs_nonneg _).trans h
  refine ⟨r,ho.envelope.positive,C*2^p,mul_nonneg hC (by positivity),p,fun u t ht => ?_⟩
  let v := GenX.restrRow ha u
  let v₁ := pick (P.pos a) v
  let v₂ := pick (P.deadAt Set.univ a) v
  let t₀ := clipScalars P a t
  have hnear : ‖t₀-(P.pop a).θ‖ ≤ r := by
    rw [← clipScalars_pop P ha]
    exact (norm_clipScalars_sub_le P a t (P.pop k).θ).trans ht
  have hbase := ho.growth v₁ v₂ t₀ hnear
  have hv : P.merge a v₁ v₂ = v := merge_picks P a v
  have hbase' : |P.inputAt a u t| ≤ C*(1+‖v₁‖+‖v₂‖)^p := by
    change |P.input a (P.merge a v₁ v₂) t₀| ≤ _ at hbase
    rw [hv,input_clipScalars] at hbase
    simpa only [Program.inputAt,dite_eq_left ha] using hbase
  have h1 : ‖v₁‖ ≤ ‖u‖ := (norm_pick_le_reduced _ v).trans (norm_restrRow_le ha u)
  have h2 : ‖v₂‖ ≤ ‖u‖ := (norm_pick_le_reduced _ v).trans (norm_restrRow_le ha u)
  calc
    _ ≤ C*(1+‖v₁‖+‖v₂‖)^p := hbase'
    _ ≤ C*(2*(1+‖u‖))^p := mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) (by linarith) p) hC
    _ = _ := by rw [mul_pow,mul_assoc]

lemma embed_clipScalars {dead : Set ℕ} {c : Coefficients L} (h : P.Causal c K)
    (ha : k ≤ K) (t : Row L)
    (u : Row (Fintype.card ↑(P.pos k))) (v : Row (Fintype.card ↑(P.deadAt dead k))) :
    P.embed dead c k (clipScalars P k t) u v = P.embed dead c k t u v := by
  funext i
  have hc : c i.val (clipScalars P k t) = c i.val t :=
    h i.val (i.isLt.trans_le ha) _ _ (fun j hj => by simp [clipScalars,hj.trans i.isLt.le])
  simp only [Program.embed,hc]

/-- In the hybrid branch row growth follows by projecting an exact reconstruction to the
    prefix of the tested input. No regularity in the positive coordinates is assumed. -/
lemma hybrid_inputAt_growth {dead : Set ℕ} {c : Coefficients L} (h : HybridHyp P K dead c)
    (hk : k < K) (a : ℕ) (ha : a ≤ k) :
    ∃ r > 0, ∃ C : ℝ, 0 ≤ C ∧ ∃ p : ℕ, ∀ (u : Row k) (t : Row L),
      u = P.embed dead c k t (pick (P.pos k) u) (pick (P.deadAt dead k) u) →
      ‖t-(P.pop k).θ‖ ≤ r → |P.inputAt a u t| ≤
        C*(1+‖pick (P.pos k) u‖+‖pick (P.deadAt dead k) u‖)^p := by
  obtain ⟨r,C,p,N,D,ho⟩ := h.integrands.1 a (ha.trans_lt hk)
  have hC : 0 ≤ C := by
    have h := ho.growth 0 0 (P.pop a).θ (by simpa using ho.envelope.positive.le)
    simp only [norm_zero,add_zero,one_pow,mul_one] at h
    exact (abs_nonneg _).trans h
  refine ⟨r,ho.envelope.positive,C,hC,p,fun u t hu ht => ?_⟩
  let v := GenX.restrRow ha u
  let v₁ := pick (P.pos a) v
  let v₂ := pick (P.deadAt dead a) v
  let t₀ := clipScalars P a t
  have hnear : ‖t₀-(P.pop a).θ‖ ≤ r := by
    rw [← clipScalars_pop P ha]
    exact (norm_clipScalars_sub_le P a t (P.pop k).θ).trans ht
  have hbase := ho.growth v₁ v₂ t₀ hnear
  have hv : P.embed dead c a t₀ v₁ v₂ = v :=
    (embed_clipScalars h.causal (ha.trans (hk.le)) t v₁ v₂).trans (restrRow_embed_of_eq ha u t hu).symm
  have hbase' : |P.inputAt a u t| ≤ C*(1+‖v₁‖+‖v₂‖)^p := by
    change |P.input a (P.embed dead c a t₀ v₁ v₂) t₀| ≤ _ at hbase
    rw [hv,input_clipScalars] at hbase
    simpa only [Program.inputAt,dite_eq_left ha] using hbase
  have h1 : ‖v₁‖ ≤ ‖pick (P.pos k) u‖ := norm_pick_restr_le ha _ _
    (fun i hi => by simpa [Program.pos] using hi) u
  have h2 : ‖v₂‖ ≤ ‖pick (P.deadAt dead k) u‖ := norm_pick_restr_le ha _ _
    (fun i hi => by simpa [Program.deadAt,Program.zeros] using hi) u
  exact hbase'.trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (by positivity) (by linarith) p) hC)

end TensorEngine.BorelFeedback
