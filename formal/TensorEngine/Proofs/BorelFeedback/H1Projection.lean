import TensorEngine.Proofs.BorelFeedback.Envelope
import TensorEngine.Proofs.Programs.Measurable.Moments

open Filter MeasureTheory
open scoped Topology

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs.Measurable (PolyMoments PolyBounded)

variable {d e l : ℕ} {ν : Measure (Row d)} {μ : Measure (Row e)} {θ θ' : Row l}

/-- Contractive row restriction transports an envelope along its pushforward law. -/
lemma Envelope.projection {A : Row d → Row e} (hA : Measurable A) (hnA : ∀ u, ‖A u‖ ≤ ‖u‖)
    (hmap : ν.map A = μ) {r : ℝ} {D : ℝ → Row e → ℝ} (hD : Envelope μ r D) :
    Envelope ν r (fun r u => D r (A u)) := by
  obtain ⟨B,q,hDb⟩ := hD.bound
  have hB : 0 ≤ B := by
    obtain ⟨h₁,h₂⟩ := (hDb r hD.positive le_rfl).2 0
    simpa using h₁.trans h₂
  refine ⟨hD.positive,⟨B,q,?_⟩, ?_, ?_⟩
  · intro ρ hρ hrs
    obtain ⟨hm,hb⟩ := hDb ρ hρ hrs
    refine ⟨hm.comp hA, fun u => ⟨(hb (A u)).1,((hb (A u)).2).trans ?_⟩⟩
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith [hnA u]) _) hB
  · intro ρ hρ hrs
    have hi := hD.integrable ρ hρ hrs
    rw [← hmap] at hi
    exact hi.comp_measurable hA
  · have hpos : ∀ᶠ ρ : ℝ in 𝓝[Set.Ioi 0] 0, 0 < ρ := self_mem_nhdsWithin
    have hle : ∀ᶠ ρ : ℝ in 𝓝[Set.Ioi 0] 0, ρ ≤ r :=
      nhdsWithin_le_nhds (Iic_mem_nhds hD.positive)
    apply hD.vanishes.congr'
    filter_upwards [hpos,hle] with ρ hρ hr
    have hm := (hDb ρ hρ hr).1
    rw [← hmap,integral_map hA.aemeasurable hm.aestronglyMeasurable]

/-- Projecting both rows and causally available parameters preserves an H1 envelope. -/
lemma h1_projection {A : Row d → Row e} (hA : Measurable A) (hnA : ∀ u, ‖A u‖ ≤ ‖u‖)
    (hmap : ν.map A = μ) {T : Row l → Row l} (hT : Measurable T)
    (hTθ : T θ = θ') (hnT : ∀ t, ‖T t - θ'‖ ≤ ‖t-θ‖)
    {F : Row e × Row l → ℝ} (hF : H1 μ θ' F) :
    H1 ν θ (fun x => F (A x.1,T x.2)) := by
  obtain ⟨⟨hFm,r₁,hr₁,C,p,hFg⟩, r,D,hD,N,hmN,hN,ho⟩ := hF
  have hC : 0 ≤ C := by
    have hh := hFg 0 θ' (by simpa using hr₁.le)
    simpa using (abs_nonneg _).trans hh
  let D' : ℝ → Row d → ℝ := fun r u => D r (A u)
  have hE : Envelope ν r D' := hD.projection hA hnA hmap
  refine ⟨⟨hFm.comp ((hA.comp measurable_fst).prodMk (hT.comp measurable_snd)), r₁,hr₁,C,p,?_⟩,
    r,D',hE,A ⁻¹' N,hmN.preimage hA,?_ ,?_⟩
  · intro u t ht
    refine (hFg _ _ ((hnT t).trans ht)).trans ?_
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith [hnA u]) _) hC
  · rw [← Measure.map_apply hA hmN,hmap,hN]
  · intro ρ hρ hr u hu t ht
    dsimp only
    rw [hTθ]
    exact ho ρ hρ hr (A u) hu (T t) ((hnT t).trans ht)

/-- An H1 oscillation envelope implies continuity of the population mean at its center. -/
lemma continuousAt_integral_h1 (hν : PolyMoments ν) {F : Row d × Row l → ℝ} (hF : H1 ν θ F) :
    ContinuousAt (fun t => ∫ u, F (u,t) ∂ν) θ := by
  obtain ⟨⟨hFm,r₁,hr₁,C,p,hFg⟩, r,D,hD,N,hmN,hN,ho⟩ := hF
  have hInt (t : Row l) (ht : ‖t-θ‖ ≤ r₁) : Integrable (fun u => F (u,t)) ν :=
    hν.integrable (hFm.comp (measurable_id.prodMk measurable_const)).aestronglyMeasurable
      ⟨C,p,fun u => hFg u t ht⟩
  apply Metric.continuousAt_iff.2
  intro ε hε
  have hp : ∀ᶠ ρ : ℝ in 𝓝[Set.Ioi 0] 0, 0 < ρ := self_mem_nhdsWithin
  have hl : ∀ᶠ ρ : ℝ in 𝓝[Set.Ioi 0] 0, ρ ≤ min r r₁ :=
    nhdsWithin_le_nhds (Iic_mem_nhds (lt_min hD.positive hr₁))
  have hs : ∀ᶠ ρ : ℝ in 𝓝[Set.Ioi 0] 0, (∫ u, D ρ u ∂ν) < ε :=
    (tendsto_order.1 hD.vanishes).2 _ hε
  obtain ⟨ρ,⟨hρ,hlim⟩,hsmall⟩ := ((hp.and hl).and hs).exists
  refine ⟨ρ,hρ,fun t ht => ?_⟩
  have hnt : ‖t-θ‖ ≤ ρ := by simpa only [dist_eq_norm] using ht.le
  have hAE : ∀ᵐ u ∂ν, |F (u,t)-F (u,θ)| ≤ D ρ u := by
    have hA : ∀ᵐ u ∂ν, u ∉ N := by
      rw [ae_iff]
      have hSet : {u | ¬ u ∉ N} = N := Set.ext fun u => by simp
      rw [hSet]
      exact hN
    exact hA.mono fun u hu => ho ρ hρ (hlim.trans (min_le_left _ _)) u hu t hnt
  have hT := hInt t (hnt.trans (hlim.trans (min_le_right _ _)))
  have hθ := hInt θ (by simpa using hr₁.le)
  have hbound : |(∫ u, F (u,t) ∂ν) - ∫ u, F (u,θ) ∂ν| ≤ ∫ u, D ρ u ∂ν := by
    rw [← integral_sub hT hθ]
    refine (abs_integral_le_integral_abs).trans ?_
    exact integral_mono_ae (hT.sub hθ).abs (hD.integrable ρ hρ (hlim.trans (min_le_left _ _))) hAE
  exact (by simpa only [dist_eq_norm,Real.norm_eq_abs] using hbound.trans_lt hsmall)

/-- Compatible projections of the live and singular variables preserve joint oscillation. -/
lemma h2b_projection {s s' : ℕ} {A : Row d →L[ℝ] Row s} {A' : Row e →L[ℝ] Row s'}
    {g : Row d → Row e} (hg : Measurable g) (hgn : ∀ u, ‖g u‖ ≤ ‖u‖)
    (hmap : ν.map g = μ) (B : Row s →L[ℝ] Row s') (hB : ‖B‖ ≤ 1)
    (hCompat : ∀ u, B (A u) = A' (g u)) {T : Row l → Row l} (hT : Measurable T)
    (hTθ : T θ = θ') (hnT : ∀ t, ‖T t-θ'‖ ≤ ‖t-θ‖)
    {F : (Row e × Row s') × Row l → ℝ} (hf : H2b μ A' θ' F) :
    H2b ν A θ (fun x => F ((g x.1.1,B x.1.2),T x.2)) := by
  obtain ⟨r,C,p,N,D,hD⟩ := hf
  have hC : 0 ≤ C := by
    have hb := hD.growth 0 0 θ' (by simpa using hD.envelope.positive.le)
    simpa using (abs_nonneg _).trans hb
  have hBn (u : Row s) : ‖B u‖ ≤ ‖u‖ :=
    (B.le_opNorm u).trans (by simpa using mul_le_mul_of_nonneg_right hB (norm_nonneg u))
  let D' : ℝ → Row d → ℝ := fun r u => D r (g u)
  refine ⟨r,C,p,g ⁻¹' N,D',⟨?_,hD.envelope.projection hg hgn hmap,hD.nullMeas.preimage hg,?_,?_,?_⟩⟩
  · exact hD.measurable.comp (((hg.comp (measurable_fst.comp measurable_fst)).prodMk
      (B.continuous.measurable.comp (measurable_snd.comp measurable_fst))).prodMk (hT.comp measurable_snd))
  · rw [← Measure.map_apply hg hD.nullMeas,hmap,hD.null]
  · intro u v t ht
    refine (hD.growth (g u) (B v) (T t) ((hnT t).trans ht)).trans ?_
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith [hgn u,hBn v]) p) hC
  · intro ρ hρ hρ₀ u hu v t hv ht
    dsimp only
    rw [hCompat,hTθ]
    have hv' : ‖B v - A' (g u)‖ ≤ ρ := by
      rw [← hCompat u, ← B.map_sub]
      exact (hBn _).trans hv
    exact hD.osc ρ hρ hρ₀ (g u) hu (B v) (T t) hv' ((hnT t).trans ht)

end TensorEngine.BorelFeedback
