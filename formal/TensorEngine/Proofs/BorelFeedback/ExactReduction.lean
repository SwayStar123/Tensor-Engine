-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.FrozenPopulation
import TensorEngine.Proofs.BorelFeedback.ExactCoefficientContinuity
import TensorEngine.Proofs.BorelFeedback.Cutoff
import TensorEngine.Proofs.BorelFeedback.EnvelopeAlgebra
import TensorEngine.Proofs.BorelFeedback.PopulationScalars
import TensorEngine.Proofs.BorelFeedback.Stage

open Finset Filter MeasureTheory
open scoped Topology ENNReal Matrix

noncomputable section

namespace TensorEngine.BorelFeedback

universe u

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded)

variable {M L K : ℕ} {P : Program M L} {c : Coefficients L}

/-- Freezing a parameter-free polynomial test gives (H1) with the zero envelope. -/
lemma h1_parameterFree {k : ℕ} {F : Row k → ℝ} (hF : Measurable F) (hg : PolyBounded F)
    (ν : Measure (Row k)) (t : Row L) : H1 ν t (fun x => F x.1) := by
  obtain ⟨C, p, hC⟩ := hg
  refine ⟨⟨hF.comp measurable_fst, 1, zero_lt_one, C, p, fun u _ _ => hC u⟩, ?_⟩
  refine ⟨1, (fun _ _ => 0), zeroEnvelope ν zero_lt_one, ∅, MeasurableSet.empty, measure_empty, ?_⟩
  intro r hr hrs u hu t ht
  simp

private lemma measurable_picked {k : ℕ} (S : Finset (Fin k)) (j : ℕ) :
    Measurable (fun v => picked S v j) := by
  unfold picked
  split_ifs
  · exact measurable_pi_apply _
  · exact measurable_const
  · exact measurable_const

lemma measurable_frozen_embed (P : Program M L) (k : ℕ) : Measurable (P.frozenEmbed k) := by
  refine measurable_pi_iff.2 fun i => ?_
  unfold Program.frozenEmbed Program.embed
  split_ifs
  · exact measurable_picked _ _
  · exact measurable_const
  · exact Finset.measurable_sum _ fun a _ => (measurable_picked _ a).const_mul _

private lemma norm_picked_le {k : ℕ} (S : Finset (Fin k)) (u : Row (Fintype.card ↑S)) (j : ℕ) :
    ‖picked S u j‖ ≤ ‖u‖ := by
  unfold picked
  split_ifs
  · exact norm_le_pi_norm u _
  · simpa using norm_nonneg u
  · simpa using norm_nonneg u

lemma frozen_embed_bound (P : Program M L) (k : ℕ) :
    ∃ C : ℝ, 1 ≤ C ∧ ∀ u, ‖P.frozenEmbed k u‖ ≤ C * ‖u‖ := by
  let C := 1 + ∑ i : Fin k, ∑ a ∈ P.same i.val, |P.coef i.val a|
  have hC : 1 ≤ C := le_add_of_nonneg_right
    (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => abs_nonneg _)
  refine ⟨C, hC, fun u => (pi_norm_le_iff_of_nonneg (mul_nonneg (zero_le_one.trans hC)
    (norm_nonneg u))).2 fun i => ?_⟩
  unfold Program.frozenEmbed Program.embed
  split_ifs
  · exact (norm_picked_le _ _ _).trans (le_mul_of_one_le_left (norm_nonneg u) hC)
  · exact (norm_picked_le (P.deadAt ∅ k) 0 i.val).trans (by
      simpa using mul_nonneg (zero_le_one.trans hC) (norm_nonneg u))
  · rw [Real.norm_eq_abs]
    calc
      _ ≤ ∑ a ∈ P.same i.val, |P.coef i.val a * picked (P.pos k) u a| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ a ∈ P.same i.val, |P.coef i.val a| * ‖u‖ := by
        apply Finset.sum_le_sum
        intro a _
        rw [abs_mul]
        exact mul_le_mul_of_nonneg_left
          (by simpa only [Real.norm_eq_abs] using norm_picked_le (P.pos k) u a) (abs_nonneg _)
      _ = (∑ a ∈ P.same i.val, |P.coef i.val a|) * ‖u‖ := by rw [Finset.sum_mul]
      _ ≤ C * ‖u‖ := by
        apply mul_le_mul_of_nonneg_right _ (norm_nonneg u)
        have hh : (∑ a ∈ P.same i.val, |P.coef i.val a|) ≤
            ∑ j : Fin k, ∑ a ∈ P.same j.val, |P.coef j.val a| :=
          Finset.single_le_sum (f := fun j : Fin k => ∑ a ∈ P.same j.val, |P.coef j.val a|)
            (fun j _ => Finset.sum_nonneg fun a _ => abs_nonneg _) (Finset.mem_univ i)
        exact hh.trans (le_add_of_nonneg_left zero_le_one)

/-- A measurable, linearly bounded pullback preserves parameter control. -/
lemma h1_measurable_pullback {d k l : ℕ} {ν : Measure (Row d)} {μ : Measure (Row k)} {θ : Row l}
    {B : Row d → Row k} (hmB : Measurable B) {M : ℝ} (hM : 1 ≤ M)
    (hB : ∀ u, ‖B u‖ ≤ M*‖u‖) (hPush : ν.map B = μ) {F : Row k × Row l → ℝ}
    (hf : H1 μ θ F) : H1 ν θ (fun x => F (B x.1,x.2)) := by
  obtain ⟨⟨hFm, r₁, hr₁, C₁, p₁, hFbound⟩, r₀, D, he, N, hmN, hN, hosc⟩ := hf
  have hM₀ : 0 ≤ M := zero_le_one.trans hM
  have hW (u : Row d) : 1 + ‖B u‖ ≤ M * (1+‖u‖) := by nlinarith [hB u]
  have hC₁ : 0 ≤ C₁ := by
    have hb := hFbound 0 θ (by simpa using hr₁.le)
    simpa using (abs_nonneg _).trans hb
  let D' : ℝ → Row d → ℝ := fun r u => D r (B u)
  have hE : Envelope ν r₀ D' := by
    obtain ⟨C, p, hb⟩ := he.bound
    have hC : 0 ≤ C := by
      have h := (hb r₀ he.positive le_rfl).2 0
      simpa using h.1.trans h.2
    refine ⟨he.positive, ⟨C*M^p,p,?_⟩, ?_, ?_⟩
    · intro r hr hrr
      obtain ⟨hm, hd⟩ := hb r hr hrr
      refine ⟨hm.comp hmB, fun u => ⟨(hd (B u)).1, ?_⟩⟩
      calc
        D r (B u) ≤ C * (1+‖B u‖)^p := (hd (B u)).2
        _ ≤ C * (M*(1+‖u‖))^p := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (hW u) p) hC
        _ = (C*M^p)*(1+‖u‖)^p := by rw [mul_pow, mul_assoc]
    · intro r hr hrr
      have hi := he.integrable r hr hrr
      rw [← hPush] at hi
      exact hi.comp_measurable hmB
    · have hpos : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, 0 < r := self_mem_nhdsWithin
      have hle : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, r ≤ r₀ :=
        nhdsWithin_le_nhds (Iic_mem_nhds he.positive)
      apply he.vanishes.congr'
      filter_upwards [hpos, hle] with r hr hrr
      have hDm := (hb r hr hrr).1
      rw [← hPush, integral_map hmB.aemeasurable hDm.aestronglyMeasurable]
  refine ⟨⟨hFm.comp ((hmB.comp measurable_fst).prodMk measurable_snd),
    r₁, hr₁, C₁*M^p₁, p₁, ?_⟩, r₀, D', hE, B ⁻¹' N, hmN.preimage hmB, ?_, ?_⟩
  · intro u t ht
    calc
      |F (B u,t)| ≤ C₁*(1+‖B u‖)^p₁ := hFbound _ _ ht
      _ ≤ C₁*(M*(1+‖u‖))^p₁ := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (hW u) _) hC₁
      _ = _ := by rw [mul_pow, mul_assoc]
  · rw [← Measure.map_apply hmB hmN, hPush, hN]
  · intro r hr hrr u hu t ht
    exact hosc r hr hrr (B u) hu t ht

/-- The pushforward identity transports the fixed-coefficient (H1) envelope. -/
lemma fixed_h1_comp {k : ℕ} (h : Standing P K) (hk : k ≤ K) {F : Row k × Row L → ℝ}
    (hF : H1 (P.pop k).law (P.pop k).θ F) :
    H1 (P.reducedLaw k) (P.pop k).θ (P.comp (fun j _ => P.coef j) F) := by
  obtain ⟨C, hC, hnorm⟩ := frozen_embed_bound P k
  exact h1_measurable_pullback (measurable_frozen_embed P k) hC hnorm
    (reduced_frozen_pushforward h k hk) hF

/-- Constant-c* input exactness pulls back through the frozen pushforward. -/
lemma constant_exact_pullback (h : ConstantHyp P K) :
    ∀ k < K, P.pivot k = 0 → P.exact ∅ (fun j _ => P.coef j) k := by
  intro k hk hz
  obtain ⟨r, hr, N, hmN, hN, hExact⟩ := h.exact k hk hz
  have hm := measurable_frozen_embed P k
  refine ⟨r, hr, P.frozenEmbed k ⁻¹' N, hmN.preimage hm, ?_, ?_⟩
  · rw [← Measure.map_apply hm hmN, reduced_frozen_pushforward h.standing k hk.le, hN]
  · intro u hu v t ht
    have hdead : P.deadAt (∅ : Set ℕ) k = ∅ := by simp [Program.deadAt]
    have hcard : Fintype.card ↑(P.deadAt (∅ : Set ℕ) k) = 0 := by simp [hdead]
    letI : Subsingleton (Row (Fintype.card ↑(P.deadAt (∅ : Set ℕ) k))) := by
      rw [hcard]
      infer_instance
    rw [show v = 0 from Subsingleton.elim _ _]
    exact hExact (P.frozenEmbed k u) hu t ht

/-- Full-row exactness with constant coefficients pulls back under the frozen reconstruction. -/
lemma constant_hyp_to_hyp (h : ConstantHyp P K) : HybridHyp P K ∅ (fun j _ => P.coef j) := by
  refine ⟨h.standing, fun _ _ _ _ _ => rfl, fun _ _ _ => measurable_const,
    fun k hk => False.elim (by simp at hk), fun k hk => False.elim (by simp at hk),
    fun k hk hz _ => constant_exact_pullback h k hk hz, ?_⟩
  refine ⟨fun k hk => (deadOsc_empty_iff P _ _).2 (fixed_h1_comp h.standing hk.le (h.integrands.1 k hk)), ?_⟩
  intro j
  have hj := h.integrands.2 j
  generalize heq : P.scalar j = instr at hj ⊢
  cases instr with
  | map Φ => exact True.intro
  | moment ψ => exact (deadOsc_empty_iff P _ _).2 (fixed_h1_comp h.standing (h.standing.time j) hj)

/-- The coefficients of the reconstructed zero coordinates at a supplied parameter. -/
def exactZeroEntries (P : Program M L) (c : Coefficients L) (k : ℕ) (t : Row L) :
    Matrix (Fin (Fintype.card ↑(P.deadAt Set.univ k))) (Fin (Fintype.card ↑(P.pos k))) ℝ :=
  Matrix.of fun i j =>
    let m := ((Fintype.equivFin ↑(P.deadAt Set.univ k)).symm i).val
    let a := ((Fintype.equivFin ↑(P.pos k)).symm j).val
    if a.val ∈ P.same m.val then c m.val t a.val else 0

/-- Turn the finite coefficient matrix into its normed-space operator. -/
def exactZeroLift (P : Program M L) (k : ℕ) :
    Matrix (Fin (Fintype.card ↑(P.deadAt Set.univ k))) (Fin (Fintype.card ↑(P.pos k))) ℝ ≃ₗ[ℝ]
      (Row (Fintype.card ↑(P.pos k)) →L[ℝ] Row (Fintype.card ↑(P.deadAt Set.univ k))) :=
  Matrix.toLin'.trans LinearMap.toContinuousLinearMap

def exactZeroMap (P : Program M L) (c : Coefficients L) (k : ℕ) (t : Row L) :
    Row (Fintype.card ↑(P.pos k)) →L[ℝ] Row (Fintype.card ↑(P.deadAt Set.univ k)) :=
  exactZeroLift P k (exactZeroEntries P c k t)

lemma exact_zero_map_measurable (h : HybridHyp P K ∅ c) (k : ℕ) (hk : k ≤ K) :
    Measurable (exactZeroMap P c k) := by
  have hl : Continuous (exactZeroLift P k) := (exactZeroLift P k).toLinearMap.continuous_of_finiteDimensional
  apply hl.measurable.comp
  refine measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_
  let m := ((Fintype.equivFin ↑(P.deadAt Set.univ k)).symm i).val
  let a := ((Fintype.equivFin ↑(P.pos k)).symm j).val
  change Measurable (fun t => if a.val ∈ P.same m.val then c m.val t a.val else 0)
  split_ifs
  · exact h.borel m.val (m.isLt.trans_le hk) a.val
  · exact measurable_const

private lemma sum_picked {k : ℕ} (S : Finset (Fin k)) (u : Row (Fintype.card ↑S))
    (f : Fin k → ℝ) :
    (∑ a : Fin k, f a * picked S u a.val) =
      ∑ j : Fin (Fintype.card ↑S), f ((Fintype.equivFin ↑S).symm j).val * u j := by
  classical
  calc
    (∑ a : Fin k, f a * picked S u a.val) = ∑ a ∈ S, f a * picked S u a.val := by
      symm
      apply Finset.sum_subset (Finset.subset_univ S)
      intro a _ ha
      simp [picked, a.isLt, ha]
    _ = ∑ a : ↑S, f a.val * u (Fintype.equivFin ↑S a) := by
      rw [← Finset.sum_attach]
      apply Finset.sum_congr rfl
      intro a _
      simp [picked, a.val.isLt, a.property]
    _ = _ := Fintype.sum_equiv (Fintype.equivFin ↑S) _ _ (fun a => by simp)

lemma exact_zero_map_merge (k : ℕ) :
    ∀ t u, P.embed ∅ c k t u 0 = P.merge k u (exactZeroMap P c k t u) := by
  classical
  intro t u
  funext i
  by_cases hi : i ∈ P.pos k
  · simp [Program.embed, Program.merge, hi]
  · have hq : 0 ≤ P.pivot i.val := integral_nonneg fun _ => sq_nonneg _
    have hq0 : P.pivot i.val = 0 := le_antisymm
      (le_of_not_gt (fun hpos => hi (by simp [Program.pos, hpos]))) hq
    have hz : i ∈ P.deadAt Set.univ k := by simp [Program.deadAt, Program.zeros, hq0]
    have he : P.deadAt (∅ : Set ℕ) k = ∅ := by simp [Program.deadAt]
    have hpicked : picked (P.deadAt Set.univ k) (exactZeroMap P c k t u) i.val =
        exactZeroMap P c k t u (Fintype.equivFin ↑(P.deadAt Set.univ k) ⟨i,hz⟩) := by
      simp [picked, i.isLt, hz]
    simp only [Program.embed, Program.merge, hi, if_false, he, Finset.notMem_empty, hpicked]
    let f : Fin k → ℝ := fun a => if a.val ∈ P.same i.val then c i.val t a.val else 0
    let ρ := Fintype.equivFin ↑(P.deadAt Set.univ k) ⟨i,hz⟩
    change (∑ a ∈ P.same i.val, c i.val t a * picked (P.pos k) u a) =
      (exactZeroEntries P c k t *ᵥ u) ρ
    have hentry (j : Fin (Fintype.card ↑(P.pos k))) :
        exactZeroEntries P c k t ρ j = f ((Fintype.equivFin ↑(P.pos k)).symm j).val := by
      simp [exactZeroEntries, f, ρ]
    change (∑ a ∈ P.same i.val, c i.val t a * picked (P.pos k) u a) =
      ∑ j, exactZeroEntries P c k t ρ j * u j
    simp_rw [hentry]
    rw [← sum_picked]
    change (∑ a ∈ P.same i.val, c i.val t a * picked (P.pos k) u a) =
      ∑ a : Fin k, (if a.val ∈ P.same i.val then c i.val t a.val else 0) * picked (P.pos k) u a.val
    rw [Fin.sum_univ_eq_sum_range (fun a =>
      (if a ∈ P.same i.val then c i.val t a else 0) * picked (P.pos k) u a)]
    simp only [ite_mul, zero_mul]
    rw [← Finset.sum_filter]
    have hrange : (Finset.range k).filter (fun j => j ∈ P.same i.val) = P.same i.val := by
      ext a
      simp only [Finset.mem_filter, Finset.mem_range]
      exact ⟨And.right, fun ha => ⟨(TensorEngine.Programs.Measurable.mem_retained_iff.1 ha).1.trans i.isLt, ha⟩⟩
    rw [hrange]

lemma exact_zero_map_center (h : HybridHyp P K ∅ c) (k : ℕ) (hk : k ≤ K)
    (hc : ∀ j < k, P.pivot j = 0 → ∀ a ∈ P.same j,
      c j (P.pop j).θ a = P.coef j a ∧ ContinuousAt (fun t => c j t a) (P.pop j).θ) :
    ContinuousAt (exactZeroMap P c k) (P.pop k).θ ∧
      exactZeroMap P c k (P.pop k).θ = P.surrogate Set.univ k := by
  have hB (i : Fin (Fintype.card ↑(P.deadAt Set.univ k)))
      (j : Fin (Fintype.card ↑(P.pos k))) :
      let m := ((Fintype.equivFin ↑(P.deadAt Set.univ k)).symm i).val
      let a := ((Fintype.equivFin ↑(P.pos k)).symm j).val
      a.val ∈ P.same m.val →
        c m.val (P.pop k).θ a.val = P.coef m.val a.val ∧
        ContinuousAt (fun t => c m.val t a.val) (P.pop k).θ := by
    let z := (Fintype.equivFin ↑(P.deadAt Set.univ k)).symm i
    let m := z.val
    let a := ((Fintype.equivFin ↑(P.pos k)).symm j).val
    dsimp only
    intro ha
    have hm0 : P.pivot m.val = 0 := by
      simpa [Program.deadAt, Program.zeros, m] using z.property
    have hm := m.isLt.trans_le hk
    have hcₘ := hc m.val m.isLt hm0 a.val ha
    have hproj := clipScalars_pop P m.isLt.le
    have hcoe (t : Row L) : c m.val t a.val = c m.val (clipScalars P m.val t) a.val :=
      congrFun (h.causal m.val hm t (clipScalars P m.val t) (fun i hi => by simp [clipScalars, hi])) a.val
    refine ⟨(hcoe _).trans (hproj.symm ▸ hcₘ.1), ?_⟩
    have hc' : ContinuousAt (fun t => c m.val t a.val) (clipScalars P m.val (P.pop k).θ) :=
      hproj.symm ▸ hcₘ.2
    exact (funext hcoe).symm ▸ hc'.comp (continuous_clipScalars P m.val).continuousAt
  have hl : Continuous (exactZeroLift P k) := (exactZeroLift P k).toLinearMap.continuous_of_finiteDimensional
  constructor
  · refine hl.continuousAt.comp (continuousAt_pi.2 fun i => continuousAt_pi.2 fun j => ?_)
    dsimp only [exactZeroEntries, Matrix.of_apply]
    split_ifs with ha
    · exact (hB i j ha).2
    · exact continuousAt_const
  · apply congrArg (exactZeroLift P k)
    funext i j
    dsimp only [exactZeroEntries, Matrix.of_apply]
    split_ifs with ha
    · exact (hB i j ha).1
    · rfl

/-- Borel exact zero-coordinate reconstruction assembled from the finite coefficient map. -/
lemma borel_exact_zero_map (h : HybridHyp P K ∅ c) (k : ℕ) (hk : k ≤ K)
    (hc : ∀ j < k, P.pivot j = 0 → ∀ a ∈ P.same j,
      c j (P.pop j).θ a = P.coef j a ∧ ContinuousAt (fun t => c j t a) (P.pop j).θ) :
    ∃ A : Row L → (Row (Fintype.card ↑(P.pos k)) →L[ℝ] Row (Fintype.card ↑(P.deadAt Set.univ k))),
      Measurable A ∧
      (∀ t u, P.embed ∅ c k t u 0 = P.merge k u (A t u)) ∧
      ContinuousAt A (P.pop k).θ ∧ A (P.pop k).θ = P.surrogate Set.univ k :=
  ⟨exactZeroMap P c k, exact_zero_map_measurable h k hk, exact_zero_map_merge k,
    exact_zero_map_center h k hk hc⟩

/-- Apply the corrected cutoff to the Borel, continuous-at-center exact zero-coordinate map. -/
lemma exact_osc_comp (h : HybridHyp P K ∅ c) {k : ℕ} (hk : k ≤ K) {F : Row k × Row L → ℝ}
    (hF : P.osc F) : H1 (P.reducedLaw k) (P.pop k).θ (P.comp c F) := by
  obtain ⟨A, hmA, heA, hcA, hvA⟩ := borel_exact_zero_map h k hk
    (fun j hj => continuous_exact_coeff h j (lt_of_lt_of_le hj hk))
  obtain ⟨r, C, p, N, D, hd⟩ := hF
  have hh := (borel_feedback_cutoff (reduced_probability_moments h.standing k hk).2 hd).2 A hmA hcA hvA
  have he : P.comp c F = fun x => F (P.merge k x.1 (A x.2 x.1), x.2) := by
    funext x
    exact congrArg (fun u => F (u, x.2)) (heA x.2 x.1)
  rw [he]
  exact hh

end TensorEngine.BorelFeedback
