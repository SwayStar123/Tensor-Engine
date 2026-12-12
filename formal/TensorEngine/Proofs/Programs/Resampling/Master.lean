/- The NETSOR⊤+ master theorem for every stage and polynomial rate ideal. -/
import TensorEngine.Proofs.Programs.Resampling.OffRankReadout

open MeasureTheory Filter
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {M l : ℕ} (p : Spec M)

/-- The original program ignoring an external parameter used only in the final readout. -/
def Spec.withReadoutParam (θ₀ : Fin l → ℝ) : ExtSpec M l :=
  ⟨p.mat, p.tr, p.σ, fun a x => p.φ a x.1, fun a x => p.ψ a x.1, p.K, θ₀⟩

lemma classA_measurable_maps (hA : ClassALoc p) :
    (∀ k, Measurable (Function.uncurry (p.φ k))) ∧
    (∀ k, Measurable (Function.uncurry (p.ψ k))) := by
  constructor
  · intro k
    by_cases hk : k < p.K
    · exact (hA.input k hk).measurable
    · exact measurable_of_stacked_joint (hA.measurablePhiTail k (le_of_not_gt hk))
  · intro k
    by_cases hk : k ≤ p.K
    · exact (hA.moment k hk).measurable
    · exact measurable_of_stacked_joint (hA.measurablePsiTail k (lt_of_not_ge hk))

lemma localRegAt_prod_ignore {a k : ℕ}
    {f : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} {c : Fin a → ℝ} {z : (Fin k → ℝ) → Fin k → ℝ}
    (θ₀ : Fin l → ℝ) (hf : LocalRegAt f c z) :
    LocalRegAt (fun (x : (Fin a → ℝ) × (Fin l → ℝ)) => f x.1) (c, θ₀) z := by
  have hm : Measurable (fun x : ((Fin a → ℝ) × (Fin l → ℝ)) × (Fin k → ℝ) => (x.1.1, x.2)) :=
    (measurable_fst.comp measurable_fst).prodMk measurable_snd
  have hc : Continuous (fun x : ((Fin a → ℝ) × (Fin l → ℝ)) × (Fin k → ℝ) => (x.1.1, x.2)) :=
    (continuous_fst.comp continuous_fst).prodMk continuous_snd
  obtain ⟨δ, hδ, B, d, hB, hg⟩ := hf.growth
  refine ⟨hf.measurable.comp hm, ?_, δ, hδ, B, d, hB, ?_⟩
  · filter_upwards [hf.continuous] with ξ hξ
    exact hξ.comp (x := ((c, θ₀), z ξ)) hc.continuousAt
  · intro m u hm
    exact hg m.1 u ((norm_fst_le _).trans hm)

lemma extLocal_of_readoutOnly (θ₀ : Fin l → ℝ) (hA : ClassALoc p) :
    ExtLocal (p.withReadoutParam θ₀) := by
  obtain ⟨hφ, hψ⟩ := classA_measurable_maps p hA
  exact ⟨fun k => (hφ k).comp ((measurable_fst.comp measurable_fst).prodMk measurable_snd),
    fun k => (hψ k).comp ((measurable_fst.comp measurable_fst).prodMk measurable_snd),
    fun k hk => localRegAt_prod_ignore θ₀ (hA.input k hk),
    fun k hk => localRegAt_prod_ignore θ₀ (hA.moment k hk)⟩

variable {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ}

lemma resampledRank_rate (hI : RateIdeal I s) (hA : ClassALoc p)
    {k : ℕ} (hk : k ≤ p.K) (hP : p.pivots I k) :
    I (fun n => Limits.weightLaw n k (resampledRank (p.withReadoutParam (0 : Fin 0 → ℝ)) 0 k n)) := by
  let e := p.withReadoutParam (0 : Fin 0 → ℝ)
  have he := extLocal_of_readoutOnly p (0 : Fin 0 → ℝ) hA
  let A (a : Fin k) (n : ℕ) := {W | usedLater p.mat p.K a ∧ p.pivotStar a = 0 ∧ p.pivot n a W ≠ 0}
  have h (a : Fin k) : I (fun n => matsLaw M n (A a n)) := by
    by_cases ha : usedLater p.mat p.K a ∧ p.pivotStar a = 0
    · obtain ⟨⟨j, hj, hm⟩, hz⟩ := ha
      obtain ⟨haj, hjK⟩ := Finset.mem_Ioo.mp hj
      exact hI.mono (fun _ => measure_mono fun _ hw => hw.2.2)
        ((hP a j haj hjK a.isLt hm.symm).resolve_left fun h => h hz)
    · apply hI.of_eq_zero
      intro n
      rw [show A a n = ∅ from Set.eq_empty_of_forall_notMem fun _ hw => ha ⟨hw.1, hw.2.1⟩, measure_empty]
  refine hI.mono (fun n => ?_) (hI.finset_sum Finset.univ fun a _ => h a)
  obtain ⟨B, hB, hF, hG⟩ := prefix_mask (n := n) e he 0 hk
  rw [← hG, ← prefix_transport e he 0 B hB, hF]
  refine (measure_mono ?_).trans (measure_iUnion_fintype_le _ (fun a => A a n))
  rintro W ⟨a, ha, hw⟩
  exact Set.mem_iUnion.mpr ⟨⟨a,ha⟩,hw⟩

/-- Restore the discarded rank event at the center. -/
lemma UniformOff.atCenter (e : ExtSpec M l) (hI : RateIdeal I s) {k : ℕ}
    (hR : I (fun n => Limits.weightLaw n k (resampledRank e e.center k n)))
    {X : (Fin l → ℝ) → ∀ n, (Fin n → Fin k → ℝ) → ℝ} {c : ℝ} (h : UniformOff e s k X c) :
    CvI I (fun n => Limits.weightLaw n k) (X e.center) c := by
  intro ε hε
  obtain ⟨δ, hδ, C, hC, hb⟩ := h ε hε
  have hoff := hI.of_le_div_pow (fun _ => prob_le_one) hC (hb e.center (by simpa using hδ.le))
  refine hI.mono (fun n => (measure_mono ?_).trans (measure_union_le _ _)) (hI.add hoff hR)
  intro E hE
  by_cases hr : E ∈ resampledRank e e.center k n
  · exact Or.inr hr
  · exact Or.inl ⟨hE, hr⟩

lemma cvI_rows_of_resample {p : Spec M} (hA : ClassALoc p) {k : ℕ}
    {F : ∀ n, (Fin n → Fin k → ℝ) → ℝ} (hF : ∀ n, Measurable (F n)) {c : ℝ}
    (h : CvI I (fun n => Limits.weightLaw n k)
      (fun n E => F n (resGen p.mat p.tr (xM p.σ p.φ p.ψ) k E)) c) :
    CvI I (matsLaw M) (fun n W => F n (p.rows k n W)) c := by
  intro ε hε
  have he := extLocal_of_readoutOnly p (0 : Fin 0 → ℝ) hA
  refine Eq.mpr (congrArg I (funext fun n => ?_)) (h ε hε)
  exact prefix_transport _ he 0 {G | ε ≤ |F n G - c|}
    (measurableSet_le measurable_const ((hF n).sub_const c).abs)

/-- **The NETSOR⊤+ master theorem.** -/
theorem master {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) {M : ℕ}
    (p : Spec M) (hA : ClassALoc p) {k : ℕ} (hk : k ≤ p.K) (hP : p.pivots I k) :
    (∀ i j q, CvI I (fun n => Limits.weightLaw n k) (fun n E => p.hat k n E i j q) (p.star k i j q)) ∧
    ∀ f : (Fin (k + 1) → ℝ) → (Fin k → ℝ) → ℝ, LocalRegAt f (fun b => p.mstar b) (p.row k) →
      CvI I (matsLaw M) (fun n W => (∑ i, f (fun b => p.moment k b n W) (p.rows k n W i)) / n)
        (∫ ξ, f (fun b => p.mstar b) (p.row k ξ) ∂(stdPi k)) := by
  let e := p.withReadoutParam (0 : Fin 0 → ℝ)
  have he := extLocal_of_readoutOnly p (0 : Fin 0 → ℝ) hA
  have hR := resampledRank_rate p hI hA hk hP
  have hs := uniform_stage_off_rank (order := s) e he k hk
  constructor
  · intro i j q ε hε
    refine hI.mono (fun n => measure_mono ?_) (UniformOff.atCenter e hI hR hs ε hε)
    intro E hE
    let T := p.hat k n E - p.star k
    have h : ε ≤ ‖T i j q‖ := by simpa only [Set.mem_ofPred_eq, T, Pi.sub_apply, Real.norm_eq_abs] using hE
    change ε ≤ |‖T‖ - 0|
    rw [sub_zero, abs_of_nonneg (norm_nonneg _)]
    exact h.trans (((norm_le_pi_norm (T i j) q).trans (norm_le_pi_norm (T i) j)).trans (norm_le_pi_norm T i))
  · intro f hf
    let F (n : ℕ) (G : Fin n → Fin k → ℝ) := (∑ i, f (fun b => momF p.ψ G b) (G i)) / n
    refine cvI_rows_of_resample (F := F) hA ?_ (UniformOff.atCenter e hI hR
      (uniform_readout_of_stage e he hk hs (fun x => f x.1) (localRegAt_prod_ignore 0 hf)))
    intro n
    have hm : Measurable fun G : Fin n → Fin k → ℝ => fun b : Fin (k+1) => momF p.ψ G b :=
      measurable_pi_iff.2 fun b => measurable_momF_of_meas (classA_measurable_maps p hA).2 b
    exact (Finset.measurable_sum _ fun i => fun _ =>
      hf.measurable.comp (hm.prodMk (measurable_pi_apply i))).div_const _

#print axioms master

end TensorEngine.Programs.GenX.ParamControlled
