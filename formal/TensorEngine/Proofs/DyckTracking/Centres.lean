/- Compactness data of the Dyck-region tracking theorem: the closed centres of the population scalars and the positive
minimum of the support integral of a gate family. -/
import TensorEngine.Proofs.DyckTracking.Regression

open MeasureTheory Set Metric Filter Topology

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

section Centres

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L : ℕ}

abbrev Region (U : Usage C M L) (K : ℕ) (R : WithTop ℝ) := ↥(DyckRegion U K R)

/-- The closure of the population scalars after `k` steps over the region. -/
def centres (U : Usage C M L) (K : ℕ) (R : WithTop ℝ) (k : ℕ) : Set (Row L) :=
  closure ((fun n => thetaStar U n k) '' DyckRegion U K R)

variable {U : Usage C M L} {K : ℕ} {R : WithTop ℝ}

omit [Fintype C] [Nonempty C] in
lemma subset_centres {n : PosProfile C} {k : ℕ} (hn : n ∈ DyckRegion U K R) : thetaStar U n k ∈ centres U K R k :=
  subset_closure (mem_image_of_mem _ hn)

omit [Fintype C] [Nonempty C] in
/-- The centres are compact when the population scalars are bounded over the region. -/
lemma centres_compact {k : ℕ} (hb : ∃ B, ∀ i : Region U K R, ‖thetaStar U i.val k‖ ≤ B) :
    IsCompact (centres U K R k) := by
  obtain ⟨B, hB⟩ := hb
  refine (isCompact_closedBall (0 : Row L) B).of_isClosed_subset isClosed_closure
    (closure_minimal ?_ isClosed_closedBall)
  rintro _ ⟨n, hn, rfl⟩
  simpa using hB ⟨n, hn⟩

/-- The closure, over the Dyck region, of the population inputs of the scalar at `ℓ`. -/
def mapCentres (U : Usage C M L) (K : ℕ) (R : WithTop ℝ) (ℓ : Fin L) : Set (Row ℓ.val) :=
  closure ((fun n => prior ℓ (thetaStar U n (U.skeleton.time ℓ))) '' DyckRegion U K R)

/-- Gates and moments have θ-jets on a neighbourhood of the closure of the population scalars at which they
are read over the Dyck region: the gate of step `k` at those of steps `k` to `K`, the moment at its inputs. -/
structure LocalJets (U : Usage C M L) (K : ℕ) (R : WithTop ℝ) : Prop where
  /-- The gate of step `k` is evaluated at the scalars of steps `k` to `K`: the later steps reread it in their tests. -/
  gates : ∀ k < K, ∃ S ∈ 𝓝ˢ (⋃ j ∈ Finset.Icc k K, centres U K R j), PolyJet S (gate U k)
  moments : ∀ ℓ ψ, U.skeleton.scalar ℓ = .moment ψ → ∃ S ∈ 𝓝ˢ (mapCentres U K R ℓ), PolyJet S fun u θ => ψ (u, θ)

/-- Gates and moments with polynomial jets on the whole scalar space have local jets on every region. -/
lemma LocalJets.of_univ (hg : ∀ k < K, PolyJet Set.univ (gate U k))
    (hm : ∀ ℓ ψ, U.skeleton.scalar ℓ = .moment ψ → PolyJet Set.univ fun u θ => ψ (u, θ)) : LocalJets U K R where
  gates k hk := ⟨Set.univ, Filter.univ_mem, hg k hk⟩
  moments ℓ ψ hs := ⟨Set.univ, Filter.univ_mem, hm ℓ ψ hs⟩

omit [Fintype C] [Nonempty C] in
/-- The jets are local at every population scalar of the region. -/
lemma LocalJets.jetted (h : LocalJets U K R) : Jetted U K (fun i : Region U K R => i.val) where
  gates k hk := by
    obtain ⟨S, hS, hJ⟩ := h.gates k hk
    exact ⟨S, hJ, fun i j hkj hjK => subset_interior_iff_mem_nhdsSet.2 hS
      (mem_iUnion₂.2 ⟨j, Finset.mem_Icc.2 ⟨hkj, hjK⟩, subset_centres i.2⟩)⟩
  moments ℓ ψ hs := by
    obtain ⟨S, hS, hJ⟩ := h.moments ℓ ψ hs
    exact ⟨S, hJ, fun i => subset_interior_iff_mem_nhdsSet.2 hS (subset_closure ⟨i.val, i.2, rfl⟩)⟩

omit [Fintype C] [Nonempty C] in
lemma LocalJets.frozenPoly (h : LocalJets U K R) : FrozenPoly U K (DyckRegion U K R) := fun n hn =>
  h.jetted.growth ⟨n, hn⟩

omit [Fintype C] [Nonempty C] in
/-- The gate of step `k` is continuous in the scalars at every centre. -/
lemma LocalJets.gate_continuousAt (h : LocalJets U K R) {k : ℕ} (hk : k < K) {η : Row L} (hη : η ∈ centres U K R k)
    (u : Row k) : ContinuousAt (gate U k u) η := by
  obtain ⟨S, hS, hJ⟩ := h.gates k hk
  exact hJ.continuousAt (subset_interior_iff_mem_nhdsSet.2 hS
    (mem_iUnion₂.2 ⟨k, Finset.mem_Icc.2 ⟨le_rfl, hk.le⟩, hη⟩)) u

end Centres

section Floor

variable {k L : ℕ} {g : Row k → Row L → ℝ}

lemma min_one_sq_nonneg (x : ℝ) : 0 ≤ min 1 (x ^ 2) := le_min zero_le_one (sq_nonneg _)

lemma measurable_min_one_sq (hm : Measurable fun z : Row k × Row L => g z.1 z.2) (η : Row L) :
    Measurable fun u => min 1 (g u η ^ 2) :=
  measurable_const.min ((hm.comp (measurable_id.prodMk measurable_const)).pow_const 2)

lemma integrable_min_one_sq (hm : Measurable fun z : Row k × Row L => g z.1 z.2) (μ : Measure (Row k))
    [IsFiniteMeasure μ] (η : Row L) : Integrable (fun u => min 1 (g u η ^ 2)) μ :=
  (integrable_const (1 : ℝ)).mono' (measurable_min_one_sq hm η).aestronglyMeasurable
    (ae_of_all _ fun u => by
      rw [Real.norm_of_nonneg (min_one_sq_nonneg _)]
      exact min_le_left _ _)

lemma support_min_one_sq (f : Row k → ℝ) : Function.support (fun u => min 1 (f u ^ 2)) = {u | f u ≠ 0} := by
  ext u
  refine not_congr ⟨fun h0 => ?_, fun h0 => by simp [h0]⟩
  by_contra hx
  have : 0 < f u ^ 2 := by positivity
  exact (lt_min one_pos this).ne' h0

/-- The support integral `θ ↦ ∫ min 1 (g u θ)² dμ` of a jointly measurable, continuous-in-`θ` family against a finite
measure has a positive minimum on a compact set where it is positive. -/
lemma family_floor (hm : Measurable fun z : Row k × Row L => g z.1 z.2) {Cc : Set (Row L)}
    (hc : ∀ u, ContinuousOn (g u) Cc) (μ : Measure (Row k)) [IsFiniteMeasure μ] (hC : IsCompact Cc)
    (hpos : ∀ η ∈ Cc, 0 < ∫ u, min 1 (g u η ^ 2) ∂μ) :
    ∃ δ > 0, ∀ η ∈ Cc, δ ≤ ∫ u, min 1 (g u η ^ 2) ∂μ := by
  have hcont : ContinuousOn (fun η => ∫ u, min 1 (g u η ^ 2) ∂μ) Cc :=
    continuousOn_of_dominated (bound := fun _ => 1) (fun η _ => (measurable_min_one_sq hm η).aestronglyMeasurable)
      (fun η _ => ae_of_all _ fun u => by
        rw [Real.norm_of_nonneg (min_one_sq_nonneg _)]
        exact min_le_left _ _)
      (integrable_const 1)
      (ae_of_all _ fun u => (continuous_min.comp_continuousOn
        ((continuousOn_const (c := (1 : ℝ))).prodMk ((hc u).pow 2)) :
          ContinuousOn (fun η => min 1 (g u η ^ 2)) Cc))
  rcases Cc.eq_empty_or_nonempty with rfl | hne
  · exact ⟨1, one_pos, by simp⟩
  obtain ⟨η₀, hη₀, hmin⟩ := hC.exists_isMinOn hne hcont
  exact ⟨_, hpos η₀ hη₀, fun η hη => hmin hη⟩

end Floor

end TensorEngine.DyckTracking
