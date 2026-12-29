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
lemma LocalJets.jetted (h : LocalJets U K R) : Jetted U K (fun i : Region U K R => i.val) := by
  choose S hS hJ using h.gates
  choose T hT hTJ using h.moments
  have key : ∀ i : Region U K R, ∀ᶠ r in 𝓝[>] (0 : ℝ), (0 < r ∧ r ≤ 1) ∧
      (∀ (k : Fin K) (j : Fin (K + 1)), k.val ≤ j.val → closedBall (thetaStar U i.val j) r ⊆ S k k.2) ∧
      ∀ ℓ ψ hs, closedBall (prior ℓ (thetaStar U i.val (U.skeleton.time ℓ))) r ⊆ T ℓ ψ hs := fun i => by
    have ball {m : ℕ} {c : Row m} {V : Set (Row m)} (hV : V ∈ 𝓝 c) : ∀ᶠ r in 𝓝[>] (0 : ℝ), closedBall c r ⊆ V :=
      (eventually_closedBall_subset hV).filter_mono nhdsWithin_le_nhds
    refine (eventually_mem_nhdsWithin.and ((eventually_le_nhds one_pos).filter_mono nhdsWithin_le_nhds)).and
      ((eventually_all.2 fun k : Fin K => eventually_all.2 fun j : Fin (K + 1) =>
        eventually_imp_distrib_left.2 fun hkj =>
        ball (nhds_le_nhdsSet (mem_iUnion₂.2 ⟨j.val, Finset.mem_Icc.2 ⟨hkj, Nat.le_of_lt_succ j.2⟩,
          subset_centres i.2⟩) (hS k k.2))).and (eventually_all.2 fun ℓ => ?_))
    by_cases hm : ∃ ψ, U.skeleton.scalar ℓ = .moment ψ
    · obtain ⟨ψ, hs⟩ := hm
      have hc : prior ℓ (thetaStar U i.val (U.skeleton.time ℓ)) ∈ mapCentres U K R ℓ :=
        subset_closure ⟨i.val, i.2, rfl⟩
      refine (ball (nhds_le_nhdsSet hc (hT ℓ ψ hs))).mono fun r hr ψ' h' => ?_
      obtain rfl : ψ = ψ' := Scalar.moment.inj (hs.symm.trans h')
      exact hr
    · exact .of_forall fun _ ψ h' => absurd ⟨ψ, h'⟩ hm
  choose r hr using fun i => (key i).exists
  exact ⟨r, fun i => (hr i).1,
    fun k hk => ⟨S k hk, hJ k hk, fun i j hkj hjK => (hr i).2.1 ⟨k, hk⟩ ⟨j, Nat.lt_succ_of_le hjK⟩ hkj⟩,
    fun ℓ ψ hs => ⟨T ℓ ψ hs, hTJ ℓ ψ hs, fun i => (hr i).2.2 ℓ ψ hs⟩⟩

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
