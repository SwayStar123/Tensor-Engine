/- P484 §12.1, the local inputs of the bounded-size rate: with bounded population scalars the map centres are
compact, local θ-jets give jet boxes of every small common radius, scalar maps continuous at the centres (`MapsCont`)
share a continuity modulus over the Dyck region, and a forward schedule started small ends small. -/
import TensorEngine.Proofs.DyckTracking.FbWitness

open Filter Finset Metric
open scoped Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ} {R : WithTop ℝ} {U : Usage C M L}

/-- Every scalar map is continuous at each point of its centres. -/
def MapsCont (U : Usage C M L) (K : ℕ) (R : WithTop ℝ) : Prop :=
  ∀ ℓ Φ, U.skeleton.scalar ℓ = .map Φ → ∀ x ∈ mapCentres U K R ℓ, ContinuousAt Φ x

omit [Fintype C] [Nonempty C] in
/-- A polynomially Lipschitz map is continuous, so such maps satisfy the hypothesis at any centres. -/
lemma PolyMaps.mapsCont (hp : PolyMaps U) (K : ℕ) (R : WithTop ℝ) : MapsCont U K R := fun ℓ Φ hs x _ => by
  obtain ⟨A, e, hA, -, hl⟩ := hp ℓ Φ hs
  refine Metric.continuousAt_iff.2 fun ε hε => ?_
  set c : ℝ := A * (2 + 2 * ‖x‖) ^ e + 1 with hc
  have hc0 : 0 < c := by positivity
  refine ⟨min 1 (ε / c), lt_min one_pos (by positivity), fun y hy => ?_⟩
  rw [dist_eq_norm] at hy
  rw [Real.dist_eq]
  have h1 : ‖y - x‖ ≤ 1 := (lt_min_iff.1 hy).1.le
  have hn : ‖y‖ ≤ ‖x‖ + 1 := (norm_le_norm_add_norm_sub' y x).trans (by linarith)
  have hA' : A * (1 + ‖y‖ + ‖x‖) ^ e ≤ c := by
    have : A * (1 + ‖y‖ + ‖x‖) ^ e ≤ A * (2 + 2 * ‖x‖) ^ e :=
      mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith) _) hA
    linarith
  calc |Φ y - Φ x| ≤ A * (1 + ‖y‖ + ‖x‖) ^ e * ‖y - x‖ := hl y x
    _ ≤ c * ‖y - x‖ := mul_le_mul_of_nonneg_right hA' (norm_nonneg _)
    _ < ε := by
        have := (lt_min_iff.1 hy).2
        rw [lt_div_iff₀ hc0] at this
        linarith

/-- The centres are compact when the population scalars are bounded over the region. -/
lemma mapCentres_compact (htime : ∀ ℓ : Fin L, U.skeleton.time ℓ ≤ K)
    (hB : ∃ B, ∀ i : Region U K R, ‖thetaStar U i.val K‖ ≤ B) (ℓ : Fin L) : IsCompact (mapCentres U K R ℓ) := by
  obtain ⟨B, hB⟩ := hB
  refine (isCompact_closedBall (0 : Row ℓ.val) B).of_isClosed_subset isClosed_closure
    (closure_minimal ?_ isClosed_closedBall)
  rintro _ ⟨n, hn, rfl⟩
  rw [mem_closedBall_zero_iff]
  exact (norm_prior_le ℓ _).trans ((norm_thetaStar_le (U := U) n (htime ℓ)).trans (hB ⟨n, hn⟩))

omit [Fintype C] [Nonempty C] in
/-- A neighbourhood of a compact set contains every closed ball of small radius about its points. -/
lemma exists_ball_subset {m : ℕ} {Cc S : Set (Row m)} (hC : IsCompact Cc) (hS : S ∈ 𝓝ˢ Cc) :
    ∃ δ > 0, ∀ r ≤ δ, ∀ x ∈ Cc, closedBall x r ⊆ S := by
  obtain ⟨O, hO, hCO, hOS⟩ := mem_nhdsSet_iff_exists.1 hS
  obtain ⟨δ, hδ, hth⟩ := hC.exists_cthickening_subset_open hO hCO
  exact ⟨δ, hδ, fun r hr x hx => (closedBall_subset_closedBall hr).trans
    ((closedBall_subset_cthickening hx δ).trans (hth.trans hOS))⟩

/-- Local θ-jets around the centres give jets on the closed balls of every small common radius about the population
scalars of the region. -/
lemma LocalJets.jetBoxes (hl : LocalJets U K R) (htime : ∀ ℓ : Fin L, U.skeleton.time ℓ ≤ K)
    (hB : ∃ B, ∀ i : Region U K R, ‖thetaStar U i.val K‖ ≤ B) :
    ∃ r₀ > 0, ∀ r, 0 < r → r ≤ r₀ → JetBoxes U K (fun i : Region U K R => i.val) (fun _ => r) := by
  obtain ⟨B, hB'⟩ := hB
  have hc : ∀ j ≤ K, IsCompact (centres U K R j) := fun j hj =>
    centres_compact ⟨B, fun i => (norm_thetaStar_le (U := U) i.val hj).trans (hB' i)⟩
  have hg : ∀ k : Fin K, ∃ δ > 0, ∃ S, PolyJet S (gate U k) ∧ ∀ r ≤ δ, ∀ i : Region U K R, ∀ j, k.val ≤ j → j ≤ K →
      closedBall (thetaStar U i.val j) r ⊆ S := fun k => by
    obtain ⟨S, hS, hJ⟩ := hl.gates k k.2
    obtain ⟨δ, hδ, hb⟩ := exists_ball_subset (Finset.isCompact_biUnion _ fun j hj => hc j (Finset.mem_Icc.1 hj).2) hS
    exact ⟨δ, hδ, S, hJ, fun r hr i j hkj hjK =>
      hb r hr _ (Set.mem_iUnion₂.2 ⟨j, Finset.mem_Icc.2 ⟨hkj, hjK⟩, subset_centres i.2⟩)⟩
  have hm : ∀ ℓ : Fin L, ∃ δ > 0, ∀ ψ, U.skeleton.scalar ℓ = .moment ψ → ∃ S : Set (Row ℓ.val),
      PolyJet S (fun u θ => ψ (u, θ)) ∧ ∀ r ≤ δ, ∀ i : Region U K R,
        closedBall (prior ℓ (thetaStar U i.val (U.skeleton.time ℓ))) r ⊆ S := fun ℓ => by
    cases hs : U.skeleton.scalar ℓ with
    | map Φ => exact ⟨1, one_pos, fun ψ h' => by cases h'⟩
    | moment ψ =>
      obtain ⟨S, hS, hJ⟩ := hl.moments ℓ ψ hs
      obtain ⟨δ, hδ, hb⟩ := exists_ball_subset (mapCentres_compact htime ⟨B, hB'⟩ ℓ) hS
      refine ⟨δ, hδ, fun ψ' h' => ?_⟩
      cases h'
      exact ⟨S, hJ, fun r hr i => hb r hr _ (subset_closure ⟨i.val, i.2, rfl⟩)⟩
  choose δg hδg Sg hJg hbg using hg
  choose δm hδm hmom using hm
  have hle (δ : ℝ) (hδ : 0 < δ) : ∀ᶠ r in 𝓝[>] (0 : ℝ), r ≤ δ :=
    (eventually_le_nhds hδ).filter_mono nhdsWithin_le_nhds
  have hev : ∀ᶠ r in 𝓝[>] (0 : ℝ), 0 < r ∧ r ≤ 1 ∧ (∀ k : Fin K, r ≤ δg k) ∧ ∀ ℓ : Fin L, r ≤ δm ℓ :=
    eventually_mem_nhdsWithin.and ((hle 1 one_pos).and
      ((Filter.eventually_all.2 fun k => hle _ (hδg k)).and (Filter.eventually_all.2 fun ℓ => hle _ (hδm ℓ))))
  obtain ⟨u, hu, hsub⟩ := mem_nhdsGT_iff_exists_Ioc_subset.1 hev
  refine ⟨u, hu, fun r hr hru => ?_⟩
  obtain ⟨-, h1, hk, hℓ⟩ := hsub ⟨hr, hru⟩
  refine ⟨fun _ => ⟨hr, h1⟩, fun k hk' => ⟨Sg ⟨k, hk'⟩, hJg ⟨k, hk'⟩, fun i j hkj hjK =>
    hbg ⟨k, hk'⟩ r (hk ⟨k, hk'⟩) i j hkj hjK⟩, fun ℓ ψ hs => ?_⟩
  obtain ⟨S, hJ, hb⟩ := hmom ℓ ψ hs
  exact ⟨S, hJ, fun i => hb r (hℓ ℓ) i⟩

/-- A locally bounded map continuous at every point of a compact set has a modulus, uniform over the set, tending to
zero at zero. -/
lemma exists_map_modulus {n : ℕ} {Φ : Row n → ℝ} (hb : LocBdd Φ) {S : Set (Row n)} (hS : IsCompact S)
    (hc : ∀ x ∈ S, ContinuousAt Φ x) :
    ∃ ω : ℝ → ℝ, Tendsto ω (𝓝[≥] 0) (𝓝 0) ∧
      ∀ t, 0 ≤ t → t ≤ 1 → ∀ x ∈ S, ∀ y, ‖y - x‖ ≤ t → |Φ y - Φ x| ≤ ω t := by
  let T : ℝ → Set ℝ := fun t => {d | ∃ x ∈ S, ∃ y, ‖y - x‖ ≤ t ∧ d = |Φ y - Φ x|}
  refine ⟨fun t => sSup (T t), ?_, fun t ht0 ht1 x hx y hy => ?_⟩
  · refine Metric.tendsto_nhdsWithin_nhds.2 fun e he => ?_
    have hloc : ∀ x : S, ∃ d > 0, ∀ y : Row n, dist y (x : Row n) < d → dist (Φ y) (Φ x) < e / 4 := fun x =>
      Metric.continuousAt_iff.1 (hc x x.2) (e / 4) (by positivity)
    choose d hd0 hd using hloc
    obtain ⟨δ, hδ, hδS⟩ := lebesgue_number_lemma_of_metric hS (c := fun x : S => Metric.ball (x : Row n) (d x))
      (fun x => Metric.isOpen_ball) fun x hx => Set.mem_iUnion.2 ⟨⟨x, hx⟩, Metric.mem_ball_self (hd0 ⟨x, hx⟩)⟩
    refine ⟨δ, hδ, fun t ht hdt => ?_⟩
    rw [Real.dist_eq, sub_zero, abs_of_nonneg ht] at hdt
    have hnn : 0 ≤ sSup (T t) := Real.sSup_nonneg (by
      rintro _ ⟨x, -, y, -, rfl⟩
      exact abs_nonneg _)
    rw [Real.dist_eq, sub_zero, abs_of_nonneg hnn]
    refine lt_of_le_of_lt (Real.sSup_le ?_ (half_pos he).le) (half_lt_self he)
    rintro _ ⟨x, hx, y, hy, rfl⟩
    obtain ⟨i, hi⟩ := hδS x hx
    have hxi : x ∈ Metric.ball x δ := Metric.mem_ball_self hδ
    have hyi : y ∈ Metric.ball x δ := by
      rw [Metric.mem_ball, dist_eq_norm]
      exact lt_of_le_of_lt hy hdt
    have h1 := hd i y (Metric.mem_ball.1 (hi hyi))
    have h2 := hd i x (Metric.mem_ball.1 (hi hxi))
    rw [Real.dist_eq] at h1 h2
    calc |Φ y - Φ x| = |(Φ y - Φ i) - (Φ x - Φ i)| := by ring_nf
      _ ≤ |Φ y - Φ i| + |Φ x - Φ i| := abs_sub _ _
      _ ≤ e / 2 := by linarith
  · have hS1 : IsCompact (cthickening 1 S) := hS.cthickening
    obtain ⟨B, hB⟩ := hb.bddOn hS1
    refine le_csSup ⟨2 * B, ?_⟩ ⟨x, hx, y, hy, rfl⟩
    rintro _ ⟨x', hx', y', hy', rfl⟩
    have h1 := hB x' (self_subset_cthickening _ hx')
    have hd : dist y' x' ≤ 1 := by
      rw [dist_eq_norm]
      exact hy'.trans ht1
    have h2 := hB y' (mem_cthickening_of_dist_le y' x' 1 S hx' hd)
    calc |Φ y' - Φ x'| ≤ |Φ y'| + |Φ x'| := abs_sub _ _
      _ ≤ 2 * B := by linarith

/-- Over the Dyck region with bounded population scalars, the scalar maps continuous at the centres have a common
modulus tending to zero at zero and valid on `[0, 1]` around every profile's population inputs. -/
lemma exists_modulus (h : Admissible U K) (hm : MapsCont U K R) (htime : ∀ ℓ : Fin L, U.skeleton.time ℓ ≤ K)
    (hB : ∃ B, ∀ i : Region U K R, ‖thetaStar U i.val K‖ ≤ B) :
    ∃ ω : Fin L → ℝ → ℝ, (∀ ℓ Φ, U.skeleton.scalar ℓ = .map Φ → Tendsto (ω ℓ) (𝓝[≥] 0) (𝓝 0)) ∧
      ∀ i : Region U K R, MapModulus U i.val 1 ω := by
  have H : ∀ ℓ : Fin L, ∃ ω : ℝ → ℝ, (∀ Φ, U.skeleton.scalar ℓ = .map Φ → Tendsto ω (𝓝[≥] 0) (𝓝 0)) ∧
      ∀ Φ, U.skeleton.scalar ℓ = .map Φ → ∀ t, 0 ≤ t → t ≤ 1 → ∀ x ∈ mapCentres U K R ℓ, ∀ y, ‖y - x‖ ≤ t →
        |Φ y - Φ x| ≤ ω t := fun ℓ => by
    cases hs : U.skeleton.scalar ℓ with
    | moment ψ => exact ⟨0, (fun Φ h' => by cases h'), fun Φ h' => by cases h'⟩
    | map Φ =>
      obtain ⟨ω, hω, hv⟩ := exists_map_modulus (h.map_bdd ℓ Φ hs) (mapCentres_compact htime hB ℓ) (hm ℓ Φ hs)
      refine ⟨ω, fun Φ' h' => ?_, fun Φ' h' => ?_⟩
      · cases h'
        exact hω
      · cases h'
        exact hv
  choose ω hω hv using H
  refine ⟨ω, fun ℓ Φ hs => hω ℓ Φ hs, fun i ℓ Φ hs t ht0 ht1 y hy => ?_⟩
  exact hv ℓ Φ hs t ht0 ht1 _ (subset_closure ⟨i.val, i.2, rfl⟩) y
    ((pi_norm_le_iff_of_nonneg ht0).2 fun l => by simpa using hy l)

omit [Fintype C] [DecidableEq C] [Nonempty C] in
/-- A forward schedule started small at bounded size ends small when the moduli tend to zero. -/
lemma Sched.small {Cm : Fin L → ℝ} {cm : Fin L → ℕ} {ω : Fin L → ℝ → ℝ} {X₀ : ℝ}
    (hω : ∀ ℓ Φ, U.skeleton.scalar ℓ = .map Φ → Tendsto (ω ℓ) (𝓝[≥] 0) (𝓝 0)) (T : ℝ) (hT : 0 < T) :
    ∃ η > 0, ∀ ε₀ X : ℝ, 0 ≤ ε₀ → ε₀ ≤ η → 0 ≤ X → X ≤ X₀ → ∀ σ : Sched U ε₀ X Cm cm ω, σ.τ L ≤ T := by
  suffices H : ∀ m, m ≤ L → ∀ T : ℝ, 0 < T → ∃ η > 0, ∀ ε₀ X : ℝ, 0 ≤ ε₀ → ε₀ ≤ η → 0 ≤ X → X ≤ X₀ →
      ∀ σ : Sched U ε₀ X Cm cm ω, σ.τ m ≤ T from H L le_rfl T hT
  intro m
  induction m with
  | zero =>
    refine fun _ T hT => ⟨T, hT, fun ε₀ X _ hη _ _ σ => ?_⟩
    rw [σ.τ0]
    exact hη
  | succ m ih =>
    intro hm T hT
    have hmL : m < L := hm
    have hmL' := Nat.le_succ m |>.trans hm
    cases hs : U.skeleton.scalar ⟨m, hmL⟩ with
    | moment ψ =>
      set c := max 1 (|Cm ⟨m, hmL⟩| * X₀ ^ cm ⟨m, hmL⟩) with hc
      have hc0 : 0 < c := lt_of_lt_of_le one_pos (le_max_left _ _)
      obtain ⟨η, hη, H⟩ := ih hmL' (T / c) (by positivity)
      refine ⟨η, hη, fun ε₀ X h0 hεη hX0 hX σ => ?_⟩
      have hτ := H ε₀ X h0 hεη hX0 hX σ
      have hnn := σ.tol_nonneg h0 hmL'
      rw [show m + 1 = (⟨m, hmL⟩ : Fin L).val + 1 from rfl, σ.mom ⟨m, hmL⟩ ψ hs]
      have hcT : c * σ.τ m ≤ T := (mul_le_mul_of_nonneg_left hτ hc0.le).trans_eq (mul_div_cancel₀ _ hc0.ne')
      refine max_le ((le_mul_of_one_le_left hnn (le_max_left _ _)).trans hcT) (le_trans ?_ hcT)
      exact mul_le_mul_of_nonneg_right ((mul_le_mul (le_abs_self _) (pow_le_pow_left₀ hX0 hX _)
        (pow_nonneg hX0 _) (abs_nonneg _)).trans (le_max_right _ _)) hnn
    | map Φ =>
      obtain ⟨δ, hδ, hd⟩ := Metric.tendsto_nhdsWithin_nhds.1 (hω ⟨m, hmL⟩ Φ hs) T hT
      obtain ⟨η, hη, H⟩ := ih hmL' (min T (δ / 2)) (lt_min hT (half_pos hδ))
      refine ⟨η, hη, fun ε₀ X h0 hεη hX0 hX σ => ?_⟩
      have hτ := H ε₀ X h0 hεη hX0 hX σ
      have hnn := σ.tol_nonneg h0 hmL'
      rw [show m + 1 = (⟨m, hmL⟩ : Fin L).val + 1 from rfl, σ.map ⟨m, hmL⟩ Φ hs]
      refine max_le (hτ.trans (min_le_left _ _)) ?_
      have := hd (Set.mem_Ici.2 hnn) (by
        rw [Real.dist_eq, sub_zero, abs_of_nonneg hnn]
        exact lt_of_le_of_lt (hτ.trans (min_le_right _ _)) (half_lt_self hδ))
      rw [Real.dist_eq, sub_zero] at this
      exact (le_abs_self _).trans this.le

end TensorEngine.DyckTracking
