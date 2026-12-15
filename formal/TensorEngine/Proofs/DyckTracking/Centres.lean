/- Compactness data of P484 §0.1, §6 and §12.1: the closed centres of the population scalars and of the scalar maps'
inputs, safe radii around them, the continuity modulus of a scalar map there, and the positive minimum of the
support integral of a θ-jet. -/
import TensorEngine.Proofs.DyckTracking.Regression

open MeasureTheory Set Metric Filter Topology

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

section Centres

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ} (U : Usage C M L) (R : WithTop ℝ)

/-- The closure of the population scalars after `k` steps over the region. -/
def centres (K : ℕ) (k : ℕ) : Set (Row L) := closure ((fun n => thetaStar U n k) '' DyckRegion U K R)

/-- The closure of the population inputs of the scalar map `ℓ`. -/
def mapCentres (K : ℕ) (ℓ : Fin L) : Set (Row ℓ.val) :=
  closure ((fun n => prior ℓ (thetaStar U n (U.skeleton.time ℓ))) '' DyckRegion U K R)

variable {U R}

lemma isCompact_closure_image {α E : Type*} [NormedAddCommGroup E] [ProperSpace E] {f : α → E} {s : Set α} {B : ℝ}
    (hb : ∀ x ∈ s, ‖f x‖ ≤ B) : IsCompact (closure (f '' s)) :=
  (isCompact_closedBall (0 : E) B).of_isClosed_subset isClosed_closure
    (closure_minimal (by rintro _ ⟨x, hx, rfl⟩; simpa using hb x hx) isClosed_closedBall)

omit [Fintype C] [Nonempty C] in
/-- The centres are compact when the population scalars are bounded over the region. -/
lemma centres_compact {k : ℕ} (hb : ∃ B, ∀ n ∈ DyckRegion U K R, ‖thetaStar U n k‖ ≤ B) :
    IsCompact (centres U R K k) :=
  isCompact_closure_image hb.choose_spec

omit [Fintype C] [Nonempty C] in
lemma mapCentres_compact {ℓ : Fin L}
    (hb : ∃ B, ∀ n ∈ DyckRegion U K R, ‖thetaStar U n (U.skeleton.time ℓ)‖ ≤ B) :
    IsCompact (mapCentres U R K ℓ) :=
  isCompact_closure_image (B := hb.choose) fun n hn =>
    (pi_norm_le_iff_of_nonneg ((norm_nonneg _).trans (hb.choose_spec n hn))).mpr fun _ =>
      (norm_le_pi_norm (thetaStar U n (U.skeleton.time ℓ)) _).trans (hb.choose_spec n hn)

end Centres

section Modulus

variable {E : Type*} [NormedAddCommGroup E]

/-- A closed ball of one radius around every point of a compact set stays inside an open superset. -/
lemma safe_radius {Cc O : Set E} (hC : IsCompact Cc) (hO : IsOpen O) (h : Cc ⊆ O) :
    ∃ r > 0, ∀ x ∈ Cc, closedBall x r ⊆ O := by
  obtain ⟨r, hr, hs⟩ := hC.exists_cthickening_subset_open hO h
  exact ⟨r, hr, fun x hx => (closedBall_subset_cthickening hx r).trans hs⟩

/-- The largest change of `Φ` between a point of `Cc` and a point of `Q` within `e` of it. -/
def modulus (Φ : E → ℝ) (Cc Q : Set E) (e : ℝ) : ℝ :=
  sSup {t | ∃ x ∈ Cc, ∃ y ∈ Q, ‖x - y‖ ≤ e ∧ t = |Φ x - Φ y|}

lemma modulus_nonneg (Φ : E → ℝ) (Cc Q : Set E) (e : ℝ) : 0 ≤ modulus Φ Cc Q e :=
  Real.sSup_nonneg (by rintro _ ⟨_, _, _, _, _, rfl⟩; exact abs_nonneg _)

lemma le_modulus {Φ : E → ℝ} {Cc Q : Set E} {B : ℝ} (hB : ∀ z ∈ Cc ∪ Q, |Φ z| ≤ B) {x y : E} (hx : x ∈ Cc)
    (hy : y ∈ Q) {e : ℝ} (he : ‖x - y‖ ≤ e) : |Φ x - Φ y| ≤ modulus Φ Cc Q e :=
  le_csSup ⟨2 * B, by
    rintro _ ⟨x', hx', y', hy', -, rfl⟩
    have := hB x' (Or.inl hx')
    have := hB y' (Or.inr hy')
    linarith [abs_sub (Φ x') (Φ y')]⟩ ⟨x, hx, y, hy, he, rfl⟩

/-- A function continuous at the points of a compact set changes uniformly little between those points and any
points near them. -/
lemma modulus_tendsto_zero {Φ : E → ℝ} {Cc : Set E} (hC : IsCompact Cc) (hΦ : ∀ x ∈ Cc, ContinuousAt Φ x)
    (Q : Set E) : Tendsto (modulus Φ Cc Q) (𝓝 0) (𝓝 0) := by
  refine Metric.tendsto_nhds.mpr fun ε hε => ?_
  have h1 (x : Cc) : ∃ δ > 0, ∀ z : E, dist z (x : E) < δ → |Φ z - Φ x| < ε / 4 := by
    obtain ⟨δ, hδ, h⟩ := Metric.continuousAt_iff.mp (hΦ x x.2) (ε / 4) (by positivity)
    exact ⟨δ, hδ, fun z hz => by simpa [Real.dist_eq] using h hz⟩
  choose δ hδ hδz using h1
  obtain ⟨η, hη, hL⟩ := lebesgue_number_lemma_of_metric hC (c := fun x : Cc => ball (x : E) (δ x))
    (fun x => isOpen_ball) fun x hx => mem_iUnion.mpr ⟨⟨x, hx⟩, mem_ball_self (hδ _)⟩
  filter_upwards [ball_mem_nhds (0 : ℝ) hη] with e he
  rw [Real.dist_eq, sub_zero, abs_of_nonneg (modulus_nonneg Φ Cc Q e)]
  refine lt_of_le_of_lt (Real.sSup_le ?_ (by positivity)) (half_lt_self hε)
  rintro _ ⟨x, hx, y, -, hxy, rfl⟩
  obtain ⟨x₀, hx₀⟩ := hL x hx
  have hxm : x ∈ ball (x₀ : E) (δ x₀) := hx₀ (mem_ball_self hη)
  have hym : y ∈ ball (x₀ : E) (δ x₀) := hx₀ (by
    rw [mem_ball, dist_comm, dist_eq_norm]
    exact lt_of_le_of_lt hxy ((le_abs_self e).trans_lt (by simpa using he)))
  have h2 := hδz x₀ x hxm
  have h3 := hδz x₀ y hym
  calc |Φ x - Φ y| ≤ |Φ x - Φ x₀| + |Φ y - Φ x₀| := by
        simpa [abs_sub_comm] using abs_sub_le (Φ x) (Φ x₀) (Φ y)
    _ ≤ ε / 2 := by linarith

end Modulus

section Floor

variable {k L : ℕ} {A : ℝ} {d : ℕ} {c : Row L} {r : ℝ} {g : Row k → Row L → ℝ} {Γ : Row k → Mask L → Row L → ℝ}

/-- The support integral `θ ↦ ∫ min 1 (g u θ)² dμ` of a θ-jet against a finite measure is continuous on a compact
subset of its box, so where it is positive it has a positive minimum. -/
lemma TJet.family_floor (hT : TJet A d c r g Γ) (hr : 0 < r) (μ : Measure (Row k)) [IsFiniteMeasure μ]
    {Cc : Set (Row L)} (hC : IsCompact Cc) (hCr : Cc ⊆ closedBall c r)
    (hpos : ∀ η ∈ Cc, 0 < ∫ u, min 1 (g u η ^ 2) ∂μ) : ∃ δ > 0, ∀ η ∈ Cc, δ ≤ ∫ u, min 1 (g u η ^ 2) ∂μ := by
  have hg : Measurable fun z : Row k × Row L => g z.1 z.2 := by
    have := hT.meas (base L)
    simpa [fun u => congrFun (hT.at_base u)] using this
  have hm (η : Row L) : Measurable fun u => min 1 (g u η ^ 2) :=
    measurable_const.min ((hg.comp (measurable_id.prodMk measurable_const)).pow_const 2)
  have hcont : ContinuousOn (fun η => ∫ u, min 1 (g u η ^ 2) ∂μ) Cc :=
    continuousOn_of_dominated (bound := fun _ => 1) (fun η _ => (hm η).aestronglyMeasurable)
      (fun η _ => ae_of_all _ fun u => by
        rw [Real.norm_eq_abs, abs_of_nonneg (le_min zero_le_one (sq_nonneg _))]
        exact min_le_left _ _)
      (integrable_const 1)
      (ae_of_all _ fun u => (continuous_const.min continuous_id).comp_continuousOn (((hT.continuousOn hr u).mono hCr).pow 2))
  rcases Cc.eq_empty_or_nonempty with rfl | hne
  · exact ⟨1, one_pos, by simp⟩
  obtain ⟨η₀, hη₀, hmin⟩ := hC.exists_isMinOn hne hcont
  exact ⟨_, hpos η₀ hη₀, fun η hη => hmin hη⟩

end Floor

end TensorEngine.DyckTracking
