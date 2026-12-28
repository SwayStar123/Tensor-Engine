/- Tracking on the Dyck region from the feedback tracking rate (`Prime.lean`) and the bounded size, and its L = 0 case,
moment-free Borel tracking under input normalization, with the schedule corollary. -/
import TensorEngine.Proofs.DyckTracking.DichRadius
import TensorEngine.Proofs.DyckTracking.FbCont
import TensorEngine.Proofs.DyckTracking.Prime

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ} {R : ℝ}

/-- Without scalars every Borel family with a polynomial bound in the inputs has a global polynomial θ-jet. -/
lemma polyJetBy_zero {A : ℝ} {q : ℕ} {f : Row K → Row 0 → ℝ} (hm : Measurable fun u => f u 0)
    (hg : ∀ u, |f u 0| ≤ A * (1 + ‖u‖) ^ q) : PolyJetBy A q 0 Set.univ f := by
  have h0 : ∀ θ : Row 0, θ = 0 := fun θ => Subsingleton.elim _ _
  have hz : Measurable fun z : Row K × Row 0 => f z.1 z.2 := by
    have : (fun z : Row K × Row 0 => f z.1 z.2) = fun z => f z.1 0 := funext fun z => by rw [h0 z.2]
    rw [this]
    exact hm.comp measurable_fst
  refine ⟨hz, fun u _ θ => f u θ, fun c r _ _ _ => ⟨fun u => rfl, fun a => hz, fun u => trivial, fun u a θ _ => ?_⟩⟩
  rw [h0 θ]
  simpa using hg u

section Feedback

variable {L : ℕ} {U : Usage C M L}

/-- Tracking on the Dyck region: with the gates and moments having θ-jets on a neighbourhood of the closure of
their population inputs, each gate inactive or active and each scalar map continuous at the closure of its population
inputs, every family of observables with a common polynomial θ-jet envelope on a neighbourhood of the centres of
the last step, and the terminal scalars, track their population values at every order of the minimum width, uniformly
over the region. -/
theorem dyck_feedback_rate (h : Admissible U K) (hl : LocalJets U K R) (hm : MapsCont U K R) (hd : Dich U K R)
    (htime : ∀ ℓ : Fin L, U.skeleton.time ℓ ≤ K) (c : C) {ε : ℝ} (hε : 0 < ε) (F : PosProfile C → Observable K L)
    (hF : ∃ (A : ℝ) (q e : ℕ), ∃ S ∈ 𝓝ˢ (centres U K R K), ∀ n ∈ DyckRegion U K R,
      PolyJetBy A q e S fun u θ => F n (u, θ)) (s : ℕ) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ n ∈ DyckRegion U K R, matsLaw M (Width n)
      {W | ε ≤ |U.skeleton.average .input n c (F n) W - U.skeleton.realLimit (moving U n) c (F n)| ∨
        ε ≤ ‖U.skeleton.parameters .input n K W - thetaStar U n K‖} ≤
        ENNReal.ofReal (B / (minDim n.val : ℝ) ^ s) := by
  obtain ⟨A, q, e, S, hS, hF⟩ := hF
  obtain ⟨⟨s₀, hs₀⟩, hB, hag, -⟩ := region_size h hl hd le_rfl
  obtain ⟨ρ, hρ, hI⟩ := inactive_radius_of_dich h hl hd
  obtain ⟨r₀, hr₀, hJB⟩ := hl.jetBoxes htime hB
  obtain ⟨δ, hδ, hbS⟩ := exists_ball_subset (centres_compact hB) hS
  obtain ⟨ω, hω, hmod⟩ := exists_modulus h hm htime hB
  set r : ℝ := min (min ρ r₀) (min δ 1) with hr
  have hr0 : 0 < r := lt_min (lt_min hρ hr₀) (lt_min hδ one_pos)
  have hrρ : r ≤ ρ := (min_le_left _ _).trans (min_le_left _ _)
  have hrr₀ : r ≤ r₀ := (min_le_left _ _).trans (min_le_right _ _)
  have hrδ : r ≤ δ := (min_le_right _ _).trans (min_le_left _ _)
  have hr1 : r ≤ 1 := (min_le_right _ _).trans (min_le_right _ _)
  obtain ⟨ν₀, K', hK'⟩ := fb_rate_cont h (hI.mono hr0 hrρ hr1) (hJB r hr0 hrr₀)
    (fun i : Region U K R => hbS r hrδ _ (subset_centres i.2)) htime
    (fun j hj => branched_of_liveAgree h hag le_rfl (fun i : Region U K R => i.2) hj)
    (fun i => div_le_div_of_nonneg_right (hs₀ i) hr0.le) hω hmod c A q e hε s
  refine ⟨|K'| + max ν₀ 1 ^ s, by positivity, fun n hn => ?_⟩
  have hpos : 0 < (minDim n.val : ℝ) := Nat.cast_pos.mpr (minDim_pos n.2)
  exact rate_of_large hpos (zero_le_one.trans (le_max_right ν₀ 1)) fun hl =>
    hK' (fun i => F i.val) (fun i => hF i.val i.2) ⟨n, hn⟩ ((le_max_left _ _).trans hl)

end Feedback

section NoScalars

variable {U : Usage C M 0} (h : Admissible U K) (hr : MomentFreeRegular U.skeleton K) (c : C)

include h hr

/-- Moment-free Borel tracking at the exact Convention II ratios, at every order. -/
theorem vardim_dyck_moment_free_rate (f : Observable K 0)
    (hm : Measurable fun u => f (u,0)) (hg : PolyBounded fun u => f (u,0))
    {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ n ∈ DyckRegion U K R, matsLaw M (Width n)
      {W | ε ≤ |U.skeleton.average .input n c f W - U.skeleton.realLimit (moving U n) c f|} ≤
        ENNReal.ofReal (B / (minDim n.val : ℝ)^s) := by
  obtain ⟨A,hA,p,hg⟩ := hg.exists_nonneg
  obtain ⟨B, hB, hbd⟩ := dyck_feedback_rate h (.of_univ (fun _ hk => .of_moment_free hr hk) fun ℓ => ℓ.elim0)
    (fun ℓ => ℓ.elim0) dich_zero (fun ℓ => ℓ.elim0) c hε
    (fun _ => f) ⟨A, p, 0, Set.univ, Filter.univ_mem, fun _ _ => polyJetBy_zero hm hg⟩ s
  exact ⟨B, hB, fun n hn => (measure_mono fun W hW => Or.inl hW).trans (hbd n hn)⟩

private lemma dyck_tails (f : Observable K 0) (hm : Measurable fun u => f (u,0)) (hg : PolyBounded fun u => f (u,0)) :
    U.skeleton.Tails (𝓟 (DyckRegion U K R)) .input K c f (moving U) (allDraws M) := by
  intro ε hε s
  obtain ⟨B,hB,hbd⟩ := vardim_dyck_moment_free_rate h hr c f hm hg hε s
  refine ⟨ENNReal.ofReal B, ENNReal.ofReal_ne_top, mem_principal.2 fun n hn => ?_⟩
  refine (measure_mono ?_).trans ((hbd n hn).trans_eq ?_)
  · rintro W ⟨-,hW | hW⟩
    · exact hW
    · have h0 : ∀ x : Fin 0 → ℝ, ‖x‖ = 0 := fun x => by rw [Subsingleton.elim x 0, norm_zero]
      exact absurd hW (not_le.2 (by rwa [h0]))
  · have hpos : 0 < (minDim n.val : ℝ) := Nat.cast_pos.2 (minDim_pos n.2)
    rw [ENNReal.ofReal_div_of_pos (by positivity), ENNReal.ofReal_pow hpos.le, ENNReal.ofReal_natCast]

/-- Moment-free Borel tracking along schedules: almost sure tracking of the moving centre on summable inverse widths. -/
theorem dyck_schedule_as (f : Observable K 0) (hm : Measurable fun u => f (u,0)) (hg : PolyBounded fun u => f (u,0)) :
    BoxAS.{0} U.skeleton .input c f (DyckRegion U K R) (moving U) (allDraws M) :=
  box_as_of_tails _ _ c f (dyck_tails h hr c f hm hg)

end NoScalars

end TensorEngine.DyckTracking
