/- P484 Theorem 3 on the Dyck region from P485 Theorem 3′ and the bounded size, and its L = 0 case P479 Theorem 1
with the schedule corollary. -/
import TensorEngine.Proofs.DyckTracking.DichRadius
import TensorEngine.Proofs.DyckTracking.Prime

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ} {R : ℝ}

/-- Without scalars every Borel family with a polynomial bound in the inputs has a polynomial θ-jet. -/
lemma polyJetBy_zero {A : ℝ} {q : ℕ} {f : Row K → Row 0 → ℝ} (hm : Measurable fun u => f u 0)
    (hg : ∀ u, |f u 0| ≤ A * (1 + ‖u‖) ^ q) : PolyJetBy A q 0 f := by
  have h0 : ∀ θ : Row 0, θ = 0 := fun θ => Subsingleton.elim _ _
  refine ⟨fun u _ θ => f u θ, fun c r _ _ => ⟨fun u => rfl, fun a => ?_, fun u => trivial, fun u a θ _ => ?_⟩⟩
  · have : (fun z : Row K × Row 0 => f z.1 z.2) = fun z => f z.1 0 := funext fun z => by rw [h0 z.2]
    rw [this]
    exact hm.comp measurable_fst
  · rw [h0 θ]
    simpa using hg u

section Feedback

variable {L : ℕ} {U : Usage C M L}

/-- P484 Theorem 3 on the Dyck region: with each gate inactive or active, every family of observables with a common
polynomial θ-jet envelope, and the terminal scalars, track their population values at every order of the minimum
width, uniformly over the region. -/
theorem dyck_feedback_rate (h : Admissible U K) (hp : PolyMaps U) (hd : Dich U K R) (htime : ∀ ℓ : Fin L, U.skeleton.time ℓ ≤ K)
    (c : C) {ε : ℝ} (hε : 0 < ε) (F : PosProfile C → Observable K L)
    (hF : ∃ (A : ℝ) (q e : ℕ), ∀ n ∈ DyckRegion U K R, PolyJetBy A q e fun u θ => F n (u, θ)) (s : ℕ) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ n ∈ DyckRegion U K R, matsLaw M (Width n)
      {W | ε ≤ |U.skeleton.average .input n c (F n) W - U.skeleton.realLimit (moving U n) c (F n)| ∨
        ε ≤ ‖U.skeleton.parameters .input n K W - thetaStar U n K‖} ≤
        ENNReal.ofReal (B / (minDim n.val : ℝ) ^ s) := by
  obtain ⟨A, q, e, hF⟩ := hF
  obtain ⟨r, hr⟩ := (region_size h hd le_rfl).1
  obtain ⟨ρ, hρ, hI⟩ := inactive_radius_of_dich h hd
  have hlim : Tendsto (fun i : Region U K R => (minDim i.val.val : ℝ))
      (comap (fun i : Region U K R => (minDim i.val.val : ℝ)) atTop) atTop := tendsto_comap
  obtain ⟨K', hK'⟩ := dyck_rate_subpoly h hp hI htime c A q e s
  have hev := hK' hlim
    (fun δ hδ => (tendsto_comap.eventually ((tendsto_rpow_atTop hδ).eventually_ge_atTop (max (r / ρ) 1))).mono
      fun i hi => (div_le_div_of_nonneg_right (hr i) hρ.le).trans ((le_max_left _ _).trans hi)) hε
  obtain ⟨ν₀, hν₀⟩ := eventually_atTop.mp (eventually_comap.mp hev)
  refine ⟨|K'| + max ν₀ 1 ^ s, by positivity, fun n hn => ?_⟩
  have hpos : 0 < (minDim n.val : ℝ) := Nat.cast_pos.mpr (minDim_pos n.2)
  exact rate_of_large hpos (zero_le_one.trans (le_max_right ν₀ 1)) fun hl =>
    hν₀ _ ((le_max_left _ _).trans hl) ⟨n, hn⟩ rfl (fun i => F i.val) fun i => hF i.val i.2

end Feedback

section NoScalars

variable {U : Usage C M 0} (h : Admissible U K) (c : C)

include h

/-- P479 Theorem 1: moment-free Borel tracking at the exact Convention II ratios, at every order. -/
theorem vardim_dyck_moment_free_rate (f : Observable K 0)
    (hm : Measurable fun u => f (u,0)) (hg : PolyBounded fun u => f (u,0))
    {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ n ∈ DyckRegion U K R, matsLaw M (Width n)
      {W | ε ≤ |U.skeleton.average .input n c f W - U.skeleton.realLimit (moving U n) c f|} ≤
        ENNReal.ofReal (B / (minDim n.val : ℝ)^s) := by
  obtain ⟨A,hA,p,hg⟩ := hg.exists_nonneg
  obtain ⟨B, hB, hbd⟩ := dyck_feedback_rate h (fun ℓ => ℓ.elim0) dich_zero (fun ℓ => ℓ.elim0) c hε (fun _ => f)
    ⟨A, p, 0, fun _ _ => polyJetBy_zero hm hg⟩ s
  exact ⟨B, hB, fun n hn => (measure_mono fun W hW => Or.inl hW).trans (hbd n hn)⟩

private lemma dyck_tails (f : Observable K 0) (hm : Measurable fun u => f (u,0)) (hg : PolyBounded fun u => f (u,0)) :
    U.skeleton.Tails (𝓟 (DyckRegion U K R)) .input K c f (moving U) (allDraws M) := by
  intro ε hε s
  obtain ⟨B,hB,hbd⟩ := vardim_dyck_moment_free_rate h c f hm hg hε s
  refine ⟨ENNReal.ofReal B, ENNReal.ofReal_ne_top, mem_principal.2 fun n hn => ?_⟩
  refine (measure_mono ?_).trans ((hbd n hn).trans_eq ?_)
  · rintro W ⟨-,hW | hW⟩
    · exact hW
    · have h0 : ∀ x : Fin 0 → ℝ, ‖x‖ = 0 := fun x => by rw [Subsingleton.elim x 0, norm_zero]
      exact absurd hW (not_le.2 (by rwa [h0]))
  · have hpos : 0 < (minDim n.val : ℝ) := Nat.cast_pos.2 (minDim_pos n.2)
    rw [ENNReal.ofReal_div_of_pos (by positivity), ENNReal.ofReal_pow hpos.le, ENNReal.ofReal_natCast]

/-- P479 Theorem 1 along schedules: almost sure tracking of the moving centre on summable inverse widths. -/
theorem dyck_schedule_as (f : Observable K 0) (hm : Measurable fun u => f (u,0)) (hg : PolyBounded fun u => f (u,0)) :
    BoxAS.{0} U.skeleton .input c f (DyckRegion U K R) (moving U) (allDraws M) :=
  box_as_of_tails _ _ c f (dyck_tails h c f hm hg)

end NoScalars

end TensorEngine.DyckTracking
