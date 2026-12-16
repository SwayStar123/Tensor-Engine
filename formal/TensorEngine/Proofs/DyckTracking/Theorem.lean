/- P479 Theorem 1 and its schedule corollary, from P483 Theorem 1' and the bounded size on the Dyck region. -/
import TensorEngine.Proofs.DyckTracking.Prime
import TensorEngine.Proofs.DyckTracking.Uniform

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ} {R : ℝ} {U : Usage C M 0}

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

/-- Without scalars the gate of a zero-pivot step vanishes almost everywhere at the one scalar vector. -/
lemma inactiveRadius_zero (h : Admissible U K) : InactiveRadius U K (fun n : PosProfile C => n) (fun _ => 1) := by
  refine ⟨fun _ => ⟨one_pos, le_rfl⟩, fun n k hk hz θ _ => ?_⟩
  simpa only [thetaStar_zero, Subsingleton.elim θ 0] using gate_ae_zero_of h.simple h.borel (h.growth n) hk hz

variable (h : Admissible U K) (c : C)

include h

/-- Uniform over profiles, with a different Borel observable allowed at each profile and tolerance. -/
theorem dyck_profile_rate {ε : ℝ} (hε : 0 < ε) (F : PosProfile C → Observable K 0)
    (hm : ∀ n ∈ DyckRegion U K R, Measurable fun u => F n (u,0))
    (hg : ∃ A : ℝ, 0 ≤ A ∧ ∃ p : ℕ, ∀ n ∈ DyckRegion U K R, ∀ u, |F n (u,0)| ≤ A * (1 + ‖u‖)^p)
    (s : ℕ) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ n ∈ DyckRegion U K R, matsLaw M (Width n)
      {W | ε ≤ |U.skeleton.average .input n c (F n) W - U.skeleton.realLimit (moving U n) c (F n)|} ≤
        ENNReal.ofReal (B / (minDim n.val : ℝ)^s) := by
  obtain ⟨A,hA,p,hg⟩ := hg
  obtain ⟨r, hr⟩ := (region_size (R := R) (k := K) h (fun j hj => dich_zero j hj) le_rfl).1
  obtain ⟨G, hGF, hG0⟩ : ∃ G : PosProfile C → Observable K 0, (∀ n ∈ DyckRegion U K R, G n = F n) ∧
      ∀ n ∉ DyckRegion U K R, G n = fun _ => 0 :=
    ⟨fun n => if n ∈ DyckRegion U K R then F n else fun _ => 0, fun n hn => by simp [hn], fun n hn => by simp [hn]⟩
  have hGm : ∀ n, Measurable fun u => G n (u,0) := fun n => by
    by_cases hn : n ∈ DyckRegion U K R
    · rw [hGF n hn]
      exact hm n hn
    · rw [hG0 n hn]
      exact measurable_const
  have hGg : ∀ n u, |G n (u,0)| ≤ A * (1 + ‖u‖)^p := fun n u => by
    by_cases hn : n ∈ DyckRegion U K R
    · rw [hGF n hn]
      exact hg n hn u
    · rw [hG0 n hn]
      exact abs_zero.trans_le (mul_nonneg hA (by positivity))
  have hlim : Tendsto (fun i : Region U K R => (minDim i.val.val : ℝ))
      (comap (fun i : Region U K R => (minDim i.val.val : ℝ)) atTop) atTop := tendsto_comap
  obtain ⟨K', hK'⟩ := dyck_rate_subpoly h (inactiveRadius_zero h) (fun ℓ => ℓ.elim0) c A p 0 s
  have hev := hK' (fun i : Region U K R => i.val) hlim
    (fun δ hδ => (tendsto_comap.eventually ((tendsto_rpow_atTop hδ).eventually_ge_atTop (max r 1))).mono
      fun i hi => (div_one (size U K i.val)).trans_le ((hr i).trans ((le_max_left _ _).trans hi))) hε
  obtain ⟨ν₀, hν₀⟩ := eventually_atTop.mp (eventually_comap.mp hev)
  refine ⟨|K'| + max ν₀ 1 ^ s, by positivity, fun n hn => ?_⟩
  have hpos : 0 < (minDim n.val : ℝ) := Nat.cast_pos.mpr (minDim_pos n.2)
  rw [← hGF n hn]
  exact rate_of_large hpos (zero_le_one.trans (le_max_right ν₀ 1)) fun hl =>
    (measure_mono fun W hW => Or.inl hW).trans
      (hν₀ _ ((le_max_left _ _).trans hl) ⟨n, hn⟩ rfl G (fun m => polyJetBy_zero (hGm m) (hGg m)))

/-- P479 Theorem 1: moment-free Borel tracking at the exact Convention II ratios, at every order. -/
theorem vardim_dyck_moment_free_rate (f : Observable K 0)
    (hm : Measurable fun u => f (u,0)) (hg : PolyBounded fun u => f (u,0))
    {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ n ∈ DyckRegion U K R, matsLaw M (Width n)
      {W | ε ≤ |U.skeleton.average .input n c f W - U.skeleton.realLimit (moving U n) c f|} ≤
        ENNReal.ofReal (B / (minDim n.val : ℝ)^s) := by
  obtain ⟨A,hA,p,hg⟩ := hg.exists_nonneg
  exact dyck_profile_rate h c hε (fun _ => f) (fun _ _ => hm) ⟨A,hA,p,fun _ _ => hg⟩ s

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

end TensorEngine.DyckTracking
