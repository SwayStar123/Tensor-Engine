/- P479 Theorem 1 and its schedule corollary, from P483 Theorem 1' and the bounded size on the Dyck region. -/
import TensorEngine.Proofs.DyckTracking.Prime

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ} {R : ℝ} {U : Usage C M}

variable (h : Admissible U K) (c : C)

include h

/-- Uniform over profiles, with a different Borel observable allowed at each profile and tolerance. -/
theorem dyck_profile_rate {ε : ℝ} (hε : 0 < ε) (F : PosProfile C → Observable K)
    (hm : ∀ n ∈ DyckRegion U K R, Measurable fun u => F n (u,0))
    (hg : ∃ A : ℝ, 0 ≤ A ∧ ∃ p : ℕ, ∀ n ∈ DyckRegion U K R, ∀ u, |F n (u,0)| ≤ A * (1 + ‖u‖)^p)
    (s : ℕ) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ n ∈ DyckRegion U K R, matsLaw M (Width n)
      {W | ε ≤ |U.skeleton.average .input n c (F n) W - U.skeleton.realLimit (moving U n) c (F n)|} ≤
        ENNReal.ofReal (B / (minDim n.val : ℝ)^s) := by
  obtain ⟨A,hA,p,hg⟩ := hg
  obtain ⟨r, hr⟩ := (region_size (R := R) h le_rfl).1
  obtain ⟨G, hGF, hG0⟩ : ∃ G : PosProfile C → Observable K, (∀ n ∈ DyckRegion U K R, G n = F n) ∧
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
  have hlim : Tendsto (fun i : Region U K R => (minDim i.val.val : ℝ)) (comap (fun i : Region U K R => (minDim i.val.val : ℝ)) atTop) atTop :=
    tendsto_comap
  obtain ⟨K', hK'⟩ := dyck_rate_subpoly h c G hGm ⟨A,hA,p,hGg⟩ (fun i : Region U K R => i.val) hlim
    (fun δ hδ => (tendsto_comap.eventually ((tendsto_rpow_atTop hδ).eventually_ge_atTop (max r 1))).mono
      fun i hi => (hr i).trans ((le_max_left _ _).trans hi)) hε s
  obtain ⟨ν₀, hν₀⟩ := eventually_atTop.mp (eventually_comap.mp hK')
  refine ⟨|K'| + max ν₀ 1 ^ s, by positivity, fun n hn => ?_⟩
  have hpos : 0 < (minDim n.val : ℝ) := Nat.cast_pos.mpr (minDim_pos n.2)
  rw [← hGF n hn]
  by_cases hl : ν₀ ≤ (minDim n.val : ℝ)
  · exact (hν₀ _ hl ⟨n,hn⟩ rfl).trans (ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right
      (by linarith [le_abs_self K', pow_nonneg (zero_le_one.trans (le_max_right ν₀ 1)) s]) (by positivity)))
  · refine prob_le_one.trans (ENNReal.one_le_ofReal.mpr ?_)
    rw [le_div_iff₀ (by positivity)]
    have : (minDim n.val : ℝ) ^ s ≤ max ν₀ 1 ^ s :=
      pow_le_pow_left₀ hpos.le ((not_le.mp hl).le.trans (le_max_left _ _)) s
    linarith [abs_nonneg K']

/-- P479 Theorem 1: moment-free Borel tracking at the exact Convention II ratios, at every order. -/
theorem vardim_dyck_moment_free_rate (f : Observable K)
    (hm : Measurable fun u => f (u,0)) (hg : PolyBounded fun u => f (u,0))
    {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ n ∈ DyckRegion U K R, matsLaw M (Width n)
      {W | ε ≤ |U.skeleton.average .input n c f W - U.skeleton.realLimit (moving U n) c f|} ≤
        ENNReal.ofReal (B / (minDim n.val : ℝ)^s) := by
  obtain ⟨A,hA,p,hg⟩ := hg.exists_nonneg
  exact dyck_profile_rate h c hε (fun _ => f) (fun _ _ => hm) ⟨A,hA,p,fun _ _ => hg⟩ s

private lemma dyck_tails (f : Observable K) (hm : Measurable fun u => f (u,0)) (hg : PolyBounded fun u => f (u,0)) :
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
theorem dyck_schedule_as (f : Observable K) (hm : Measurable fun u => f (u,0)) (hg : PolyBounded fun u => f (u,0)) :
    BoxAS.{0} U.skeleton .input c f (DyckRegion U K R) (moving U) (allDraws M) :=
  box_as_of_tails _ _ c f (dyck_tails h c f hm hg)

end TensorEngine.DyckTracking
