/- Tracking at bounded `size / r` (`fb_rate_cont`) on a family of profiles whose scalar maps have a common
modulus tending to zero, as maps continuous at the centres do (`exists_modulus`): the tolerances are chosen backwards
from the target error, so the modulus needs no rate. -/
import TensorEngine.Proofs.DyckTracking.FbCore
import TensorEngine.Proofs.DyckTracking.MapCont

open MeasureTheory Finset Filter Real
open scoped ENNReal Classical Topology

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ} {U : Usage C M L}

/-- On a family of profiles with an inactivity radius bounded below and `size / r` bounded, whose
scalar maps have a common modulus `ω` tending to zero, valid on `[0, 1]` around each profile's population inputs: for
every tolerance `ε` and order `s`, a minimum width and a constant `K'` such that every observable with the polynomial
θ-jet envelope `(A, q, e)` and the final scalars are within `ε` of their limits except on probability `K' / ν^s`. -/
theorem fb_rate_cont {ι : Type} {N : ι → PosProfile C} {r : ι → ℝ} (h : Admissible U K)
    (hI : InactiveRadius U K N r) (hb : JetBoxes U K N r) {Sj : Set (Row L)}
    (hSj : ∀ i, Metric.closedBall (thetaStar U (N i) K) (r i) ⊆ Sj) (htime : ∀ ℓ : Fin L, U.skeleton.time ℓ ≤ K)
    (hbr : ∀ j < K, Branched U N (fun i => size U K (N i) / r i) j) {s₀ : ℝ}
    (hs₀ : ∀ i, size U K (N i) / r i ≤ s₀) {ω : Fin L → ℝ → ℝ}
    (hω : ∀ ℓ Φ, U.skeleton.scalar ℓ = .map Φ → Tendsto (ω ℓ) (𝓝[≥] 0) (𝓝 0))
    (hmod : ∀ i, MapModulus U (N i) 1 ω) (a : C) (A : ℝ) (q e : ℕ) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ ν₀ K' : ℝ, ∀ F : ι → Observable K L, (∀ j, PolyJetBy A q e Sj fun u θ => F j (u, θ)) → ∀ i : ι,
      ν₀ ≤ (minDim (N i).val : ℝ) →
      matsLaw M (Width (N i)) {W | ε ≤ |U.skeleton.average .input (N i) a (F i) W -
          U.skeleton.realLimit (moving U (N i)) a (F i)| ∨
        ε ≤ ‖U.skeleton.parameters .input (N i) K W - thetaStar U (N i) K‖} ≤
        ENNReal.ofReal (K' / (minDim (N i).val : ℝ) ^ s) := by
  have hρ1 i := one_le_size.trans (hb.size_le i)
  have H := dyck_population h ⟨_, hb⟩ (h.toReusable.mapsCtl hρ1 ⟨s₀, hs₀⟩) hbr le_rfl hb.size_le
  obtain ⟨Cm, cm, Mf, cf, c₀, C₀, Zp, Ep, hc₀, hC₀, hZp, hEp, hZpC, hbad⟩ :=
    fb_bad h H hI hb htime hSj a A q e
  obtain ⟨Ks, hK⟩ := hbad s
  have hr := hI.pos
  set S₀ : ℝ := max s₀ 1 with hS₀
  have hS1 : 1 ≤ S₀ := le_max_right _ _
  have hS0 : 0 < S₀ := zero_lt_one.trans_le hS1
  set Y : ℝ := Zp * S₀ ^ Ep with hY
  have hY0 : 0 ≤ Y := by positivity
  set W : ℝ := (|Mf| + 1) * S₀ ^ cf with hW
  have hW0 : 0 < W := by positivity
  set T : ℝ := min (min (ε / (2 * W)) (1 / S₀)) (1 / (Y + 1)) with hT
  have hT0 : 0 < T := lt_min (lt_min (by positivity) (by positivity)) (by positivity)
  obtain ⟨η, hη, hsmall⟩ := Sched.small (U := U) (Cm := Cm) (cm := cm) (X₀ := S₀) hω T hT0
  refine ⟨max (max 2 (η ^ (-(8 / 3) : ℝ))) ((S₀ ^ c₀ * C₀) ^ 2), Ks, fun F hFJ i hν => ?_⟩
  set ν : ℝ := (minDim (N i).val : ℝ) with hνd
  have hν2 : 2 ≤ ν := (le_max_left _ _).trans ((le_max_left _ _).trans hν)
  have hν0 : 0 < ν := by linarith
  set ρ : ℝ := size U K (N i) / r i with hρd
  have hρi : 1 ≤ ρ := hρ1 i
  have hρS : ρ ≤ S₀ := (hs₀ i).trans (le_max_left _ _)
  have hC1 : 0 < C₀ := zero_lt_one.trans_le hC₀
  have hsz : ρ ^ c₀ ≤ √ν / C₀ := by
    rw [le_div_iff₀ hC1]
    have h1 : ρ ^ c₀ * C₀ ≤ S₀ ^ c₀ * C₀ :=
      mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (zero_le_one.trans hρi) hρS _) hC1.le
    refine h1.trans (Real.le_sqrt_of_sq_le ?_)
    exact (le_max_right _ _).trans hν
  have hε₀η : ν ^ (-(3 / 8) : ℝ) ≤ η := by
    have h1 : η ^ (-(8 / 3) : ℝ) ≤ ν := ((le_max_right _ _).trans (le_max_left _ _)).trans hν
    calc ν ^ (-(3 / 8) : ℝ) ≤ (η ^ (-(8 / 3) : ℝ)) ^ (-(3 / 8) : ℝ) :=
          Real.rpow_le_rpow_of_nonpos (Real.rpow_pos_of_pos hη _) h1 (by norm_num)
      _ = η := by
        rw [← Real.rpow_mul hη.le]
        norm_num
  have hε₀ : 0 ≤ ν ^ (-(3 / 8) : ℝ) := Real.rpow_nonneg hν0.le _
  set σs : Sched U (ν ^ (-(3 / 8) : ℝ)) ρ Cm cm ω := Sched.ofData U _ ρ Cm cm ω with hσs
  have hTup : σs.τ L ≤ T := hsmall _ _ hε₀ hε₀η (zero_le_one.trans hρi) hρS σs
  have hTlow : ν ^ (-(3 / 8) : ℝ) ≤ σs.τ L := by
    have := σs.mono (Nat.zero_le L) le_rfl
    rwa [σs.τ0] at this
  have hT0' : 0 ≤ σs.τ L := hε₀.trans hTlow
  have hεr : σs.τ L ≤ r i := by
    have h1 : σs.τ L ≤ 1 / S₀ := hTup.trans ((min_le_left _ _).trans (min_le_right _ _))
    have h2 : σs.τ L * ρ ≤ 1 :=
      calc σs.τ L * ρ ≤ 1 / S₀ * S₀ := mul_le_mul h1 hρS (zero_le_one.trans hρi) (by positivity)
        _ = 1 := by field_simp
    have hrρ : r i * ρ = size U K (N i) := by
      rw [hρd]
      exact mul_div_cancel₀ _ (hr i).1.ne'
    have : σs.τ L * ρ ≤ r i * ρ := by
      rw [hrρ]
      exact h2.trans one_le_size
    exact le_of_mul_le_mul_right this (zero_lt_one.trans_le hρi)
  have hcapτ : σs.τ L * (Zp * ρ ^ Ep) ≤ 1 := by
    have h2 : σs.τ L ≤ 1 / (Y + 1) := hTup.trans (min_le_right _ _)
    calc σs.τ L * (Zp * ρ ^ Ep) ≤ 1 / (Y + 1) * Y :=
          mul_le_mul h2 (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (zero_le_one.trans hρi) hρS _) hZp)
            (mul_nonneg hZp (pow_nonneg (zero_le_one.trans hρi) _)) (by positivity)
      _ = Y / (Y + 1) := by ring
      _ ≤ 1 := (div_le_one (by positivity)).2 (by linarith)
  have hX : (|Mf| + 1) * ρ ^ cf * σs.τ L < ε :=
    calc (|Mf| + 1) * ρ ^ cf * σs.τ L ≤ W * (ε / (2 * W)) :=
          mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (zero_le_one.trans hρi) hρS _) (by positivity))
            (hTup.trans ((min_le_left _ _).trans (min_le_left _ _))) hT0' hW0.le
      _ = ε / 2 := by
        field_simp
      _ < ε := half_lt_self hε
  have hmapi : MapModulus U (N i) (r i) ω := fun ℓ Φ hΦ t ht0 htr y hy =>
    hmod i ℓ Φ hΦ t ht0 (htr.trans (hr i).2) y hy
  exact hK ω F hFJ i ε σs hν2 hsz hmapi hTlow hcapτ hεr hX

end TensorEngine.DyckTracking
