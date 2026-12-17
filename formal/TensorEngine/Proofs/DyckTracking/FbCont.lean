/- P484 Theorem 3 at bounded size with scalar maps continuous at the centres: the tolerances are chosen backwards from
the target error, so the continuity moduli need no rate. -/
import TensorEngine.Proofs.DyckTracking.FbCore
import TensorEngine.Proofs.DyckTracking.MapCont

open MeasureTheory Finset Filter Real
open scoped ENNReal Classical Topology

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ} {U : Usage C M L}

/-- P484 Theorem 3 on a family of profiles with an inactivity radius bounded below and `size / r` bounded, whose
scalar maps have a common modulus `ω` tending to zero, valid on `[0, 1]` around each profile's population inputs: for
every tolerance `ε` and order `s`, a minimum width and a constant `K'` such that every observable with the polynomial
θ-jet envelope `(A, q, e)` and the final scalars are within `ε` of their limits except on probability `K' / ν^s`. -/
theorem fb_rate_cont {ι : Type} {N : ι → PosProfile C} {r : ι → ℝ} (h : Admissible U K)
    (hI : InactiveRadius U K N r) (htime : ∀ ℓ : Fin L, U.skeleton.time ℓ ≤ K)
    (hbr : ∀ j < K, Branched U N (fun i => size U K (N i) / r i) j) {r₀ s₀ : ℝ} (hr₀ : 0 < r₀)
    (hrr : ∀ i, r₀ ≤ r i) (hs₀ : ∀ i, size U K (N i) / r i ≤ s₀) {ω : Fin L → ℝ → ℝ}
    (hω : ∀ ℓ Φ, U.skeleton.scalar ℓ = .map Φ → Tendsto (ω ℓ) (𝓝[≥] 0) (𝓝 0))
    (hmod : ∀ i, MapModulus U (N i) 1 ω) (a : C) (A : ℝ) (q e : ℕ) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ ν₀ K' : ℝ, ∀ F : ι → Observable K L, (∀ j, PolyJetBy A q e fun u θ => F j (u, θ)) → ∀ i : ι,
      ν₀ ≤ (minDim (N i).val : ℝ) →
      matsLaw M (Width (N i)) {W | ε ≤ |U.skeleton.average .input (N i) a (F i) W -
          U.skeleton.realLimit (moving U (N i)) a (F i)| ∨
        ε ≤ ‖U.skeleton.parameters .input (N i) K W - thetaStar U (N i) K‖} ≤
        ENNReal.ofReal (K' / (minDim (N i).val : ℝ) ^ s) := by
  choose! tt htt using fun j : ℕ => Link.exists U j
  have hr := hI.pos
  obtain ⟨Γ, hJ⟩ := fbFit_jets N hr h a (fun j _ => htt j)
  set D := fbFit U N r K a tt Γ with hD
  have hρ1 : ∀ i, 1 ≤ D.ρ i := fun i =>
    one_le_size.trans (le_div_self (zero_le_one.trans one_le_size) (hr i).1 (hr i).2)
  have hρ : ∀ i, size U K (N i) ≤ D.ρ i := fun i =>
    le_div_self (zero_le_one.trans one_le_size) (hr i).1 (hr i).2
  have hDs : ∃ s, ∀ i, D.ρ i ≤ s := ⟨s₀, hs₀⟩
  have H : Population U N D.ρ K := dyck_population h (Or.inr hDs) hbr le_rfl hρ
  obtain ⟨hκ, hκ', hκκ', -⟩ := fbFit_distinct (U := U) (K := K) N r a tt Γ
  have hF : D.Fitted K := ⟨h, Or.inr hDs, hJ, fun j _ => htt j, fun _ => one_pos, hκ, hκ', hκκ'⟩
  obtain ⟨B, c, σ, Cm, cm, Mf, cf, hB, hch⟩ := D.exists_fb_chains (R := ⊤) hF hρ1 hρ H hbr A q e
  obtain ⟨c₀, C₀, Zp, Ep, hc₀, hC₀, hZp, hEp, hZpC, hstep, Hs⟩ :=
    chk_rate (R := ⊤) (E := D.withB B c) (hF.withB c hB) hρ1 hρ H hI σ
  obtain ⟨Ks, hK⟩ := Hs s
  set S₀ : ℝ := max s₀ 1 with hS₀
  have hS1 : 1 ≤ S₀ := le_max_right _ _
  have hS0 : 0 < S₀ := zero_lt_one.trans_le hS1
  set Y : ℝ := Zp * S₀ ^ Ep with hY
  have hY0 : 0 ≤ Y := by positivity
  set W : ℝ := (|Mf| + 1) * S₀ ^ cf with hW
  have hW0 : 0 < W := by positivity
  set T : ℝ := min (min (ε / (2 * W)) r₀) (1 / (Y + 1)) with hT
  have hT0 : 0 < T := lt_min (lt_min (by positivity) hr₀) (by positivity)
  obtain ⟨η, hη, hsmall⟩ := Sched.small (U := U) (Cm := Cm) (cm := cm) (X₀ := S₀) hω T hT0
  refine ⟨max (max 2 (η ^ (-(8 / 3) : ℝ))) ((S₀ ^ c₀ * C₀) ^ 2), Ks, fun F hFJ i hν => ?_⟩
  set ν : ℝ := (minDim (N i).val : ℝ) with hνd
  have hν2 : 2 ≤ ν := (le_max_left _ _).trans ((le_max_left _ _).trans hν)
  have hν1 : 1 < ν := by linarith
  have hν0 : 0 < ν := by linarith
  have hρi : 1 ≤ D.ρ i := hρ1 i
  have hρS : D.ρ i ≤ S₀ := (hs₀ i).trans (le_max_left _ _)
  have hC1 : 0 < C₀ := zero_lt_one.trans_le hC₀
  have hsz : D.ρ i ^ c₀ ≤ √ν / C₀ := by
    rw [le_div_iff₀ hC1]
    have h1 : D.ρ i ^ c₀ * C₀ ≤ S₀ ^ c₀ * C₀ :=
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
  set σs : Sched U (ν ^ (-(3 / 8) : ℝ)) (D.ρ i) Cm cm ω := Sched.ofData U _ (D.ρ i) Cm cm ω with hσs
  have hTup : σs.τ L ≤ T := hsmall _ _ hε₀ hε₀η (zero_le_one.trans hρi) hρS σs
  have hTlow : ν ^ (-(3 / 8) : ℝ) ≤ σs.τ L := by
    have := σs.mono (Nat.zero_le L) le_rfl
    rwa [σs.τ0] at this
  have hT0' : 0 ≤ σs.τ L := hε₀.trans hTlow
  have hεr : σs.τ L ≤ r i := hTup.trans (((min_le_left _ _).trans (min_le_right _ _)).trans (hrr i))
  have hmapi : MapModulus U (N i) (D.rθ i) ω := fun ℓ Φ hΦ t ht0 htr y hy =>
    hmod i ℓ Φ hΦ t ht0 (htr.trans (hr i).2) y hy
  have hFi := polyJetBy_observe (U := U) (hFJ i) a
  obtain ⟨ch, hσ, hw⟩ := hch hFi (fun θ => reads_observe a (F i) θ)
  have hcapP (k : ℕ) (hk : k < K) : σs.τ L * stepPoly (D.withB B c) ch.bounds ⟨k, hk⟩ i ≤ 1 := by
    have h1 : stepPoly (D.withB B c) ch.bounds ⟨k, hk⟩ i ≤ Y :=
      (hstep ch hσ i k hk).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (zero_le_one.trans hρi) hρS _) hZp)
    have h2 : σs.τ L ≤ 1 / (Y + 1) := hTup.trans (min_le_right _ _)
    calc σs.τ L * stepPoly (D.withB B c) ch.bounds ⟨k, hk⟩ i ≤ 1 / (Y + 1) * Y :=
          mul_le_mul h2 h1 (stepPoly_nonneg (E := D.withB B c) (fun m => hρ1 m) hB _ _ _) (by positivity)
      _ = Y / (Y + 1) := by ring
      _ ≤ 1 := (div_le_one (by positivity)).2 (by linarith)
  let reg : Region U K ⊤ := ⟨N i, fun _ _ _ _ => le_top⟩
  obtain ⟨thr, ε', Ens, S, hprob⟩ := hK ch hσ i reg rfl hν2 hsz (σs.τ L) Cm cm ω σs hTlow hcapP hεr hεr le_rfl
    (hw i).1 hmapi
  have hmeas : Measurable (F i) := (hFJ i).measurable
  rw [on_matrices h a reg (F i) hmeas]
  refine le_trans (measure_mono (t := (ChkSet (i := reg) ch i thr (EnergyOk Ens) K)ᶜ) ?_) hprob
  intro e he hc
  obtain ⟨hb1, hb2⟩ := fb_good_error (hF.withB c hB) S σs le_rfl hεr (hw i).1 hmapi htime
    (fun u θ => observe U a (F i) θ u) (hw i).2 hc
  have hX : (|Mf| + 1) * D.ρ i ^ cf * σs.τ L < ε := by
    calc (|Mf| + 1) * D.ρ i ^ cf * σs.τ L ≤ W * (ε / (2 * W)) :=
          mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (zero_le_one.trans hρi) hρS _) (by positivity))
            (hTup.trans ((min_le_left _ _).trans (min_le_left _ _))) hT0' hW0.le
      _ = ε / 2 := by
        field_simp
      _ < ε := half_lt_self hε
  have hM : Mf * D.ρ i ^ cf * σs.τ L ≤ (|Mf| + 1) * D.ρ i ^ cf * σs.τ L :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (by linarith [le_abs_self Mf]) (by positivity)) hT0'
  have hTX : σs.τ L ≤ (|Mf| + 1) * D.ρ i ^ cf * σs.τ L := by
    have : 1 ≤ (|Mf| + 1) * D.ρ i ^ cf :=
      one_le_mul_of_one_le_of_one_le (by linarith [abs_nonneg Mf]) (one_le_pow₀ hρi)
    nlinarith
  rcases he with he | he
  · exact absurd (he.trans (hb1.trans hM)) (not_le.2 hX)
  · have : ‖thetaHat (⟨reg, e⟩ : Sample U K ⊤ K) - thetaStar U (N i) K‖ ≤ σs.τ L :=
      (pi_norm_le_iff_of_nonneg hT0').2 fun ℓ => hb2 ℓ
    exact absurd (he.trans (this.trans hTX)) (not_le.2 hX)

end TensorEngine.DyckTracking
