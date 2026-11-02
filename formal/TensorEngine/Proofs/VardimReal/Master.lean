/- Existence of the variable-dimension limit at real width ratios, for Lipschitz moment-free engine programs.

   The large programs at the chosen rational profiles are CDC block programs (`Bridge`), so
   `netsor_master_vardim_commensurate` supplies the convergence that `rational_profiles_cvp_cauchy` assumes. The
   real-ratio limit is the limit of those commensurate limits; `Identified` identifies it with E ψ(Z_ρ). -/
import TensorEngine.Proofs.VardimReal.Bridge
import TensorEngine.Proofs.VardimReal.Normalize
import TensorEngine.Proofs.VardimReal.Coupled
import TensorEngine.Proofs.Blocks.CDCMaster

open MeasureTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.VardimReal

open Blocks Blocks.CDC Programs

variable {C : Type} (S : Spec C)

/-- The channel bound of a size profile: max_c s c (1 when C is empty). -/
def channels [Fintype C] (s : C → ℕ) : ℕ := max 1 (univ.sup s)

theorem channels_pos [Fintype C] (s : C → ℕ) : 0 < channels s :=
  lt_of_lt_of_le one_pos (le_max_left _ _)

theorem le_channels [Fintype C] (s : C → ℕ) (c : C) : s c ≤ channels s :=
  (le_sup (mem_univ c)).trans (le_max_right _ _)

theorem rationalApproximant_size_pos [Fintype C] (ρ : C → ℝ) (η : ℝ) (c : C) :
    0 < (rationalApproximant ρ η).2 c := by
  unfold rationalApproximant
  split_ifs with hv
  · exact (rational_upper_approximation ρ hv.1 hv.2).choose_spec.2.choose_spec.1 c
  · exact one_pos

/-- The gaps 1 / (j + 2) of the rational profiles. -/
def profileGap (j : ℕ) : ℝ := 1 / (j + 2)

theorem profileGap_pos (j : ℕ) : 0 < profileGap j := by
  unfold profileGap
  positivity

theorem profileGap_le_half (j : ℕ) : profileGap j ≤ 1 / 2 := by
  unfold profileGap
  exact one_div_le_one_div_of_le (by norm_num) (by linarith [(j.cast_nonneg : (0 : ℝ) ≤ j)])

theorem profileGap_tendsto : Tendsto profileGap atTop (𝓝 0) := by
  have h := (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).comp (tendsto_add_atTop_nat 1)
  refine h.congr fun j => ?_
  simp only [Function.comp_apply, profileGap, Nat.cast_add, Nat.cast_one]
  ring_nf

/-- The normalised CDC program at the chosen rational profile j of ρ (sizes s_j, s_j/D_j ∈ (ρ, ρ + 1/(j+2))). -/
abbrev Spec.profileCDC [Fintype C] (T : ℕ) (ρ : C → ℝ) (j : ℕ) :
    CDC.Spec C (channels (rationalApproximant ρ (profileGap j)).2) :=
  (S.normalize T).cdc (rationalApproximant ρ (profileGap j)).2 (channels_pos _)
    (rationalApproximant_size_pos ρ (profileGap j)) (le_channels _)

variable [DecidableEq C]

/-- The commensurate limit of the class-c average of ψ at the chosen rational profile j of ρ. -/
def Spec.profileLimit [Fintype C] {T : ℕ} {L : ℝ} (P : LipschitzProgram S T L) (ρ : C → ℝ) (c : C)
    (ψ : (Fin T → ℝ) → ℝ) (j : ℕ) : ℝ :=
  ∫ ξ, ψ (canonicalClassRow (S.profileCDC T ρ j)
    (blockPL_of_jointPL (S.normalize_jointPL_φ P) (S.normalize_jointPL_ψ T)) T c ξ)
    ∂stdPi (T * (channels (rationalApproximant ρ (profileGap j)).2 *
      channels (rationalApproximant ρ (profileGap j)).2))

/-- The large program at the chosen rational profile j converges to its commensurate limit. -/
theorem rationalProfile_cvp [Fintype C] (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c) {T : ℕ} {L Lψ : ℝ}
    (P : LipschitzProgram S T L) (hLψ : 0 ≤ Lψ) (c : C) (ψ : (Fin T → ℝ) → ℝ)
    (hψ : ∀ u v, |ψ u - ψ v| ≤ Lψ * ∑ j, |u j - v j|) (j : ℕ) :
    CvP (fun m => law S (rationalProfile ρ profileGap j m))
      (fun m W => empiricalAverage S (rationalProfile ρ profileGap j m)
        (execute S (rationalProfile ρ profileGap j m) W T) c ψ) (S.profileLimit P ρ c ψ j) := by
  set S' := S.profileCDC T ρ j
  have hPL : BlockPL S'.blocks := blockPL_of_jointPL (S.normalize_jointPL_φ P) (S.normalize_jointPL_ψ T)
  have hm := netsor_master_vardim_commensurate S' (S.normalize_jointPL_φ P) (S.normalize_jointPL_ψ T)
    (S.normalize_momentFree T) T c ψ (plx_of_lipschitz hLψ hψ)
  have hdense : CvP (fun m => denseLaw S'.blocks m)
      (fun m W => (∑ q : Fin (m * S'.size c), ψ (classRows S' m T c W q)) / (m * S'.size c : ℕ))
      (S.profileLimit P ρ c ψ j) := by
    intro ε hε
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (hm ε hε)
      (fun _ => bot_le) fun m => ?_
    have h := Measure.le_map_apply (μ := denseLaw S'.blocks m) (measurable_classRows hPL m T c).aemeasurable
      {x | ε ≤ |(∑ q, ψ (x q)) / ((m * S'.size c : ℕ) : ℝ) - S.profileLimit P ρ c ψ j|}
    exact h
  have hrow : ∀ m (W : DIdx S'.blocks m → ℝ),
      (∑ q : Fin (m * S'.size c), ψ (classRows S' m T c W q)) / (m * S'.size c : ℕ) =
        empiricalAverage S (fun c => m * S'.size c) (execute S (fun c => m * S'.size c) W T) c ψ := by
    intro m W
    unfold empiricalAverage
    simp only [S', Spec.profileCDC, classRows_eq_history]
    rw [execute_normalize S P.momentFree (fun c => m * S'.size c) W T le_rfl]
    rfl
  simp only [hrow] at hdense
  exact cvp_reindex hdense (rationalApproximant_spec ρ hρ (profileGap_pos j)).2.2.2.1

/-- For a program whose first T inputs ignore the moments with σ_k φ_k(0, ·) ℓ¹-Lipschitz, an ℓ¹-Lipschitz test ψ
    and widths n_c(m) / m → ρ_c > 0, the class average of ψ converges in probability to the limit F of the
    commensurate limits at the chosen rational profiles of ρ, for every width sequence with these ratios
    (`Identified` shows F = E ψ(Z_ρ)). -/
theorem real_ratio_limit_exists [Fintype C] (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c)
    {T : ℕ} {L Lψ : ℝ} (P : LipschitzProgram S T L) (hLψ : 0 ≤ Lψ) (c : C) (ψ : (Fin T → ℝ) → ℝ)
    (hψ : ∀ u v, |ψ u - ψ v| ≤ Lψ * ∑ j, |u j - v j|) :
    ∃ F, Tendsto (S.profileLimit P ρ c ψ) atTop (𝓝 F) ∧
      ∀ n : ℕ → C → ℕ, (∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) →
        CvP (fun m => law S (n m)) (fun m W => empiricalAverage S (n m) (execute S (n m) W T) c ψ) F := by
  have hn : ∀ c, Tendsto (fun m : ℕ => ((⌈ρ c * m⌉₊ : ℕ) : ℝ) / m) atTop (𝓝 (ρ c)) := fun c => by
    simpa only [Function.comp_def] using
      (tendsto_nat_ceil_mul_div_atTop (hρ c).le).comp tendsto_natCast_atTop_atTop
  obtain ⟨F, hF, -, -, hall⟩ := rational_profiles_cvp_cauchy S ρ (fun m c => ⌈ρ c * m⌉₊) hρ hn P hLψ
    profileGap profileGap_pos profileGap_le_half profileGap_tendsto c ψ hψ _
    (rationalProfile_cvp S ρ hρ P hLψ c ψ hψ)
  exact ⟨F, hF, hall⟩

#print axioms rationalProfile_cvp
#print axioms real_ratio_limit_exists

end TensorEngine.VardimReal
