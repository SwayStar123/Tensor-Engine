import TensorEngine.Proofs.VardimEpsFree.Master

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.VardimReal

open Programs

variable {C : Type} [Fintype C] [Nonempty C]

/-- P71 Prop 17 normalises each profile by the smallest class actually present. -/
def minClassWidth (N : C → ℕ) : ℕ := univ.inf' univ_nonempty N

/-- The compact ratio box has an attained unit coordinate after passing to the limit. -/
theorem balanced_ratio_subsequence {R : ℝ} (hR : 1 ≤ R) (N : ℕ → C → ℕ)
    (hN : ∀ j, Balanced (N j) R (minClassWidth (N j))) :
    ∃ (ρ : C → ℝ) (s : ℕ → ℕ), StrictMono s ∧ (∀ c, 1 ≤ ρ c ∧ ρ c ≤ R) ∧ (∃ c, ρ c = 1) ∧
      ∀ c, Tendsto (fun j => (N (s j) c : ℝ) / minClassWidth (N (s j))) atTop (𝓝 (ρ c)) := by
  sorry

private theorem uniform_tail_below_minClassWidth (S : Spec C)
    (Y : ∀ N : C → ℕ, (WIdx S N → ℝ) → ℝ) (hY : ∀ N, Measurable (Y N))
    (R : ℝ) (N₀ : ℕ) {δ : ENNReal} (hδ : 0 < δ) :
    ∃ B : ℝ, ∀ N : C → ℕ, minClassWidth N < N₀ → Balanced N R (minClassWidth N) →
      law S N {W | B < Y N W} ≤ δ := by
  -- At a fixed profile the strict tails decrease to the empty set.
  have htail (N : C → ℕ) : ∀ᶠ B : ℝ in atTop, law S N {W | B < Y N W} < δ := by
    let E (B : ℝ) : Set (WIdx S N → ℝ) := {W | B < Y N W}
    have hm (B : ℝ) : MeasurableSet (E B) := measurableSet_lt measurable_const (hY N)
    have hanti : Antitone E := fun _ _ h _ hW => lt_of_le_of_lt h hW
    have hempty : (⋂ B : ℝ, E B) = ∅ := by
      refine Set.eq_empty_of_forall_notMem fun W hW => ?_
      exact (lt_irrefl (Y N W)) (Set.mem_iInter.1 hW (Y N W))
    -- Continuity from above applies because the Gaussian law is finite.
    have hlim := tendsto_measure_iInter_atTop (μ := law S N) (s := E)
      (fun B => (hm B).nullMeasurableSet) hanti ⟨0, measure_ne_top _ _⟩
    rw [hempty, measure_empty] at hlim
    exact (tendsto_order.1 hlim).2 δ hδ
  -- Intersect the eventual tail bounds over the finite product of width intervals.
  let M : ℕ := ⌈R * (N₀ : ℝ)⌉₊
  let profiles : Set (C → ℕ) := {N | ∀ c, N c ≤ M}
  have hfin : profiles.Finite := Set.Finite.pi' (fun _ : C => Set.finite_le_nat M)
  have hall : ∀ᶠ B : ℝ in atTop, ∀ N ∈ profiles, law S N {W | B < Y N W} < δ :=
    (eventually_all_finite hfin).2 (fun N _ => htail N)
  obtain ⟨B, hB⟩ := hall.exists
  refine ⟨B, fun N hmin hbal => (hB N ?_).le⟩
  -- Balance puts every width of this profile below the common ceiling.
  intro c
  have hcut : (minClassWidth N : ℝ) ≤ N₀ := Nat.cast_le.2 hmin.le
  have hR : 0 ≤ R := zero_le_one.trans hbal.R_one_le
  have hwidth : (N c : ℝ) ≤ (M : ℝ) := calc
    (N c : ℝ) ≤ R * minClassWidth N := hbal.upper c
    _ ≤ R * N₀ := mul_le_mul_of_nonneg_left hcut hR
    _ ≤ (M : ℝ) := Nat.le_ceil _
  exact Nat.cast_le.1 hwidth

private theorem measurable_empiricalAbsPower_add_input [DecidableEq C] {S : Spec C} {T : ℕ}
    {α : ℕ → ℝ} {r L : ℝ} {p : ℕ} (P : LocalFeedbackPLProgram S T α r L p)
    (N : C → ℕ) {k : ℕ} (hk : k < T) (q : ℝ) :
    Measurable (fun W => empiricalAbsPower S N W k q + empiricalInputAbsPower S N W k q) := by
  sorry

/-- P71 Prop 17 extends to every balanced profile by measurability at the finitely many small widths. -/
theorem uniform_tight_empiricalAbsPower [DecidableEq C] (S : Spec C) {T : ℕ} {R : ℝ} (hR : 1 ≤ R)
    (hlocal : ∀ ρ : C → ℝ, (∀ c, 1 ≤ ρ c ∧ ρ c ≤ R) → (∃ c, ρ c = 1) →
      ∃ (r L : ℝ) (p : ℕ), LocalFeedbackPLProgram S T (S.alpha ρ) r L p)
    {k : ℕ} (hk : k < T) {q : ℝ} (hq : 0 < q) {δ : ENNReal} (hδ : 0 < δ) :
    ∃ B : ℝ, ∀ N : C → ℕ, Balanced N R (minClassWidth N) →
      law S N {W | B < empiricalAbsPower S N W k q} ≤ δ ∧
      law S N {W | B < empiricalInputAbsPower S N W k q} ≤ δ := by
  classical
  let Y (N : C → ℕ) (W : WIdx S N → ℝ) :=
    empiricalAbsPower S N W k q + empiricalInputAbsPower S N W k q
  have hlarge : ∃ (B : ℝ) (N₀ : ℕ), ∀ N : C → ℕ, N₀ ≤ minClassWidth N →
      Balanced N R (minClassWidth N) → law S N {W | B < Y N W} ≤ δ := by
    by_contra! h
    choose N hmin hbal hbad using fun j : ℕ => h (j : ℝ) j
    obtain ⟨ρ, s, hs, hbox, hunit, hn⟩ := balanced_ratio_subsequence hR N hbal
    obtain ⟨r, L, p, P⟩ := hlocal ρ hbox hunit
    have hν : Tendsto (fun j => minClassWidth (N (s j))) atTop atTop :=
      tendsto_atTop_mono (fun j => hmin (s j)) hs.tendsto_atTop
    have hlim := local_feedback_master_real_ratios P (fun c => lt_of_lt_of_le zero_lt_one (hbox c).1) hν hn
    obtain ⟨hout, hin⟩ := hlim.tight k hk q hq
    obtain ⟨B, hB⟩ := (hout.add hin) δ hδ
    obtain ⟨j, hj, hj'⟩ := (hB.and (hs.tendsto_atTop.eventually (eventually_ge_atTop ⌈B⌉₊))).exists
    have hBs : B ≤ (s j : ℝ) := (Nat.le_ceil B).trans (by exact_mod_cast hj')
    exact (hbad (s j)).not_ge ((measure_mono (fun W (hW : (s j : ℝ) < Y (N (s j)) W) =>
      hBs.trans_lt hW)).trans hj)
  obtain ⟨B, N₀, hB⟩ := hlarge
  obtain ⟨r, L, p, P⟩ := hlocal (fun _ => 1) (fun _ => ⟨le_rfl, hR⟩)
    ⟨Classical.choice (inferInstance : Nonempty C), rfl⟩
  obtain ⟨B₀, hB₀⟩ := uniform_tail_below_minClassWidth S Y
    (fun N => measurable_empiricalAbsPower_add_input P N hk q) R N₀ hδ
  refine ⟨max B B₀, fun N hN => ?_⟩
  have hsum : law S N {W | max B B₀ < Y N W} ≤ δ := by
    by_cases hwidth : N₀ ≤ minClassWidth N
    · exact (measure_mono (fun W (hW : max B B₀ < Y N W) => (le_max_left B B₀).trans_lt hW)).trans
        (hB N hwidth hN)
    · exact (measure_mono (fun W (hW : max B B₀ < Y N W) => (le_max_right B B₀).trans_lt hW)).trans
        (hB₀ N (lt_of_not_ge hwidth) hN)
  have hout (W : WIdx S N → ℝ) : 0 ≤ empiricalAbsPower S N W k q := by
    unfold empiricalAbsPower
    positivity
  have hin (W : WIdx S N → ℝ) : 0 ≤ empiricalInputAbsPower S N W k q := by
    unfold empiricalInputAbsPower
    positivity
  exact ⟨(measure_mono (fun W (hW : max B B₀ < empiricalAbsPower S N W k q) =>
      hW.trans_le (le_add_of_nonneg_right (hin W)))).trans hsum,
    (measure_mono (fun W (hW : max B B₀ < empiricalInputAbsPower S N W k q) =>
      hW.trans_le (le_add_of_nonneg_left (hout W)))).trans hsum⟩

#print axioms uniform_tight_empiricalAbsPower

end TensorEngine.VardimReal
