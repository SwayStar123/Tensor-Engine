import TensorEngine.Proofs.VardimEpsFree.Master

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [Fintype C] [Nonempty C]

/-- P71 Prop 17 normalises each profile by the smallest class actually present. -/
def minClassWidth (N : C → ℕ) : ℕ := univ.inf' univ_nonempty N

/-- The compact ratio box has an attained unit coordinate after passing to the limit. -/
theorem balanced_ratio_subsequence {R : ℝ} (hR : 1 ≤ R) (N : ℕ → C → ℕ)
    (hN : ∀ j, Balanced (N j) R (minClassWidth (N j))) :
    ∃ (ρ : C → ℝ) (s : ℕ → ℕ), StrictMono s ∧ (∀ c, 1 ≤ ρ c ∧ ρ c ≤ R) ∧ (∃ c, ρ c = 1) ∧
      ∀ c, Tendsto (fun j => (N (s j) c : ℝ) / minClassWidth (N (s j))) atTop (𝓝 (ρ c)) := by
  sorry

/-- P71 Prop 17, TP III [A:366-379], gives uniform tightness when each normalised ratio has its own F2 box. -/
theorem uniform_tight_empiricalAbsPower [DecidableEq C] (S : Spec C) {T : ℕ} {R : ℝ} (hR : 1 ≤ R)
    (hlocal : ∀ ρ : C → ℝ, (∀ c, 1 ≤ ρ c ∧ ρ c ≤ R) → (∃ c, ρ c = 1) →
      ∃ (r L : ℝ) (p : ℕ), LocalFeedbackPLProgram S T (S.alpha ρ) r L p)
    {k : ℕ} (hk : k < T) {q : ℝ} (hq : 0 < q) {δ : ENNReal} (hδ : 0 < δ) :
    ∃ (B : ℝ) (N₀ : ℕ), ∀ N : C → ℕ, N₀ ≤ minClassWidth N → Balanced N R (minClassWidth N) →
      law S N {W | B < empiricalAbsPower S N W k q} ≤ δ := by
  classical
  by_contra! h
  choose N hmin hbal hbad using fun j : ℕ => h (j : ℝ) j
  obtain ⟨ρ, s, hs, hbox, hunit, hn⟩ := balanced_ratio_subsequence hR N hbal
  obtain ⟨r, L, p, P⟩ := hlocal ρ hbox hunit
  have hν : Tendsto (fun j => minClassWidth (N (s j))) atTop atTop :=
    tendsto_atTop_mono (fun j => hmin (s j)) hs.tendsto_atTop
  have hlim := local_feedback_master_real_ratios P (fun c => lt_of_lt_of_le zero_lt_one (hbox c).1) hν hn
  obtain ⟨B, hB⟩ := hlim.tight k hk q hq δ hδ
  obtain ⟨j, hj, hj'⟩ := (hB.and (hs.tendsto_atTop.eventually (eventually_ge_atTop ⌈B⌉₊))).exists
  have hBs : B ≤ (s j : ℝ) := (Nat.le_ceil B).trans (by exact_mod_cast hj')
  exact (hbad (s j)).not_ge ((measure_mono (fun W (hW : (s j : ℝ) < empiricalAbsPower S (N (s j)) W k q) =>
    hBs.trans_lt hW)).trans hj)

#print axioms uniform_tight_empiricalAbsPower

end TensorEngine.VardimReal
