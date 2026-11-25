import Mathlib.Analysis.SpecificLimits.Basic
import TensorEngine.Proofs.Programs.Plumbing

open Filter Topology MeasureTheory

namespace TensorEngine.VardimReal

variable {C : Type} {ρ : C → ℝ}

variable (hρ : ∀ c, 0 < ρ c) {n : ℕ → C → ℕ} {w : ℕ → ℕ}
  (hw : Tendsto w atTop atTop) (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c)))

include hρ hw hn

/-- A profile property that eventually holds on every index-normalized path also holds along any diverging width scale. -/
theorem eventually_along_relative_widths (Q : (C → ℕ) → Prop)
    (hQ : ∀ u : ℕ → C → ℕ, (∀ c, Tendsto (fun m => (u m c : ℝ) / m) atTop (𝓝 (ρ c))) →
      ∀ᶠ m in atTop, Q (u m)) :
    ∀ᶠ m in atTop, Q (n m) := by
  classical
  -- Keep one failing profile at each width that has one, and round the ratios elsewhere.
  let bad (k : ℕ) : Prop := ∃ m, w m = k ∧ ¬ Q (n m)
  let u (k : ℕ) : C → ℕ := if h : bad k then n h.choose else fun c => ⌊ρ c * k⌋₊
  have hu (c : C) : Tendsto (fun k => (u k c : ℝ) / k) atTop (𝓝 (ρ c)) := by
    apply tendsto_def.2
    intro s hs
    have htail : ∀ᶠ m in atTop, (n m c : ℝ) / w m ∈ s := (hn c).eventually hs
    obtain ⟨M, hM⟩ := eventually_atTop.1 htail
    have hround : Tendsto (fun k : ℕ => (⌊ρ c * k⌋₊ : ℝ) / k) atTop (𝓝 (ρ c)) :=
      (tendsto_nat_floor_mul_div_atTop (hρ c).le).comp tendsto_natCast_atTop_atTop
    -- Beyond the largest of the first M widths, every chosen index is at least M.
    filter_upwards [eventually_gt_atTop ((Finset.range M).sup w), hround.eventually hs] with k hk hr
    change (u k c : ℝ) / k ∈ s
    by_cases h : bad k
    · have hlate : M ≤ h.choose := by
        by_contra! hearly
        have hle : w h.choose ≤ (Finset.range M).sup w :=
          Finset.le_sup (f := w) (Finset.mem_range.mpr hearly)
        exact (not_le_of_gt hk) (h.choose_spec.1 ▸ hle)
      simp only [u, dif_pos h]
      simpa only [h.choose_spec.1] using hM h.choose hlate
    · simpa only [u, dif_neg h] using (show (⌊ρ c * k⌋₊ : ℝ) / k ∈ s from hr)
  -- An eventual success at w m rules out every failing profile of that width.
  filter_upwards [hw.eventually (hQ u hu)] with m hm
  by_contra hfail
  have h : bad (w m) := ⟨m, rfl, hfail⟩
  exact h.choose_spec.2 (by simpa only [u, dif_pos h] using hm)

/-- Transport a limit of profile statistics along an arbitrarily indexed width sequence. -/
theorem tendsto_along_relative_widths {E : Type*} (l : Filter E) (f : (C → ℕ) → E)
    (hf : ∀ u : ℕ → C → ℕ, (∀ c, Tendsto (fun m => (u m c : ℝ) / m) atTop (𝓝 (ρ c))) →
      Tendsto (fun m => f (u m)) atTop l) : Tendsto (fun m => f (n m)) atTop l :=
  tendsto_def.2 fun s hs => eventually_along_relative_widths hρ hw hn (fun N => f N ∈ s)
    (fun u hu => tendsto_def.1 (hf u hu) s hs)

/-- CvP only reads the profile through its bad-event probabilities. -/
theorem cvp_along_relative_widths {Ω : (C → ℕ) → Type*} [∀ N, MeasurableSpace (Ω N)]
    (μ : ∀ N, Measure (Ω N)) (X : ∀ N, Ω N → ℝ) (a : ℝ)
    (hX : ∀ u : ℕ → C → ℕ, (∀ c, Tendsto (fun m => (u m c : ℝ) / m) atTop (𝓝 (ρ c))) →
      Programs.CvP (fun m => μ (u m)) (fun m => X (u m)) a) :
    Programs.CvP (fun m => μ (n m)) (fun m => X (n m)) a :=
  fun ε hε => tendsto_along_relative_widths hρ hw hn (𝓝 0) (fun N => μ N {ω | ε ≤ |X N ω - a|})
    (fun u hu => hX u hu ε hε)

end TensorEngine.VardimReal
