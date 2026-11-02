/- The trajectory of a quantity driven by a gated Adam history (pure algebra, any history), for the no-atom arguments
   of the relu programs.

   A sequence y moves by y_(s+1) = y_s − η A(g_0, …, g_s) with gradient entries g_i = d_i heav(h_i) (`gEnt`), gated by
   the activity h_i > 0, A an update map of histories (`adS c`, or `adSw c w`) with A(0, …, 0) = 0. If r is the LAST
   step ≤ s with h_r > 0, the gradient history up to step s is the frozen history (g_<r, d_r, 0, …, 0) (`frz`) and
   y_(s+1) = y_r − η frzSum A (g; d_r) (`traj`); if no step ≤ s is active, y_(s+1) = y_0. So
   {y_(s+1) = 0} ⊆ {y_0 = 0} ∪ ⋃_(r ≤ s) {h_r > 0, y_r − η frzSum A (g; d_r) = 0} (`traj_cover`), and each piece is
   null by `frz_null` / `frz_null_w` along a Gaussian coordinate that moves d_r only (`null_level`); `null_of_traj`
   assembles the cover over the standard Gaussian. y = h is the first-layer pre-activation of a row (its own
   activity); y a trained gain gated by the pre-activation of another quantity is the general case. -/
import TensorEngine.Proofs.Programs.Adam.FrzNull
import TensorEngine.Proofs.Programs.NonSmooth.NoAtom
import TensorEngine.Proofs.Programs.NonSmooth.Reg

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX.NonSmooth

lemma adS_zero_hist (c : Cfg) (t : ℕ) : adS c (fun _ : Fin t => (0 : ℝ)) = 0 := by
  simp [adS, ema, Training.adamUpd]

lemma adSw_zero_hist (c : Cfg) {m : ℕ} (w : Fin m → ℝ) (t : ℕ) : adSw c w (fun _ : Fin t => (0 : ℝ)) = 0 := by
  simp [adSw, adS_zero_hist]

lemma frz_congr {g g' : ℕ → ℝ} {r : ℕ} (h : ∀ i < r, g i = g' i) (a : ℝ) (k : ℕ) :
    frz g r a k = frz g' r a k := by
  funext i
  unfold frz
  split_ifs with h1
  · exact h _ h1
  · rfl
  · rfl

lemma frzSum_congr (A : ∀ {t : ℕ}, (Fin t → ℝ) → ℝ) {g g' : ℕ → ℝ} {r : ℕ} (h : ∀ i < r, g i = g' i) (s : ℕ)
    (a : ℝ) : frzSum A g r s a = frzSum A g' r s a := by
  unfold frzSum
  exact sum_congr rfl fun k _ => by rw [frz_congr h]

section Traj

variable (A : ∀ {t : ℕ}, (Fin t → ℝ) → ℝ) (η : ℝ) (y h d : ℕ → ℝ)

/-- The gradient entry at step i: d_i · heav(h_i). -/
def gEnt (i : ℕ) : ℝ := d i * heav (h i)

variable {A η y h d}

lemma gEnt_pos {i : ℕ} (hi : 0 < h i) : gEnt h d i = d i := by
  simp [gEnt, heav, hi]

lemma gEnt_nonpos {i : ℕ} (hi : h i ≤ 0) : gEnt h d i = 0 := by
  simp [gEnt, heav, not_lt.2 hi]

lemma hist_frz {r k : ℕ} (hr : 0 < h r) (hz : ∀ i, r < i → i ≤ k → h i ≤ 0) :
    (fun i : Fin (k + 1) => gEnt h d i) = frz (gEnt h d) r (d r) k := by
  funext i
  unfold frz
  have hik := Nat.lt_succ_iff.1 i.isLt
  split_ifs with h1 h2
  · rfl
  · rw [h2, gEnt_pos hr]
  · exact gEnt_nonpos (hz i (by omega) hik)

/-- **The trajectory**: either no step ≤ s is active and y_(s+1) = y_0, or r ≤ s is the last active step and
    y_(s+1) = y_r − η frzSum A (g; d_r). -/
lemma traj (hA : ∀ t, A (fun _ : Fin t => (0 : ℝ)) = 0)
    (hrec : ∀ s, y (s + 1) = y s - η * A (fun i : Fin (s + 1) => gEnt h d i)) :
    ∀ s, ((∀ i ≤ s, h i ≤ 0) ∧ y (s + 1) = y 0) ∨
      ∃ r ≤ s, 0 < h r ∧ (∀ i, r < i → i ≤ s → h i ≤ 0) ∧
        y (s + 1) = y r - η * frzSum A (gEnt h d) r s (d r) := by
  have hzero : ∀ {t : ℕ} (H : Fin t → ℝ), (∀ i, H i = 0) → A H = 0 := fun H hH => by
    rw [show H = fun _ => 0 from funext hH, hA]
  intro s
  induction s with
  | zero =>
      by_cases h0 : 0 < h 0
      · refine Or.inr ⟨0, le_rfl, h0, fun i hi hi' => absurd hi' (by omega), ?_⟩
        rw [hrec 0, hist_frz h0 (fun i hi hi' => absurd hi' (by omega))]
        simp [frzSum]
      · refine Or.inl ⟨fun i hi => by
        rw [Nat.le_zero.1 hi]
        exact not_lt.1 h0, ?_⟩
        rw [hrec 0, hzero _ (fun i => ?_)]
        · ring
        · have : (i : ℕ) = 0 := by omega
          rw [this]
          exact gEnt_nonpos (not_lt.1 h0)
  | succ s ih =>
      by_cases hp : 0 < h (s + 1)
      · refine Or.inr ⟨s + 1, le_rfl, hp, fun i hi hi' => absurd hi' (by omega), ?_⟩
        rw [hrec (s + 1), hist_frz hp (fun i hi hi' => absurd hi' (by omega))]
        simp [frzSum]
      · have hz : gEnt h d (s + 1) = 0 := gEnt_nonpos (not_lt.1 hp)
        rcases ih with ⟨hall, heq⟩ | ⟨r, hrs, hr, hzr, heq⟩
        · refine Or.inl ⟨fun i hi => ?_, ?_⟩
          · rcases Nat.lt_or_ge i (s + 1) with hi' | hi'
            · exact hall i (by omega)
            · rw [show i = s + 1 by omega]
              exact not_lt.1 hp
          · rw [hrec (s + 1), hzero _ (fun i => ?_), heq]
            · ring
            · have hi := Nat.lt_succ_iff.1 i.isLt
              rcases Nat.lt_or_ge (i : ℕ) (s + 1) with hi' | hi'
              · exact gEnt_nonpos (hall i (by omega))
              · rw [show (i : ℕ) = s + 1 by omega]
                exact hz
        · have hzr' : ∀ i, r < i → i ≤ s + 1 → h i ≤ 0 := fun i hi hi' => by
            rcases Nat.lt_or_ge i (s + 1) with h1 | h1
            · exact hzr i hi (by omega)
            · rw [show i = s + 1 by omega]
              exact not_lt.1 hp
          refine Or.inr ⟨r, by omega, hr, hzr', ?_⟩
          rw [hrec (s + 1), heq, hist_frz hr hzr']
          unfold frzSum
          rw [sum_Icc_succ_top (by omega)]
          ring

/-- The cover: y_(s+1) = 0 forces y_0 = 0 or a zero of the frozen-history level function at some r ≤ s. -/
lemma traj_cover (hA : ∀ t, A (fun _ : Fin t => (0 : ℝ)) = 0)
    (hrec : ∀ s, y (s + 1) = y s - η * A (fun i : Fin (s + 1) => gEnt h d i)) (s : ℕ) (h0 : y (s + 1) = 0) :
    y 0 = 0 ∨ ∃ r ≤ s, 0 < h r ∧ y r - η * frzSum A (gEnt h d) r s (d r) = 0 := by
  rcases traj hA hrec s with ⟨-, heq⟩ | ⟨r, hrs, hr, -, heq⟩
  · exact Or.inl (heq.symm.trans h0)
  · exact Or.inr ⟨r, hrs, hr, heq.symm.trans h0⟩

end Traj

section Null

variable {A : ∀ {t : ℕ}, (Fin t → ℝ) → ℝ} {η : ℝ} {n : ℕ} {y h d : ℕ → (Fin n → ℝ) → ℝ}

/-- The level function y_r − η frzSum A (g; d_r) of entries g_i = d_i heav(h_i) is measurable. -/
lemma measurable_level (hA : ∀ t, Measurable fun g : Fin t → ℝ => A g) (hy : ∀ i, Measurable (y i))
    (hd : ∀ i, Measurable (d i)) (hh : ∀ i, Measurable (h i)) (r s : ℕ) :
    Measurable fun ξ => y r ξ - η * frzSum A (gEnt (fun i => h i ξ) (fun i => d i ξ)) r s (d r ξ) := by
  refine (hy r).sub (measurable_const.mul (Finset.measurable_sum _ fun k _ => (hA (k + 1)).comp ?_))
  refine measurable_pi_iff.2 fun i => ?_
  unfold frz
  split_ifs
  · exact (hd i).mul (measurable_heav.comp (hh i))
  · exact hd r
  · exact measurable_const

/-- **A level set of the last-active-step displacement is null** along a coordinate j that moves only d_r, affinely
    with slope M ≠ 0, given the null level sets of one affine argument (`frz_null`, `frz_null_w`). -/
lemma null_level {M : (Fin n → ℝ) → ℝ} {r s : ℕ} (j : Fin n)
    (hnull : ∀ (g : ℕ → ℝ) (C α L : ℝ), L ≠ 0 → volume {x : ℝ | C - η * frzSum A g r s (α + L * x) = 0} = 0)
    (hA : ∀ t, Measurable fun g : Fin t → ℝ => A g) (hy : ∀ i, Measurable (y i)) (hd : ∀ i, Measurable (d i))
    (hh : ∀ i, Measurable (h i)) (hM : Measurable M)
    (hkp : ∀ i ≤ r, ∀ ξ x, h i (Function.update ξ j x) = h i ξ)
    (hyj : ∀ ξ x, y r (Function.update ξ j x) = y r ξ)
    (hdl : ∀ i < r, ∀ ξ x, d i (Function.update ξ j x) = d i ξ) (hMj : ∀ ξ x, M (Function.update ξ j x) = M ξ)
    (hds : ∀ ξ x, d r (Function.update ξ j x) = d r ξ + M ξ * (x - ξ j)) :
    stdPi n {ξ | 0 < h r ξ ∧ M ξ ≠ 0 ∧
      y r ξ - η * frzSum A (gEnt (fun i => h i ξ) (fun i => d i ξ)) r s (d r ξ) = 0} = 0 := by
  have hmeas : MeasurableSet {ξ | 0 < h r ξ ∧ M ξ ≠ 0 ∧
      y r ξ - η * frzSum A (gEnt (fun i => h i ξ) (fun i => d i ξ)) r s (d r ξ) = 0} :=
    (measurableSet_lt measurable_const (hh r)).inter (((hM (measurableSet_singleton 0)).compl).inter
      (measurable_level hA hy hd hh r s (measurableSet_singleton 0)))
  refine stdPi_null_of_sections j hmeas fun ξ => ?_
  by_cases hp : 0 < h r ξ ∧ M ξ ≠ 0
  · refine measure_mono_null (fun x hx => ?_)
      (hnull (gEnt (fun i => h i ξ) (fun i => d i ξ)) (y r ξ) (d r ξ - M ξ * ξ j) (M ξ) hp.2)
    have h2 : y r (Function.update ξ j x) - η * frzSum A
        (gEnt (fun i => h i (Function.update ξ j x)) (fun i => d i (Function.update ξ j x))) r s
        (d r (Function.update ξ j x)) = 0 := hx.2.2
    rw [hyj, hds, frzSum_congr A (g' := gEnt (fun i => h i ξ) (fun i => d i ξ))
      (fun i hi => by
        simp only [gEnt]
        rw [hkp i hi.le, hdl i hi])] at h2
    show y r ξ - η * frzSum A (gEnt (fun i => h i ξ) (fun i => d i ξ)) r s ((d r ξ - M ξ * ξ j) + M ξ * x) = 0
    rw [show (d r ξ - M ξ * ξ j) + M ξ * x = d r ξ + M ξ * (x - ξ j) by ring]
    exact h2
  · have : {x : ℝ | Function.update ξ j x ∈ {ξ | 0 < h r ξ ∧ M ξ ≠ 0 ∧
        y r ξ - η * frzSum A (gEnt (fun i => h i ξ) (fun i => d i ξ)) r s (d r ξ) = 0}} = ∅ := by
      ext x
      simp only [Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false]
      intro hx
      apply hp
      rw [hkp r le_rfl, hMj] at hx
      exact ⟨hx.1, hx.2.1⟩
    rw [this]
    simp

/-- **The zero set of y_(s+1) is null** when y_0's is and every last-active-step level set at r ≤ s is. -/
lemma null_of_traj (hA : ∀ t, A (fun _ : Fin t => (0 : ℝ)) = 0)
    (hrec : ∀ ξ s, y (s + 1) ξ = y s ξ - η * A (fun i : Fin (s + 1) => gEnt (fun r => h r ξ) (fun r => d r ξ) i))
    {s : ℕ} (h0 : stdPi n {ξ | y 0 ξ = 0} = 0)
    (hlvl : ∀ r ≤ s, stdPi n {ξ | 0 < h r ξ ∧
      y r ξ - η * frzSum A (gEnt (fun i => h i ξ) (fun i => d i ξ)) r s (d r ξ) = 0} = 0) :
    stdPi n {ξ | y (s + 1) ξ = 0} = 0 := by
  refine measure_mono_null (fun ξ hξ => ?_) (measure_union_null h0
    ((measure_biUnion_null_iff (Finset.range (s + 1)).countable_toSet).2 fun r hr =>
      hlvl r (Nat.lt_succ_iff.1 (Finset.mem_range.1 hr))))
  rcases traj_cover (y := fun r => y r ξ) (h := fun r => h r ξ) (d := fun r => d r ξ) hA (hrec ξ) s hξ with h0 | ⟨r, hrs, hr, hz⟩
  · exact Or.inl h0
  · exact Or.inr (Set.mem_biUnion (x := r) (Finset.mem_coe.2 (Finset.mem_range.2 (by omega))) ⟨hr, hz⟩)

end Null

end TensorEngine.Programs.AdamMlp
