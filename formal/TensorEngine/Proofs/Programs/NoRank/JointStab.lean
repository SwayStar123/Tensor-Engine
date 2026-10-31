/- NETSOR⊤+ without rank stability: a jointly pseudo-Lipschitz h(m; u) of the moments m and a row u is stable along
   two arrays with bounded tails.

   For arrays G, G' with columns close in mean square, moments m → m0 in probability, and every (p+1)-th tail of G
   and G' tight (`WeakTailUI`), h(m; G'_i) − h(m0; G_i) → 0 in mean square in probability
   (`msToZero_jointPL`) and so do the averages (`cvp_avg_jointPL`). Proof: on rows of norm at most R the difference
   is controlled by ‖m − m0‖ and the row distance (constant depending on R); on the other rows it is bounded by
   the tails of both arrays, whatever the row distance. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.NoRank.Defs
import TensorEngine.Proofs.Programs.Degenerate.FrozenStab
import TensorEngine.Proofs.StableDegree.Transfer

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.NoRank

open Limits (PseudoLipschitz)
open StableDeg (tailPow)

variable {M a : ℕ}

/-- h(m; u) as a function of the stacked vector (m, u). -/
abbrev stacked (h : (Fin a → ℝ) → (Fin a → ℝ) → ℝ) (v : Fin (a + a) → ℝ) : ℝ :=
  h (fun b => v (Fin.castAdd a b)) (fun c => v (Fin.natAdd a c))

lemma norm_append_le (m u : Fin a → ℝ) : ‖(Fin.append m u : Fin (a + a) → ℝ)‖ ≤ ‖m‖ + ‖u‖ := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
  refine Fin.addCases (fun b => ?_) (fun c => ?_) i
  · simp only [Fin.append_left]
    linarith [norm_le_pi_norm m b, norm_nonneg u]
  · simp only [Fin.append_right]
    linarith [norm_le_pi_norm u c, norm_nonneg m]

lemma append_sub (m m' u u' : Fin a → ℝ) :
    (Fin.append m u : Fin (a + a) → ℝ) - Fin.append m' u' = Fin.append (m - m') (u - u') := by
  funext i
  refine Fin.addCases (fun b => ?_) (fun c => ?_) i <;> simp only [Pi.sub_apply, Fin.append_left, Fin.append_right]

/-- The pseudo-Lipschitz bound of a jointly pseudo-Lipschitz function, in the moments and row separately. -/
lemma jointPL_bound {h : (Fin a → ℝ) → (Fin a → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hh : PseudoLipschitz (stacked h) L p)
    (m m' u u' : Fin a → ℝ) :
    |h m u - h m' u'| ≤ |L| * (1 + ‖m‖ + ‖u‖ + ‖m'‖ + ‖u'‖) ^ p * (‖m - m'‖ + ‖u - u'‖) := by
  have h1 := Limits.PseudoLipschitz.abs_const hh (Fin.append m u) (Fin.append m' u')
  simp only [stacked, Fin.append_left, Fin.append_right] at h1
  rw [append_sub] at h1
  have n1 := norm_append_le m u
  have n2 := norm_append_le m' u'
  have n3 := norm_append_le (m - m') (u - u')
  have hp : (1 + ‖(Fin.append m u : Fin (a + a) → ℝ)‖ + ‖(Fin.append m' u' : Fin (a + a) → ℝ)‖) ^ p
      ≤ (1 + ‖m‖ + ‖u‖ + ‖m'‖ + ‖u'‖) ^ p := pow_le_pow_left₀ (by positivity) (by linarith) p
  exact h1.trans (mul_le_mul (mul_le_mul_of_nonneg_left hp (abs_nonneg L)) n3 (norm_nonneg _) (by positivity))

/-- The row-by-row bound: on ‖m − m0‖ ≤ 1 and R ≥ 1, with q = 2p + 2, the squared difference is controlled on rows
    of norm at most R by the distances, and otherwise by the q-th powers of the rows beyond R. -/
lemma sq_diff_le {h : (Fin a → ℝ) → (Fin a → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hh : PseudoLipschitz (stacked h) L p)
    {R : ℝ} (hR : 1 ≤ R) {m m0 : Fin a → ℝ} (hm : ‖m - m0‖ ≤ 1) (u u' : Fin a → ℝ) :
    (h m u' - h m0 u) ^ 2 ≤ 2 * L ^ 2 * (2 + 2 * ‖m0‖ + 2 * R) ^ (2 * p) * (‖m - m0‖ ^ 2 + ‖u - u'‖ ^ 2)
      + 9 * L ^ 2 * (4 + 2 * ‖m0‖) ^ (2 * p) * ((if R < ‖u‖ then ‖u‖ ^ (2 * p + 2) else 0)
          + (if R < ‖u'‖ then ‖u'‖ ^ (2 * p + 2) else 0)) := by
  have hb := jointPL_bound hh m m0 u' u
  rw [norm_sub_rev u' u] at hb
  set x := ‖m - m0‖ with hx
  set y := ‖u - u'‖ with hy
  have hx0 : 0 ≤ x := norm_nonneg _
  have hy0 : 0 ≤ y := norm_nonneg _
  have hmm : ‖m‖ ≤ ‖m0‖ + 1 := by linarith [norm_sub_norm_le m m0]
  have hu0 := norm_nonneg u
  have hu'0 := norm_nonneg u'
  have hm00 := norm_nonneg m0
  set S := 1 + ‖m‖ + ‖u'‖ + ‖m0‖ + ‖u‖ with hS
  have hS0 : 0 ≤ S := by positivity
  have hSle : S ≤ 2 + 2 * ‖m0‖ + ‖u‖ + ‖u'‖ := by linarith
  have hsq : (h m u' - h m0 u) ^ 2 ≤ L ^ 2 * S ^ (2 * p) * (x + y) ^ 2 := by
    rw [← sq_abs]
    calc |h m u' - h m0 u| ^ 2 ≤ (|L| * S ^ p * (x + y)) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) hb 2
      _ = L ^ 2 * S ^ (2 * p) * (x + y) ^ 2 := by rw [mul_pow, mul_pow, sq_abs, ← pow_mul, mul_comm p 2]
  have t1 : 0 ≤ if R < ‖u‖ then ‖u‖ ^ (2 * p + 2) else 0 := by split_ifs <;> positivity
  have t2 : 0 ≤ if R < ‖u'‖ then ‖u'‖ ^ (2 * p + 2) else 0 := by split_ifs <;> positivity
  have hL2 : 0 ≤ L ^ 2 := sq_nonneg L
  by_cases hbulk : ‖u‖ ≤ R ∧ ‖u'‖ ≤ R
  · have hS1 : S ≤ 2 + 2 * ‖m0‖ + 2 * R := by linarith [hbulk.1, hbulk.2]
    have h1 : S ^ (2 * p) ≤ (2 + 2 * ‖m0‖ + 2 * R) ^ (2 * p) := pow_le_pow_left₀ hS0 hS1 _
    have h2 : (x + y) ^ 2 ≤ 2 * (x ^ 2 + y ^ 2) := by nlinarith [sq_nonneg (x - y)]
    have h3 : L ^ 2 * S ^ (2 * p) * (x + y) ^ 2
        ≤ L ^ 2 * (2 + 2 * ‖m0‖ + 2 * R) ^ (2 * p) * (2 * (x ^ 2 + y ^ 2)) :=
      mul_le_mul (mul_le_mul_of_nonneg_left h1 hL2) h2 (sq_nonneg _) (by positivity)
    have h4 : 0 ≤ 9 * L ^ 2 * (4 + 2 * ‖m0‖) ^ (2 * p) * ((if R < ‖u‖ then ‖u‖ ^ (2 * p + 2) else 0)
          + (if R < ‖u'‖ then ‖u'‖ ^ (2 * p + 2) else 0)) := by positivity
    nlinarith
  · have hM : R < max ‖u‖ ‖u'‖ := by
      by_contra hc
      exact hbulk ⟨(le_max_left _ _).trans (not_lt.1 hc), (le_max_right _ _).trans (not_lt.1 hc)⟩
    set M := max ‖u‖ ‖u'‖ with hMdef
    have hM1 : 1 ≤ M := hR.trans hM.le
    have huM : ‖u‖ ≤ M := le_max_left _ _
    have hu'M : ‖u'‖ ≤ M := le_max_right _ _
    have hS1 : S ≤ (4 + 2 * ‖m0‖) * M := by nlinarith
    have h1 : S ^ (2 * p) ≤ ((4 + 2 * ‖m0‖) * M) ^ (2 * p) := pow_le_pow_left₀ hS0 hS1 _
    have h2 : (x + y) ^ 2 ≤ (3 * M) ^ 2 := by
      have : x + y ≤ 3 * M := by linarith [norm_sub_le u u']
      exact pow_le_pow_left₀ (by positivity) this 2
    have h3 : L ^ 2 * S ^ (2 * p) * (x + y) ^ 2
        ≤ 9 * L ^ 2 * (4 + 2 * ‖m0‖) ^ (2 * p) * M ^ (2 * p + 2) := by
      calc L ^ 2 * S ^ (2 * p) * (x + y) ^ 2
          ≤ L ^ 2 * ((4 + 2 * ‖m0‖) * M) ^ (2 * p) * (3 * M) ^ 2 :=
            mul_le_mul (mul_le_mul_of_nonneg_left h1 hL2) h2 (sq_nonneg _) (by positivity)
        _ = _ := by rw [mul_pow, pow_add]; ring
    have h4 : M ^ (2 * p + 2) ≤ (if R < ‖u‖ then ‖u‖ ^ (2 * p + 2) else 0)
        + (if R < ‖u'‖ then ‖u'‖ ^ (2 * p + 2) else 0) := by
      rcases le_total ‖u'‖ ‖u‖ with hle | hle
      · have e : M = ‖u‖ := max_eq_left hle
        have hRu : R < ‖u‖ := e ▸ hM
        simp only [hRu, ↓reduceIte, e]
        linarith
      · have e : M = ‖u'‖ := max_eq_right hle
        have hRu : R < ‖u'‖ := e ▸ hM
        simp only [hRu, ↓reduceIte, e]
        linarith
    have h5 : 0 ≤ 2 * L ^ 2 * (2 + 2 * ‖m0‖ + 2 * R) ^ (2 * p) * (x ^ 2 + y ^ 2) := by positivity
    have h6 : 9 * L ^ 2 * (4 + 2 * ‖m0‖) ^ (2 * p) * M ^ (2 * p + 2)
        ≤ 9 * L ^ 2 * (4 + 2 * ‖m0‖) ^ (2 * p) * ((if R < ‖u‖ then ‖u‖ ^ (2 * p + 2) else 0)
          + (if R < ‖u'‖ then ‖u'‖ ^ (2 * p + 2) else 0)) := mul_le_mul_of_nonneg_left h4 (by positivity)
    linarith

lemma tailPow_nonneg (q : ℕ) (R : ℝ) {n : ℕ} (G : Fin n → Fin a → ℝ) : 0 ≤ tailPow q R G :=
  div_nonneg (sum_nonneg fun _ _ => by split_ifs <;> positivity) (Nat.cast_nonneg n)

/-- The mean squared row distance is at most the sum of the column mean squares. -/
lemma avg_normSq_le {n : ℕ} (g g' : Fin n → Fin a → ℝ) :
    (∑ i, ‖g i - g' i‖ ^ 2) / n ≤ ∑ s, Stab.ms (fun i => g i s - g' i s) := by
  rcases Nat.eq_zero_or_pos n with hn | hn
  · subst hn
    simpa using sum_nonneg fun s _ => Stab.ms_nonneg (n := 0) (fun i => g i s - g' i s)
  have hN : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have h1 : ∑ i, ‖g i - g' i‖ ^ 2 ≤ ∑ i, ∑ s, (g i s - g' i s) ^ 2 :=
    sum_le_sum fun i _ => Stab.norm_sq_le_sum_sq (g i - g' i)
  rw [sum_comm] at h1
  rw [div_le_iff₀ hN]
  refine h1.trans (le_of_eq ?_)
  simp only [Stab.ms, ← sum_div]
  rw [div_mul_cancel₀ _ hN.ne']

/-- The mean square of the difference, with q = 2p + 2. -/
lemma ms_diff_le {h : (Fin a → ℝ) → (Fin a → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hh : PseudoLipschitz (stacked h) L p)
    {R : ℝ} (hR : 1 ≤ R) {m m0 : Fin a → ℝ} (hm : ‖m - m0‖ ≤ 1) {n : ℕ} (G G' : Fin n → Fin a → ℝ) :
    Stab.ms (fun i => h m (G' i) - h m0 (G i))
      ≤ 2 * L ^ 2 * (2 + 2 * ‖m0‖ + 2 * R) ^ (2 * p)
          * (‖m - m0‖ ^ 2 + ∑ s, Stab.ms (fun i => G i s - G' i s))
        + 9 * L ^ 2 * (4 + 2 * ‖m0‖) ^ (2 * p)
          * (tailPow (2 * p + 2) (R ^ (2 * p + 2)) G + tailPow (2 * p + 2) (R ^ (2 * p + 2)) G') := by
  have hq : 2 * p + 2 ≠ 0 := by omega
  have hR0 : 0 ≤ R := by linarith
  set B1 := 2 * L ^ 2 * (2 + 2 * ‖m0‖ + 2 * R) ^ (2 * p) with hB1
  set B2 := 9 * L ^ 2 * (4 + 2 * ‖m0‖) ^ (2 * p) with hB2
  have hB1' : 0 ≤ B1 := by positivity
  have hB2' : 0 ≤ B2 := by positivity
  have hΔ := avg_normSq_le G G'
  have hΔ0 : 0 ≤ ∑ s, Stab.ms (fun i => G i s - G' i s) := sum_nonneg fun s _ => Stab.ms_nonneg _
  rcases Nat.eq_zero_or_pos n with hn | hn
  · subst hn
    have h0 : Stab.ms (fun i : Fin 0 => h m (G' i) - h m0 (G i)) = 0 := by simp [Stab.ms]
    rw [h0]
    exact add_nonneg (mul_nonneg hB1' (add_nonneg (sq_nonneg _) hΔ0))
      (mul_nonneg hB2' (add_nonneg (tailPow_nonneg _ _ _) (tailPow_nonneg _ _ _)))
  rw [StableDeg.tailPow_pow_eq hq hR0, StableDeg.tailPow_pow_eq hq hR0]
  have hN : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hpt := fun i => sq_diff_le hh hR hm (G i) (G' i)
  conv_lhs => unfold Stab.ms
  calc (∑ i, (h m (G' i) - h m0 (G i)) ^ 2) / n
      ≤ (∑ i, (B1 * (‖m - m0‖ ^ 2 + ‖G i - G' i‖ ^ 2) + B2 * ((if R < ‖G i‖ then ‖G i‖ ^ (2 * p + 2) else 0)
          + (if R < ‖G' i‖ then ‖G' i‖ ^ (2 * p + 2) else 0)))) / n :=
        div_le_div_of_nonneg_right (sum_le_sum fun i _ => hpt i) hN.le
    _ = B1 * (‖m - m0‖ ^ 2 + (∑ i, ‖G i - G' i‖ ^ 2) / n)
        + B2 * ((∑ i, if R < ‖G i‖ then ‖G i‖ ^ (2 * p + 2) else 0) / n
          + (∑ i, if R < ‖G' i‖ then ‖G' i‖ ^ (2 * p + 2) else 0) / n) := by
        simp only [sum_add_distrib, ← mul_sum, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
        field_simp
    _ ≤ _ := by
        have := mul_le_mul_of_nonneg_left hΔ hB1'
        nlinarith

lemma mul_div_lt {B ε : ℝ} (hB : 0 ≤ B) (hε : 0 < ε) : B * (2 * (ε / (4 * (B + 1)))) < ε / 2 := by
  have e : B * (2 * (ε / (4 * (B + 1)))) = ε / 2 * (B / (B + 1)) := by
    field_simp
    ring
  have hlt : B / (B + 1) < 1 := by
    rw [div_lt_one (by positivity)]
    linarith
  rw [e]
  exact mul_lt_of_lt_one_right (by positivity) hlt

variable {G G' : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin a → ℝ}

/-- **Joint stability.** For arrays with close columns and tight (2p+2)-th tails, and moments m → m0, a jointly
    pseudo-Lipschitz h(m; G'_i) − h(m0; G_i) → 0 in mean square in probability. -/
theorem msToZero_jointPL {h : (Fin a → ℝ) → (Fin a → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hh : PseudoLipschitz (stacked h) L p)
    {m : (n : ℕ) → (Idx M n → ℝ) → Fin a → ℝ} {m0 : Fin a → ℝ}
    (hd : ∀ s, Stab.MsToZero (fun n Ws i => G n Ws i s - G' n Ws i s))
    (hm : ∀ b, CvP (fun n => matsLaw M n) (fun n Ws => m n Ws b) (m0 b))
    (hG : StableDeg.WeakTailUI (2 * p + 2) G) (hG' : StableDeg.WeakTailUI (2 * p + 2) G') :
    Stab.MsToZero (fun n Ws i => h (m n Ws) (G' n Ws i) - h m0 (G n Ws i)) := by
  intro ε hε
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  have hδ2 : 0 < δ / 2 := ENNReal.half_pos hδ.ne'
  have hδ4 : 0 < δ / 2 / 2 := ENNReal.half_pos hδ2.ne'
  set B2 : ℝ := 9 * L ^ 2 * (4 + 2 * ‖m0‖) ^ (2 * p) with hB2
  have hB20 : 0 ≤ B2 := by positivity
  set η : ℝ := ε / (4 * (B2 + 1)) with hη
  have hη0 : 0 < η := by positivity
  obtain ⟨R1, hR1⟩ := hG η hη0 _ hδ4
  obtain ⟨R2, hR2⟩ := hG' η hη0 _ hδ4
  set R : ℝ := max 1 (max R1 R2) with hRdef
  have hR1' : 1 ≤ R := le_max_left _ _
  have hRq : R ≤ R ^ (2 * p + 2) := le_self_pow₀ hR1' (by omega)
  have hRG : R1 ≤ R ^ (2 * p + 2) := ((le_max_left _ _).trans (le_max_right _ _)).trans hRq
  have hRG' : R2 ≤ R ^ (2 * p + 2) := ((le_max_right _ _).trans (le_max_right _ _)).trans hRq
  set B1 : ℝ := 2 * L ^ 2 * (2 + 2 * ‖m0‖ + 2 * R) ^ (2 * p) with hB1
  have hB10 : 0 ≤ B1 := by positivity
  set τ : ℝ := min 1 (ε / (4 * (B1 + 1))) with hτ
  have hτ0 : 0 < τ := lt_min one_pos (by positivity)
  have hmv := GenX.cvp_comp_vec (c := fun v => ‖v - m0‖ ^ 2) hm (by fun_prop)
  simp only [sub_self, norm_zero] at hmv
  have hC := ENNReal.tendsto_nhds_zero.1 (hmv τ hτ0) _ hδ4
  have hD := ENNReal.tendsto_nhds_zero.1
    (Stab.sum_msToZero (V := fun s n Ws i => G n Ws i s - G' n Ws i s) hd τ hτ0) _ hδ4
  filter_upwards [hR1, hR2, hC, hD] with n h1 h2 h3 h4
  refine le_trans (measure_mono (t := (({Ws | η ≤ tailPow (2 * p + 2) R1 (G n Ws)}
      ∪ {Ws | η ≤ tailPow (2 * p + 2) R2 (G' n Ws)}) ∪ {Ws | τ ≤ |‖m n Ws - m0‖ ^ 2 - 0 ^ 2|})
      ∪ {Ws | τ ≤ ∑ s, Stab.ms (fun i => G n Ws i s - G' n Ws i s)}) ?_) ?_
  · intro Ws hw
    have hw' : ε ≤ Stab.ms (fun i => h (m n Ws) (G' n Ws i) - h m0 (G n Ws i)) := hw
    by_contra hcon
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hcon
    obtain ⟨⟨⟨hA, hB⟩, hC'⟩, hD'⟩ := hcon
    set x := ‖m n Ws - m0‖ with hx
    have hx2 : x ^ 2 < τ := by simpa [abs_of_nonneg (sq_nonneg x)] using hC'
    have hτ1 : τ ≤ 1 := min_le_left _ _
    have hx1 : x ≤ 1 := by nlinarith [norm_nonneg (m n Ws - m0)]
    have hle := ms_diff_le hh hR1' hx1 (G n Ws) (G' n Ws)
    have hτ2 : τ ≤ ε / (4 * (B1 + 1)) := min_le_right _ _
    have hAt : tailPow (2 * p + 2) (R ^ (2 * p + 2)) (G n Ws) < η :=
      lt_of_le_of_lt (StableDeg.tailPow_anti _ hRG _) hA
    have hBt : tailPow (2 * p + 2) (R ^ (2 * p + 2)) (G' n Ws) < η :=
      lt_of_le_of_lt (StableDeg.tailPow_anti _ hRG' _) hB
    have e1 : B1 * (x ^ 2 + ∑ s, Stab.ms (fun i => G n Ws i s - G' n Ws i s))
        ≤ B1 * (2 * (ε / (4 * (B1 + 1)))) :=
      mul_le_mul_of_nonneg_left (by linarith) hB10
    have e2 : B2 * (tailPow (2 * p + 2) (R ^ (2 * p + 2)) (G n Ws)
        + tailPow (2 * p + 2) (R ^ (2 * p + 2)) (G' n Ws)) ≤ B2 * (2 * η) :=
      mul_le_mul_of_nonneg_left (by linarith) hB20
    linarith [mul_div_lt hB10 hε, mul_div_lt hB20 hε]
  · refine (measure_union_le _ _).trans ?_
    refine (add_le_add ((measure_union_le _ _).trans (add_le_add ((measure_union_le _ _).trans
      (add_le_add h1 h2)) h3)) h4).trans ?_
    rw [add_assoc, add_assoc, ← add_assoc (δ / 2 / 2), ENNReal.add_halves, ENNReal.add_halves]

lemma avg_sq_le_ms {n : ℕ} (D : Fin n → ℝ) : ((∑ i, D i) / n) ^ 2 ≤ Stab.ms D := by
  have h := Stab.avg_mul_sq_le D (fun _ => 1)
  have h1 : Stab.ms (fun _ : Fin n => (1 : ℝ)) ≤ 1 := by
    simp only [Stab.ms, one_pow, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
    exact div_self_le_one _
  simp only [mul_one] at h
  exact h.trans (mul_le_of_le_one_right (Stab.ms_nonneg D) h1)

/-- The averages of the jointly pseudo-Lipschitz difference vanish in probability too. -/
theorem cvp_avg_jointPL {h : (Fin a → ℝ) → (Fin a → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hh : PseudoLipschitz (stacked h) L p)
    {m : (n : ℕ) → (Idx M n → ℝ) → Fin a → ℝ} {m0 : Fin a → ℝ}
    (hd : ∀ s, Stab.MsToZero (fun n Ws i => G n Ws i s - G' n Ws i s))
    (hm : ∀ b, CvP (fun n => matsLaw M n) (fun n Ws => m n Ws b) (m0 b))
    (hG : StableDeg.WeakTailUI (2 * p + 2) G) (hG' : StableDeg.WeakTailUI (2 * p + 2) G') :
    CvP (fun n => matsLaw M n)
      (fun n Ws => (∑ i, h (m n Ws) (G' n Ws i)) / n - (∑ i, h m0 (G n Ws i)) / n) 0 := by
  intro ε hε
  refine Stab.tendsto_measure_zero_of_subset'
    (A := fun n => {Ws | ε ^ 2 ≤ Stab.ms (fun i => h (m n Ws) (G' n Ws i) - h m0 (G n Ws i))})
    (fun n Ws hw => ?_) (msToZero_jointPL hh hd hm hG hG' (ε ^ 2) (by positivity))
  have hw' : ε ≤ |(∑ i, h (m n Ws) (G' n Ws i)) / n - (∑ i, h m0 (G n Ws i)) / n - 0| := hw
  show ε ^ 2 ≤ _
  rw [sub_zero, ← sub_div, ← sum_sub_distrib] at hw'
  calc ε ^ 2 ≤ |(∑ i, (h (m n Ws) (G' n Ws i) - h m0 (G n Ws i))) / n| ^ 2 := pow_le_pow_left₀ hε.le hw' 2
    _ = ((∑ i, (h (m n Ws) (G' n Ws i) - h m0 (G n Ws i))) / n) ^ 2 := sq_abs _
    _ ≤ _ := avg_sq_le_ms _

end TensorEngine.Programs.NoRank
