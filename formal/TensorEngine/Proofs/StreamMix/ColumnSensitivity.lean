/- Unbuilt: written without a local Lean build; the merge train's Lean build checks it.

   S5b of `docs/research/spectral_view.md` (open target `sinkhorn_column_sum_sensitivity`): for the executed
   ε > 0 Sinkhorn with bounded logits and 4 exp(8H) ε ≤ 1, the column sums after K + 1 iterations are
   ε C ρ^K-Lipschitz in the logits, C and ρ independent of K and ε.

   Proved here, from the single named hypothesis `PrefinalColumnDecay` (steps 1-7 of the paper proof: the pair
   recursion, the round contraction, the single-trajectory decay, the a priori bound, the increment recursion and
   the level lemma; local in the logit distance): the final column map s ↦ s / (s + ε) (Lipschitz with constant
   ε / m² by the floor `sinkhorn_prefinal_floor`), the case K = 0 (`ratio_softmax`, `ratio_column_sums`), and the
   passage from distances ≤ v₀ to all distances by subdividing the segment inside the box. Not registered as a
   claim; no generated file refers to it. The supremum of the target is replaced by an explicit bound `v`. -/
import TensorEngine.Proofs.StreamMix

namespace TensorEngine

open Ops

/-- A bound for pairs at distance at most `v₀` upgrades to all distances by subdividing the segment, which stays in
    the box. -/
theorem lipschitz_of_local {n : ℕ} (H L v₀ : ℝ) (hL : 0 ≤ L) (hv₀ : 0 < v₀)
    (f : (Fin n → Fin n → ℝ) → ℝ)
    (hloc : ∀ Z Z' : Fin n → Fin n → ℝ, (∀ i j, |Z i j| ≤ H) → (∀ i j, |Z' i j| ≤ H) →
      ∀ w : ℝ, 0 ≤ w → w ≤ v₀ → (∀ i j, |Z' i j - Z i j| ≤ w) → |f Z' - f Z| ≤ L * w)
    (Z Z' : Fin n → Fin n → ℝ) (hZ : ∀ i j, |Z i j| ≤ H) (hZ' : ∀ i j, |Z' i j| ≤ H)
    (v : ℝ) (hv : 0 ≤ v) (hZZ : ∀ i j, |Z' i j - Z i j| ≤ v) : |f Z' - f Z| ≤ L * v := by
  obtain ⟨N₀, hN₀⟩ := exists_nat_ge (v / v₀)
  have hM : (0 : ℝ) < (N₀ : ℝ) + 1 := by positivity
  have hvM : v ≤ ((N₀ : ℝ) + 1) * v₀ := by
    have h1 : v / v₀ ≤ (N₀ : ℝ) + 1 := hN₀.trans (by linarith)
    exact (div_le_iff₀ hv₀).1 h1
  have hstep : v / ((N₀ : ℝ) + 1) ≤ v₀ := by
    rw [div_le_iff₀ hM]
    linarith
  let Zk : ℕ → Fin n → Fin n → ℝ :=
    fun k i j => Z i j + ((k : ℝ) / ((N₀ : ℝ) + 1)) * (Z' i j - Z i j)
  have hbox : ∀ k : ℕ, k ≤ N₀ + 1 → ∀ i j, |Zk k i j| ≤ H := by
    intro k hk i j
    have hτ0 : 0 ≤ (k : ℝ) / ((N₀ : ℝ) + 1) := by positivity
    have hτ1 : (k : ℝ) / ((N₀ : ℝ) + 1) ≤ 1 := by
      rw [div_le_one hM]
      exact_mod_cast hk
    have hform : Zk k i j = (1 - (k : ℝ) / ((N₀ : ℝ) + 1)) * Z i j
        + ((k : ℝ) / ((N₀ : ℝ) + 1)) * Z' i j := by
      simp only [Zk]
      ring
    rw [hform]
    calc |(1 - (k : ℝ) / ((N₀ : ℝ) + 1)) * Z i j + ((k : ℝ) / ((N₀ : ℝ) + 1)) * Z' i j|
        ≤ |(1 - (k : ℝ) / ((N₀ : ℝ) + 1)) * Z i j| + |((k : ℝ) / ((N₀ : ℝ) + 1)) * Z' i j| :=
          abs_add_le _ _
      _ = (1 - (k : ℝ) / ((N₀ : ℝ) + 1)) * |Z i j| + ((k : ℝ) / ((N₀ : ℝ) + 1)) * |Z' i j| := by
          rw [abs_mul, abs_mul, abs_of_nonneg (by linarith : (0 : ℝ) ≤ 1 - (k : ℝ) / ((N₀ : ℝ) + 1)),
            abs_of_nonneg hτ0]
      _ ≤ (1 - (k : ℝ) / ((N₀ : ℝ) + 1)) * H + ((k : ℝ) / ((N₀ : ℝ) + 1)) * H :=
          add_le_add (mul_le_mul_of_nonneg_left (hZ i j) (by linarith))
            (mul_le_mul_of_nonneg_left (hZ' i j) hτ0)
      _ = H := by ring
  have hinc : ∀ (k : ℕ) (i j : Fin n), |Zk (k + 1) i j - Zk k i j| ≤ v / ((N₀ : ℝ) + 1) := by
    intro k i j
    have hform : Zk (k + 1) i j - Zk k i j = (1 / ((N₀ : ℝ) + 1)) * (Z' i j - Z i j) := by
      simp only [Zk]
      push_cast
      ring
    rw [hform, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < 1 / ((N₀ : ℝ) + 1))]
    calc 1 / ((N₀ : ℝ) + 1) * |Z' i j - Z i j| ≤ 1 / ((N₀ : ℝ) + 1) * v :=
          mul_le_mul_of_nonneg_left (hZZ i j) (by positivity)
      _ = v / ((N₀ : ℝ) + 1) := by ring
  have hterm : ∀ k ∈ Finset.range (N₀ + 1), |f (Zk (k + 1)) - f (Zk k)| ≤ L * (v / ((N₀ : ℝ) + 1)) := by
    intro k hk
    have hk' : k < N₀ + 1 := Finset.mem_range.1 hk
    exact hloc (Zk k) (Zk (k + 1)) (hbox k (by omega)) (hbox (k + 1) (by omega))
      (v / ((N₀ : ℝ) + 1)) (by positivity) hstep (hinc k)
  have htel : ∑ k ∈ Finset.range (N₀ + 1), (f (Zk (k + 1)) - f (Zk k)) = f (Zk (N₀ + 1)) - f (Zk 0) :=
    Finset.sum_range_sub (fun k => f (Zk k)) (N₀ + 1)
  have h0 : Zk 0 = Z := by
    funext i j
    simp [Zk]
  have h1 : Zk (N₀ + 1) = Z' := by
    funext i j
    have hdiv : ((N₀ + 1 : ℕ) : ℝ) / ((N₀ : ℝ) + 1) = 1 := by
      push_cast
      exact div_self hM.ne'
    simp only [Zk, hdiv]
    ring
  rw [h0, h1] at htel
  calc |f Z' - f Z| = |∑ k ∈ Finset.range (N₀ + 1), (f (Zk (k + 1)) - f (Zk k))| := by rw [htel]
    _ ≤ ∑ k ∈ Finset.range (N₀ + 1), |f (Zk (k + 1)) - f (Zk k)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _k ∈ Finset.range (N₀ + 1), L * (v / ((N₀ : ℝ) + 1)) := Finset.sum_le_sum hterm
    _ = L * v := by
        rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
        push_cast
        field_simp

/-- The final column step `s ↦ s / (s + ε)` is `ε / m²`-Lipschitz on `s ≥ m`. -/
lemma frac_sub_le {ε m a b : ℝ} (hε : 0 ≤ ε) (hm : 0 < m) (ha : m ≤ a) (hb : m ≤ b) :
    |a / (a + ε) - b / (b + ε)| ≤ (ε / m ^ 2) * |a - b| := by
  have hpos : 0 < a + ε := by linarith
  have hpos' : 0 < b + ε := by linarith
  have hden : m ^ 2 ≤ (a + ε) * (b + ε) := by
    have h := mul_le_mul (show m ≤ a + ε by linarith) (show m ≤ b + ε by linarith) hm.le hpos.le
    nlinarith [h]
  rw [show a / (a + ε) - b / (b + ε) = ε * (a - b) / ((a + ε) * (b + ε)) by field_simp <;> ring]
  rw [abs_div, abs_mul, abs_of_nonneg hε, abs_of_pos (mul_pos hpos hpos'), div_mul_eq_mul_div]
  exact div_le_div_of_nonneg_left (mul_nonneg hε (abs_nonneg _)) (sq_pos_of_pos hm) hden

/-- The same with a relative bound `|a - b| ≤ δ a` on the sums, which needs no upper bound on `a`. -/
lemma frac_sub_le_rel {ε m a b δ : ℝ} (hε : 0 ≤ ε) (hm : 0 < m) (ha : m ≤ a) (hb : m ≤ b)
    (hδ : |a - b| ≤ δ * a) : |a / (a + ε) - b / (b + ε)| ≤ ε * δ / m := by
  have hpos : 0 < a + ε := by linarith
  have hpos' : 0 < b + ε := by linarith
  have hδ0 : 0 ≤ δ := by
    by_contra h
    push_neg at h
    have hneg : δ * a < 0 := mul_neg_of_neg_of_pos h (by linarith)
    linarith [abs_nonneg (a - b)]
  rw [show a / (a + ε) - b / (b + ε) = ε * (a - b) / ((a + ε) * (b + ε)) by field_simp <;> ring]
  rw [abs_div, abs_mul, abs_of_nonneg hε, abs_of_pos (mul_pos hpos hpos')]
  rw [div_le_div_iff₀ (mul_pos hpos hpos') hm]
  have hbase : a * m ≤ (a + ε) * (b + ε) :=
    mul_le_mul (show a ≤ a + ε by linarith) (show m ≤ b + ε by linarith) hm.le hpos.le
  have h1 : |a - b| * m ≤ δ * ((a + ε) * (b + ε)) := by
    have e1 : |a - b| * m ≤ (δ * a) * m := mul_le_mul_of_nonneg_right hδ hm.le
    have e2 : (δ * a) * m ≤ δ * ((a + ε) * (b + ε)) := by
      calc (δ * a) * m = δ * (a * m) := by ring
        _ ≤ δ * ((a + ε) * (b + ε)) := mul_le_mul_of_nonneg_left hbase hδ0
    exact e1.trans e2
  calc ε * |a - b| * m = ε * (|a - b| * m) := by ring
    _ ≤ ε * (δ * ((a + ε) * (b + ε))) := mul_le_mul_of_nonneg_left h1 hε
    _ = ε * δ * ((a + ε) * (b + ε)) := by ring

lemma sinkhornSoftmax_nonneg' {n : ℕ} (ε : ℝ) (hε : 0 ≤ ε) (Z : Fin n → Fin n → ℝ) (i j : Fin n) :
    0 ≤ sinkhornSoftmax ε Z i j := by
  simp only [sinkhornSoftmax, softmaxRow, sumFin_eq_sum]
  exact add_nonneg (div_nonneg (Real.exp_pos _).le
    (Finset.sum_nonneg fun k _ => (Real.exp_pos _).le)) hε

/-- The named hypothesis: the column sums `Σ_i Y_ij` of the row-normalised state before the final column step, after
    `r` complete rounds, change by at most `C ρ^r v` when the logits move by at most `v ≤ v₀` (steps 1-7 of S5b in
    `docs/research/spectral_view.md`; the contraction argument, not formalised here). -/
def PrefinalColumnDecay (n : ℕ) (H ε : ℝ) : Prop :=
  ∃ v₀ C ρ : ℝ, 0 < v₀ ∧ 0 ≤ C ∧ 0 ≤ ρ ∧ ρ < 1 ∧
    ∀ (r : ℕ) (Z Z' : Fin n → Fin n → ℝ), (∀ i j, |Z i j| ≤ H) → (∀ i j, |Z' i j| ≤ H) →
      ∀ v : ℝ, 0 ≤ v → v ≤ v₀ → (∀ i j, |Z' i j - Z i j| ≤ v) → ∀ j,
        |∑ i, sinkhornRows ε (sinkhornRounds ε r (sinkhornCols ε (sinkhornSoftmax ε Z'))) i j
          - ∑ i, sinkhornRows ε (sinkhornRounds ε r (sinkhornCols ε (sinkhornSoftmax ε Z))) i j|
        ≤ C * ρ ^ r * v

theorem sinkhorn_column_sum_sensitivity {n : ℕ} (hn : 1 ≤ n) (H ε : ℝ) (hε : 0 < ε)
    (hεH : 4 * Real.exp (8 * H) * ε ≤ 1) (hdecay : PrefinalColumnDecay n H ε) :
    ∃ C ρ : ℝ, 0 ≤ C ∧ ρ < 1 ∧
      ∀ (K : ℕ) (Z Z' : Fin n → Fin n → ℝ), (∀ i j, |Z i j| ≤ H) → (∀ i j, |Z' i j| ≤ H) →
        ∀ v : ℝ, 0 ≤ v → (∀ i j, |Z' i j - Z i j| ≤ v) → ∀ k,
          |∑ i, Ops.sinkhorn (K + 1) ε Z' i k - ∑ i, Ops.sinkhorn (K + 1) ε Z i k|
            ≤ ε * C * ρ ^ K * v := by
  obtain ⟨v₀, C₁, ρ₁, hv₀, hC₁, hρ₁, hρ₁1, hloc⟩ := hdecay
  have hm : 0 < 1 / (4 * Real.exp (8 * H)) := by positivity
  have hm₂ : 0 < 1 / Real.exp (2 * H) := by positivity
  obtain ⟨ρ, hρdef⟩ : ∃ ρ : ℝ, ρ = (ρ₁ + 1) / 2 := ⟨_, rfl⟩
  have hρpos : 0 < ρ := by rw [hρdef]; linarith
  have hρ1 : ρ < 1 := by rw [hρdef]; linarith
  have hρρ : ρ₁ ≤ ρ := by rw [hρdef]; linarith
  have hρne : ρ ≠ 0 := hρpos.ne'
  obtain ⟨C₂, hC₂⟩ : ∃ C₂ : ℝ, C₂ = C₁ / ((1 / (4 * Real.exp (8 * H))) ^ 2 * ρ) := ⟨_, rfl⟩
  obtain ⟨C₀, hC₀⟩ : ∃ C₀ : ℝ, C₀ = 4 / (1 / Real.exp (2 * H)) := ⟨_, rfl⟩
  have hC₂0 : 0 ≤ C₂ := by rw [hC₂]; exact div_nonneg hC₁ (by positivity)
  obtain ⟨C, hCdef⟩ : ∃ C : ℝ, C = max C₂ C₀ := ⟨_, rfl⟩
  have hC₂C : C₂ ≤ C := by rw [hCdef]; exact le_max_left _ _
  have hC₀C : C₀ ≤ C := by rw [hCdef]; exact le_max_right _ _
  have hC0 : 0 ≤ C := hC₂0.trans hC₂C
  refine ⟨C, ρ, hC0, hρ1, ?_⟩
  intro K Z Z' hZ hZ' v hv hZZ k
  have hvmin : 0 < min v₀ (1 / 2) := lt_min hv₀ (by norm_num)
  have key : ∀ Z Z' : Fin n → Fin n → ℝ, (∀ i j, |Z i j| ≤ H) → (∀ i j, |Z' i j| ≤ H) →
      ∀ w : ℝ, 0 ≤ w → w ≤ min v₀ (1 / 2) → (∀ i j, |Z' i j - Z i j| ≤ w) →
        |∑ i, Ops.sinkhorn (K + 1) ε Z' i k - ∑ i, Ops.sinkhorn (K + 1) ε Z i k|
          ≤ ε * C * ρ ^ K * w := by
    intro Z Z' hZ hZ' w hw0 hw hdiff
    have hwv : w ≤ v₀ := hw.trans (min_le_left _ _)
    have hwh : w ≤ 1 / 2 := hw.trans (min_le_right _ _)
    cases K with
    | zero =>
        have e0 : ∀ Y : Fin n → Fin n → ℝ, ∑ i, Ops.sinkhorn (0 + 1) ε Y i k
            = (∑ i, sinkhornSoftmax ε Y i k) / ((∑ i, sinkhornSoftmax ε Y i k) + ε) := by
          intro Y
          have hY : Ops.sinkhorn (0 + 1) ε Y = sinkhornCols ε (sinkhornSoftmax ε Y) := by
            simp [Ops.sinkhorn, sinkhornRounds]
          rw [hY]
          simp only [sinkhornCols_apply, ← Finset.sum_div]
        rw [e0 Z', e0 Z, abs_sub_comm]
        have hratio := ratio_softmax w ε Z Z' hε.le (fun i j => by rw [abs_sub_comm]; exact hdiff i j)
        have hsum := ratio_column_sums (2 * w) (sinkhornSoftmax ε Z) (sinkhornSoftmax ε Z') (by linarith)
          (fun i j => sinkhornSoftmax_nonneg' ε hε.le Z i j)
          (fun i j => by simpa only [neg_mul] using hratio i j) k
        have h2 : |2 * w| ≤ 1 := by
          rw [abs_of_nonneg (by linarith : (0 : ℝ) ≤ 2 * w)]
          linarith
        have hexp : Real.exp (2 * w) - 1 ≤ 4 * w := by
          have := Real.abs_exp_sub_one_le h2
          rw [abs_of_nonneg (by linarith : (0 : ℝ) ≤ 2 * w)] at this
          linarith [le_abs_self (Real.exp (2 * w) - 1)]
        have hfl := sinkhornSoftmax_col_floor ε H Z hε.le hZ k
        have hfl' := sinkhornSoftmax_col_floor ε H Z' hε.le hZ' k
        have hfrac := frac_sub_le_rel hε.le hm₂ hfl hfl' hsum
        refine hfrac.trans ?_
        calc ε * (Real.exp (2 * w) - 1) / (1 / Real.exp (2 * H))
            ≤ ε * (4 * w) / (1 / Real.exp (2 * H)) := by gcongr
          _ = ε * C₀ * ρ ^ 0 * w := by rw [hC₀, pow_zero]; ring
          _ ≤ ε * C * ρ ^ 0 * w := by gcongr
    | succ r =>
        have hS : ∀ Y : Fin n → Fin n → ℝ, ∑ i, Ops.sinkhorn (r + 1 + 1) ε Y i k
            = (∑ i, sinkhornRows ε (sinkhornRounds ε r (sinkhornCols ε (sinkhornSoftmax ε Y))) i k)
              / ((∑ i, sinkhornRows ε (sinkhornRounds ε r (sinkhornCols ε (sinkhornSoftmax ε Y))) i k) + ε) := by
          intro Y
          have hY : Ops.sinkhorn (r + 1 + 1) ε Y = sinkhornCols ε (sinkhornRows ε
              (sinkhornRounds ε r (sinkhornCols ε (sinkhornSoftmax ε Y)))) := by
            simp only [Ops.sinkhorn, Nat.add_sub_cancel]
            exact sinkhornRounds_succ_last ε r _
          rw [hY]
          simp only [sinkhornCols_apply, ← Finset.sum_div]
        rw [hS Z', hS Z, abs_sub_comm]
        have hfl := sinkhorn_prefinal_floor r ε H Z hn hZ hε.le hεH k
        have hfl' := sinkhorn_prefinal_floor r ε H Z' hn hZ' hε.le hεH k
        have hd := hloc r Z Z' hZ hZ' w hw0 hwv hdiff k
        rw [abs_sub_comm] at hd
        have hlip := frac_sub_le hε.le hm hfl hfl'
        refine hlip.trans ((mul_le_mul_of_nonneg_left hd (by positivity)).trans ?_)
        calc ε / (1 / (4 * Real.exp (8 * H))) ^ 2 * (C₁ * ρ₁ ^ r * w)
            ≤ ε / (1 / (4 * Real.exp (8 * H))) ^ 2 * (C₁ * ρ ^ r * w) := by gcongr
          _ = ε * C₂ * ρ ^ (r + 1) * w := by rw [hC₂, pow_succ]; field_simp <;> ring
          _ ≤ ε * C * ρ ^ (r + 1) * w := by gcongr
  have hL : 0 ≤ ε * C * ρ ^ K := mul_nonneg (mul_nonneg hε.le hC0) (pow_nonneg hρpos.le K)
  exact lipschitz_of_local (n := n) H (ε * C * ρ ^ K) (min v₀ (1 / 2)) hL hvmin
    (fun Y => ∑ i, Ops.sinkhorn (K + 1) ε Y i k)
    (fun Y Y' hY hY' w hw0 hw hd => key Y Y' hY hY' w hw0 hw hd) Z Z' hZ hZ' v hv hZZ

end TensorEngine
