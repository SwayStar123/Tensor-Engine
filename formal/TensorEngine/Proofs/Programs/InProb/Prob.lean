/- Convergence in probability (`CvP`, the rate calculus `Rate.CvI` at `ProbRate`) of width-indexed random reals:
   its link with boundedness in probability (`Tight`, `Stab.BddInProb`) and with `Stab.MsToZero`, order, and limits
   along sequences of widths. -/
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Proofs.Programs.Stability.Basic

open MeasureTheory ProbabilityTheory Filter Finset Topology

noncomputable section

namespace TensorEngine.Programs

section CvP

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}

lemma CvP.bdd {Y : ∀ n, Ω n → ℝ} {c : ℝ} (h : CvP μ Y c) : Tight μ Y := Tight.of_tendsto c h

/-- |Y| ≤ |X| Z with X → 0 and Z bounded in probability: Y → 0. -/
lemma CvP.zero_of_le_mul {X Y Z : ∀ n, Ω n → ℝ} (hX : CvP μ X 0) (hZ : Tight μ Z)
    (h : ∀ n ω, |Y n ω| ≤ |X n ω| * Z n ω) : CvP μ Y 0 := by
  intro ε hε
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  obtain ⟨B, hB⟩ := hZ (δ / 2) (ENNReal.half_pos hδ.ne')
  have hB1 : 0 < |B| + 1 := by positivity
  filter_upwards [hB, ENNReal.tendsto_nhds_zero.1 (hX (ε / (|B| + 1)) (by positivity)) (δ / 2)
    (ENNReal.half_pos hδ.ne')] with n h1 h2
  refine (measure_mono (t := {ω | B < Z n ω} ∪ {ω | ε / (|B| + 1) ≤ |X n ω - 0|}) ?_).trans
    ((measure_union_le _ _).trans ((add_le_add h1 h2).trans (ENNReal.add_halves δ).le))
  intro ω hw
  have hw' : ε ≤ |Y n ω - 0| := hw
  rw [sub_zero] at hw'
  by_contra hc
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt, not_le, sub_zero] at hc
  obtain ⟨hZB, hXs⟩ := hc
  have hX0 := abs_nonneg (X n ω)
  have h3 : |X n ω| * Z n ω ≤ |X n ω| * |B| := mul_le_mul_of_nonneg_left (hZB.trans (le_abs_self B)) hX0
  have h4 : |X n ω| * (|B| + 1) < ε := by rwa [lt_div_iff₀ hB1] at hXs
  have h5 : |X n ω| * |B| ≤ |X n ω| * (|B| + 1) := by nlinarith
  linarith [h n ω]

/-- Variables that agree for n ≥ 1 have the same limit in probability. -/
lemma CvP.congr_pos {X X' : ∀ n, Ω n → ℝ} {c : ℝ} (h : ∀ n, 0 < n → ∀ ω, X n ω = X' n ω)
    (hX' : CvP μ X' c) : CvP μ X c :=
  hX'.congr_ev (eventually_atTop.2 ⟨1, fun n hn ω => (h n hn ω).symm⟩)

/-- Limits in probability preserve ≤. -/
lemma CvP.le [∀ n, IsProbabilityMeasure (μ n)] {X Y : ∀ n, Ω n → ℝ} {a b : ℝ} (hX : CvP μ X a)
    (hY : CvP μ Y b) (h : ∀ n ω, X n ω ≤ Y n ω) : a ≤ b := by
  by_contra hab
  have hε : 0 < (a - b) / 2 := by linarith
  refine CvP.false_of_cover (hX _ hε) (hY _ hε) fun n ω => ?_
  by_contra hc
  simp only [Set.mem_ofPred_eq, not_or, not_le] at hc
  linarith [abs_lt.1 hc.1, abs_lt.1 hc.2, h n ω]

end CvP

namespace InProb

open Stab

variable {M : ℕ} {P : (n : ℕ) → Measure (Idx M n → ℝ)}

/-- A width-indexed random real. -/
abbrev RV (M : ℕ) : Type := (n : ℕ) → (Idx M n → ℝ) → ℝ

lemma msToZero_iff {V : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ} :
    MsToZero V P ↔ CvP P (fun n Ws => ms (V n Ws)) 0 := by
  simp only [MsToZero, CvP, sub_zero, abs_of_nonneg (ms_nonneg _), gt_iff_lt]

/-- **A diagonal argument**: if Y k → c k in probability for every k, and Y (κ n) → c₀ in probability (at width n)
    along every κ → ∞, then c k → c₀. -/
lemma tendsto_of_diag {Y : ℕ → RV M} {c : ℕ → ℝ} {c₀ : ℝ} (hY : ∀ k, CvP (matsLaw M) (Y k) (c k))
    (hd : ∀ κ : ℕ → ℕ, Tendsto κ atTop atTop → CvP (matsLaw M) (fun n Ws => Y (κ n) n Ws) c₀) :
    Tendsto c atTop (𝓝 c₀) := by
  rw [Metric.tendsto_atTop]
  intro ε hε
  have hε3 : 0 < ε / 3 := by positivity
  have hhalf : (0 : ENNReal) < 1 / 2 := by simp
  obtain ⟨N, hN, hNY⟩ := extraction_forall_of_eventually fun k =>
    (hY k (ε / 3) hε3).eventually (gt_mem_nhds hhalf)
  let κ : ℕ → ℕ := fun n => Nat.findGreatest (fun k => N k ≤ n) n
  have hκN : ∀ k, κ (N k) = k := fun k => le_antisymm
    (hN.le_iff_le.1 (Nat.findGreatest_spec (P := fun j => N j ≤ N k) (hN.id_le k) le_rfl))
    (Nat.le_findGreatest (hN.id_le k) le_rfl)
  have hκ : Tendsto κ atTop atTop := tendsto_atTop_atTop.2 fun K =>
    ⟨N K, fun n hn => Nat.le_findGreatest ((hN.id_le K).trans hn) hn⟩
  obtain ⟨K, hK⟩ := eventually_atTop.1
    (((hd κ hκ (ε / 3) hε3).comp hN.tendsto_atTop).eventually (gt_mem_nhds hhalf))
  refine ⟨K, fun k hk => ?_⟩
  have h1 := hNY k
  have h2 := hK k hk
  simp only [Function.comp_apply, hκN] at h2
  obtain ⟨Ws, hW⟩ : ∃ Ws, Ws ∉ {Ws | ε / 3 ≤ |Y k (N k) Ws - c k|} ∪ {Ws | ε / 3 ≤ |Y k (N k) Ws - c₀|} := by
    by_contra hcon
    push Not at hcon
    have hU := (measure_union_le (μ := matsLaw M (N k)) _ _).trans_lt (ENNReal.add_lt_add h1 h2)
    rw [Set.eq_univ_of_forall hcon, measure_univ, ENNReal.add_halves] at hU
    exact lt_irrefl _ hU
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hW
  rw [Real.dist_eq]
  calc |c k - c₀| ≤ |c k - Y k (N k) Ws| + |Y k (N k) Ws - c₀| := abs_sub_le _ _ _
    _ < ε / 3 + ε / 3 := by
      rw [abs_sub_comm]
      exact add_lt_add hW.1 hW.2
    _ < ε := by linarith

/-- **Continuity from sequences**: c is continuous at x₀ when the executed quantities X x converge in probability to
    c x' along every sequence x n → x' (at width n). -/
lemma continuousAt_of_seq {X : ℝ → RV M} {c : ℝ → ℝ} {x₀ : ℝ}
    (h : ∀ (x : ℕ → ℝ) (x' : ℝ), Tendsto x atTop (𝓝 x') →
      CvP (matsLaw M) (fun n Ws => X (x n) n Ws) (c x')) :
    ContinuousAt c x₀ :=
  tendsto_nhds_iff_seq_tendsto.2 fun x hx => tendsto_of_diag (Y := fun k => X (x k))
    (fun k => h (fun _ => x k) (x k) tendsto_const_nhds) fun κ hκ => h (x ∘ κ) x₀ (hx.comp hκ)

end TensorEngine.Programs.InProb
