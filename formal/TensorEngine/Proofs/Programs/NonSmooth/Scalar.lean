/- Scalar operations on locally regular rows. -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.Programs.NonSmooth.Osc

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

lemma norm_fin1 (u : Fin 1 → ℝ) : ‖u‖ = |u 0| := by
  rw [Pi.norm_def]
  simp

lemma pl1_fin {F : ℝ → ℝ} {L : ℝ} {p : ℕ} :
    (∀ a b, |F a - F b| ≤ L * (1 + |a| + |b|) ^ p * |a - b|) ↔
      Limits.PseudoLipschitz (fun u : Fin 1 → ℝ => F (u 0)) L p := by
  refine ⟨fun h u u' => ?_, fun h a b => ?_⟩
  · simpa [norm_fin1] using h (u 0) (u' 0)
  · simpa [norm_fin1] using h (fun _ => a) (fun _ => b)

lemma reg_scalar {k : ℕ} (c : ℝ) : LocReg (K := k) (fun θ _ => θ) c :=
  LocReg.param fun _ _ => le_of_eq (Real.norm_eq_abs _).symm

namespace LocReg

variable {Θ : Type*} [SeminormedAddCommGroup Θ] {K : ℕ} {θ₀ : Θ} {F : Θ → (Fin K → ℝ) → ℝ}

lemma coord {r : ℕ} {a : Fin r → ℝ} (i : Fin r) : LocReg (K := K) (fun θ _ => θ i) a :=
  LocReg.param fun θ θ' => norm_le_pi_norm (θ - θ') i

lemma of_row {a : (Fin K → ℝ) → ℝ} (ha : Measurable a) {C : ℝ} (hC : 0 ≤ C) (q : ℕ)
    (hb : ∀ r, |a r| ≤ C * (1 + ‖r‖) ^ q) : LocReg (fun (_ : Θ) r => a r) θ₀ :=
  ⟨ha, C, q, fun _ _ => 0, hC, fun _ r _ => hb r, fun _ => measurable_const,
    fun _ r => by rw [abs_zero]; positivity, fun _ _ _ _ => by simp, ae_of_all _ fun _ => tendsto_const_nhds⟩

lemma const_mul (hF : LocReg F θ₀) (c : ℝ) : LocReg (fun θ r => c * F θ r) θ₀ :=
  (LocReg.const c).mul hF

lemma sq (hF : LocReg F θ₀) : LocReg (fun θ r => F θ r ^ 2) θ₀ :=
  (hF.mul hF).congr fun _ _ => (pow_two _).symm

lemma comp (hF : LocReg F θ₀) {φ : ℝ → ℝ} {L : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ L * |x - y|) :
    LocReg (fun θ r => φ (F θ r)) θ₀ := by
  have hp : Limits.PseudoLipschitz (fun x : Fin 1 → ℝ => φ (x 0)) L 0 :=
    pl1_fin.1 fun x y => by simpa using hφ x y
  exact LocReg.comp_pl hp (F := fun _ => F) fun _ => hF

lemma comp_lipschitz (hF : LocReg F θ₀) {φ : ℝ → ℝ} {L : NNReal} (hφ : LipschitzWith L φ) :
    LocReg (fun θ r => φ (F θ r)) θ₀ :=
  hF.comp (L := L) fun x y => by simpa [Real.dist_eq] using hφ.dist_le_mul x y

/-- A bounded map Lipschitz on each open half-line needs no continuity at zero. -/
lemma jump (hF : LocReg F θ₀) {ψ : ℝ → ℝ} {M L : ℝ} (hm : Measurable ψ)
    (hM : ∀ x, |ψ x| ≤ M) (hL : 0 ≤ L)
    (hp : ∀ x y, 0 < x → 0 < y → |ψ x - ψ y| ≤ L * |x - y|)
    (hn : ∀ x y, x < 0 → y < 0 → |ψ x - ψ y| ≤ L * |x - y|)
    (h0 : stdPi K {r | F θ₀ r = 0} = 0) : LocReg (fun θ r => ψ (F θ r)) θ₀ := by
  refine LocReg.comp_cont (g := fun x : Fin 1 → ℝ => ψ (x 0)) (hm.comp (measurable_pi_apply _))
    (Cg := M) (q := 0) (fun x => by simpa using hM (x 0)) (F := fun _ => F) (fun _ => hF) ?_
  have hne : ∀ᵐ r ∂stdPi K, F θ₀ r ≠ 0 := ae_iff.2 (by simpa using h0)
  filter_upwards [hne] with r hr
  suffices ContinuousAt ψ (F θ₀ r) from this.comp (f := fun x : Fin 1 → ℝ => x 0) (continuous_apply 0).continuousAt
  have aux (s : Set ℝ) (hs : s ∈ 𝓝 (F θ₀ r))
      (h : ∀ x y, x ∈ s → y ∈ s → |ψ x - ψ y| ≤ L * |x - y|) : ContinuousAt ψ (F θ₀ r) := by
    have hl : LipschitzOnWith ⟨L, hL⟩ ψ s := LipschitzOnWith.of_dist_le_mul fun x hx y hy => by
      rw [Real.dist_eq, Real.dist_eq]
      exact h x y hx hy
    exact hl.continuousOn.continuousAt hs
  rcases hr.lt_or_gt with h | h
  · exact aux _ (gt_mem_nhds h) hn
  · exact aux _ (lt_mem_nhds h) hp

lemma sqrt (hF : LocReg F θ₀) : LocReg (fun θ r => Real.sqrt (F θ r)) θ₀ := by
  refine LocReg.comp_cont (g := fun x : Fin 1 → ℝ => Real.sqrt (x 0)) (by fun_prop)
    (Cg := 1) (q := 1) ?_ (F := fun _ => F) (fun _ => hF)
    (ae_of_all _ fun _ => (Real.continuous_sqrt.comp (continuous_apply 0)).continuousAt)
  intro x
  rw [abs_of_nonneg (Real.sqrt_nonneg _), pow_one, one_mul]
  have hx := (le_abs_self (x 0)).trans (norm_le_pi_norm x 0)
  exact Real.sqrt_le_iff.mpr ⟨by positivity, by nlinarith [norm_nonneg x]⟩

lemma div_const (hF : LocReg F θ₀) (c : ℝ) : LocReg (fun θ r => F θ r / c) θ₀ :=
  (hF.mul (LocReg.const c⁻¹)).congr fun _ _ => (div_eq_mul_inv _ _).symm

/-- On nonnegative denominators the regularized reciprocal is bounded by 1/ε. -/
lemma ratio {N : Θ → (Fin K → ℝ) → ℝ} (hF : LocReg F θ₀) (hN : LocReg N θ₀)
    (hn : ∀ θ r, 0 ≤ N θ r) {ε : ℝ} (hε : 0 < ε) :
    LocReg (fun θ r => F θ r / (N θ r + ε)) θ₀ := by
  let g := fun x : Fin 1 → ℝ => (|x 0| + ε)⁻¹
  have hc : Continuous g := (continuous_apply 0).abs.add continuous_const |>.inv₀ fun x =>
    (add_pos_of_nonneg_of_pos (abs_nonneg _) hε).ne'
  have hb : ∀ x, |g x| ≤ ε⁻¹ * (1 + ‖x‖) ^ 0 := by
    intro x
    simp only [g, pow_zero, mul_one, abs_inv, abs_of_pos (show 0 < |x 0| + ε by positivity)]
    exact inv_anti₀ hε (le_add_of_nonneg_left (abs_nonneg _))
  have hi := LocReg.comp_cont hc.measurable hb (F := fun _ => N) (fun _ => hN)
    (ae_of_all _ fun _ => hc.continuousAt)
  exact (hF.mul hi).congr fun θ r => by simp only [g, abs_of_nonneg (hn θ r), div_eq_mul_inv]

end LocReg

end TensorEngine.Programs.GenX.NonSmooth
