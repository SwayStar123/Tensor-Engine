/- Functions pseudo-Lipschitz in (parameter, row), uniformly for parameters in the unit ball around θ₀
   (`LocPL`) and their calculus: the analytic engine of part (II) for programs with transposes, where a coordinate of
   the resampled program is a NONLINEAR function of the row and of random scalar parameters. The law of large
   numbers with a parameter (`lln_param`) is in `Rate/Param.lean`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Limits.PseudoLipschitz

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)

variable {Θ : Type*} [SeminormedAddCommGroup Θ]

/-- F(θ, e) is pseudo-Lipschitz in (θ, e), uniformly for θ in the unit ball around θ₀. -/
def LocPL {K : ℕ} (F : Θ → (Fin K → ℝ) → ℝ) (θ₀ : Θ) : Prop :=
  ∃ (L : ℝ) (p : ℕ), ∀ θ θ' e e', ‖θ - θ₀‖ ≤ 1 → ‖θ' - θ₀‖ ≤ 1 →
    |F θ e - F θ' e'| ≤ L * (1 + ‖e‖ + ‖e'‖) ^ p * (‖θ - θ'‖ + ‖e - e'‖)

lemma LocPL.congr {Θ : Type*} [SeminormedAddCommGroup Θ] {K : ℕ} {F G : Θ → (Fin K → ℝ) → ℝ} {θ₀ : Θ}
    (h : ∀ θ e, F θ e = G θ e) (hF : LocPL F θ₀) : LocPL G θ₀ := by
  have : F = G := funext fun θ => funext fun e => h θ e
  rwa [← this]

lemma norm_init_le {k : ℕ} {β : Type*} [SeminormedAddCommGroup β] (x : Fin (k + 1) → β) :
    ‖(Fin.init x : Fin k → β)‖ ≤ ‖x‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg x)).2 fun i => norm_le_pi_norm x _

lemma norm_init_sub_le {k : ℕ} {β : Type*} [SeminormedAddCommGroup β] (x y : Fin (k + 1) → β) :
    ‖(Fin.init x : Fin k → β) - Fin.init y‖ ≤ ‖x - y‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => norm_le_pi_norm (x - y) _

section Calculus

variable {K : ℕ} {θ₀ : Θ}

/-- A pseudo-Lipschitz function of the row at fixed parameter θ₀ (hence continuous). -/
lemma LocPL.pl_at {F : Θ → (Fin K → ℝ) → ℝ} (hF : LocPL F θ₀) : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (F θ₀) L p := by
  obtain ⟨L, p, h⟩ := hF
  refine ⟨L, p, fun e e' => ?_⟩
  have := h θ₀ θ₀ e e' (by simp) (by simp)
  simpa using this

lemma LocPL.continuous_at₀ {F : Θ → (Fin K → ℝ) → ℝ} (hF : LocPL F θ₀) : Continuous (F θ₀) := by
  obtain ⟨L, p, h⟩ := hF.pl_at
  exact h.continuous

lemma one_le_s (e e' : Fin K → ℝ) : 1 ≤ 1 + ‖e‖ + ‖e'‖ := by
  have := norm_nonneg e
  have := norm_nonneg e'
  linarith

lemma LocPL.abs {F : Θ → (Fin K → ℝ) → ℝ} (hF : LocPL F θ₀) :
    ∃ (L : ℝ) (p : ℕ), 0 ≤ L ∧ ∀ θ θ' e e', ‖θ - θ₀‖ ≤ 1 → ‖θ' - θ₀‖ ≤ 1 →
      |F θ e - F θ' e'| ≤ L * (1 + ‖e‖ + ‖e'‖) ^ p * (‖θ - θ'‖ + ‖e - e'‖) := by
  obtain ⟨L, p, h⟩ := hF
  refine ⟨|L|, p, abs_nonneg L, fun θ θ' e e' h1 h2 => (h θ θ' e e' h1 h2).trans ?_⟩
  gcongr
  exact le_abs_self L

/-- Raise the degree: (1 + ‖e‖ + ‖e'‖)^p ≤ (1 + ‖e‖ + ‖e'‖)^q for p ≤ q. -/
lemma s_pow_le (e e' : Fin K → ℝ) {p q : ℕ} (h : p ≤ q) :
    (1 + ‖e‖ + ‖e'‖) ^ p ≤ (1 + ‖e‖ + ‖e'‖) ^ q := pow_le_pow_right₀ (one_le_s e e') h

/-- Growth on the ball: |F θ e| ≤ C (1 + ‖e‖)^(p+1). -/
lemma LocPL.growth {F : Θ → (Fin K → ℝ) → ℝ} (hF : LocPL F θ₀) :
    ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ θ e, ‖θ - θ₀‖ ≤ 1 → |F θ e| ≤ C * (1 + ‖e‖) ^ q := by
  obtain ⟨L, p, hL, h⟩ := hF.abs
  refine ⟨|F θ₀ 0| + L, p + 1, by positivity, fun θ e hθ => ?_⟩
  have h1 := h θ θ₀ e 0 hθ (by simp)
  simp only [norm_zero, add_zero, sub_zero] at h1
  have hb : (1 + ‖e‖) ^ p * (‖θ - θ₀‖ + ‖e‖) ≤ (1 + ‖e‖) ^ (p + 1) := by
    rw [pow_succ]
    exact mul_le_mul_of_nonneg_left (by linarith) (by positivity)
  have h2 : (1 : ℝ) ≤ (1 + ‖e‖) ^ (p + 1) := one_le_pow₀ (by linarith [norm_nonneg e])
  calc |F θ e| ≤ |F θ₀ 0| + |F θ e - F θ₀ 0| := by
        have := abs_add_le (F θ₀ 0) (F θ e - F θ₀ 0)
        simpa using this
    _ ≤ |F θ₀ 0| * 1 + L * ((1 + ‖e‖) ^ p * (‖θ - θ₀‖ + ‖e‖)) := by rw [mul_one, ← mul_assoc]; linarith
    _ ≤ |F θ₀ 0| * (1 + ‖e‖) ^ (p + 1) + L * (1 + ‖e‖) ^ (p + 1) := by gcongr
    _ = (|F θ₀ 0| + L) * (1 + ‖e‖) ^ (p + 1) := by ring

lemma LocPL.of_pl {ψ : (Fin K → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : PseudoLipschitz ψ L p) :
    LocPL (fun (_ : Θ) e => ψ e) θ₀ := by
  refine ⟨|L|, p, fun θ θ' e e' _ _ => ?_⟩
  refine (hψ.abs_const e e').trans ?_
  gcongr
  linarith [norm_nonneg (θ - θ')]

lemma LocPL.param {f : Θ → ℝ} (hf : ∀ θ θ', |f θ - f θ'| ≤ ‖θ - θ'‖) :
    LocPL (K := K) (fun θ _ => f θ) θ₀ := by
  refine ⟨1, 0, fun θ θ' e e' _ _ => ?_⟩
  simp only [pow_zero, one_mul]
  linarith [hf θ θ', norm_nonneg (e - e')]

lemma LocPL.const (c : ℝ) : LocPL (K := K) (fun (_ : Θ) _ => c) θ₀ :=
  ⟨0, 0, fun θ θ' e e' _ _ => by simp⟩

lemma LocPL.add {F G : Θ → (Fin K → ℝ) → ℝ} (hF : LocPL F θ₀) (hG : LocPL G θ₀) :
    LocPL (fun θ e => F θ e + G θ e) θ₀ := by
  obtain ⟨L1, p1, hL1, h1⟩ := hF.abs
  obtain ⟨L2, p2, hL2, h2⟩ := hG.abs
  refine ⟨L1 + L2, p1 + p2, fun θ θ' e e' hθ hθ' => ?_⟩
  have a1 := h1 θ θ' e e' hθ hθ'
  have a2 := h2 θ θ' e e' hθ hθ'
  have s1 := s_pow_le e e' (Nat.le_add_right p1 p2)
  have s2 := s_pow_le e e' (Nat.le_add_left p2 p1)
  have hd : 0 ≤ ‖θ - θ'‖ + ‖e - e'‖ := by positivity
  calc |F θ e + G θ e - (F θ' e' + G θ' e')| ≤ |F θ e - F θ' e'| + |G θ e - G θ' e'| := by
        rw [show F θ e + G θ e - (F θ' e' + G θ' e') = (F θ e - F θ' e') + (G θ e - G θ' e') by ring]
        exact abs_add_le _ _
    _ ≤ L1 * (1 + ‖e‖ + ‖e'‖) ^ (p1 + p2) * (‖θ - θ'‖ + ‖e - e'‖)
        + L2 * (1 + ‖e‖ + ‖e'‖) ^ (p1 + p2) * (‖θ - θ'‖ + ‖e - e'‖) := by
        gcongr
        · exact a1.trans (by gcongr)
        · exact a2.trans (by gcongr)
    _ = (L1 + L2) * (1 + ‖e‖ + ‖e'‖) ^ (p1 + p2) * (‖θ - θ'‖ + ‖e - e'‖) := by ring

lemma LocPL.mul {F G : Θ → (Fin K → ℝ) → ℝ} (hF : LocPL F θ₀) (hG : LocPL G θ₀) :
    LocPL (fun θ e => F θ e * G θ e) θ₀ := by
  obtain ⟨L1, p1, hL1, h1⟩ := hF.abs
  obtain ⟨L2, p2, hL2, h2⟩ := hG.abs
  obtain ⟨C1, q1, hC1, g1⟩ := hF.growth
  obtain ⟨C2, q2, hC2, g2⟩ := hG.growth
  set P := q1 + q2 + p1 + p2
  refine ⟨C1 * L2 + C2 * L1, P, fun θ θ' e e' hθ hθ' => ?_⟩
  set s := 1 + ‖e‖ + ‖e'‖
  have hs : 1 ≤ s := one_le_s e e'
  have ge : (1 + ‖e‖) ≤ s := by linarith [norm_nonneg e']
  have ge' : (1 + ‖e'‖) ≤ s := by linarith [norm_nonneg e]
  have hd : 0 ≤ ‖θ - θ'‖ + ‖e - e'‖ := by positivity
  have b1 : |F θ e| ≤ C1 * s ^ q1 :=
    (g1 θ e hθ).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ge _) hC1)
  have b2 : |G θ' e'| ≤ C2 * s ^ q2 :=
    (g2 θ' e' hθ').trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ge' _) hC2)
  have hP1 : s ^ q1 * s ^ p2 ≤ s ^ P := by
    rw [← pow_add]; exact pow_le_pow_right₀ hs (by omega)
  have hP2 : s ^ q2 * s ^ p1 ≤ s ^ P := by
    rw [← pow_add]; exact pow_le_pow_right₀ hs (by omega)
  calc |F θ e * G θ e - F θ' e' * G θ' e'|
      = |F θ e * (G θ e - G θ' e') + G θ' e' * (F θ e - F θ' e')| := by ring_nf
    _ ≤ |F θ e| * |G θ e - G θ' e'| + |G θ' e'| * |F θ e - F θ' e'| := by
        refine (abs_add_le _ _).trans ?_
        rw [abs_mul, abs_mul]
    _ ≤ (C1 * s ^ q1) * (L2 * s ^ p2 * (‖θ - θ'‖ + ‖e - e'‖))
        + (C2 * s ^ q2) * (L1 * s ^ p1 * (‖θ - θ'‖ + ‖e - e'‖)) := by
        gcongr
        · exact h2 θ θ' e e' hθ hθ'
        · exact h1 θ θ' e e' hθ hθ'
    _ = C1 * L2 * (s ^ q1 * s ^ p2) * (‖θ - θ'‖ + ‖e - e'‖)
        + C2 * L1 * (s ^ q2 * s ^ p1) * (‖θ - θ'‖ + ‖e - e'‖) := by ring
    _ ≤ C1 * L2 * s ^ P * (‖θ - θ'‖ + ‖e - e'‖) + C2 * L1 * s ^ P * (‖θ - θ'‖ + ‖e - e'‖) := by
        gcongr
    _ = (C1 * L2 + C2 * L1) * s ^ P * (‖θ - θ'‖ + ‖e - e'‖) := by ring

lemma LocPL.finset_sum {ι : Type*} (S : Finset ι) {F : ι → Θ → (Fin K → ℝ) → ℝ}
    (hF : ∀ i ∈ S, LocPL (F i) θ₀) : LocPL (fun θ e => ∑ i ∈ S, F i θ e) θ₀ := by
  classical
  induction S using Finset.induction_on with
  | empty => simpa using LocPL.const (K := K) (θ₀ := θ₀) 0
  | insert j S hj ih =>
      simp_rw [Finset.sum_insert hj]
      exact (hF j (Finset.mem_insert_self j S)).add (ih fun i hi => hF i (Finset.mem_insert_of_mem hi))

/-- A pseudo-Lipschitz function of a vector of LocPL functions is LocPL. -/
lemma LocPL.comp_pl {m : ℕ} {ψ : (Fin m → ℝ) → ℝ} {Lψ : ℝ} {pψ : ℕ} (hψ : PseudoLipschitz ψ Lψ pψ)
    {F : Fin m → Θ → (Fin K → ℝ) → ℝ} (hF : ∀ j, LocPL (F j) θ₀) :
    LocPL (fun θ e => ψ (fun j => F j θ e)) θ₀ := by
  choose L p hL hLp using fun j => (hF j).abs
  choose C q hC hCq using fun j => (hF j).growth
  set La := ∑ j, L j
  set pa := ∑ j, p j
  set Ca := ∑ j, C j
  set qa := ∑ j, q j
  have hLa : 0 ≤ La := sum_nonneg fun j _ => hL j
  have hCa : 0 ≤ Ca := sum_nonneg fun j _ => hC j
  refine ⟨|Lψ| * (1 + 2 * Ca) ^ pψ * La, qa * pψ + pa, fun θ θ' e e' hθ hθ' => ?_⟩
  set s := 1 + ‖e‖ + ‖e'‖
  have hs : 1 ≤ s := one_le_s e e'
  have hd : 0 ≤ ‖θ - θ'‖ + ‖e - e'‖ := by positivity
  set V := fun j => F j θ e
  set V' := fun j => F j θ' e'
  have hdiff : ‖V - V'‖ ≤ La * s ^ pa * (‖θ - θ'‖ + ‖e - e'‖) := by
    refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun j => ?_
    rw [Pi.sub_apply, Real.norm_eq_abs]
    refine (hLp j θ θ' e e' hθ hθ').trans ?_
    gcongr
    · exact single_le_sum (f := L) (fun j _ => hL j) (mem_univ j)
    · exact single_le_sum (f := p) (fun _ _ => Nat.zero_le _) (mem_univ j)
  have hV : ∀ θ1 e1, ‖θ1 - θ₀‖ ≤ 1 → (1 + ‖e1‖) ≤ s → ‖fun j => F j θ1 e1‖ ≤ Ca * s ^ qa := by
    intro θ1 e1 h1 hs1
    refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun j => ?_
    rw [Real.norm_eq_abs]
    refine (hCq j θ1 e1 h1).trans ?_
    gcongr
    · exact single_le_sum (f := C) (fun j _ => hC j) (mem_univ j)
    · exact (pow_le_pow_left₀ (by positivity) hs1 _).trans
        (pow_le_pow_right₀ hs (single_le_sum (f := q) (fun _ _ => Nat.zero_le _) (mem_univ j)))
  have hVn := hV θ e hθ (by linarith [norm_nonneg e'])
  have hVn' := hV θ' e' hθ' (by linarith [norm_nonneg e])
  have hsq : (1 : ℝ) ≤ s ^ qa := one_le_pow₀ hs
  have hbase : 1 + ‖V‖ + ‖V'‖ ≤ (1 + 2 * Ca) * s ^ qa := by nlinarith
  calc |ψ V - ψ V'| ≤ |Lψ| * (1 + ‖V‖ + ‖V'‖) ^ pψ * ‖V - V'‖ := hψ.abs_const V V'
    _ ≤ |Lψ| * ((1 + 2 * Ca) * s ^ qa) ^ pψ * (La * s ^ pa * (‖θ - θ'‖ + ‖e - e'‖)) := by
        gcongr
    _ = |Lψ| * (1 + 2 * Ca) ^ pψ * La * (s ^ (qa * pψ) * s ^ pa) * (‖θ - θ'‖ + ‖e - e'‖) := by
        rw [mul_pow, ← pow_mul]; ring
    _ = |Lψ| * (1 + 2 * Ca) ^ pψ * La * s ^ (qa * pψ + pa) * (‖θ - θ'‖ + ‖e - e'‖) := by rw [← pow_add]

/-- Reparametrisation by 1-Lipschitz maps of the parameter and of the row. -/
lemma LocPL.comp_lip {Θ' : Type*} [SeminormedAddCommGroup Θ'] {K' : ℕ} {F : Θ → (Fin K → ℝ) → ℝ}
    (hF : LocPL F θ₀) {g : Θ' → Θ} {θ₀' : Θ'} (hg0 : g θ₀' = θ₀) (hg : ∀ a b, ‖g a - g b‖ ≤ ‖a - b‖)
    {r : (Fin K' → ℝ) → (Fin K → ℝ)} (hr : ∀ a b, ‖r a - r b‖ ≤ ‖a - b‖) (hr0 : ∀ a, ‖r a‖ ≤ ‖a‖) :
    LocPL (fun θ e => F (g θ) (r e)) θ₀' := by
  obtain ⟨L, p, hL, h⟩ := hF.abs
  refine ⟨L, p, fun θ θ' e e' hθ hθ' => ?_⟩
  have h1 : ‖g θ - θ₀‖ ≤ 1 := by rw [← hg0]; exact (hg θ θ₀').trans hθ
  have h2 : ‖g θ' - θ₀‖ ≤ 1 := by rw [← hg0]; exact (hg θ' θ₀').trans hθ'
  refine (h _ _ _ _ h1 h2).trans ?_
  gcongr
  · exact hr0 e
  · exact hr0 e'
  · exact hg θ θ'
  · exact hr e e'

end Calculus

end TensorEngine.Programs
