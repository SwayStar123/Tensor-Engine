/- The softmax row of the query row and the attention output of one realisation, locally (see Local.lean). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedAttention.Local2

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Finset

namespace TensorEngine.Rules.TrainedAttn

open Ops

/-! ### the softmax row -/

theorem csr_nonneg {T : ℕ} (q : Fin T) (a : Fin T → ℝ) (k : Fin T) : 0 ≤ causalSoftmaxRow q a k := by
  rw [causalSoftmaxRow_eq]
  split_ifs
  · exact div_nonneg (Real.exp_pos _).le (Finset.sum_nonneg fun j _ => by split_ifs <;> positivity)
  · exact le_rfl

/-- Bounded scores |a_s| ≤ M give weights at most e^{2M}/T (the row attends all T keys). -/
theorem softmax_le_spread {T : ℕ} (qr : Fin T) (hall : ∀ k : Fin T, k ≤ qr) (a : Fin T → ℝ) (M : ℝ)
    (ha : ∀ s, |a s| ≤ M) (s : Fin T) : causalSoftmaxRow qr a s ≤ Real.exp (2 * M) / T := by
  have hT : 0 < T := Fin.pos qr
  have hTR : (0 : ℝ) < T := by exact_mod_cast hT
  rw [softmax_all qr hall]
  have hlow : (T : ℝ) * Real.exp (-M) ≤ ∑ j, Real.exp (a j) := by
    calc (T : ℝ) * Real.exp (-M) = ∑ _j : Fin T, Real.exp (-M) := by simp
      _ ≤ ∑ j, Real.exp (a j) := Finset.sum_le_sum fun j _ =>
          Real.exp_le_exp.2 (by linarith [neg_abs_le (a j), ha j])
  have hpos : 0 < (T : ℝ) * Real.exp (-M) := by positivity
  rw [div_le_div_iff₀ (lt_of_lt_of_le hpos hlow) hTR]
  have h1 : Real.exp (a s) ≤ Real.exp M := Real.exp_le_exp.2 (le_trans (le_abs_self _) (ha s))
  have h2 : Real.exp (2 * M) * (T * Real.exp (-M)) = T * Real.exp M := by
    rw [show (2 : ℝ) * M = M + M by ring, Real.exp_add]
    have : Real.exp M * Real.exp (-M) = 1 := by rw [← Real.exp_add]; simp
    calc Real.exp M * Real.exp M * (T * Real.exp (-M)) = T * Real.exp M * (Real.exp M * Real.exp (-M)) := by ring
      _ = T * Real.exp M := by rw [this, mul_one]
  calc Real.exp (a s) * T ≤ Real.exp M * T := mul_le_mul_of_nonneg_right h1 hTR.le
    _ = Real.exp (2 * M) * (T * Real.exp (-M)) := by rw [h2]; ring
    _ ≤ Real.exp (2 * M) * ∑ j, Real.exp (a j) := mul_le_mul_of_nonneg_left hlow (Real.exp_pos _).le

section Heads

variable {H D T : ℕ}

/-- **The softmax row per head, locally**: base scores |S| ≤ M0 and score changes |dS| ≤ M1 give every weight at most
    e^{2M0}/T, ms(P) ≤ e^{2M0}/T² and ms(dP) ≤ 4 e^{4M1} e^{4M0} ms(dS) / T². -/
theorem softmax_local (qr : Fin T) (hall : ∀ k : Fin T, k ≤ qr) (hH : 0 < H) (S dS : Fin H → Fin T → ℝ)
    (M0 M1 : ℝ) (hS : ∀ hd s, |S hd s| ≤ M0) (hdS : ∀ hd s, |dS hd s| ≤ M1) :
    (∀ hd s, causalSoftmaxRow qr (S hd) s ≤ Real.exp (2 * M0) / T) ∧
    msHT (fun hd s => causalSoftmaxRow qr (S hd) s) ≤ Real.exp (2 * M0) / (T : ℝ) ^ 2 ∧
    msHT (fun hd s => causalSoftmaxRow qr (fun s' => S hd s' + dS hd s') s - causalSoftmaxRow qr (S hd) s)
      ≤ 4 * Real.exp (4 * M1) * Real.exp (4 * M0) / (T : ℝ) ^ 2 * msHT dS := by
  have hT : 0 < T := Fin.pos qr
  have hTR : (0 : ℝ) < T := by exact_mod_cast hT
  have hHR : (0 : ℝ) < H := by exact_mod_cast hH
  have hp : ∀ hd s, causalSoftmaxRow qr (S hd) s ≤ Real.exp (2 * M0) / T := fun hd s =>
    softmax_le_spread qr hall (S hd) M0 (hS hd) s
  refine ⟨hp, ?_, ?_⟩
  · -- Σ_s P² ≤ p Σ_s P = p per head
    have hrow : ∀ hd, ∑ s, causalSoftmaxRow qr (S hd) s ^ 2 ≤ Real.exp (2 * M0) / T := fun hd => by
      calc ∑ s, causalSoftmaxRow qr (S hd) s ^ 2 ≤ ∑ s, Real.exp (2 * M0) / T * causalSoftmaxRow qr (S hd) s :=
            Finset.sum_le_sum fun s _ => by
              rw [sq]; exact mul_le_mul_of_nonneg_right (hp hd s) (csr_nonneg qr _ s)
        _ = Real.exp (2 * M0) / T := by rw [← Finset.mul_sum, causalSoftmaxRow_sum, mul_one]
    unfold msHT
    rw [div_le_iff₀ (by positivity)]
    calc ∑ hd, ∑ s, causalSoftmaxRow qr (S hd) s ^ 2 ≤ ∑ _hd : Fin H, Real.exp (2 * M0) / T :=
          Finset.sum_le_sum fun hd _ => hrow hd
      _ = Real.exp (2 * M0) / (T : ℝ) ^ 2 * (H * T) := by
          simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          field_simp
  · have hrow : ∀ hd, ∑ s, (causalSoftmaxRow qr (fun s' => S hd s' + dS hd s') s - causalSoftmaxRow qr (S hd) s) ^ 2
        ≤ 4 * Real.exp (4 * M1) * Real.exp (4 * M0) / (T : ℝ) ^ 2 * ∑ s, dS hd s ^ 2 := fun hd => by
      have h := softmax_change_sq qr hall (S hd) (dS hd) M1 (Real.exp (2 * M0) / T) (hdS hd) (hp hd)
      refine h.trans (le_of_eq ?_)
      rw [div_pow, ← Real.exp_nat_mul]
      push_cast
      ring_nf
    unfold msHT
    rw [mul_div_assoc', le_div_iff₀ (by positivity), div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
    have hsum := Finset.sum_le_sum fun hd (_ : hd ∈ Finset.univ) => hrow hd
    rw [← Finset.mul_sum] at hsum
    nlinarith [hsum, show (0 : ℝ) < H * T by positivity]

/-! ### attention -/

/-- The attention output: Z_i = Σ_s P_(head i, s) v_s(i). -/
noncomputable def att (P : Fin H → Fin T → ℝ) (v : Fin T → Fin (H * D) → ℝ) : Fin (H * D) → ℝ :=
  fun i => ∑ s, P (headOf i) s * v s i

theorem sum_sq_cs_head (w : Fin H → Fin T → ℝ) (u : Fin T → Fin (H * D) → ℝ) (Ku : ℝ)
    (hu : ∀ s hd, headSq (u s) hd ≤ Ku) :
    ∑ i, (∑ s, w (headOf i) s * u s i) ^ 2 ≤ T * Ku * ∑ hd, ∑ s, w hd s ^ 2 := by
  rw [sum_heads]
  simp only [headOf_hc]
  have hrow : ∀ hd, ∑ o, (∑ s, w hd s * u s (hc hd o)) ^ 2 ≤ (∑ s, w hd s ^ 2) * (T * Ku) := fun hd => by
    calc ∑ o, (∑ s, w hd s * u s (hc hd o)) ^ 2 ≤ ∑ o, (∑ s, w hd s ^ 2) * ∑ s, u s (hc hd o) ^ 2 :=
          Finset.sum_le_sum fun o _ => attend_cs _ _
      _ = (∑ s, w hd s ^ 2) * ∑ s, headSq (u s) hd := by
          rw [← Finset.mul_sum, Finset.sum_comm]; rfl
      _ ≤ (∑ s, w hd s ^ 2) * ∑ _s : Fin T, Ku :=
          mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun s _ => hu s hd)
            (Finset.sum_nonneg fun s _ => sq_nonneg _)
      _ = (∑ s, w hd s ^ 2) * (T * Ku) := by simp
  calc ∑ hd, ∑ o, (∑ s, w hd s * u s (hc hd o)) ^ 2 ≤ ∑ hd, (∑ s, w hd s ^ 2) * (T * Ku) :=
        Finset.sum_le_sum fun hd _ => hrow hd
    _ = T * Ku * ∑ hd, ∑ s, w hd s ^ 2 := by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun hd _ => by ring

theorem sum_sq_jensen_head (P : Fin H → Fin T → ℝ) (u : Fin T → Fin (H * D) → ℝ) (pm : ℝ)
    (h0 : ∀ hd s, 0 ≤ P hd s) (h1 : ∀ hd, ∑ s, P hd s = 1) (hp : ∀ hd s, P hd s ≤ pm) :
    ∑ i, (∑ s, P (headOf i) s * u s i) ^ 2 ≤ pm * ∑ s, ∑ i, u s i ^ 2 := by
  calc ∑ i, (∑ s, P (headOf i) s * u s i) ^ 2 ≤ ∑ i, ∑ s, P (headOf i) s * u s i ^ 2 :=
        Finset.sum_le_sum fun i _ => attend_jensen _ _ (fun s => h0 _ s) (h1 _)
    _ ≤ ∑ i, ∑ s, pm * u s i ^ 2 :=
        Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun s _ => mul_le_mul_of_nonneg_right (hp _ s) (sq_nonneg _)
    _ = pm * ∑ s, ∑ i, u s i ^ 2 := by rw [Finset.sum_comm, Finset.mul_sum]; simp [Finset.mul_sum]

/-- **The attention output and its change, locally**: P probability rows with weights at most pm; per-head squared
    norms of the values |v_{s,h}|² ≤ Kv and of their change |dv_{s,h}|² ≤ Kdv; ms(dv_s) ≤ Bv, ms(v_s) ≤ Fv; then
    ms(Z) ≤ pm T Fv and ms(dZ) ≤ 3 (T² (Kv + Kdv) ms(dP) / D + pm T Bv). -/
theorem attend_local (hH : 0 < H) (hD : 0 < D) (hT : 0 < T) (P dP : Fin H → Fin T → ℝ)
    (v dv : Fin T → Fin (H * D) → ℝ) (pm Kv Kdv Bv Fv : ℝ) (h0 : ∀ hd s, 0 ≤ P hd s) (h1 : ∀ hd, ∑ s, P hd s = 1)
    (hp : ∀ hd s, P hd s ≤ pm) (hv : ∀ s hd, headSq (v s) hd ≤ Kv) (hdv : ∀ s hd, headSq (dv s) hd ≤ Kdv)
    (hBv : ∀ s, meanSquare (H * D) (dv s) ≤ Bv) (hFv : ∀ s, meanSquare (H * D) (v s) ≤ Fv) :
    meanSquare (H * D) (att P v) ≤ pm * T * Fv ∧
    meanSquare (H * D) (fun i => ∑ s, (P (headOf i) s + dP (headOf i) s) * (v s i + dv s i) - att P v i)
      ≤ 3 * ((T : ℝ) ^ 2 * (Kv + Kdv) * msHT dP / D + pm * T * Bv) := by
  have hHR : (0 : ℝ) < H := by exact_mod_cast hH
  have hDR : (0 : ℝ) < D := by exact_mod_cast hD
  have hTR : (0 : ℝ) < T := by exact_mod_cast hT
  have hn : ((H * D : ℕ) : ℝ) = H * D := by push_cast; ring
  have hnpos : (0 : ℝ) < ((H * D : ℕ) : ℝ) := by rw [hn]; positivity
  have hpm : 0 ≤ pm := le_trans (h0 ⟨0, hH⟩ ⟨0, hT⟩) (hp _ _)
  have hsumv : ∀ (u : Fin T → Fin (H * D) → ℝ) (B : ℝ), (∀ s, meanSquare (H * D) (u s) ≤ B) →
      ∑ s, ∑ i, u s i ^ 2 ≤ T * (((H * D : ℕ) : ℝ) * B) := by
    intro u B hB
    calc ∑ s, ∑ i, u s i ^ 2 = ∑ s, ((H * D : ℕ) : ℝ) * meanSquare (H * D) (u s) := by
          refine Finset.sum_congr rfl fun s _ => ?_
          rw [meanSquare_eq]; field_simp
      _ ≤ ∑ _s : Fin T, ((H * D : ℕ) : ℝ) * B := Finset.sum_le_sum fun s _ =>
          mul_le_mul_of_nonneg_left (hB s) hnpos.le
      _ = T * (((H * D : ℕ) : ℝ) * B) := by simp
  constructor
  · have h := sum_sq_jensen_head P v pm h0 h1 hp
    have h2 := hsumv v Fv hFv
    rw [meanSquare_eq, div_le_iff₀ hnpos]
    unfold att
    calc ∑ i, (∑ s, P (headOf i) s * v s i) ^ 2 ≤ pm * ∑ s, ∑ i, v s i ^ 2 := h
      _ ≤ pm * (T * (((H * D : ℕ) : ℝ) * Fv)) := mul_le_mul_of_nonneg_left h2 hpm
      _ = pm * T * Fv * ((H * D : ℕ) : ℝ) := by ring
  · have e : (fun i => ∑ s, (P (headOf i) s + dP (headOf i) s) * (v s i + dv s i) - att P v i)
        = fun i => (∑ s, dP (headOf i) s * v s i) + (∑ s, P (headOf i) s * dv s i)
          + (∑ s, dP (headOf i) s * dv s i) := by
      funext i
      unfold att
      rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun s _ => by ring
    rw [e]
    refine (ms_add3 _ _ _ _).trans ?_
    have hA := sum_sq_cs_head dP v Kv hv
    have hB := sum_sq_jensen_head P dv pm h0 h1 hp
    have hC := sum_sq_cs_head dP dv Kdv hdv
    have hBv' := hsumv dv Bv hBv
    have hdP : ∑ hd, ∑ s, dP hd s ^ 2 = H * T * msHT dP := by
      unfold msHT; field_simp
    simp only [meanSquare_eq]
    rw [hdP] at hA hC
    rw [hn] at hBv' ⊢
    have hK : 0 ≤ msHT dP := by unfold msHT; positivity
    have e1 : (∑ i, (∑ s, dP (headOf i) s * v s i) ^ 2) / (H * D) ≤ (T : ℝ) ^ 2 * Kv * msHT dP / D := by
      rw [div_le_div_iff₀ (by positivity) hDR]
      calc (∑ i, (∑ s, dP (headOf i) s * v s i) ^ 2) * D ≤ T * Kv * (H * T * msHT dP) * D :=
            mul_le_mul_of_nonneg_right hA hDR.le
        _ = (T : ℝ) ^ 2 * Kv * msHT dP * (H * D) := by ring
    have e3 : (∑ i, (∑ s, dP (headOf i) s * dv s i) ^ 2) / (H * D) ≤ (T : ℝ) ^ 2 * Kdv * msHT dP / D := by
      rw [div_le_div_iff₀ (by positivity) hDR]
      calc (∑ i, (∑ s, dP (headOf i) s * dv s i) ^ 2) * D ≤ T * Kdv * (H * T * msHT dP) * D :=
            mul_le_mul_of_nonneg_right hC hDR.le
        _ = (T : ℝ) ^ 2 * Kdv * msHT dP * (H * D) := by ring
    have e2 : (∑ i, (∑ s, P (headOf i) s * dv s i) ^ 2) / (H * D) ≤ pm * T * Bv := by
      rw [div_le_iff₀ (by positivity)]
      calc (∑ i, (∑ s, P (headOf i) s * dv s i) ^ 2) ≤ pm * ∑ s, ∑ i, dv s i ^ 2 := hB
        _ ≤ pm * (T * (H * D * Bv)) := mul_le_mul_of_nonneg_left hBv' hpm
        _ = pm * T * Bv * (H * D) := by ring
    have e4 : (T : ℝ) ^ 2 * Kv * msHT dP / D + (T : ℝ) ^ 2 * Kdv * msHT dP / D
        = (T : ℝ) ^ 2 * (Kv + Kdv) * msHT dP / D := by ring
    linarith

end Heads

end TensorEngine.Rules.TrainedAttn
