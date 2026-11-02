/- Deterministic bounds for the executed MLP at x*: the layers' init and step entries, and the one-layer recursions of
   the init, backprop and step-change vectors. -/
import Mathlib.Analysis.InnerProductSpace.PiL2
import TensorEngine.Proofs.Programs.Stability.Basic
import TensorEngine.Soundness.Grad

open Finset

noncomputable section

namespace TensorEngine.Soundness

/-! ### Layer entries -/

section Layers

variable {k d n : ℕ}

private lemma sq_sum_le_of {T N M : ℝ} (hN : 0 ≤ N) (h : Real.sqrt (T / N) ≤ M)
    (h0 : N = 0 → T = 0) : T ≤ M ^ 2 * N := by
  rcases hN.eq_or_lt with hN0 | hNp
  · rw [h0 hN0.symm, ← hN0]
    simp
  · have := (Real.sqrt_le_iff.1 h).2
    rw [div_le_iff₀ hNp] at this
    linarith

/-- A layer-RMS bound on W_in bounds its squared entries. -/
lemma sq_sum_in_le (hk : 1 ≤ k) (f : Par k d n → ℝ) {M : ℝ} (h : layerRms f 0 ≤ M) :
    ∑ i, ∑ a, f (.inl (i, a)) ^ 2 ≤ M ^ 2 * (n * d) := by
  have hc : (((entries (0 : Fin (k + 1)) : Finset (Par k d n)).card : ℕ) : ℝ) = n * d := by
    rw [Finset.cast_card, sum_entries_in hk]
    simp
  rw [layerRms, hc, sum_entries_in hk] at h
  exact sq_sum_le_of (by positivity) h
    fun h0 => by
      rcases mul_eq_zero.1 h0 with h | h <;> simp [Nat.cast_eq_zero.1 h]

/-- A layer-RMS bound on a hidden weight bounds its squared entries. -/
lemma sq_sum_hid_le (m : Fin (k - 1)) (f : Par k d n → ℝ) {M : ℝ} (h : layerRms f (hidL m) ≤ M) :
    ∑ i, ∑ j, f (.inr (.inl (m, i, j))) ^ 2 ≤ M ^ 2 * (n * n) := by
  have hc : (((entries (hidL m) : Finset (Par k d n)).card : ℕ) : ℝ) = n * n := by
    rw [Finset.cast_card, sum_entries_hid]
    simp
  rw [layerRms, hc, sum_entries_hid] at h
  exact sq_sum_le_of (by positivity) h
    fun h0 => by
      rcases mul_eq_zero.1 h0 with h | h <;> simp [Nat.cast_eq_zero.1 h]

/-- A layer-RMS bound on the readout bounds its squared entries. -/
lemma sq_sum_out_le (hk : 1 ≤ k) (f : Par k d n → ℝ) {M : ℝ} (h : layerRms f (Fin.last k) ≤ M) :
    ∑ j, f (.inr (.inr j)) ^ 2 ≤ M ^ 2 * (1 * n) := by
  have hc : (((entries (Fin.last k) : Finset (Par k d n)).card : ℕ) : ℝ) = n := by
    rw [Finset.cast_card, sum_entries_out hk]
    simp
  rw [layerRms, hc, sum_entries_out hk] at h
  rw [one_mul]
  exact sq_sum_le_of (by positivity) h
    fun h0 => by simp [Nat.cast_eq_zero.1 h0]

end Layers

/-! ### The network at x*: pre-activations, init and step entries -/

namespace Setup

variable {k d n : ℕ} (S : Setup k d)

lemma pre_zero (θW θx : Par k d n → ℝ) : S.pre θW θx 0 = fun i => ∑ a, θW (.inl (i, a)) * S.x a := by
  funext i
  simp [pre]

lemma pre_succ (θW θx : Par k d n → ℝ) {m : ℕ} (hm : m < k - 1) :
    S.pre θW θx (m + 1) = fun i => ∑ j, θW (.inr (.inl (⟨m, hm⟩, i, j))) * S.φ (S.pre θx θx m j) := by
  funext i
  simp [pre, hm]

lemma pre_succ_of_ge (θW θx : Par k d n → ℝ) {m : ℕ} (hm : ¬m < k - 1) : S.pre θW θx (m + 1) = 0 := by
  simp [pre, hm]

lemma out_eq (θW θx : Par k d n → ℝ) :
    S.out θW θx 0 = ∑ j, θW (.inr (.inr j)) * S.φ (S.pre θx θx (k - 1) j) := by
  simp [out]

/-! #### Lipschitz activation -/

lemma rms_phi_le {L : NNReal} (hL : LipschitzWith L S.φ) {w : ℕ} (v : Fin w → ℝ) :
    rms (S.φ ∘ v) ≤ |S.φ 0| + L * rms v := by
  have h := rms_add_le (fun _ => S.φ 0) fun i => S.φ (v i) - S.φ 0
  simp only [add_sub_cancel] at h
  refine h.trans (add_le_add (rms_le_of_abs_le _ (abs_nonneg _) fun _ => le_rfl) (rms_le_mul_rms L.2 fun i => ?_))
  simpa [Real.dist_eq] using hL.dist_le_mul (v i) 0

lemma rms_phi_sub_le {L : NNReal} (hL : LipschitzWith L S.φ) {w : ℕ} (u v : Fin w → ℝ) :
    rms (fun i => S.φ (u i) - S.φ (v i)) ≤ L * rms (fun i => u i - v i) :=
  rms_le_mul_rms L.2 fun i => S.abs_phi_sub_le hL (u i) (v i)

end Setup

namespace Setup

variable {k d n : ℕ} (S : Setup k d) {p : Coord k → ℝ}
  (hp : ∀ l : Fin (k + 1), l ≠ Fin.last k → ∀ κ, p (l, κ) = xstar k (l, κ))

include hp

lemma init_in (hk : 1 ≤ k) (z : Par k d n → ℝ) (i : Fin n) (a : Fin d) :
    S.init p z (.inl (i, a)) = S.c (0, .sigma) * z (.inl (i, a)) := by
  have h0 : (0 : Fin (k + 1)) ≠ Fin.last k := by
    simp [Fin.ext_iff]
    omega
  show S.c (0, .sigma) * (n : ℝ) ^ p (0, .sigma) * z _ = _
  rw [hp 0 h0, xstar_zero_sigma]
  simp

lemma init_hid (z : Par k d n → ℝ) (m : Fin (k - 1)) (i j : Fin n) :
    S.init p z (.inr (.inl (m, i, j))) = S.c (hidL m, .sigma) * (z (.inr (.inl (m, i, j))) / Real.sqrt n) := by
  show S.c (hidL m, .sigma) * (n : ℝ) ^ p (hidL m, .sigma) * z _ = _
  rw [hp _ (hidL_ne_last m), xstar_hid_sigma, show (-1 / 2 : ℝ) = -(1 / 2) by ring,
    Real.rpow_neg (Nat.cast_nonneg n), ← Real.sqrt_eq_rpow]
  ring

omit hp in
lemma step_out_sq (hS : Hyp S) (θ : Par k d n → ℝ) :
    ∑ j, S.step p θ (.inr (.inr j)) ^ 2 ≤ (S.c (Fin.last k, .mu) * (n : ℝ) ^ p (Fin.last k, .mu)) ^ 2 * (1 * n) :=
  sq_sum_out_le hS.depth _ (S.layerRms_step_le hS p θ (Fin.last k))

/-! A step `Δ` whose layer RMS is at most `C n^μ` moves each layer's output by at most `C` times its input. -/

lemma rms_dstep_in_le (hk : 1 ≤ k) (hn : 0 < n) {Δ : Par k d n → ℝ} {C : ℝ} (hC : 0 ≤ C)
    (hΔ : layerRms Δ 0 ≤ C * (n : ℝ) ^ p (0, .mu)) (v : Fin d → ℝ) :
    rms (fun i => ∑ a, Δ (.inl (i, a)) * v a) ≤ C * d * rms v := by
  have h0 : (0 : Fin (k + 1)) ≠ Fin.last k := by
    simp [Fin.ext_iff]
    omega
  rw [hp 0 h0, xstar_zero_mu, Real.rpow_zero, mul_one] at hΔ
  exact rms_frob_le hn _ v hC (sq_sum_in_le hk Δ hΔ)

lemma rms_dstep_hid_le (hn : 0 < n) (m : Fin (k - 1)) {Δ : Par k d n → ℝ} {C : ℝ} (hC : 0 ≤ C)
    (hΔ : layerRms Δ (hidL m) ≤ C * (n : ℝ) ^ p (hidL m, .mu)) (v : Fin n → ℝ) :
    rms (fun i => ∑ j, Δ (.inr (.inl (m, i, j))) * v j) ≤ C * rms v := by
  rw [hp _ (hidL_ne_last m), xstar_hid_mu] at hΔ
  have h := rms_frob_le hn _ v (mul_nonneg hC (Real.rpow_nonneg (Nat.cast_nonneg n) _)) (sq_sum_hid_le m Δ hΔ)
  rwa [mul_assoc C, mul_assoc, Real.rpow_neg_one, inv_mul_cancel₀ (Nat.cast_pos.2 hn).ne', one_mul] at h

omit hp in
lemma abs_dstep_out_le (hk : 1 ≤ k) (hμ : p (Fin.last k, .mu) = -1) {Δ : Par k d n → ℝ} {C : ℝ} (hC : 0 ≤ C)
    (hΔ : layerRms Δ (Fin.last k) ≤ C * (n : ℝ) ^ p (Fin.last k, .mu)) (v : Fin n → ℝ) :
    |∑ j, Δ (.inr (.inr j)) * v j| ≤ C * rms v := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simpa using mul_nonneg hC (rms_nonneg v)
  have h := abs_dot_le (fun j => Δ (.inr (.inr j))) v
    (mul_nonneg hC (Real.rpow_nonneg (Nat.cast_nonneg n) (p (Fin.last k, .mu)))) (sq_sum_out_le hk Δ hΔ)
  rwa [hμ, mul_assoc C, mul_assoc, Real.rpow_neg_one, inv_mul_cancel₀ (Nat.cast_pos.2 hn).ne', one_mul] at h

omit hp in
lemma abs_dinit_out_le (hS : Hyp S) (hσ : p (Fin.last k, .sigma) = -1) (z : Par k d n → ℝ) (u : Fin n → ℝ) :
    |∑ j, S.init p z (.inr (.inr j)) * u j| ≤
      S.c (Fin.last k, .sigma) * rms (fun j => z (.inr (.inr j))) * rms u := by
  have hc := (hS.consts (Fin.last k, .sigma)).le
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simpa using mul_nonneg (mul_nonneg hc (rms_nonneg _)) (rms_nonneg u)
  have hK : 0 ≤ S.c (Fin.last k, .sigma) * (n : ℝ) ^ p (Fin.last k, .sigma) :=
    mul_nonneg hc (Real.rpow_nonneg (Nat.cast_nonneg n) _)
  have h := abs_dot_le (fun j => S.init p z (.inr (.inr j))) u
    (M := S.c (Fin.last k, .sigma) * (n : ℝ) ^ p (Fin.last k, .sigma) * rms (fun j => z (.inr (.inr j))))
    (mul_nonneg hK (rms_nonneg _)) (by
      have e : ∀ j, S.init p z (.inr (.inr j)) ^ 2 =
          (S.c (Fin.last k, .sigma) * (n : ℝ) ^ p (Fin.last k, .sigma)) ^ 2 * z (.inr (.inr j)) ^ 2 :=
        fun j => by
          have hl : layer (.inr (.inr j) : Par k d n) = Fin.last k := rfl
          simp only [init, hl]
          ring
      rw [sum_congr rfl fun j _ => e j, ← mul_sum, sum_sq_eq_rms (fun j => z (.inr (.inr j)))]
      exact le_of_eq (by ring))
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  rw [hσ, mul_assoc (S.c _), Real.rpow_neg_one] at h
  calc _ ≤ _ := h
    _ = _ := by
      field_simp

end Setup

/-! ### One-layer recursions of the init and backprop vectors -/

namespace Setup

variable {k d n : ℕ} (S : Setup k d) {p : Coord k → ℝ}
  (hp : ∀ l : Fin (k + 1), l ≠ Fin.last k → ∀ κ, p (l, κ) = xstar k (l, κ))

include hp in
lemma rms_hInit_zero (hS : Hyp S) (z : Par k d n → ℝ) :
    rms (S.hInit p z 0) = S.c (0, .sigma) * rms fun i => ∑ a, z (.inl (i, a)) * S.x a := by
  have h : S.hInit p z 0 = fun i => S.c (0, .sigma) * ∑ a, z (.inl (i, a)) * S.x a := by
    funext i
    simp only [hInit, pre_zero, S.init_in hp hS.depth, mul_sum, mul_assoc]
  rw [h, rms_smul, abs_of_pos (hS.consts _)]

include hp in
/-- With the hidden weight's operator norm bounded, the init pre-activation grows by a constant factor per layer. -/
lemma rms_hInit_succ_le (hS : Hyp S) {L : NNReal} (hL : LipschitzWith L S.φ) (z : Par k d n → ℝ) {m : ℕ}
    (hm : m < k - 1)
    (hop : Programs.Stab.OpNormLe (fun i j => z (.inr (.inl (⟨m, hm⟩, i, j))) / Real.sqrt n) 8) :
    rms (S.hInit p z (m + 1)) ≤ 8 * S.c (hidL ⟨m, hm⟩, .sigma) * (|S.φ 0| + L * rms (S.hInit p z m)) := by
  have hc := hS.consts (hidL ⟨m, hm⟩, .sigma)
  have h : S.hInit p z (m + 1) = fun i => S.c (hidL ⟨m, hm⟩, .sigma) *
      ∑ j, z (.inr (.inl (⟨m, hm⟩, i, j))) / Real.sqrt n * S.φ (S.hInit p z m j) := by
    unfold hInit
    rw [S.pre_succ _ _ hm]
    funext i
    simp only [S.init_hid hp, mul_sum, mul_assoc]
  have h1 : rms (fun i => ∑ j, z (.inr (.inl (⟨m, hm⟩, i, j))) / Real.sqrt n * S.φ (S.hInit p z m j)) ≤
      8 * rms (S.φ ∘ S.hInit p z m) := rms_op_le (by norm_num) hop _
  rw [h, rms_smul, abs_of_pos hc]
  calc _ ≤ S.c (hidL ⟨m, hm⟩, .sigma) * (8 * (|S.φ 0| + L * rms (S.hInit p z m))) :=
        mul_le_mul_of_nonneg_left (h1.trans (mul_le_mul_of_nonneg_left (S.rms_phi_le hL _) (by norm_num))) hc.le
    _ = _ := by ring

omit hp in
lemma rms_bpR_zero_le (hS : Hyp S) {L : NNReal} (hL : LipschitzWith L S.φ) (p : Coord k → ℝ)
    (z : Par k d n → ℝ) :
    rms (S.bpR (S.init p z) 0) ≤
      L * (S.c (Fin.last k, .sigma) * (n : ℝ) ^ p (Fin.last k, .sigma)) * rms fun j => z (.inr (.inr j)) := by
  have h := rms_le_mul_rms (u := S.bpR (S.init p z) 0) (v := fun i => S.init p z (.inr (.inr i))) L.2
    fun i => by
      rw [bpR, abs_mul]
      exact (mul_le_mul_of_nonneg_left (S.abs_deriv_phi_le hL _) (abs_nonneg _)).trans_eq (mul_comm _ _)
  have e : (fun i => S.init p z (.inr (.inr i))) =
      fun i => (S.c (Fin.last k, .sigma) * (n : ℝ) ^ p (Fin.last k, .sigma)) * z (.inr (.inr i)) := rfl
  rw [e, rms_smul, abs_of_nonneg (mul_nonneg (hS.consts _).le (Real.rpow_nonneg (Nat.cast_nonneg n) _))] at h
  rwa [mul_assoc]

include hp in
/-- With the hidden weight's operator norm bounded, backprop grows by a constant factor per layer. -/
lemma rms_bpR_succ_le (hS : Hyp S) {L : NNReal} (hL : LipschitzWith L S.φ) (z : Par k d n → ℝ) {r : ℕ}
    (hr : r + 1 < k) (m : Fin (k - 1)) (hm : m.val = k - 2 - r)
    (hop : Programs.Stab.OpNormLe (fun i j => z (.inr (.inl (m, i, j))) / Real.sqrt n) 8) :
    rms (S.bpR (S.init p z) (r + 1)) ≤ L * (8 * S.c (hidL m, .sigma)) * rms (S.bpR (S.init p z) r) := by
  have hc := hS.consts (hidL m, .sigma)
  have hT := rms_op_le (C := 8) (by norm_num) (Programs.Stab.opNormLe_transpose hop) (S.bpR (S.init p z) r)
  have h : S.bpR (S.init p z) (r + 1) = fun i =>
      deriv S.φ (S.pre (S.init p z) (S.init p z) (k - 2 - r) i) * (S.c (hidL m, .sigma) *
        ∑ j, z (.inr (.inl (m, j, i))) / Real.sqrt n * S.bpR (S.init p z) r j) := by
    rcases m with ⟨m, hm'⟩
    simp only at hm
    subst hm
    funext i
    simp only [bpR, hr, ↓reduceDIte, S.init_hid hp, mul_sum, mul_assoc]
  rw [h]
  calc _ ≤ L * rms (fun i => S.c (hidL m, .sigma) *
          ∑ j, z (.inr (.inl (m, j, i))) / Real.sqrt n * S.bpR (S.init p z) r j) :=
        rms_le_mul_rms L.2 fun i => by
          rw [abs_mul]
          exact (mul_le_mul_of_nonneg_right (S.abs_deriv_phi_le hL _) (abs_nonneg _))
    _ = L * (S.c (hidL m, .sigma) *
          rms (fun i => ∑ j, z (.inr (.inl (m, j, i))) / Real.sqrt n * S.bpR (S.init p z) r j)) := by
        rw [rms_smul, abs_of_pos hc]
    _ ≤ L * (S.c (hidL m, .sigma) * (8 * rms (S.bpR (S.init p z) r))) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hT hc.le) L.2
    _ = _ := by ring

/-! ### One-layer recursion of a step's change

A step `Δ` from the init, θ₁ = θ₀ + Δ, with layer RMS at most `C n^μ` per layer. -/

omit hp in
lemma rms_pre_le (z : Par k d n → ℝ) (θ₁ : Par k d n → ℝ) (m : ℕ) :
    rms (S.pre θ₁ θ₁ m) ≤ rms (S.hInit p z m) + rms fun i => S.pre θ₁ θ₁ m i - S.hInit p z m i :=
  (rms_add_le (S.hInit p z m) fun i => S.pre θ₁ θ₁ m i - S.hInit p z m i).trans_eq' (by simp)

include hp in
lemma rms_change_zero_le (hS : Hyp S) (z : Par k d n → ℝ) {Δ : Par k d n → ℝ} {C : ℝ} (hC : 0 ≤ C)
    (hΔ : layerRms Δ 0 ≤ C * (n : ℝ) ^ p (0, .mu)) :
    rms (fun i => S.pre (S.init p z + Δ) (S.init p z + Δ) 0 i - S.hInit p z 0 i) ≤ C * d * rms S.x := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · rw [rms_width_zero]
    exact mul_nonneg (mul_nonneg hC (Nat.cast_nonneg d)) (rms_nonneg _)
  have h : (fun i => S.pre (S.init p z + Δ) (S.init p z + Δ) 0 i - S.hInit p z 0 i) =
      fun i => ∑ a, Δ (.inl (i, a)) * S.x a := by
    funext i
    simp only [hInit, pre_zero, Pi.add_apply, add_mul, sum_add_distrib]
    ring
  rw [h]
  exact rms_dstep_in_le hp hS.depth hn hC hΔ _

include hp in
lemma rms_change_succ_le (hS : Hyp S) {L : NNReal} (hL : LipschitzWith L S.φ) (z : Par k d n → ℝ) {m : ℕ}
    (hm : m < k - 1)
    (hop : Programs.Stab.OpNormLe (fun i j => z (.inr (.inl (⟨m, hm⟩, i, j))) / Real.sqrt n) 8)
    {Δ : Par k d n → ℝ} {C : ℝ} (hC : 0 ≤ C)
    (hΔ : layerRms Δ (hidL ⟨m, hm⟩) ≤ C * (n : ℝ) ^ p (hidL ⟨m, hm⟩, .mu)) :
    rms (fun i => S.pre (S.init p z + Δ) (S.init p z + Δ) (m + 1) i - S.hInit p z (m + 1) i) ≤
      C * (|S.φ 0| + L * rms (S.hInit p z m)) +
      L * (C + 8 * S.c (hidL ⟨m, hm⟩, .sigma)) *
        rms (fun i => S.pre (S.init p z + Δ) (S.init p z + Δ) m i - S.hInit p z m i) := by
  have hσ := (hS.consts (hidL ⟨m, hm⟩, .sigma)).le
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · rw [rms_width_zero]
    exact add_nonneg (mul_nonneg hC (add_nonneg (abs_nonneg _) (mul_nonneg L.2 (rms_nonneg _))))
      (mul_nonneg (mul_nonneg L.2 (add_nonneg hC (mul_nonneg (by norm_num) hσ))) (rms_nonneg _))
  set θ₁ := S.init p z + Δ with hθ₁
  set D : Fin n → ℝ := fun i => S.pre θ₁ θ₁ m i - S.hInit p z m i with hD
  have h : (fun i => S.pre θ₁ θ₁ (m + 1) i - S.hInit p z (m + 1) i) = fun i =>
      (∑ j, Δ (.inr (.inl (⟨m, hm⟩, i, j))) * S.φ (S.pre θ₁ θ₁ m j)) +
        S.c (hidL ⟨m, hm⟩, .sigma) * ∑ j, z (.inr (.inl (⟨m, hm⟩, i, j))) / Real.sqrt n *
          (S.φ (S.pre θ₁ θ₁ m j) - S.φ (S.hInit p z m j)) := by
    unfold hInit
    rw [S.pre_succ _ _ hm, S.pre_succ _ _ hm]
    funext i
    simp only [hθ₁, Pi.add_apply, S.init_hid hp, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun j _ => by ring
  have h1 := rms_dstep_hid_le hp hn ⟨m, hm⟩ hC hΔ (fun j => S.φ (S.pre θ₁ θ₁ m j))
  have h2 : rms (fun i => ∑ j, z (.inr (.inl (⟨m, hm⟩, i, j))) / Real.sqrt n *
      (S.φ (S.pre θ₁ θ₁ m j) - S.φ (S.hInit p z m j))) ≤
      8 * rms (fun j => S.φ (S.pre θ₁ θ₁ m j) - S.φ (S.hInit p z m j)) := rms_op_le (by norm_num) hop _
  have h3 := S.rms_phi_sub_le hL (S.pre θ₁ θ₁ m) (S.hInit p z m)
  have h4 := S.rms_pre_le (p := p) z θ₁ m
  have h5 := S.rms_phi_le hL (S.pre θ₁ θ₁ m)
  rw [h]
  refine (rms_add_le _ _).trans ?_
  rw [rms_smul, abs_of_nonneg hσ]
  calc _ ≤ C * rms (S.φ ∘ S.pre θ₁ θ₁ m) +
        S.c (hidL ⟨m, hm⟩, .sigma) * (8 * rms fun j => S.φ (S.pre θ₁ θ₁ m j) - S.φ (S.hInit p z m j)) :=
        add_le_add h1 (mul_le_mul_of_nonneg_left h2 hσ)
    _ ≤ C * (|S.φ 0| + L * (rms (S.hInit p z m) + rms D)) + S.c (hidL ⟨m, hm⟩, .sigma) * (8 * (L * rms D)) :=
        add_le_add (mul_le_mul_of_nonneg_left (h5.trans (add_le_add le_rfl (mul_le_mul_of_nonneg_left h4 L.2))) hC)
          (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h3 (by norm_num)) hσ)
    _ = _ := by ring

omit hp in
/-- The output change: the readout's step on the new activations plus its init times the activations' change. -/
lemma f1_sub_f0 (p : Coord k → ℝ) (z Δ : Par k d n → ℝ) :
    S.out (S.init p z + Δ) (S.init p z + Δ) 0 - S.f0 p z =
      (∑ j, Δ (.inr (.inr j)) * S.φ (S.pre (S.init p z + Δ) (S.init p z + Δ) (k - 1) j)) +
        ∑ j, S.init p z (.inr (.inr j)) *
          (S.φ (S.pre (S.init p z + Δ) (S.init p z + Δ) (k - 1) j) - S.φ (S.hInit p z (k - 1) j)) := by
  simp only [f0, out_eq]
  rw [← sum_sub_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  simp only [Pi.add_apply, hInit]
  ring

omit hp in
/-- `f1_sub_f0` with the init term written through the readout's coherence `coh`. -/
lemma f1_sub_f0_coh (p : Coord k → ℝ) (hn : 0 < n) (z : Par k d n → ℝ) :
    S.f1 p z - S.f0 p z = S.c (Fin.last k, .sigma) * (n : ℝ) ^ p (Fin.last k, .sigma) * (n * S.coh p z) +
      ∑ j, S.step p (S.init p z) (.inr (.inr j)) * S.φ (S.hStep p z (k - 1) j) := by
  have hcoh : (n : ℝ) * S.coh p z =
      ∑ j, z (.inr (.inr j)) * (S.φ (S.hStep p z (k - 1) j) - S.φ (S.hInit p z (k - 1) j)) := by
    have : (n : ℝ) ≠ 0 := (Nat.cast_pos.2 hn).ne'
    unfold coh
    field_simp
  rw [show S.f1 p z - S.f0 p z = _ from S.f1_sub_f0 p z (S.step p (S.init p z)), hcoh, Finset.mul_sum, add_comm]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [init, layer, hStep, θ1]
  ring

omit hp in
/-- The output's change is bounded by the hidden activation's size and change (readout exponents -1). -/
lemma abs_f1_sub_f0_le (hS : Hyp S) {L : NNReal} (hL : LipschitzWith L S.φ) (hσ : p (Fin.last k, .sigma) = -1)
    (hμ : p (Fin.last k, .mu) = -1) (z : Par k d n → ℝ) {Δ : Par k d n → ℝ} {C : ℝ} (hC : 0 ≤ C)
    (hΔ : layerRms Δ (Fin.last k) ≤ C * (n : ℝ) ^ p (Fin.last k, .mu)) :
    |S.out (S.init p z + Δ) (S.init p z + Δ) 0 - S.f0 p z| ≤
      C * (|S.φ 0| + L * (rms (S.hInit p z (k - 1)) +
        rms fun i => S.pre (S.init p z + Δ) (S.init p z + Δ) (k - 1) i - S.hInit p z (k - 1) i)) +
      S.c (Fin.last k, .sigma) * rms (fun j => z (.inr (.inr j))) *
        (L * rms fun i => S.pre (S.init p z + Δ) (S.init p z + Δ) (k - 1) i - S.hInit p z (k - 1) i) := by
  set θ₁ := S.init p z + Δ
  have h1 := abs_dstep_out_le hS.depth hμ hC hΔ fun j => S.φ (S.pre θ₁ θ₁ (k - 1) j)
  have h2 := S.abs_dinit_out_le hS hσ z fun j => S.φ (S.pre θ₁ θ₁ (k - 1) j) - S.φ (S.hInit p z (k - 1) j)
  have h3 := S.rms_phi_sub_le hL (S.pre θ₁ θ₁ (k - 1)) (S.hInit p z (k - 1))
  have h4 := S.rms_pre_le (p := p) z θ₁ (k - 1)
  have h5 := S.rms_phi_le hL (S.pre θ₁ θ₁ (k - 1))
  rw [f1_sub_f0]
  calc _ ≤ _ := abs_add_le _ _
    _ ≤ C * rms (S.φ ∘ S.pre θ₁ θ₁ (k - 1)) +
        S.c (Fin.last k, .sigma) * rms (fun j => z (.inr (.inr j))) *
          rms fun j => S.φ (S.pre θ₁ θ₁ (k - 1) j) - S.φ (S.hInit p z (k - 1) j) := add_le_add h1 h2
    _ ≤ _ := add_le_add
        (mul_le_mul_of_nonneg_left (h5.trans (add_le_add le_rfl (mul_le_mul_of_nonneg_left h4 L.2))) hC)
        (mul_le_mul_of_nonneg_left h3 (mul_nonneg (hS.consts _).le (rms_nonneg _)))

end Setup

end TensorEngine.Soundness
