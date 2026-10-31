/- Deterministic bounds for the executed MLP at x*: RMS under sums and operator-norm / Frobenius products, the
   layers' init and step entries, and the one-layer recursions of the init, backprop and step-change vectors. -/
import Mathlib.Analysis.InnerProductSpace.PiL2
import TensorEngine.Soundness.Grad
import TensorEngine.Soundness.Vec
import TensorEngine.Proofs.Programs.Stability.Basic

open Finset

noncomputable section

namespace TensorEngine.Soundness

/-! ### RMS of sums and products -/

section Rms

variable {w : ℕ}

lemma rms_add_le (u v : Fin w → ℝ) : rms (fun i => u i + v i) ≤ rms u + rms v := by
  have key : ∀ v : Fin w → ℝ,
      rms v = ‖(WithLp.toLp 2 v : EuclideanSpace ℝ (Fin w))‖ / Real.sqrt w := by
    intro v
    rw [EuclideanSpace.norm_eq, rms, Real.sqrt_div (sum_nonneg fun _ _ => sq_nonneg _)]
    simp only [Real.norm_eq_abs, sq_abs]
  rw [key, key, key, ← add_div]
  refine div_le_div_of_nonneg_right ?_ (Real.sqrt_nonneg _)
  exact norm_add_le (WithLp.toLp 2 u : EuclideanSpace ℝ (Fin w)) (WithLp.toLp 2 v)

lemma rms_mono {u v : Fin w → ℝ} (h : ∀ i, |u i| ≤ |v i|) : rms u ≤ rms v :=
  Real.sqrt_le_sqrt (div_le_div_of_nonneg_right
    (sum_le_sum fun i _ => sq_le_sq.2 (h i)) (Nat.cast_nonneg w))

lemma rms_le_mul_rms {u v : Fin w → ℝ} {M : ℝ} (hM : 0 ≤ M) (h : ∀ i, |u i| ≤ M * |v i|) :
    rms u ≤ M * rms v := by
  have := rms_mono (u := u) (v := fun i => M * v i) fun i => by simpa [abs_mul, abs_of_nonneg hM] using h i
  rwa [rms_smul, abs_of_nonneg hM] at this

lemma rms_width_zero (v : Fin 0 → ℝ) : rms v = 0 := by
  simp [rms]

lemma rms_fin_one (v : Fin 1 → ℝ) : rms v = |v 0| := by
  simp [rms, Real.sqrt_sq_eq_abs]

/-- A matrix of operator norm ≤ C scales RMS by at most C. -/
lemma rms_op_le {A : Fin w → Fin w → ℝ} {C : ℝ} (hC : 0 ≤ C) (h : Programs.Stab.OpNormLe A C)
    (v : Fin w → ℝ) : rms (fun i => ∑ j, A i j * v j) ≤ C * rms v := by
  calc rms (fun i => ∑ j, A i j * v j) ≤ rms (fun i => C * v i) :=
        Real.sqrt_le_sqrt (div_le_div_of_nonneg_right (by simpa [mul_pow, ← mul_sum] using h v)
          (Nat.cast_nonneg w))
    _ = C * rms v := by rw [rms_smul, abs_of_nonneg hC]

/-- Frobenius bound: Σ A² ≤ M² a b gives RMS gain ≤ M b. -/
lemma rms_frob_le {a b : ℕ} (ha : 0 < a) (A : Fin a → Fin b → ℝ) (v : Fin b → ℝ) {M : ℝ} (hM : 0 ≤ M)
    (hA : ∑ i, ∑ j, A i j ^ 2 ≤ M ^ 2 * (a * b)) : rms (fun i => ∑ j, A i j * v j) ≤ M * b * rms v := by
  refine (rms_matVec_le ha A v).trans (mul_le_mul_of_nonneg_right ?_ (rms_nonneg v))
  have ha' : (0 : ℝ) < a := Nat.cast_pos.2 ha
  refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
  rw [div_le_iff₀ ha']
  have hb : (0 : ℝ) ≤ b := Nat.cast_nonneg b
  calc (∑ i, ∑ j, A i j ^ 2) * b ≤ M ^ 2 * (a * b) * b := mul_le_mul_of_nonneg_right hA hb
    _ = (M * b) ^ 2 * a := by ring

/-- Cauchy–Schwarz for a dot product. -/
lemma abs_dot_le (a u : Fin w → ℝ) {M : ℝ} (hM : 0 ≤ M) (ha : ∑ j, a j ^ 2 ≤ M ^ 2 * (1 * w)) :
    |∑ j, a j * u j| ≤ M * w * rms u := by
  have := rms_frob_le (a := 1) one_pos (fun _ j => a j) u hM (by simpa using ha)
  simpa [rms_fin_one] using this

lemma sum_sq_eq_rms (v : Fin w → ℝ) : ∑ i, v i ^ 2 = rms v ^ 2 * w := by
  rcases Nat.eq_zero_or_pos w with rfl | hw
  · simp
  · rw [rms_sq, div_mul_cancel₀ _ (Nat.cast_pos.2 hw).ne']

end Rms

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

private lemma layer_inl (x : Fin n × Fin d) : layer (.inl x : Par k d n) = 0 := rfl

private lemma layer_hid (m : Fin (k - 1)) (i j : Fin n) : layer (.inr (.inl (m, i, j)) : Par k d n) = hidL m := rfl

private lemma layer_out (j : Fin n) : layer (.inr (.inr j) : Par k d n) = Fin.last k := rfl

private lemma sum_entries (l : Fin (k + 1)) (f : Par k d n → ℝ) :
    ∑ e ∈ entries l, f e =
      (if (0 : Fin (k + 1)) = l then ∑ i, ∑ a, f (.inl (i, a)) else 0) +
      (∑ m : Fin (k - 1), if hidL m = l then ∑ i, ∑ j, f (.inr (.inl (m, i, j))) else 0) +
      (if Fin.last k = l then ∑ j, f (.inr (.inr j)) else 0) := by
  simp only [entries, sum_filter, Fintype.sum_sum_type, Fintype.sum_prod_type]
  simp only [layer_inl, layer_hid, layer_out, add_assoc]
  congr 1
  · by_cases h : (0 : Fin (k + 1)) = l <;> simp [h]
  congr 1
  · refine sum_congr rfl fun m _ => ?_
    by_cases h : hidL m = l <;> simp [h]
  · by_cases h : Fin.last k = l <;> simp [h]

lemma hidL_ne_zero' (m : Fin (k - 1)) : hidL m ≠ 0 := by
  simp [hidL, Fin.ext_iff]

lemma hidL_ne_last' (m : Fin (k - 1)) : hidL m ≠ Fin.last k := by
  have := m.isLt
  simp [hidL, Fin.ext_iff]
  omega

private lemma sum_entries_in (hk : 1 ≤ k) (f : Par k d n → ℝ) :
    ∑ e ∈ entries (0 : Fin (k + 1)), f e = ∑ i, ∑ a, f (.inl (i, a)) := by
  have h2 : Fin.last k ≠ (0 : Fin (k + 1)) := by
    simp [Fin.ext_iff]
    omega
  simp [sum_entries, hidL_ne_zero', h2]

private lemma sum_entries_hid (m : Fin (k - 1)) (f : Par k d n → ℝ) :
    ∑ e ∈ entries (hidL m), f e = ∑ i, ∑ j, f (.inr (.inl (m, i, j))) := by
  have hinj : ∀ m' : Fin (k - 1), hidL m' = hidL m ↔ m' = m := fun m' => by
    simp [hidL, Fin.ext_iff]
  simp [sum_entries, (hidL_ne_zero' m).symm, (hidL_ne_last' m).symm, hinj]

private lemma sum_entries_out (hk : 1 ≤ k) (f : Par k d n → ℝ) :
    ∑ e ∈ entries (Fin.last k), f e = ∑ j, f (.inr (.inr j)) := by
  have h1 : (0 : Fin (k + 1)) ≠ Fin.last k := by
    simp [Fin.ext_iff]
    omega
  simp [sum_entries, h1, hidL_ne_last']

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

lemma abs_phi_le (hS : Hyp S) {L : NNReal} (hL : LipschitzWith L S.φ) (t : ℝ) : |S.φ t| ≤ L * |t| := by
  simpa [Real.dist_eq, hS.odd.map_zero] using hL.dist_le_mul t 0

lemma abs_phi_sub_le {L : NNReal} (hL : LipschitzWith L S.φ) (a b : ℝ) : |S.φ a - S.φ b| ≤ L * |a - b| := by
  simpa [Real.dist_eq] using hL.dist_le_mul a b

lemma abs_deriv_phi_le {L : NNReal} (hL : LipschitzWith L S.φ) (t : ℝ) : |deriv S.φ t| ≤ L := by
  simpa using norm_deriv_le_of_lipschitz (x₀ := t) hL

lemma rms_phi_le (hS : Hyp S) {L : NNReal} (hL : LipschitzWith L S.φ) {w : ℕ} (v : Fin w → ℝ) :
    rms (S.φ ∘ v) ≤ L * rms v :=
  rms_le_mul_rms L.2 fun i => S.abs_phi_le hS hL (v i)

lemma rms_phi_sub_le {L : NNReal} (hL : LipschitzWith L S.φ) {w : ℕ} (u v : Fin w → ℝ) :
    rms (fun i => S.φ (u i) - S.φ (v i)) ≤ L * rms (fun i => u i - v i) :=
  rms_le_mul_rms L.2 fun i => S.abs_phi_sub_le hL (u i) (v i)

end Setup

lemma xstar_zero_sigma (k : ℕ) : xstar k (0, .sigma) = 0 := by simp [xstar, xstarQ]

lemma xstar_zero_mu (k : ℕ) : xstar k (0, .mu) = 0 := by simp [xstar, xstarQ]

lemma xstar_hid_sigma {k : ℕ} (m : Fin (k - 1)) : xstar k (hidL m, .sigma) = -1 / 2 := by
  simp [xstar, xstarQ, hidL_ne_zero', hidL_ne_last']

lemma xstar_hid_mu {k : ℕ} (m : Fin (k - 1)) : xstar k (hidL m, .mu) = -1 := by
  simp [xstar, xstarQ, hidL_ne_zero']

lemma xstar_last_mu {k : ℕ} (hk : 1 ≤ k) : xstar k (Fin.last k, .mu) = -1 := by
  have : Fin.last k ≠ 0 := by
    simp [Fin.ext_iff]
    omega
  simp [xstar, xstarQ, this]

lemma xstar_last_sigma {k : ℕ} (hk : 1 ≤ k) : xstar k (Fin.last k, .sigma) = -1 := by
  have : Fin.last k ≠ 0 := by
    simp [Fin.ext_iff]
    omega
  simp [xstar, xstarQ, this]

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
  rw [hp _ (hidL_ne_last' m), xstar_hid_sigma, show (-1 / 2 : ℝ) = -(1 / 2) by ring,
    Real.rpow_neg (Nat.cast_nonneg n), ← Real.sqrt_eq_rpow]
  ring

lemma step_in_sq (hS : Hyp S) (θ : Par k d n → ℝ) :
    ∑ i, ∑ a, S.step p θ (.inl (i, a)) ^ 2 ≤ S.c (0, .mu) ^ 2 * (n * d) := by
  have h0 : (0 : Fin (k + 1)) ≠ Fin.last k := by
    simp [Fin.ext_iff]
    have := hS.depth
    omega
  have := S.layerRms_step_le hS p θ 0
  rw [hp 0 h0, xstar_zero_mu, Real.rpow_zero, mul_one] at this
  exact sq_sum_in_le hS.depth _ this

lemma step_hid_sq (hS : Hyp S) (θ : Par k d n → ℝ) (m : Fin (k - 1)) :
    ∑ i, ∑ j, S.step p θ (.inr (.inl (m, i, j))) ^ 2 ≤ (S.c (hidL m, .mu) * (n : ℝ) ^ (-1 : ℝ)) ^ 2 * (n * n) := by
  have := S.layerRms_step_le hS p θ (hidL m)
  rw [hp _ (hidL_ne_last' m), xstar_hid_mu] at this
  exact sq_sum_hid_le m _ this

omit hp in
lemma step_out_sq (hS : Hyp S) (θ : Par k d n → ℝ) :
    ∑ j, S.step p θ (.inr (.inr j)) ^ 2 ≤ (S.c (Fin.last k, .mu) * (n : ℝ) ^ p (Fin.last k, .mu)) ^ 2 * (1 * n) :=
  sq_sum_out_le hS.depth _ (S.layerRms_step_le hS p θ (Fin.last k))

lemma rms_dstep_in_le (hS : Hyp S) (hn : 0 < n) (θ : Par k d n → ℝ) (v : Fin d → ℝ) :
    rms (fun i => ∑ a, S.step p θ (.inl (i, a)) * v a) ≤ S.c (0, .mu) * d * rms v :=
  rms_frob_le hn _ v (hS.consts _).le (S.step_in_sq hp hS θ)

lemma rms_dstep_hid_le (hS : Hyp S) (hn : 0 < n) (θ : Par k d n → ℝ) (m : Fin (k - 1)) (v : Fin n → ℝ) :
    rms (fun i => ∑ j, S.step p θ (.inr (.inl (m, i, j))) * v j) ≤ S.c (hidL m, .mu) * rms v := by
  have hc := (hS.consts (hidL m, .mu)).le
  have h := rms_frob_le hn _ v (mul_nonneg hc (Real.rpow_nonneg (Nat.cast_nonneg n) _)) (S.step_hid_sq hp hS θ m)
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  rwa [mul_assoc (S.c _), mul_assoc, Real.rpow_neg_one, inv_mul_cancel₀ hn'.ne', one_mul] at h

omit hp in
lemma abs_dstep_out_le (hS : Hyp S) (hμ : p (Fin.last k, .mu) = -1) (θ : Par k d n → ℝ) (v : Fin n → ℝ) :
    |∑ j, S.step p θ (.inr (.inr j)) * v j| ≤ S.c (Fin.last k, .mu) * rms v := by
  have hc := (hS.consts (Fin.last k, .mu)).le
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simpa using mul_nonneg hc (rms_nonneg v)
  have h := abs_dot_le (fun j => S.step p θ (.inr (.inr j))) v
    (mul_nonneg hc (Real.rpow_nonneg (Nat.cast_nonneg n) (p (Fin.last k, .mu)))) (S.step_out_sq hS θ)
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  rwa [hμ, mul_assoc (S.c _), mul_assoc, Real.rpow_neg_one, inv_mul_cancel₀ hn'.ne', one_mul] at h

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
    rms (S.hInit p z (m + 1)) ≤ 8 * S.c (hidL ⟨m, hm⟩, .sigma) * L * rms (S.hInit p z m) := by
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
  calc _ ≤ S.c (hidL ⟨m, hm⟩, .sigma) * (8 * (L * rms (S.hInit p z m))) :=
        mul_le_mul_of_nonneg_left (h1.trans (mul_le_mul_of_nonneg_left (S.rms_phi_le hS hL _) (by norm_num))) hc.le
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

/-! ### One-layer recursion of the step's change -/

omit hp in
lemma rms_hStep_le (z : Par k d n → ℝ) (m : ℕ) :
    rms (S.hStep p z m) ≤ rms (S.hInit p z m) + rms fun i => S.hStep p z m i - S.hInit p z m i :=
  (rms_add_le (S.hInit p z m) fun i => S.hStep p z m i - S.hInit p z m i).trans_eq' (by simp)

include hp in
lemma rms_change_zero_le (hS : Hyp S) (z : Par k d n → ℝ) :
    rms (fun i => S.hStep p z 0 i - S.hInit p z 0 i) ≤ S.c (0, .mu) * d * rms S.x := by
  have hc := (hS.consts (0, .mu)).le
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · rw [rms_width_zero]
    exact mul_nonneg (mul_nonneg hc (Nat.cast_nonneg d)) (rms_nonneg _)
  have h : (fun i => S.hStep p z 0 i - S.hInit p z 0 i) =
      fun i => ∑ a, S.step p (S.init p z) (.inl (i, a)) * S.x a := by
    funext i
    simp only [hStep, hInit, θ1, pre_zero, Pi.add_apply, add_mul, sum_add_distrib]
    ring
  rw [h]
  exact S.rms_dstep_in_le hp hS hn _ _

include hp in
lemma rms_change_succ_le (hS : Hyp S) {L : NNReal} (hL : LipschitzWith L S.φ) (z : Par k d n → ℝ) {m : ℕ}
    (hm : m < k - 1)
    (hop : Programs.Stab.OpNormLe (fun i j => z (.inr (.inl (⟨m, hm⟩, i, j))) / Real.sqrt n) 8) :
    rms (fun i => S.hStep p z (m + 1) i - S.hInit p z (m + 1) i) ≤
      S.c (hidL ⟨m, hm⟩, .mu) * L * rms (S.hInit p z m) +
      L * (S.c (hidL ⟨m, hm⟩, .mu) + 8 * S.c (hidL ⟨m, hm⟩, .sigma)) *
        rms (fun i => S.hStep p z m i - S.hInit p z m i) := by
  have hμ := (hS.consts (hidL ⟨m, hm⟩, .mu)).le
  have hσ := (hS.consts (hidL ⟨m, hm⟩, .sigma)).le
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · rw [rms_width_zero]
    exact add_nonneg (mul_nonneg (mul_nonneg hμ L.2) (rms_nonneg _))
      (mul_nonneg (mul_nonneg L.2 (add_nonneg hμ (mul_nonneg (by norm_num) hσ))) (rms_nonneg _))
  set D : Fin n → ℝ := fun i => S.hStep p z m i - S.hInit p z m i with hD
  have h : (fun i => S.hStep p z (m + 1) i - S.hInit p z (m + 1) i) = fun i =>
      (∑ j, S.step p (S.init p z) (.inr (.inl (⟨m, hm⟩, i, j))) * S.φ (S.hStep p z m j)) +
        S.c (hidL ⟨m, hm⟩, .sigma) * ∑ j, z (.inr (.inl (⟨m, hm⟩, i, j))) / Real.sqrt n *
          (S.φ (S.hStep p z m j) - S.φ (S.hInit p z m j)) := by
    unfold hStep hInit
    rw [S.pre_succ _ _ hm, S.pre_succ _ _ hm]
    funext i
    simp only [θ1, Pi.add_apply, S.init_hid hp, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun j _ => by ring
  have h1 := S.rms_dstep_hid_le hp hS hn (S.init p z) ⟨m, hm⟩ (fun j => S.φ (S.hStep p z m j))
  have h2 : rms (fun i => ∑ j, z (.inr (.inl (⟨m, hm⟩, i, j))) / Real.sqrt n *
      (S.φ (S.hStep p z m j) - S.φ (S.hInit p z m j))) ≤
      8 * rms (fun j => S.φ (S.hStep p z m j) - S.φ (S.hInit p z m j)) := rms_op_le (by norm_num) hop _
  have h3 := S.rms_phi_sub_le hL (S.hStep p z m) (S.hInit p z m)
  have h4 := S.rms_hStep_le (p := p) z m
  have h5 := S.rms_phi_le hS hL (S.hStep p z m)
  rw [h]
  refine (rms_add_le _ _).trans ?_
  rw [rms_smul, abs_of_nonneg hσ]
  calc _ ≤ S.c (hidL ⟨m, hm⟩, .mu) * rms (S.φ ∘ S.hStep p z m) +
        S.c (hidL ⟨m, hm⟩, .sigma) * (8 * rms fun j => S.φ (S.hStep p z m j) - S.φ (S.hInit p z m j)) :=
        add_le_add h1 (mul_le_mul_of_nonneg_left h2 hσ)
    _ ≤ S.c (hidL ⟨m, hm⟩, .mu) * (L * (rms (S.hInit p z m) + rms D)) +
        S.c (hidL ⟨m, hm⟩, .sigma) * (8 * (L * rms D)) :=
        add_le_add (mul_le_mul_of_nonneg_left (h5.trans (mul_le_mul_of_nonneg_left h4 L.2)) hμ)
          (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h3 (by norm_num)) hσ)
    _ = _ := by ring

omit hp in
/-- The output's change is bounded by the hidden activation's size and change (readout exponents -1). -/
lemma abs_f1_sub_f0_le (hS : Hyp S) {L : NNReal} (hL : LipschitzWith L S.φ) (hσ : p (Fin.last k, .sigma) = -1)
    (hμ : p (Fin.last k, .mu) = -1) (z : Par k d n → ℝ) :
    |S.f1 p z - S.f0 p z| ≤
      S.c (Fin.last k, .mu) * (L * (rms (S.hInit p z (k - 1)) +
        rms fun i => S.hStep p z (k - 1) i - S.hInit p z (k - 1) i)) +
      S.c (Fin.last k, .sigma) * rms (fun j => z (.inr (.inr j))) *
        (L * rms fun i => S.hStep p z (k - 1) i - S.hInit p z (k - 1) i) := by
  have h : S.f1 p z - S.f0 p z =
      (∑ j, S.step p (S.init p z) (.inr (.inr j)) * S.φ (S.hStep p z (k - 1) j)) +
        ∑ j, S.init p z (.inr (.inr j)) * (S.φ (S.hStep p z (k - 1) j) - S.φ (S.hInit p z (k - 1) j)) := by
    simp only [f1, f0, out_eq]
    rw [← sum_sub_distrib, ← sum_add_distrib]
    refine sum_congr rfl fun j _ => ?_
    simp only [θ1, Pi.add_apply, hStep, hInit]
    ring
  have h1 := S.abs_dstep_out_le hS hμ (S.init p z) fun j => S.φ (S.hStep p z (k - 1) j)
  have h2 := S.abs_dinit_out_le hS hσ z fun j => S.φ (S.hStep p z (k - 1) j) - S.φ (S.hInit p z (k - 1) j)
  have h3 := S.rms_phi_sub_le hL (S.hStep p z (k - 1)) (S.hInit p z (k - 1))
  have h4 := S.rms_hStep_le (p := p) z (k - 1)
  have h5 := S.rms_phi_le hS hL (S.hStep p z (k - 1))
  rw [h]
  calc _ ≤ _ := abs_add_le _ _
    _ ≤ S.c (Fin.last k, .mu) * rms (S.φ ∘ S.hStep p z (k - 1)) +
        S.c (Fin.last k, .sigma) * rms (fun j => z (.inr (.inr j))) *
          rms fun j => S.φ (S.hStep p z (k - 1) j) - S.φ (S.hInit p z (k - 1) j) := add_le_add h1 h2
    _ ≤ _ := add_le_add
        (mul_le_mul_of_nonneg_left (h5.trans (mul_le_mul_of_nonneg_left h4 L.2)) (hS.consts _).le)
        (mul_le_mul_of_nonneg_left h3 (mul_nonneg (hS.consts _).le (rms_nonneg _)))

end Setup

end TensorEngine.Soundness
