/- The executed MLP's exact algebra at x*: the init is congruent and scales by layer, each layer's gradient RMS,
   the step's size, every weight's local action under normalised SGD and Adam, and the invariance of the
   non-readout trajectory to the readout's scale and the loss (up to the sign of ℓ'). -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Basic.Real.Sign
import TensorEngine.Proofs.Programs.Training.Adam
import TensorEngine.Soundness.GradBasic
import TensorEngine.Soundness.Vec

open Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs.Training (adamDir adamDir_scale)

namespace Setup

variable {k d : ℕ} (S : Setup k d)

/-! ### Init: congruence and scaling -/

private lemma pre_congr {n : ℕ} {θ θ' : Par k d n → ℝ} (m : ℕ) (h : ∀ e, (layer e).val ≤ m → θ e = θ' e) :
    S.pre θ θ m = S.pre θ' θ' m := by
  induction m with
  | zero =>
    funext i
    simp only [pre, Ops.linear_apply]
    exact congrArg (· * 1) (Finset.sum_congr rfl fun a _ => by rw [h (.inl (i, a)) (by simp [layer])])
  | succ m ih =>
    have ih' := ih fun e he => h e (by omega)
    funext i
    by_cases hm : m < k - 1
    · simp only [pre, hm, ↓reduceDIte, Ops.linear_apply, ih']
      refine congrArg (· * 1) (Finset.sum_congr rfl fun j _ => ?_)
      rw [h (.inr (.inl (⟨m, hm⟩, i, j))) (by simp [layer])]
    · simp [pre, hm]

private lemma init_congr {n : ℕ} {p q : Coord k → ℝ} (z : Par k d n → ℝ) (e : Par k d n)
    (h : p (layer e, .sigma) = q (layer e, .sigma)) : S.init p z e = S.init q z e := by
  simp [init, h]

private lemma init_scale {n : ℕ} (p q : Coord k → ℝ) (hn : 0 < n) (z : Par k d n → ℝ) (e : Par k d n) :
    S.init p z e = (n : ℝ) ^ (p (layer e, .sigma) - q (layer e, .sigma)) * S.init q z e := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have : (n : ℝ) ^ q (layer e, .sigma) ≠ 0 := (Real.rpow_pos_of_pos hn' _).ne'
  simp only [init, Real.rpow_sub hn']
  field_simp

/-- Init pre-activation m depends only on the init exponents of layers ≤ m. -/
lemma hInit_congr {p q : Coord k → ℝ} (m : ℕ) (h : ∀ l : Fin (k + 1), l.val ≤ m → p (l, .sigma) = q (l, .sigma))
    {n : ℕ} (z : Par k d n → ℝ) : S.hInit p z m = S.hInit q z m :=
  S.pre_congr m fun e he => S.init_congr z e (h _ he)

/-- Init pre-activation m scales with its own layer's σ exponent. -/
lemma hInit_scale {p q : Coord k → ℝ} (m : ℕ) (hm : m < k)
    (h : ∀ l : Fin (k + 1), l.val < m → p (l, .sigma) = q (l, .sigma)) {n : ℕ} (hn : 0 < n)
    (z : Par k d n → ℝ) :
    S.hInit p z m = fun i =>
      (n : ℝ) ^ (p (⟨m, by omega⟩, .sigma) - q (⟨m, by omega⟩, .sigma)) * S.hInit q z m i := by
  funext i
  cases m with
  | zero =>
    simp only [hInit, pre, Ops.linear_apply, mul_one, Finset.mul_sum]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [S.init_scale p q hn z (.inl (i, a)), mul_assoc]
    rfl
  | succ m =>
    have hm' : m < k - 1 := by omega
    have hc := S.hInit_congr (p := p) (q := q) m (fun l hl => h l (by omega)) z
    simp only [hInit, pre, hm', ↓reduceDIte, Ops.linear_apply, mul_one, Finset.mul_sum] at hc ⊢
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hc, S.init_scale p q hn z (.inr (.inl (⟨m, hm'⟩, i, j))), mul_assoc]
    rfl

/-- The init output scales with the readout's σ exponent (false at k = 0, where W_in is the readout). -/
lemma f0_scale {p q : Coord k → ℝ} (hk : 1 ≤ k)
    (h : ∀ l : Fin (k + 1), l ≠ Fin.last k → p (l, .sigma) = q (l, .sigma))
    {n : ℕ} (hn : 0 < n) (z : Par k d n → ℝ) :
    S.f0 p z = (n : ℝ) ^ (p (Fin.last k, .sigma) - q (Fin.last k, .sigma)) * S.f0 q z := by
  have hc : S.hInit p z (k - 1) = S.hInit q z (k - 1) :=
    S.hInit_congr (k - 1) (fun l hl => h l (Fin.ne_of_val_ne (by simp only [Fin.val_last]; omega))) z
  simp only [f0, out, Ops.linear_apply, mul_one, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  have hc' : S.pre (S.init p z) (S.init p z) (k - 1) = S.pre (S.init q z) (S.init q z) (k - 1) := hc
  rw [hc', S.init_scale p q hn z (.inr (.inr j)), mul_assoc]
  rfl

/-- A nonzero linear loss keeps `Hyp`. -/
lemma hyp_withLinLoss (hS : Hyp S) {s : ℝ} (hs : s ≠ 0) : Hyp (S.withLinLoss s) where
  depth := hS.depth
  input := hS.input
  mono := hS.mono
  odd := hS.odd
  smooth := hS.smooth
  derivNull := hS.derivNull
  lip := hS.lip
  lipDeriv := hS.lipDeriv
  loss := contDiff_const.mul contDiff_id
  loss0 := by simpa [withLinLoss] using hs
  lossNull := by simp [withLinLoss, hs]
  consts := hS.consts
  eps := hS.eps

end Setup

/-! ### Layer sums -/

section Entries

variable {k d n : ℕ}

private lemma layer_inl (x : Fin n × Fin d) : layer (.inl x : Par k d n) = 0 := rfl

private lemma layer_hid (m : Fin (k - 1)) (i j : Fin n) : layer (.inr (.inl (m, i, j)) : Par k d n) = hidL m := rfl

private lemma layer_out (j : Fin n) : layer (.inr (.inr j) : Par k d n) = Fin.last k := rfl

private lemma sum_entries (l : Fin (k + 1)) (f : Par k d n → ℝ) :
    ∑ e ∈ entries l, f e =
      (if (0 : Fin (k + 1)) = l then ∑ i, ∑ a, f (.inl (i, a)) else 0) +
      (∑ m : Fin (k - 1), if hidL m = l then ∑ i, ∑ j, f (.inr (.inl (m, i, j))) else 0) +
      (if Fin.last k = l then ∑ j, f (.inr (.inr j)) else 0) := by
  simp only [entries, Finset.sum_filter, Fintype.sum_sum_type, Fintype.sum_prod_type]
  simp only [layer_inl, layer_hid, layer_out, add_assoc]
  congr 1
  · by_cases h : (0 : Fin (k + 1)) = l <;> simp [h]
  congr 1
  · refine Finset.sum_congr rfl fun m _ => ?_
    by_cases h : hidL m = l <;> simp [h]
  · by_cases h : Fin.last k = l <;> simp [h]

private lemma hidL_ne_zero (m : Fin (k - 1)) : hidL m ≠ 0 := by
  simp [hidL, Fin.ext_iff]

private lemma hidL_ne_last (m : Fin (k - 1)) : hidL m ≠ Fin.last k := by
  have := m.isLt
  simp [hidL, Fin.ext_iff]
  omega

private lemma sum_entries_in (hk : 1 ≤ k) (f : Par k d n → ℝ) :
    ∑ e ∈ entries (0 : Fin (k + 1)), f e = ∑ i, ∑ a, f (.inl (i, a)) := by
  have h2 : Fin.last k ≠ (0 : Fin (k + 1)) := by
    simp [Fin.ext_iff]
    omega
  simp [sum_entries, hidL_ne_zero, h2]

private lemma sum_entries_hid (m : Fin (k - 1)) (f : Par k d n → ℝ) :
    ∑ e ∈ entries (hidL m), f e = ∑ i, ∑ j, f (.inr (.inl (m, i, j))) := by
  have h1 : (0 : Fin (k + 1)) ≠ hidL m := (hidL_ne_zero m).symm
  have h2 : Fin.last k ≠ hidL m := (hidL_ne_last m).symm
  have hinj : ∀ m' : Fin (k - 1), hidL m' = hidL m ↔ m' = m := fun m' => by
    simp [hidL, Fin.ext_iff]
  simp [sum_entries, h1, h2, hinj]

private lemma sum_entries_out (hk : 1 ≤ k) (f : Par k d n → ℝ) :
    ∑ e ∈ entries (Fin.last k), f e = ∑ j, f (.inr (.inr j)) := by
  have h1 : (0 : Fin (k + 1)) ≠ Fin.last k := by
    simp [Fin.ext_iff]
    omega
  simp [sum_entries, h1, hidL_ne_last]

private lemma layerRms_in (hk : 1 ≤ k) (f : Par k d n → ℝ) :
    layerRms f 0 = Real.sqrt ((∑ i, ∑ a, f (.inl (i, a)) ^ 2) / ((n : ℝ) * d)) := by
  have hc : (((entries (0 : Fin (k + 1)) : Finset (Par k d n)).card : ℕ) : ℝ) = n * d := by
    rw [Finset.cast_card, sum_entries_in hk]
    simp
  rw [layerRms, hc, sum_entries_in hk]

private lemma layerRms_hid (m : Fin (k - 1)) (f : Par k d n → ℝ) :
    layerRms f (hidL m) = Real.sqrt ((∑ i, ∑ j, f (.inr (.inl (m, i, j))) ^ 2) / ((n : ℝ) * n)) := by
  have hc : (((entries (hidL m) : Finset (Par k d n)).card : ℕ) : ℝ) = n * n := by
    rw [Finset.cast_card, sum_entries_hid]
    simp
  rw [layerRms, hc, sum_entries_hid]

private lemma layerRms_out (hk : 1 ≤ k) (f : Par k d n → ℝ) :
    layerRms f (Fin.last k) = Real.sqrt ((∑ j, f (.inr (.inr j)) ^ 2) / n) := by
  have hc : (((entries (Fin.last k) : Finset (Par k d n)).card : ℕ) : ℝ) = n := by
    rw [Finset.cast_card, sum_entries_out hk]
    simp
  rw [layerRms, hc, sum_entries_out hk]

end Entries

/-! ### Gradient RMS -/

private lemma sqrt_outer {a b : ℕ} (c : ℝ) (u : Fin a → ℝ) (v : Fin b → ℝ) :
    Real.sqrt ((∑ i, ∑ j, (c * (u i * v j)) ^ 2) / ((a : ℝ) * b)) = |c| * rms u * rms v := by
  have h : ∑ i, ∑ j, (c * (u i * v j)) ^ 2 = c ^ 2 * ((∑ i, u i ^ 2) * ∑ j, v j ^ 2) := by
    rw [Finset.sum_mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [h, rms, rms, ← Real.sqrt_sq_eq_abs, ← Real.sqrt_mul (sq_nonneg _),
    ← Real.sqrt_mul (by positivity)]
  congr 1
  rw [mul_assoc, mul_div_mul_comm]
  ring

private lemma abs_adamDir_le_one {ε : ℝ} (hε : 0 ≤ ε) (g : ℝ) : |adamDir ε g| ≤ 1 := by
  unfold adamDir
  rw [abs_div, abs_of_nonneg (add_nonneg (abs_nonneg g) hε)]
  exact div_le_one_of_le₀ (by linarith) (add_nonneg (abs_nonneg g) hε)

private lemma abs_mul_sign (x : ℝ) : |x| * Real.sign x = x := by
  rcases lt_trichotomy x 0 with h | h | h
  · rw [abs_of_neg h, Real.sign_of_neg h]
    ring
  · simp [h]
  · rw [abs_of_pos h, Real.sign_of_pos h]
    ring

private lemma abs_sign {x : ℝ} (hx : x ≠ 0) : |Real.sign x| = 1 := by
  rcases Real.sign_apply_eq_of_ne_zero x hx with h | h <;> simp [h]

namespace Setup

variable (S : Setup k d)

/-- The input weight's gradient RMS: `|ℓ'| rms(∂f/∂h₀) rms x`. -/
lemma layerRms_grad_in (hS : Hyp S) {n : ℕ} (θ : Par k d n → ℝ) :
    layerRms (S.grad θ) 0 = |deriv S.ℓ (S.out θ θ 0)| * rms (S.bp θ 0) * rms S.x := by
  rw [layerRms_in hS.depth, ← sqrt_outer]
  simp [S.grad_eq hS θ, gradDir]

/-- A hidden weight's gradient RMS: `|ℓ'| rms(∂f/∂h) rms(its input)`. -/
lemma layerRms_grad_hid (hS : Hyp S) {n : ℕ} (θ : Par k d n → ℝ) (m : Fin (k - 1)) :
    layerRms (S.grad θ) (hidL m) =
      |deriv S.ℓ (S.out θ θ 0)| * rms (S.bp θ (m.val + 1)) * rms (S.φ ∘ S.pre θ θ m.val) := by
  rw [layerRms_hid, ← sqrt_outer]
  simp [S.grad_eq hS θ, gradDir]

/-- The readout's gradient RMS: `|ℓ'| rms(φ(h_{k-1}))`. -/
lemma layerRms_grad_out (hS : Hyp S) {n : ℕ} (θ : Par k d n → ℝ) :
    layerRms (S.grad θ) (Fin.last k) = |deriv S.ℓ (S.out θ θ 0)| * rms (S.φ ∘ S.pre θ θ (k - 1)) := by
  rw [layerRms_out hS.depth, ← rms_smul, rms]
  simp [S.grad_eq hS θ, gradDir]

/-- Each layer's step has RMS at most its update size `c n^μ`. -/
lemma layerRms_step_le (hS : Hyp S) (p : Coord k → ℝ) {n : ℕ} (θ : Par k d n → ℝ) (l : Fin (k + 1)) :
    layerRms (S.step p θ) l ≤ S.c (l, .mu) * (n : ℝ) ^ p (l, .mu) := by
  set r := layerRms (S.grad θ) l with hr
  set E : Finset (Par k d n) := entries l with hE
  have ha : 0 ≤ S.c (l, .mu) * (n : ℝ) ^ p (l, .mu) :=
    mul_nonneg (hS.consts _).le (Real.rpow_nonneg (Nat.cast_nonneg n) _)
  have hdir : ∑ e ∈ E, (S.opt.dir S.ε₀ r (S.grad θ e)) ^ 2 ≤ (E.card : ℝ) := by
    cases hopt : S.opt with
    | sgd =>
      have hg : ∑ e ∈ E, S.grad θ e ^ 2 = r ^ 2 * E.card := by
        rcases E.eq_empty_or_nonempty with h0 | hne
        · simp [h0]
        · have hc : (E.card : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Finset.card_ne_zero.2 hne)
          rw [hr, layerRms, Real.sq_sqrt (div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _)
            (Nat.cast_nonneg _))]
          field_simp
          rfl
      simp only [Opt.dir, div_pow, ← Finset.sum_div, hg]
      rcases eq_or_ne (r ^ 2) 0 with h | h
      · simp [h]
      · rw [mul_div_cancel_left₀ _ h]
    | adam =>
      calc ∑ e ∈ E, (Opt.adam.dir S.ε₀ r (S.grad θ e)) ^ 2 ≤ ∑ _e ∈ E, (1 : ℝ) :=
            Finset.sum_le_sum fun e _ => by
              exact (sq_le_one_iff_abs_le_one _).2
                (abs_adamDir_le_one (mul_nonneg hS.eps.le (Real.sqrt_nonneg _)) _)
        _ = E.card := by simp
  have hstep : ∑ e ∈ E, S.step p θ e ^ 2 =
      (S.c (l, .mu) * (n : ℝ) ^ p (l, .mu)) ^ 2 * ∑ e ∈ E, (S.opt.dir S.ε₀ r (S.grad θ e)) ^ 2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun e he => ?_
    have hl : layer e = l := (Finset.mem_filter.1 he).2
    simp only [step, hl]
    ring
  rw [layerRms, hstep]
  refine Real.sqrt_le_iff.2 ⟨ha, ?_⟩
  rcases E.eq_empty_or_nonempty with h0 | hne
  · simp [h0, ← hE]
    positivity
  · have hc : (0 : ℝ) < E.card := Nat.cast_pos.2 (Finset.card_pos.2 hne)
    rw [div_le_iff₀ hc]
    exact mul_le_mul_of_nonneg_left hdir (sq_nonneg _)

end Setup

/-! ### Rows: the output change of one weight under a normalised step -/

section Rows

variable {m w : ℕ}

private lemma sum_sq_rms (v : Fin w → ℝ) : ∑ i, v i ^ 2 = rms v ^ 2 * w := by
  rcases Nat.eq_zero_or_pos w with rfl | hw
  · simp
  · rw [rms_sq, div_mul_cancel₀ _ (Nat.cast_pos.2 hw).ne']

private lemma rms_le_of_abs_le (v : Fin w → ℝ) {M : ℝ} (hM : 0 ≤ M) (h : ∀ i, |v i| ≤ M) : rms v ≤ M := by
  refine Real.sqrt_le_iff.2 ⟨hM, ?_⟩
  rcases Nat.eq_zero_or_pos w with rfl | hw
  · simp [sq_nonneg]
  · rw [div_le_iff₀ (Nat.cast_pos.2 hw)]
    calc ∑ i, v i ^ 2 ≤ ∑ _i : Fin w, M ^ 2 := Finset.sum_le_sum fun i _ => sq_le_sq' (by linarith [h i, abs_le.1 (h i)]) (by linarith [abs_le.1 (h i)])
      _ = M ^ 2 * w := by simp [mul_comm]

private lemma rms_mono {v v' : Fin w → ℝ} (h : ∀ i, |v' i| ≤ |v i|) : rms v' ≤ rms v :=
  Real.sqrt_le_sqrt (div_le_div_of_nonneg_right
    (Finset.sum_le_sum fun i _ => sq_le_sq.2 (h i)) (Nat.cast_nonneg w))

private lemma sum_abs_le {y : Fin w → ℝ} (hy : rms y = 1) : ∑ i, |y i| ≤ w := by
  have h1 : ∑ i, y i ^ 2 = w := by simp [sum_sq_rms, hy]
  calc ∑ i, |y i| ≤ ∑ i, (y i ^ 2 + 1) / 2 :=
        Finset.sum_le_sum fun i _ => by nlinarith [sq_abs (y i), sq_nonneg (|y i| - 1)]
    _ = w := by
        rw [← Finset.sum_div, Finset.sum_add_distrib, h1]
        simp

private lemma row_sgd (ε₀ a ℓ' : ℝ) (ha : 0 ≤ a) (b : Fin m → ℝ) (u : Fin w → ℝ) (hl : ℓ' ≠ 0)
    (hb : rms b ≠ 0) (hu : rms u ≠ 0) :
    rms (fun i => ∑ j, (-a * Opt.sgd.dir ε₀ (|ℓ'| * rms b * rms u) (ℓ' * (b i * u j))) * u j) =
      a * (w * rms u) := by
  have hrb : 0 < rms b := lt_of_le_of_ne (rms_nonneg b) (Ne.symm hb)
  have hl' : |ℓ'| ≠ 0 := abs_ne_zero.2 hl
  have e1 : ∀ x, ℓ' * x = |ℓ'| * (Real.sign ℓ' * x) := fun x => by rw [← mul_assoc, abs_mul_sign]
  have key : ∀ i, ∑ j, (-a * Opt.sgd.dir ε₀ (|ℓ'| * rms b * rms u) (ℓ' * (b i * u j))) * u j =
      (-(a * Real.sign ℓ' * (w * rms u) / rms b)) * b i := by
    intro i
    have h1 : ∀ j, (-a * Opt.sgd.dir ε₀ (|ℓ'| * rms b * rms u) (ℓ' * (b i * u j))) * u j =
        (-a * Real.sign ℓ' * b i / (rms b * rms u)) * u j ^ 2 := by
      intro j
      simp only [Opt.dir, e1]
      field_simp
    simp only [h1, ← Finset.mul_sum, sum_sq_rms]
    field_simp
  simp only [key]
  rw [rms_smul, abs_neg, abs_div, abs_mul, abs_mul, abs_sign hl, abs_of_nonneg ha, abs_of_nonneg (rms_nonneg b),
    abs_of_nonneg (mul_nonneg (Nat.cast_nonneg w) (rms_nonneg u))]
  field_simp

/-- Adam's row, normalised by `|ℓ'| rms b`, then by `rms u` (`Opt.dir_smul`, `adamDir_scale`). -/
private lemma row_adam_eq {ε₀ : ℝ} (a ℓ' : ℝ) (b : Fin m → ℝ) (u : Fin w → ℝ) (hl : ℓ' ≠ 0)
    (hb : rms b ≠ 0) (hu : rms u ≠ 0) (i : Fin m) :
    ∑ j, (-a * Opt.adam.dir ε₀ (|ℓ'| * rms b * rms u) (ℓ' * (b i * u j))) * u j =
      -(a * rms u) * ∑ j, adamDir ε₀ (Real.sign ℓ' * (b i / rms b) * (u j / rms u)) * (u j / rms u) := by
  have hrb : 0 < rms b := lt_of_le_of_ne (rms_nonneg b) (Ne.symm hb)
  have hru : 0 < rms u := lt_of_le_of_ne (rms_nonneg u) (Ne.symm hu)
  have hl' : |ℓ'| ≠ 0 := abs_ne_zero.2 hl
  have e1 : ∀ x, ℓ' * x = |ℓ'| * (Real.sign ℓ' * x) := fun x => by rw [← mul_assoc, abs_mul_sign]
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  have hd : Opt.adam.dir ε₀ (|ℓ'| * rms b * rms u) (ℓ' * (b i * u j)) =
      adamDir ε₀ (Real.sign ℓ' * (b i / rms b) * (u j / rms u)) := by
    have h1 : |ℓ'| * rms b * rms u = (|ℓ'| * rms b) * rms u := rfl
    have h2 : ℓ' * (b i * u j) = (|ℓ'| * rms b) * (Real.sign ℓ' * (b i / rms b) * u j) := by
      rw [e1]
      field_simp
    rw [h1, h2, Opt.dir_smul _ (by positivity)]
    simp only [Opt.dir]
    have := adamDir_scale (ε₀ * rms u) (Real.sign ℓ' * (b i / rms b) * u j) hru
    rw [mul_div_cancel_right₀ _ hu, mul_div_assoc] at this
    exact this.symm
  rw [hd]
  field_simp

private lemma abs_row_adam {ε₀ : ℝ} (a ℓ' : ℝ) (b : Fin m → ℝ) (u : Fin w → ℝ) (hl : ℓ' ≠ 0)
    (hb : rms b ≠ 0) (hu : rms u ≠ 0) (i : Fin m) :
    |∑ j, (-a * Opt.adam.dir ε₀ (|ℓ'| * rms b * rms u) (ℓ' * (b i * u j))) * u j| =
      |a| * rms u * |∑ j, adamDir ε₀ (Real.sign ℓ' * (b i / rms b) * (u j / rms u)) * (u j / rms u)| := by
  rw [row_adam_eq a ℓ' b u hl hb hu i, abs_mul, abs_neg, abs_mul, abs_of_nonneg (rms_nonneg u)]

private lemma rms_norm_eq_one {u : Fin w → ℝ} (hu : rms u ≠ 0) : rms (fun j => u j / rms u) = 1 := by
  have : (fun j => u j / rms u) = fun j => (rms u)⁻¹ * u j := by
    funext j
    simp [div_eq_inv_mul]
  rw [this, rms_smul, abs_of_pos (inv_pos.2 (lt_of_le_of_ne (rms_nonneg u) (Ne.symm hu))), inv_mul_cancel₀ hu]

private lemma row_adam_le {ε₀ : ℝ} (hε : 0 < ε₀) (a ℓ' : ℝ) (ha : 0 ≤ a) (b : Fin m → ℝ) (u : Fin w → ℝ)
    (hl : ℓ' ≠ 0) (hb : rms b ≠ 0) (hu : rms u ≠ 0) :
    rms (fun i => ∑ j, (-a * Opt.adam.dir ε₀ (|ℓ'| * rms b * rms u) (ℓ' * (b i * u j))) * u j) ≤
      a * (w * rms u) := by
  refine rms_le_of_abs_le _ (mul_nonneg ha (mul_nonneg (Nat.cast_nonneg w) (rms_nonneg u))) fun i => ?_
  rw [abs_row_adam a ℓ' b u hl hb hu i, abs_of_nonneg ha]
  have h1 := (abs_sum_adamDir_le hε (Real.sign ℓ' * (b i / rms b)) fun j => u j / rms u).trans
    (sum_abs_le (rms_norm_eq_one hu))
  calc a * rms u * _ ≤ a * rms u * w := mul_le_mul_of_nonneg_left h1 (mul_nonneg ha (rms_nonneg u))
    _ = a * (w * rms u) := by ring

private lemma row_adam_ge {ε₀ : ℝ} (hε : 0 < ε₀) (a ℓ' : ℝ) (ha : 0 ≤ a) (b : Fin m → ℝ) (u : Fin w → ℝ)
    (hl : ℓ' ≠ 0) (hb : rms b ≠ 0) (hu : rms u ≠ 0) :
    a * (w * rms u) * adamL ε₀ (fun j => u j / rms u) * rms (fun i => min |b i / rms b| 1) ≤
      rms (fun i => ∑ j, (-a * Opt.adam.dir ε₀ (|ℓ'| * rms b * rms u) (ℓ' * (b i * u j))) * u j) := by
  set y : Fin w → ℝ := fun j => u j / rms u with hy
  have hsum : ∑ j, y j ^ 2 / (|y j| + ε₀) = adamL ε₀ y * w := by
    unfold adamL
    rcases Nat.eq_zero_or_pos w with rfl | hw
    · simp
    · rw [div_mul_cancel₀ _ (Nat.cast_pos.2 hw).ne']
  have hL0 : 0 ≤ adamL ε₀ y :=
    div_nonneg (Finset.sum_nonneg fun j _ => div_nonneg (sq_nonneg _) (by positivity)) (Nat.cast_nonneg _)
  have hK : 0 ≤ a * (w * rms u) * adamL ε₀ y :=
    mul_nonneg (mul_nonneg ha (mul_nonneg (Nat.cast_nonneg w) (rms_nonneg u))) hL0
  calc a * (w * rms u) * adamL ε₀ y * rms (fun i => min |b i / rms b| 1)
      = rms (fun i => (a * (w * rms u) * adamL ε₀ y) * min |b i / rms b| 1) := by
        rw [rms_smul, abs_of_nonneg hK]
    _ ≤ _ := rms_mono fun i => ?_
  rw [abs_row_adam a ℓ' b u hl hb hu i, abs_of_nonneg ha,
    abs_of_nonneg (mul_nonneg hK (le_min (abs_nonneg _) zero_le_one))]
  have h1 := abs_sum_adamDir_ge hε (Real.sign ℓ' * (b i / rms b)) y
  rw [abs_mul, abs_sign hl, one_mul, hsum] at h1
  calc a * (w * rms u) * adamL ε₀ y * min |b i / rms b| 1
      = a * rms u * (min |b i / rms b| 1 * (adamL ε₀ y * w)) := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_left h1 (mul_nonneg ha (rms_nonneg u))

/-- The readout's row (length 1, `b = 1`) under Adam: exactly the gain `adamL`. -/
private lemma row_out_adam {ε₀ : ℝ} (hε : 0 < ε₀) (a ℓ' : ℝ) (ha : 0 ≤ a) (u : Fin w → ℝ) (hl : ℓ' ≠ 0)
    (hu : rms u ≠ 0) :
    rms (fun _ : Fin 1 => ∑ j, (-a * Opt.adam.dir ε₀ (|ℓ'| * rms u) (ℓ' * u j)) * u j) =
      a * (w * rms u * adamL ε₀ (fun j => u j / rms u)) := by
  have hb : rms (fun _ : Fin 1 => (1 : ℝ)) = 1 := by simp [rms]
  have h := row_adam_eq (ε₀ := ε₀) a ℓ' (fun _ : Fin 1 => (1 : ℝ)) u hl (by rw [hb]; norm_num) hu 0
  simp only [hb, one_mul, mul_one, div_one] at h
  have hsum : ∑ j, (u j / rms u) ^ 2 / (|u j / rms u| + ε₀) = adamL ε₀ (fun j => u j / rms u) * w := by
    simp only [adamL]
    rcases Nat.eq_zero_or_pos w with rfl | hw
    · simp
    · rw [div_mul_cancel₀ _ (Nat.cast_pos.2 hw).ne']
  have hS : ∑ j, adamDir ε₀ (Real.sign ℓ' * (u j / rms u)) * (u j / rms u) =
      Real.sign ℓ' * (adamL ε₀ (fun j => u j / rms u) * w) := by
    rw [← hsum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [adamDir_mul_self, abs_mul, abs_sign hl, one_mul]
  have hrms : ∀ X : ℝ, rms (fun _ : Fin 1 => X) = |X| := fun X => by
    simp [rms, Real.sqrt_sq_eq_abs]
  have hL0 : 0 ≤ adamL ε₀ (fun j => u j / rms u) :=
    div_nonneg (Finset.sum_nonneg fun j _ => div_nonneg (sq_nonneg _) (by positivity)) (Nat.cast_nonneg _)
  rw [hrms, h, hS, abs_mul, abs_neg, abs_mul, abs_mul, abs_sign hl, abs_of_nonneg ha,
    abs_of_nonneg (rms_nonneg u), abs_of_nonneg (mul_nonneg hL0 (Nat.cast_nonneg w))]
  ring

end Rows

/-! ### Local actions -/

namespace Setup

variable {k d : ℕ} (S : Setup k d)

private lemma step_in (hS : Hyp S) (p : Coord k → ℝ) {n : ℕ} (θ : Par k d n → ℝ) (i : Fin n) (a : Fin d) :
    S.step p θ (.inl (i, a)) = -(S.c (0, .mu) * (n : ℝ) ^ p (0, .mu)) *
      S.opt.dir S.ε₀ (|deriv S.ℓ (S.out θ θ 0)| * rms (S.bp θ 0) * rms S.x)
        (deriv S.ℓ (S.out θ θ 0) * (S.bp θ 0 i * S.x a)) := by
  rw [step, layer_inl, S.layerRms_grad_in hS, S.grad_eq hS]
  rfl

private lemma step_hid (hS : Hyp S) (p : Coord k → ℝ) {n : ℕ} (θ : Par k d n → ℝ) (m : Fin (k - 1))
    (i j : Fin n) :
    S.step p θ (.inr (.inl (m, i, j))) = -(S.c (hidL m, .mu) * (n : ℝ) ^ p (hidL m, .mu)) *
      S.opt.dir S.ε₀ (|deriv S.ℓ (S.out θ θ 0)| * rms (S.bp θ (m.val + 1)) * rms (S.φ ∘ S.pre θ θ m.val))
        (deriv S.ℓ (S.out θ θ 0) * (S.bp θ (m.val + 1) i * (S.φ ∘ S.pre θ θ m.val) j)) := by
  rw [step, layer_hid, S.layerRms_grad_hid hS, S.grad_eq hS]
  rfl

private lemma step_out (hS : Hyp S) (p : Coord k → ℝ) {n : ℕ} (θ : Par k d n → ℝ) (j : Fin n) :
    S.step p θ (.inr (.inr j)) = -(S.c (Fin.last k, .mu) * (n : ℝ) ^ p (Fin.last k, .mu)) *
      S.opt.dir S.ε₀ (|deriv S.ℓ (S.out θ θ 0)| * rms (S.φ ∘ S.pre θ θ (k - 1)))
        (deriv S.ℓ (S.out θ θ 0) * (S.φ ∘ S.pre θ θ (k - 1)) j) := by
  rw [step, layer_out, S.layerRms_grad_out hS, S.grad_eq hS]
  rfl

private lemma probe_pre (p : Coord k → ℝ) {n : ℕ} (z : Par k d n → ℝ) {l : Fin (k + 1)} (h : l.val < k) :
    S.probe p (.action l) n z = rms (S.pre (S.step p (S.init p z)) (S.init p z) l) := by
  simp [probe, probeAt, h]

private lemma probe_out (p : Coord k → ℝ) {n : ℕ} (z : Par k d n → ℝ) :
    S.probe p (.action (Fin.last k)) n z = rms (S.out (S.step p (S.init p z)) (S.init p z)) := by
  simp [probe, probeAt]

private lemma three_ne {A B C : ℝ} (h : |A| * B * C ≠ 0) : A ≠ 0 ∧ B ≠ 0 ∧ C ≠ 0 := by
  have h1 := mul_ne_zero_iff.1 h
  have h2 := mul_ne_zero_iff.1 h1.1
  exact ⟨abs_ne_zero.1 h2.1, h2.2, h1.2⟩

private lemma two_ne {A B : ℝ} (h : |A| * B ≠ 0) : A ≠ 0 ∧ B ≠ 0 := by
  have h1 := mul_ne_zero_iff.1 h
  exact ⟨abs_ne_zero.1 h1.1, h1.2⟩

private lemma const_nonneg (hS : Hyp S) (p : Coord k → ℝ) (n : ℕ) (l : Fin (k + 1)) :
    0 ≤ S.c (l, .mu) * (n : ℝ) ^ p (l, .mu) :=
  mul_nonneg (hS.consts _).le (Real.rpow_nonneg (Nat.cast_nonneg n) _)

/-- Exact local actions under normalised SGD (fan-in × input RMS). -/
lemma action_in_sgd (hS : Hyp S) (hopt : S.opt = .sgd) (p : Coord k → ℝ) {n : ℕ} (z : Par k d n → ℝ)
    (hr : layerRms (S.grad (S.init p z)) 0 ≠ 0) :
    S.probe p (.action 0) n z = S.c (0, .mu) * (n : ℝ) ^ p (0, .mu) * (d * rms S.x) := by
  rw [S.layerRms_grad_in hS] at hr
  obtain ⟨hl, hb, hu⟩ := three_ne hr
  have hlt : (0 : Fin (k + 1)).val < k := by
    rw [Fin.val_zero]
    exact hS.depth
  rw [S.probe_pre p z hlt, ← row_sgd S.ε₀ _ _ (S.const_nonneg hS p n 0) _ _ hl hb hu]
  congr 1
  funext i
  simp [pre, S.step_in hS, hopt]

private lemma hidL_lt (m : Fin (k - 1)) : (hidL m).val < k := by
  have := m.isLt
  simp only [hidL]
  omega

/-- A hidden weight's exact local action under normalised SGD. -/
lemma action_hid_sgd (hS : Hyp S) (hopt : S.opt = .sgd) (p : Coord k → ℝ) {n : ℕ} (z : Par k d n → ℝ)
    (m : Fin (k - 1)) (hr : layerRms (S.grad (S.init p z)) (hidL m) ≠ 0) :
    S.probe p (.action (hidL m)) n z =
      S.c (hidL m, .mu) * (n : ℝ) ^ p (hidL m, .mu) * (n * rms (S.φ ∘ S.hInit p z m.val)) := by
  rw [S.layerRms_grad_hid hS] at hr
  obtain ⟨hl, hb, hu⟩ := three_ne hr
  unfold hInit
  rw [S.probe_pre p z (hidL_lt m), ← row_sgd S.ε₀ _ _ (S.const_nonneg hS p n (hidL m)) _ _ hl hb hu]
  congr 1
  funext i
  simp [pre, m.isLt, S.step_hid hS, hopt, hidL]

/-- The readout's exact local action under normalised SGD. -/
lemma action_out_sgd (hS : Hyp S) (hopt : S.opt = .sgd) (p : Coord k → ℝ) {n : ℕ} (z : Par k d n → ℝ)
    (hr : layerRms (S.grad (S.init p z)) (Fin.last k) ≠ 0) :
    S.probe p (.action (Fin.last k)) n z =
      S.c (Fin.last k, .mu) * (n : ℝ) ^ p (Fin.last k, .mu) * (n * rms (S.φ ∘ S.hInit p z (k - 1))) := by
  rw [S.layerRms_grad_out hS] at hr
  obtain ⟨hl, hu⟩ := two_ne hr
  have hb : rms (fun _ : Fin 1 => (1 : ℝ)) = 1 := by simp [rms]
  have h := row_sgd S.ε₀ (S.c (Fin.last k, .mu) * (n : ℝ) ^ p (Fin.last k, .mu)) _
    (S.const_nonneg hS p n (Fin.last k)) (fun _ : Fin 1 => (1 : ℝ))
    (S.φ ∘ S.pre (S.init p z) (S.init p z) (k - 1)) hl
    (by rw [hb]; norm_num) hu
  simp only [hb, one_mul, mul_one] at h
  unfold hInit
  rw [S.probe_out p z, ← h]
  congr 1
  funext i
  simp [out, S.step_out hS, hopt]

/-- Adam's local actions: the SGD value times the Adam gain, between bounds. -/
lemma action_in_adam (hS : Hyp S) (hopt : S.opt = .adam) (p : Coord k → ℝ) {n : ℕ} (z : Par k d n → ℝ)
    (hr : layerRms (S.grad (S.init p z)) 0 ≠ 0) :
    S.probe p (.action 0) n z ≤ S.c (0, .mu) * (n : ℝ) ^ p (0, .mu) * (d * rms S.x) ∧
    S.c (0, .mu) * (n : ℝ) ^ p (0, .mu) * (d * rms S.x) * adamL S.ε₀ (fun a => S.x a / rms S.x) *
        rms (fun i => min |S.bp (S.init p z) 0 i / rms (S.bp (S.init p z) 0)| 1)
      ≤ S.probe p (.action 0) n z := by
  rw [S.layerRms_grad_in hS] at hr
  obtain ⟨hl, hb, hu⟩ := three_ne hr
  have hlt : (0 : Fin (k + 1)).val < k := by
    rw [Fin.val_zero]
    exact hS.depth
  rw [S.probe_pre p z hlt]
  have hrow : S.pre (S.step p (S.init p z)) (S.init p z) (0 : Fin (k + 1)) = fun i =>
      ∑ a, (-(S.c (0, .mu) * (n : ℝ) ^ p (0, .mu)) * Opt.adam.dir S.ε₀
        (|deriv S.ℓ (S.out (S.init p z) (S.init p z) 0)| * rms (S.bp (S.init p z) 0) * rms S.x)
        (deriv S.ℓ (S.out (S.init p z) (S.init p z) 0) * (S.bp (S.init p z) 0 i * S.x a))) * S.x a := by
    funext i
    simp [pre, S.step_in hS, hopt]
  rw [hrow]
  exact ⟨row_adam_le hS.eps _ _ (S.const_nonneg hS p n 0) _ _ hl hb hu,
    row_adam_ge hS.eps _ _ (S.const_nonneg hS p n 0) _ _ hl hb hu⟩

/-- A hidden weight's Adam action, between the SGD value times the gain and the SGD value. -/
lemma action_hid_adam (hS : Hyp S) (hopt : S.opt = .adam) (p : Coord k → ℝ) {n : ℕ} (z : Par k d n → ℝ)
    (m : Fin (k - 1)) (hr : layerRms (S.grad (S.init p z)) (hidL m) ≠ 0) :
    let u := S.φ ∘ S.hInit p z m.val
    let b := S.bp (S.init p z) (m.val + 1)
    S.probe p (.action (hidL m)) n z ≤ S.c (hidL m, .mu) * (n : ℝ) ^ p (hidL m, .mu) * (n * rms u) ∧
    S.c (hidL m, .mu) * (n : ℝ) ^ p (hidL m, .mu) * (n * rms u) * adamL S.ε₀ (fun j => u j / rms u) *
        rms (fun i => min |b i / rms b| 1) ≤ S.probe p (.action (hidL m)) n z := by
  intro u b
  rw [S.layerRms_grad_hid hS] at hr
  obtain ⟨hl, hb, hu⟩ := three_ne hr
  rw [S.probe_pre p z (hidL_lt m)]
  have hrow : S.pre (S.step p (S.init p z)) (S.init p z) (hidL m).val = fun i =>
      ∑ j, (-(S.c (hidL m, .mu) * (n : ℝ) ^ p (hidL m, .mu)) * Opt.adam.dir S.ε₀
        (|deriv S.ℓ (S.out (S.init p z) (S.init p z) 0)| * rms b * rms u)
        (deriv S.ℓ (S.out (S.init p z) (S.init p z) 0) * (b i * u j))) * u j := by
    funext i
    simp [pre, m.isLt, S.step_hid hS, hopt, hidL, u, b, hInit]
  rw [hrow]
  exact ⟨row_adam_le hS.eps _ _ (S.const_nonneg hS p n (hidL m)) _ _ hl hb hu,
    row_adam_ge hS.eps _ _ (S.const_nonneg hS p n (hidL m)) _ _ hl hb hu⟩

/-- The readout's Adam action is exactly the SGD value times the gain. -/
lemma action_out_adam (hS : Hyp S) (hopt : S.opt = .adam) (p : Coord k → ℝ) {n : ℕ} (z : Par k d n → ℝ)
    (hr : layerRms (S.grad (S.init p z)) (Fin.last k) ≠ 0) :
    let u := S.φ ∘ S.hInit p z (k - 1)
    S.probe p (.action (Fin.last k)) n z =
      S.c (Fin.last k, .mu) * (n : ℝ) ^ p (Fin.last k, .mu) * (n * rms u * adamL S.ε₀ (fun j => u j / rms u)) := by
  intro u
  rw [S.layerRms_grad_out hS] at hr
  obtain ⟨hl, hu⟩ := two_ne hr
  rw [S.probe_out p z, ← row_out_adam hS.eps _ _ (S.const_nonneg hS p n (Fin.last k)) u hl hu]
  congr 1
  funext i
  simp [out, S.step_out hS, hopt, u, hInit]

/-! ### The non-readout trajectory is free of the readout's scale and the loss -/

private lemma pre_withLinLoss (s : ℝ) {n : ℕ} (m : ℕ) :
    ∀ θW θx : Par k d n → ℝ, (S.withLinLoss s).pre θW θx m = S.pre θW θx m := by
  induction m with
  | zero => intro θW θx; rfl
  | succ m ih =>
    intro θW θx
    simp only [pre, ih]
    rfl

private lemma bpR_withLinLoss (s : ℝ) {n : ℕ} (θ : Par k d n → ℝ) (r : ℕ) :
    (S.withLinLoss s).bpR θ r = S.bpR θ r := by
  induction r with
  | zero =>
    funext i
    simp only [bpR, pre_withLinLoss]
    rfl
  | succ r ih =>
    funext i
    simp only [bpR, ih, pre_withLinLoss]
    rfl

private lemma gradDir_withLinLoss (s : ℝ) {n : ℕ} (θ : Par k d n → ℝ) (e : Par k d n) :
    (S.withLinLoss s).gradDir θ e = S.gradDir θ e := by
  rcases e with _ | ⟨m, _, _⟩ | _ <;> simp only [gradDir, bp, bpR_withLinLoss, pre_withLinLoss] <;> rfl

private lemma layer_ne_last_of_le (e : Par k d n) {m : ℕ} (hm : m < k) (he : (layer e).val ≤ m) :
    layer e ≠ Fin.last k := fun h => by
  have := congrArg Fin.val h
  simp only [Fin.val_last] at this
  omega

private lemma layerRms_smul {n : ℕ} {v w : Par k d n → ℝ} (l : Fin (k + 1)) {κ : ℝ} (hκ : 0 ≤ κ)
    (h : ∀ e, layer e = l → v e = κ * w e) : layerRms v l = κ * layerRms w l := by
  have hs : ∑ e ∈ entries l, v e ^ 2 = κ ^ 2 * ∑ e ∈ entries l, w e ^ 2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun e he => ?_
    rw [h e (Finset.mem_filter.1 he).2]
    ring
  rw [layerRms, layerRms, hs, ← Real.sqrt_sq hκ, ← Real.sqrt_mul (sq_nonneg κ), Real.sqrt_sq hκ, mul_div_assoc]

/-- Scaling the readout weights scales every backprop vector. -/
private lemma bpR_scale (hk : 1 ≤ k) {n : ℕ} {θ θ' : Par k d n → ℝ} (c : ℝ)
    (hne : ∀ e, layer e ≠ Fin.last k → θ e = θ' e) (hro : ∀ j, θ (.inr (.inr j)) = c * θ' (.inr (.inr j))) :
    ∀ r i, S.bpR θ r i = c * S.bpR θ' r i := by
  have hpre : ∀ m, m < k → S.pre θ θ m = S.pre θ' θ' m := fun m hm =>
    S.pre_congr m fun e he => hne e (layer_ne_last_of_le e hm he)
  intro r
  induction r with
  | zero =>
    intro i
    simp only [bpR]
    rw [hro, hpre (k - 1) (by omega)]
    ring
  | succ r ih =>
    intro i
    simp only [bpR]
    by_cases h : r + 1 < k
    · simp only [h, ↓reduceDIte]
      rw [hpre (k - 2 - r) (by omega)]
      have hw : ∀ j, θ (.inr (.inl (⟨k - 2 - r, by omega⟩, j, i))) = θ' (.inr (.inl (⟨k - 2 - r, by omega⟩, j, i))) :=
        fun j => hne _ (hidL_ne_last _)
      simp only [hw, ih]
      have : ∑ j, θ' (.inr (.inl (⟨k - 2 - r, by omega⟩, j, i))) * (c * S.bpR θ' r j) =
          c * ∑ j, θ' (.inr (.inl (⟨k - 2 - r, by omega⟩, j, i))) * S.bpR θ' r j := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun _ _ => by ring
      rw [this]
      ring
    · simp [h]

private lemma gradDir_scale (hk : 1 ≤ k) {n : ℕ} {θ θ' : Par k d n → ℝ} (c : ℝ)
    (hne : ∀ e, layer e ≠ Fin.last k → θ e = θ' e) (hro : ∀ j, θ (.inr (.inr j)) = c * θ' (.inr (.inr j)))
    (e : Par k d n) (he : layer e ≠ Fin.last k) : S.gradDir θ e = c * S.gradDir θ' e := by
  have hpre : ∀ m, m < k → S.pre θ θ m = S.pre θ' θ' m := fun m hm =>
    S.pre_congr m fun e he => hne e (layer_ne_last_of_le e hm he)
  have hbp : ∀ m i, S.bp θ m i = c * S.bp θ' m i := fun m i => S.bpR_scale hk c hne hro _ i
  rcases e with ⟨i, a⟩ | ⟨m, i, j⟩ | j
  · simp only [gradDir, hbp]
    ring
  · simp only [gradDir, hbp, hpre m (by have := m.isLt; omega)]
    ring
  · exact absurd rfl he

/-- Normalised steps: the non-readout trajectory sees the readout only through sign ℓ'(f₀) and Z_out. -/
theorem hStep_readout_free (hS : Hyp S) {p : Coord k → ℝ}
    (hp : ∀ l : Fin (k + 1), l ≠ Fin.last k → ∀ κ, p (l, κ) = xstar k (l, κ)) {n : ℕ} (hn : 0 < n)
    (z : Par k d n → ℝ) (hs : deriv S.ℓ (S.f0 p z) ≠ 0) (m : ℕ) (hm : m < k) :
    S.hStep p z m = (S.withLinLoss (Real.sign (deriv S.ℓ (S.f0 p z)))).hStep (xstar k) z m := by
  set s := Real.sign (deriv S.ℓ (S.f0 p z)) with hsdef
  have hs0 : s ≠ 0 := fun h => hs (Real.sign_eq_zero_iff.1 h)
  have hT := S.hyp_withLinLoss hS hs0
  set T := S.withLinLoss s with hTdef
  set ℓ₀ := deriv S.ℓ (S.f0 p z) with hℓ₀
  set lam : ℝ := (n : ℝ) ^ (p (Fin.last k, .sigma) - xstar k (Fin.last k, .sigma)) with hlam
  have hlam0 : 0 < lam := Real.rpow_pos_of_pos (Nat.cast_pos.2 hn) _
  have hκ : 0 < |ℓ₀| * lam := mul_pos (abs_pos.2 hs) hlam0
  have hne : ∀ e, layer e ≠ Fin.last k → S.init p z e = T.init (xstar k) z e := fun e he =>
    S.init_congr z e (hp _ he .sigma)
  have hro : ∀ j, S.init p z (.inr (.inr j)) = lam * T.init (xstar k) z (.inr (.inr j)) := fun j =>
    S.init_scale p (xstar k) hn z (.inr (.inr j))
  have hgrad : ∀ e, layer e ≠ Fin.last k → S.grad (S.init p z) e = (|ℓ₀| * lam) * T.grad (T.init (xstar k) z) e := by
    intro e he
    rw [S.grad_eq hS, T.grad_eq hT, S.gradDir_scale hS.depth lam hne hro e he]
    have : deriv T.ℓ (T.out (T.init (xstar k) z) (T.init (xstar k) z) 0) = s := by
      simp [hTdef, withLinLoss]
    rw [this]
    have h0 : deriv S.ℓ (S.out (S.init p z) (S.init p z) 0) = ℓ₀ := rfl
    rw [h0]
    have h1 : ℓ₀ = |ℓ₀| * s := by rw [hsdef, abs_mul_sign]
    rw [hTdef, S.gradDir_withLinLoss s]
    linear_combination (lam * S.gradDir (T.init (xstar k) z) e) * h1
  have hstep : ∀ e, layer e ≠ Fin.last k →
      S.step p (S.init p z) e = T.step (xstar k) (T.init (xstar k) z) e := by
    intro e he
    have hr : layerRms (S.grad (S.init p z)) (layer e) =
        (|ℓ₀| * lam) * layerRms (T.grad (T.init (xstar k) z)) (layer e) :=
      layerRms_smul _ hκ.le fun e' he' => hgrad e' (he' ▸ he)
    show -(S.c (layer e, .mu) * (n : ℝ) ^ p (layer e, .mu)) *
        S.opt.dir S.ε₀ (layerRms (S.grad (S.init p z)) (layer e)) (S.grad (S.init p z) e) =
      -(S.c (layer e, .mu) * (n : ℝ) ^ xstar k (layer e, .mu)) *
        S.opt.dir S.ε₀ (layerRms (T.grad (T.init (xstar k) z)) (layer e)) (T.grad (T.init (xstar k) z) e)
    rw [hr, hgrad e he, Opt.dir_smul _ hκ, hp _ he .mu]
  have hθ1 : ∀ e, layer e ≠ Fin.last k → S.θ1 p z e = T.θ1 (xstar k) z e := fun e he => by
    show S.init p z e + S.step p (S.init p z) e =
      T.init (xstar k) z e + T.step (xstar k) (T.init (xstar k) z) e
    rw [hne e he, hstep e he]
  simp only [hStep, hTdef, pre_withLinLoss]
  exact S.pre_congr m fun e he => hθ1 e (layer_ne_last_of_le e hm he)

/-- The readout coherence sees the readout's exponent only through the sign of ℓ'(f₀). -/
lemma coh_readout_free (hS : Hyp S) {p : Coord k → ℝ}
    (hp : ∀ l : Fin (k + 1), l ≠ Fin.last k → ∀ κ, p (l, κ) = xstar k (l, κ)) {n : ℕ} (hn : 0 < n)
    (z : Par k d n → ℝ) (hs : deriv S.ℓ (S.f0 p z) ≠ 0) :
    S.coh p z = (S.withLinLoss (Real.sign (deriv S.ℓ (S.f0 p z)))).coh (xstar k) z := by
  have hk := hS.depth
  have hstep := S.hStep_readout_free hS hp hn z hs (k - 1) (by omega)
  have hinit : S.hInit p z (k - 1) = S.hInit (xstar k) z (k - 1) :=
    S.hInit_congr (k - 1) (fun l hl => hp l (Fin.ne_of_val_ne (by simp only [Fin.val_last]; omega)) .sigma) z
  simp only [coh]
  rw [hstep, hinit]
  simp only [hInit, pre_withLinLoss]
  rfl

end Setup

end TensorEngine.Soundness
