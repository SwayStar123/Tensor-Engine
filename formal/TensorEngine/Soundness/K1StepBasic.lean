/- The one-hidden-layer network (k = 1) after one step at x*, exactly at every width: the input layer's step is the
   response Λ = `lam1` to the normalised backprop entry (`hStep_one`), and the output change is the readout's
   coherence plus its own update (`f1_sub_f0`). -/
import Mathlib.Basic.Real.Sign
import TensorEngine.Soundness.K1Init

noncomputable section

namespace TensorEngine.Soundness

open Programs.Training (adamDir adamDir_lip)

/-! ### The step direction on a unit-RMS gradient -/

section Dir

private lemma dir_one_neg (o : Opt) (ε t : ℝ) : o.dir ε 1 (-t) = -o.dir ε 1 t := by
  cases o <;> simp [Opt.dir, adamDir, abs_neg, neg_div]

private lemma dir_one_strictMono (o : Opt) {ε : ℝ} (hε : 0 < ε) : StrictMono (o.dir ε 1) := by
  cases o
  · intro x y h
    simpa [Opt.dir] using h
  · intro x y h
    simp only [Opt.dir, adamDir, mul_one]
    rw [div_lt_div_iff₀ (by positivity) (by positivity)]
    rcases abs_cases x with ⟨hx, hx0⟩ | ⟨hx, hx0⟩ <;> rcases abs_cases y with ⟨hy, hy0⟩ | ⟨hy, hy0⟩ <;>
      rw [hx, hy] <;> nlinarith

private lemma dir_one_lip (o : Opt) {ε : ℝ} (hε : 0 < ε) : ∃ L, LipschitzWith L (o.dir ε 1) := by
  cases o
  · exact ⟨1, LipschitzWith.of_dist_le_mul fun x y => by simp [Opt.dir]⟩
  · refine ⟨(1 / ε).toNNReal, LipschitzWith.of_dist_le_mul fun x y => ?_⟩
    rw [Real.coe_toNNReal _ (by positivity : (0 : ℝ) ≤ 1 / ε), Real.dist_eq, Real.dist_eq]
    simpa [Opt.dir] using adamDir_lip (ε := ε) hε x y

/-- A positive gradient scale only rescales the entry: `dir ε₀ r g = dir ε₀ 1 (g / r)`. -/
private lemma dir_div (o : Opt) {r : ℝ} (hr : 0 < r) (ε g : ℝ) : o.dir ε r g = o.dir ε 1 (g / r) := by
  have := Opt.dir_smul o hr ε 1 (g / r)
  rwa [mul_one, mul_div_cancel₀ _ hr.ne'] at this

end Dir

/-! ### The input layer's response Λ -/

section Resp

variable {g : ℝ → ℝ} {d : ℕ} (y : Fin d → ℝ)

private lemma resp_odd (hg : Function.Odd g) : Function.Odd fun t => ∑ a, g (t * y a) * y a := by
  intro t
  simp only [neg_mul, hg _, neg_mul, Finset.sum_neg_distrib]

private lemma resp_strictMono (hg : StrictMono g) (hy : y ≠ 0) :
    StrictMono fun t => ∑ a, g (t * y a) * y a := by
  obtain ⟨a0, ha0⟩ : ∃ a, y a ≠ 0 := by simpa [funext_iff] using hy
  intro s t hst
  refine Finset.sum_lt_sum (fun a _ => ?_) ⟨a0, Finset.mem_univ _, ?_⟩
  · rcases lt_trichotomy (y a) 0 with h | h | h
    · exact (mul_le_mul_of_nonpos_right (hg.monotone (by nlinarith)) h.le)
    · simp [h]
    · exact mul_le_mul_of_nonneg_right (hg.monotone (by nlinarith)) h.le
  · rcases lt_or_gt_of_ne ha0 with h | h
    · exact mul_lt_mul_of_neg_right (hg (by nlinarith)) h
    · exact mul_lt_mul_of_pos_right (hg (by nlinarith)) h

private lemma resp_lip {K : NNReal} (hg : LipschitzWith K g) :
    ∃ L, LipschitzWith L fun t => ∑ a, g (t * y a) * y a := by
  refine ⟨(K * ∑ a, y a ^ 2 : ℝ).toNNReal, LipschitzWith.of_dist_le_mul fun s t => ?_⟩
  have hK : (0 : ℝ) ≤ K * ∑ a, y a ^ 2 := by positivity
  rw [Real.coe_toNNReal _ hK, Real.dist_eq, Real.dist_eq, ← Finset.sum_sub_distrib, mul_assoc, Finset.sum_mul,
    Finset.mul_sum]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun a _ => ?_)
  rw [← sub_mul, abs_mul]
  have h := hg.dist_le_mul (s * y a) (t * y a)
  rw [Real.dist_eq, Real.dist_eq, ← sub_mul, abs_mul] at h
  calc |g (s * y a) - g (t * y a)| * |y a| ≤ K * (|s - t| * |y a|) * |y a| :=
        mul_le_mul_of_nonneg_right h (abs_nonneg _)
    _ = K * (y a ^ 2 * |s - t|) := by
        rw [← sq_abs (y a)]
        ring

end Resp

section WP9

variable {d : ℕ} (S : Setup 1 d)

/-- The k = 1 input-layer response Λ to a normalised backprop entry t (odd, strictly increasing). -/
def Setup.lam1 (t : ℝ) : ℝ :=
  match S.opt with
  | .sgd => S.c (0, .mu) * (d * rms S.x) * t
  | .adam => S.c (0, .mu) * rms S.x * ∑ a, adamDir S.ε₀ (t * (S.x a / rms S.x)) * (S.x a / rms S.x)

/-- The step direction on a unit-RMS gradient entry. -/
def Setup.dn (t : ℝ) : ℝ := S.opt.dir S.ε₀ 1 t

lemma dn_odd : Function.Odd S.dn := fun t => dir_one_neg S.opt S.ε₀ t

lemma dn_strictMono (hS : Hyp S) : StrictMono S.dn := dir_one_strictMono S.opt hS.eps

lemma dn_lip (hS : Hyp S) : ∃ L, LipschitzWith L S.dn := dir_one_lip S.opt hS.eps

/-- Λ = c rms(x) Σ_a dn(t x_a / rms x) x_a / rms x. -/
lemma lam1_eq (hS : Hyp S) (t : ℝ) :
    S.lam1 t = S.c (0, .mu) * rms S.x * ∑ a, S.dn (t * (S.x a / rms S.x)) * (S.x a / rms S.x) := by
  have hx : rms S.x ≠ 0 := rms_ne_zero hS.input
  obtain ⟨a0, -⟩ : ∃ a, S.x a ≠ 0 := by simpa [funext_iff] using hS.input
  have hd : (d : ℝ) ≠ 0 := (Nat.cast_pos.2 (Fin.pos a0)).ne'
  unfold Setup.lam1 Setup.dn
  cases hopt : S.opt
  · have hsq : ∑ a, (S.x a / rms S.x) ^ 2 = d := by
      have h : ∑ i, S.x i ^ 2 = rms S.x ^ 2 * d := by
        rw [rms_sq S.x]
        field_simp
      simp only [div_pow, ← Finset.sum_div]
      rw [h]
      field_simp
    simp only [Opt.dir, div_one]
    calc S.c (0, .mu) * (d * rms S.x) * t
        = S.c (0, .mu) * rms S.x * (t * ∑ a, (S.x a / rms S.x) ^ 2) := by
          rw [hsq]
          ring
      _ = _ := by
          rw [Finset.mul_sum]
          congr 1
          exact Finset.sum_congr rfl fun a _ => by ring
  · simp [Opt.dir]

lemma lam1_odd (hS : Hyp S) : Function.Odd S.lam1 := by
  intro t
  have h : ∀ x, S.dn (-x) = -S.dn x := dn_odd S
  simp only [lam1_eq S hS, neg_mul, h, Finset.sum_neg_distrib, mul_neg]

lemma lam1_strictMono (hS : Hyp S) : StrictMono S.lam1 := by
  have hx : rms S.x ≠ 0 := rms_ne_zero hS.input
  have hy : (fun a => S.x a / rms S.x) ≠ 0 := by
    obtain ⟨a, ha⟩ : ∃ a, S.x a ≠ 0 := by simpa [funext_iff] using hS.input
    exact fun h => ha (by simpa [hx] using congrFun h a)
  have hc : 0 < S.c (0, .mu) * rms S.x :=
    mul_pos (hS.consts _) (lt_of_le_of_ne (rms_nonneg _) hx.symm)
  intro s t hst
  simp only [lam1_eq S hS]
  exact mul_lt_mul_of_pos_left (resp_strictMono (fun a => S.x a / rms S.x) (dn_strictMono S hS) hy hst) hc

lemma lam1_lip (hS : Hyp S) : ∃ L, LipschitzWith L S.lam1 := by
  obtain ⟨K, hK⟩ := dn_lip S hS
  obtain ⟨L, hL⟩ := resp_lip (fun a => S.x a / rms S.x) hK
  have hc : 0 ≤ S.c (0, .mu) * rms S.x := mul_nonneg (hS.consts _).le (rms_nonneg _)
  refine ⟨(S.c (0, .mu) * rms S.x).toNNReal * L, LipschitzWith.of_dist_le_mul fun s t => ?_⟩
  have h := hL.dist_le_mul s t
  simp only [lam1_eq S hS, Real.dist_eq, NNReal.coe_mul, Real.coe_toNNReal _ hc] at h ⊢
  rw [← mul_sub, abs_mul, abs_of_nonneg hc]
  exact (mul_le_mul_of_nonneg_left h hc).trans_eq (by ring)

/-! ### The step of the input layer -/

private lemma arg_eq {ℓ s m A ρ rx W X : ℝ} (hℓ : ℓ = s * m) (hm : m ≠ 0) (hA : A ≠ 0) (hρ : ρ ≠ 0)
    (hrx : rx ≠ 0) : ℓ * (A * W * X) / (m * (A * ρ) * rx) = s * (W / ρ * (X / rx)) := by
  subst hℓ
  field_simp

private lemma sign_mul_abs_eq {ℓ : ℝ} (h : ℓ ≠ 0) :
    ℓ = Real.sign ℓ * |ℓ| ∧ (Real.sign ℓ = 1 ∨ Real.sign ℓ = -1) := by
  rcases lt_or_gt_of_ne h with h | h
  · simp [Real.sign_of_neg h, abs_of_neg h]
  · simp [Real.sign_of_pos h, abs_of_pos h]

private lemma step_in (hS : Hyp S) (p : Coord 1 → ℝ) {n : ℕ} (θ : Par 1 d n → ℝ) (i : Fin n) (a : Fin d) :
    S.step p θ (.inl (i, a)) = -(S.c (0, .mu) * (n : ℝ) ^ p (0, .mu)) *
      S.opt.dir S.ε₀ (|deriv S.ℓ (S.out θ θ 0)| * rms (S.bp θ 0) * rms S.x)
        (deriv S.ℓ (S.out θ θ 0) * (S.bp θ 0 i * S.x a)) := by
  rw [Setup.step, show layer (.inl (i, a) : Par 1 d n) = 0 from rfl, S.layerRms_grad_in hS, S.grad_eq hS]
  rfl

private lemma xstar_in_mu : xstar 1 (0, .mu) = 0 := by simp [xstar, xstarQ]

/-- The backprop vector at init is the readout's scale times `w_j = Z_out,j φ'(h_j)`. -/
private lemma bp_eq_smul {n : ℕ} (z : Par 1 d n → ℝ) :
    S.bp (S.init (xstar 1) z) 0 = fun j => (S.c (Fin.last 1, .sigma) * (n : ℝ) ^ xstar 1 (Fin.last 1, .sigma)) *
      (z (.inr (.inr j)) * deriv S.φ (S.hInit (xstar 1) z 0 j)) :=
  funext fun j => by
    rw [bp_one]
    ring

lemma hStep_one (hS : Hyp S) {n : ℕ} (hn : 0 < n) (z : Par 1 d n → ℝ)
    (hr : layerRms (S.grad (S.init (xstar 1) z)) 0 ≠ 0) (i : Fin n) :
    S.hStep (xstar 1) z 0 i = S.hInit (xstar 1) z 0 i -
      Real.sign (deriv S.ℓ (S.f0 (xstar 1) z)) *
        S.lam1 (z (.inr (.inr i)) * deriv S.φ (S.hInit (xstar 1) z 0 i) /
          rms fun j => z (.inr (.inr j)) * deriv S.φ (S.hInit (xstar 1) z 0 j)) := by
  set θ0 := S.init (xstar 1) z with hθ0
  set ℓ0 := deriv S.ℓ (S.f0 (xstar 1) z) with hℓ0
  set w : Fin n → ℝ := fun j => z (.inr (.inr j)) * deriv S.φ (S.hInit (xstar 1) z 0 j) with hw
  set A := S.c (Fin.last 1, .sigma) * (n : ℝ) ^ xstar 1 (Fin.last 1, .sigma) with hA
  have hA0 : 0 < A := mul_pos (hS.consts _) (Real.rpow_pos_of_pos (Nat.cast_pos.2 hn) _)
  have hbp : S.bp θ0 0 = fun j => A * w j := bp_eq_smul S z
  have hrbp : rms (S.bp θ0 0) = A * rms w := by
    rw [hbp, rms_smul, abs_of_pos hA0]
  have hℓ : ℓ0 = deriv S.ℓ (S.out θ0 θ0 0) := rfl
  have hr' := hr
  rw [S.layerRms_grad_in hS, ← hℓ, hrbp] at hr'
  obtain ⟨h1, hrx⟩ := mul_ne_zero_iff.1 hr'
  obtain ⟨hl0, h2⟩ := mul_ne_zero_iff.1 h1
  obtain ⟨-, hρ⟩ := mul_ne_zero_iff.1 h2
  have hℓne : ℓ0 ≠ 0 := fun h => hl0 (by simp [h])
  obtain ⟨hsgn, hs1⟩ := sign_mul_abs_eq hℓne
  set s := Real.sign ℓ0 with hs
  set ρ := rms w with hρdef
  have hdn : ∀ u, S.opt.dir S.ε₀ 1 (s * u) = s * S.dn u := by
    intro u
    rcases hs1 with h | h
    · simp [h, Setup.dn]
    · rw [h, neg_one_mul, neg_one_mul]
      exact dn_odd S u
  have hpos : 0 < |ℓ0| * rms (S.bp θ0 0) * rms S.x :=
    lt_of_le_of_ne (mul_nonneg (mul_nonneg (abs_nonneg _) (rms_nonneg _)) (rms_nonneg _)) (by
      rw [hrbp]
      exact hr'.symm)
  have hbi : S.bp θ0 0 i = A * w i := congrFun hbp i
  have hstep : ∀ a, S.step (xstar 1) θ0 (.inl (i, a)) =
      -S.c (0, .mu) * (s * S.dn (w i / ρ * (S.x a / rms S.x))) := by
    intro a
    rw [step_in S hS, ← hℓ, xstar_in_mu, Real.rpow_zero, mul_one, dir_div _ hpos, hbi, hrbp,
      arg_eq hsgn hl0 hA0.ne' hρ hrx, hdn]
  have hsum : ∑ a, S.step (xstar 1) θ0 (.inl (i, a)) * S.x a = -s * S.lam1 (w i / ρ) := by
    rw [lam1_eq S hS, mul_assoc, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [hstep a]
    field_simp
  have hpre : S.hStep (xstar 1) z 0 i =
      S.hInit (xstar 1) z 0 i + ∑ a, S.step (xstar 1) θ0 (.inl (i, a)) * S.x a := by
    simp only [Setup.hStep, Setup.θ1, Setup.pre, Ops.linear_apply, mul_one, Setup.hInit, Pi.add_apply, add_mul,
      Finset.sum_add_distrib]
    rfl
  rw [hpre, hsum]
  ring

private lemma xstar_out_mu : xstar 1 (Fin.last 1, .mu) = -1 := by simp [xstar, xstarQ]

private lemma step_out (hS : Hyp S) (p : Coord 1 → ℝ) {n : ℕ} (θ : Par 1 d n → ℝ) (j : Fin n) :
    S.step p θ (.inr (.inr j)) = -(S.c (Fin.last 1, .mu) * (n : ℝ) ^ p (Fin.last 1, .mu)) *
      S.opt.dir S.ε₀ (|deriv S.ℓ (S.out θ θ 0)| * rms (S.φ ∘ S.pre θ θ (1 - 1)))
        (deriv S.ℓ (S.out θ θ 0) * (S.φ ∘ S.pre θ θ (1 - 1)) j) := by
  rw [Setup.step, show layer (.inr (.inr j) : Par 1 d n) = Fin.last 1 from rfl, S.layerRms_grad_out hS,
    S.grad_eq hS]
  rfl

/-- The output change of the step: the readout's coherence plus the readout's own update on the new activations. -/
lemma f1_sub_f0 (hS : Hyp S) {n : ℕ} (hn : 0 < n) (z : Par 1 d n → ℝ)
    (hℓ : deriv S.ℓ (S.f0 (xstar 1) z) ≠ 0) (hr : rms (S.φ ∘ S.hInit (xstar 1) z 0) ≠ 0) :
    S.f1 (xstar 1) z - S.f0 (xstar 1) z = S.c (Fin.last 1, .sigma) * S.coh (xstar 1) z -
      S.c (Fin.last 1, .mu) * Real.sign (deriv S.ℓ (S.f0 (xstar 1) z)) *
        ((∑ j, S.dn (S.φ (S.hInit (xstar 1) z 0 j) / rms (S.φ ∘ S.hInit (xstar 1) z 0)) *
          S.φ (S.hStep (xstar 1) z 0 j)) / n) := by
  set θ0 := S.init (xstar 1) z with hθ0
  set ℓ0 := deriv S.ℓ (S.f0 (xstar 1) z) with hℓ0
  set r := rms (S.φ ∘ S.hInit (xstar 1) z 0) with hrdef
  obtain ⟨hsgn, hs1⟩ := sign_mul_abs_eq hℓ
  set s := Real.sign ℓ0 with hs
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hr0 : 0 < r := lt_of_le_of_ne (rms_nonneg _) hr.symm
  have hl0 : |ℓ0| ≠ 0 := abs_ne_zero.2 hℓ
  have hdn : ∀ u, S.opt.dir S.ε₀ 1 (s * u) = s * S.dn u := by
    intro u
    rcases hs1 with h | h
    · simp [h, Setup.dn]
    · rw [h, neg_one_mul, neg_one_mul]
      exact dn_odd S u
  have hθ : ∀ j, S.θ1 (xstar 1) z (.inr (.inr j)) = S.c (Fin.last 1, .sigma) * ((n : ℝ) ^ (-1 : ℝ) * z (.inr (.inr j))) -
      S.c (Fin.last 1, .mu) * (n : ℝ) ^ (-1 : ℝ) * (s * S.dn (S.φ (S.hInit (xstar 1) z 0 j) / r)) := by
    intro j
    have hpos : 0 < |ℓ0| * r := mul_pos (abs_pos.2 hℓ) hr0
    have hstep := step_out S hS (xstar 1) θ0 j
    have hrr : rms (S.φ ∘ S.pre θ0 θ0 (1 - 1)) = r := rfl
    rw [show S.out θ0 θ0 0 = S.f0 (xstar 1) z from rfl, ← hℓ0, xstar_out_mu, hrr, dir_div _ hpos] at hstep
    have harg : ℓ0 * (S.φ ∘ S.pre θ0 θ0 (1 - 1)) j / (|ℓ0| * r) = s * (S.φ (S.hInit (xstar 1) z 0 j) / r) := by
      rw [show (S.φ ∘ S.pre θ0 θ0 (1 - 1)) j = S.φ (S.hInit (xstar 1) z 0 j) from rfl]
      nth_rewrite 1 [hsgn]
      field_simp
    rw [harg, hdn] at hstep
    show S.init (xstar 1) z (.inr (.inr j)) + S.step (xstar 1) θ0 (.inr (.inr j)) = _
    rw [hstep]
    simp only [Setup.init, show layer (.inr (.inr j) : Par 1 d n) = Fin.last 1 from rfl, xstar_out_sigma]
    ring
  have hf1 : S.f1 (xstar 1) z = ∑ j, S.θ1 (xstar 1) z (.inr (.inr j)) * S.φ (S.hStep (xstar 1) z 0 j) := by
    simp only [Setup.f1, Setup.out, Ops.linear_apply, mul_one]
    rfl
  have hf0 : S.f0 (xstar 1) z = ∑ j, S.c (Fin.last 1, .sigma) * ((n : ℝ) ^ (-1 : ℝ) * z (.inr (.inr j))) *
      S.φ (S.hInit (xstar 1) z 0 j) := by
    simp only [Setup.f0, Setup.out, Ops.linear_apply, mul_one, Setup.init]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [show layer (.inr (.inr j) : Par 1 d n) = Fin.last 1 from rfl, xstar_out_sigma]
    rw [show (S.φ ∘ S.pre θ0 θ0 (1 - 1)) j = S.φ (S.hInit (xstar 1) z 0 j) from rfl]
    ring
  simp only [Setup.coh, hf1, hf0, hθ, Real.rpow_neg_one, Finset.sum_div, Finset.mul_sum, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  field_simp
  ring

end WP9

end TensorEngine.Soundness
