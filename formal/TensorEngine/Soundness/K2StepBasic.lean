/- The executed step at k = 2 at x*, exactly off the NonDeg bad set: the input layer's step (`hStep_zero_k2`), the
   hidden layer's (`hStep_one_k2`), the readout coherence and the output change as functions of the tuple. -/
import Mathlib.Basic.Real.Sign
import TensorEngine.Soundness.K2Law
import TensorEngine.Soundness.StableBasic

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (CvP Tight stdPi stdG)

section Gen

variable {k d : ℕ} (S : Setup k d)

private lemma sign_mul_abs_eq {ℓ : ℝ} (h : ℓ ≠ 0) :
    ℓ = Real.sign ℓ * |ℓ| ∧ (Real.sign ℓ = 1 ∨ Real.sign ℓ = -1) := by
  rcases lt_or_gt_of_ne h with h | h
  · simp [Real.sign_of_neg h, abs_of_neg h]
  · simp [Real.sign_of_pos h, abs_of_pos h]

/-- A positive gradient scale only rescales the entry. -/
private lemma dir_div (o : Opt) {r : ℝ} (hr : 0 < r) (ε g : ℝ) : o.dir ε r g = o.dir ε 1 (g / r) := by
  have := Opt.dir_smul o hr ε 1 (g / r)
  rwa [mul_one, mul_div_cancel₀ _ hr.ne'] at this

/-- The input layer's step at any depth: `h₀ - s Λ(bp₀ / rms bp₀)`. -/
private lemma hStep_zero_gen (hS : Hyp S) {n : ℕ} (p : Coord k → ℝ) (hp : p (0, .mu) = 0) (z : Par k d n → ℝ)
    (hr : layerRms (S.grad (S.init p z)) 0 ≠ 0) (i : Fin n) :
    S.hStep p z 0 i = S.hInit p z 0 i - Real.sign (deriv S.ℓ (S.f0 p z)) *
      S.lamK (S.bp (S.init p z) 0 i / rms (S.bp (S.init p z) 0)) := by
  set θ0 := S.init p z with hθ0
  set ℓ0 := deriv S.ℓ (S.f0 p z) with hℓ0
  have hℓ : ℓ0 = deriv S.ℓ (S.out θ0 θ0 0) := rfl
  have hr' := hr
  rw [S.layerRms_grad_in hS, ← hℓ] at hr'
  obtain ⟨h1, hrx⟩ := mul_ne_zero_iff.1 hr'
  obtain ⟨hl0, hρ⟩ := mul_ne_zero_iff.1 h1
  have hℓne : ℓ0 ≠ 0 := fun h => hl0 (by simp [h])
  obtain ⟨hsgn, hs1⟩ := sign_mul_abs_eq hℓne
  set s := Real.sign ℓ0 with hs
  set ρ := rms (S.bp θ0 0) with hρdef
  have hdn : ∀ u, S.opt.dir S.ε₀ 1 (s * u) = s * S.dnK u := by
    intro u
    rcases hs1 with h | h
    · simp [h, Setup.dnK]
    · rw [h, neg_one_mul, neg_one_mul]
      exact dnK_odd S u
  have hpos : 0 < |ℓ0| * ρ * rms S.x :=
    lt_of_le_of_ne (mul_nonneg (mul_nonneg (abs_nonneg _) (rms_nonneg _)) (rms_nonneg _)) hr'.symm
  have hstep : ∀ a, S.step p θ0 (.inl (i, a)) =
      -S.c (0, .mu) * (s * S.dnK (S.bp θ0 0 i / ρ * (S.x a / rms S.x))) := by
    intro a
    have harg : ℓ0 * (S.bp θ0 0 i * S.x a) / (|ℓ0| * ρ * rms S.x) = s * (S.bp θ0 0 i / ρ * (S.x a / rms S.x)) := by
      nth_rewrite 1 [hsgn]
      field_simp
    rw [S.step_in hS, ← hℓ, hp, Real.rpow_zero, mul_one, dir_div _ hpos, harg, hdn]
  have hsum : ∑ a, S.step p θ0 (.inl (i, a)) * S.x a = -s * S.lamK (S.bp θ0 0 i / ρ) := by
    rw [lamK_eq S hS, mul_assoc, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [hstep a]
    field_simp
  have hpre : S.hStep p z 0 i = S.hInit p z 0 i + ∑ a, S.step p θ0 (.inl (i, a)) * S.x a := by
    simp only [Setup.hStep, Setup.θ1, Setup.pre, Ops.linear_apply, mul_one, Setup.hInit, Pi.add_apply, add_mul,
      Finset.sum_add_distrib]
    rfl
  rw [hpre, hsum]
  ring

end Gen

section Tuple

variable {d n : ℕ} (S : Setup 2 d)

/-- `G = W û` of a split draw `(r, W)`. -/
private def gW (r : HidRest 2 d n 0 → ℝ) (W : Fin n × Fin n → ℝ) : Fin n → ℝ :=
  fun i => ∑ j, W (i, j) * hidU S 0 (xstar 2) r j

/-- `ξ = Wᵀ bp₁` of a split draw `(r, W)`. -/
private def xiW (r : HidRest 2 d n 0 → ℝ) (W : Fin n × Fin n → ℝ) : Fin n → ℝ :=
  fun j => ∑ i, W (i, j) * k2Y S r (gW S r W) i

private lemma k2Map_asm (r : HidRest 2 d n 0 → ℝ) (W : Fin n × Fin n → ℝ) :
    k2Map S (hidAsm 0 r W) = (((r, gW S r W), xiW S r W),
      fun i => ∑ j, W (i, j) * k2U S ((r, gW S r W), xiW S r W) j) := by
  have hs : hidSplit 0 (hidAsm 0 r W) = (r, W) := (hidSplit 0).apply_symm_apply (r, W)
  simp only [k2Map, hs]
  rfl

variable {S}

private lemma bp_one_eq (hn : 0 < n) (r : HidRest 2 d n 0 → ℝ) (W : Fin n × Fin n → ℝ) :
    S.bp (S.init (xstar 2) (hidAsm 0 r W)) 1 = k2Y S r (gW S r W) :=
  bp_above 0 (xstar 2) hn r W

private lemma bp_zero_eq (hn : 0 < n) (r : HidRest 2 d n 0 → ℝ) (W : Fin n × Fin n → ℝ) :
    S.bp (S.init (xstar 2) (hidAsm 0 r W)) 0 = fun j => S.c (hidL 0, .sigma) * (n : ℝ) ^ xstar 2 (hidL 0, .sigma) *
      k2b S r (xiW S r W) j := by
  funext j
  refine (bp_hid (S := S) 0 (xstar 2) hn r W j).trans ?_
  simp only [xiW, k2b, hidD, k2h0, mul_assoc]
  rfl

private lemma hInit_zero_eq (r : HidRest 2 d n 0 → ℝ) (W : Fin n × Fin n → ℝ) :
    S.hInit (xstar 2) (hidAsm 0 r W) 0 = k2h0 S r :=
  hInit_hidAsm_le 0 S (xstar 2) r W 0 (j := 0) (Nat.zero_le _)

private lemma hInit_one_eq (hn : 0 < n) (r : HidRest 2 d n 0 → ℝ) (W : Fin n × Fin n → ℝ) :
    S.hInit (xstar 2) (hidAsm 0 r W) 1 = k2h1 S r (gW S r W) :=
  hInit_hidAsm_congr 0 S (xstar 2) r W _ (hidG_rk1 0 (xstar 2) hn r W) 1

private lemma f0_eq (hn : 0 < n) (r : HidRest 2 d n 0 → ℝ) (W : Fin n × Fin n → ℝ) :
    S.f0 (xstar 2) (hidAsm 0 r W) = S.f0 (xstar 2) (k2z S r (gW S r W)) := by
  have hout : ∀ (b : Fin n × Fin n → ℝ) (j : Fin n), S.init (xstar 2) (hidAsm 0 r b) (.inr (.inr j)) =
      S.init (xstar 2) (hidAsm 0 r 0) (.inr (.inr j)) := fun b j => by
    simp only [Setup.init, hidAsm_ne 0 r b (out_not_hid j), hidAsm_ne 0 r 0 (out_not_hid j)]
  have h1 := hInit_hidAsm_congr 0 S (xstar 2) r W _ (hidG_rk1 0 (xstar 2) hn r W) 1
  simp only [Setup.f0, Setup.out_eq, hout W, k2z, hout (rk1 (hidU S 0 (xstar 2) r) (gW S r W))]
  exact Finset.sum_congr rfl fun j _ => by
    have := congrFun h1 j
    simp only [Setup.hInit] at this
    show _ * S.φ (S.pre _ _ 1 j) = _ * S.φ (S.pre _ _ 1 j)
    rw [this]
    rfl

/-- The scale `c₁ n^-1/2` of the hidden weight is positive. -/
private lemma hid_scale_pos (hS : Hyp S) (hn : 0 < n) :
    0 < S.c (hidL 0, .sigma) * (n : ℝ) ^ xstar 2 (hidL 0, .sigma) :=
  coef_pos S (xstar 2) hS hn _ _

/-- Off the NonDeg bad set no normaliser of the tuple vanishes. -/
private lemma nonzero (hS : Hyp S) (hn : 0 < n) (r : HidRest 2 d n 0 → ℝ) (W : Fin n × Fin n → ℝ)
    (hz : hidAsm 0 r W ∉ k2BadZ S n) :
    deriv S.ℓ (S.f0 (xstar 2) (k2z S r (gW S r W))) ≠ 0 ∧ rms (k2Y S r (gW S r W)) ≠ 0 ∧
      rms (k2b S r (xiW S r W)) ≠ 0 ∧ rms (hidIn 0 S (xstar 2) r) ≠ 0 ∧
      rms (S.φ ∘ k2h1 S r (gW S r W)) ≠ 0 := by
  simp only [k2BadZ, Set.mem_ofPred_eq, not_exists] at hz
  have h0 := hz 0
  have h1 := hz (hidL 0)
  have h2 := hz (Fin.last 2)
  rw [S.layerRms_grad_in hS] at h0
  rw [S.layerRms_grad_hid hS] at h1
  rw [S.layerRms_grad_out hS] at h2
  change |deriv S.ℓ (S.f0 (xstar 2) (hidAsm 0 r W))| * rms (S.bp (S.init (xstar 2) (hidAsm 0 r W)) 0) *
    rms S.x ≠ 0 at h0
  change |deriv S.ℓ (S.f0 (xstar 2) (hidAsm 0 r W))| * rms (S.bp (S.init (xstar 2) (hidAsm 0 r W)) 1) *
    rms (S.φ ∘ S.hInit (xstar 2) (hidAsm 0 r W) 0) ≠ 0 at h1
  change |deriv S.ℓ (S.f0 (xstar 2) (hidAsm 0 r W))| * rms (S.φ ∘ S.hInit (xstar 2) (hidAsm 0 r W) 1) ≠ 0 at h2
  rw [bp_zero_eq hn r W, rms_smul, abs_of_pos (hid_scale_pos hS hn)] at h0
  rw [bp_one_eq hn r W, hInit_zero_eq] at h1
  rw [hInit_one_eq hn r W] at h2
  rw [f0_eq hn r W] at h0 h1 h2
  exact ⟨abs_ne_zero.1 (left_ne_zero_of_mul (left_ne_zero_of_mul h0)),
    right_ne_zero_of_mul (left_ne_zero_of_mul h1),
    right_ne_zero_of_mul (right_ne_zero_of_mul (left_ne_zero_of_mul h0)),
    right_ne_zero_of_mul h1, right_ne_zero_of_mul h2⟩

private lemma init_hid_eq (r : HidRest 2 d n 0 → ℝ) (W : Fin n × Fin n → ℝ) (i j : Fin n) :
    S.init (xstar 2) (hidAsm 0 r W) (.inr (.inl (0, i, j))) =
      S.c (hidL 0, .sigma) * (n : ℝ) ^ xstar 2 (hidL 0, .sigma) * W (i, j) := by
  unfold Setup.init
  rw [hidAsm_blk]
  rfl

/-- The hidden weight's step on the new activations: `-c₁μ F_n(ŷ)`. -/
private lemma step_hid_sum (hS : Hyp S) (hn : 0 < n) (r : HidRest 2 d n 0 → ℝ) (W : Fin n × Fin n → ℝ)
    (hz : hidAsm 0 r W ∉ k2BadZ S n) (i : Fin n) (v : Fin n → ℝ) :
    ∑ j, S.step (xstar 2) (S.init (xstar 2) (hidAsm 0 r W)) (.inr (.inl (0, i, j))) * v j =
      -(S.c (hidL 0, .mu) * (∑ j, S.dnK (k2sgn S r (gW S r W) * (k2Y S r (gW S r W) i / rms (k2Y S r (gW S r W))) *
        (hidIn 0 S (xstar 2) r j / rms (hidIn 0 S (xstar 2) r))) * v j) / n) := by
  obtain ⟨hl, hy, -, hu, -⟩ := nonzero hS hn r W hz
  obtain ⟨hsgn, -⟩ := sign_mul_abs_eq hl
  have hρ : 0 < |deriv S.ℓ (S.f0 (xstar 2) (k2z S r (gW S r W)))| * rms (k2Y S r (gW S r W)) *
      rms (hidIn 0 S (xstar 2) r) :=
    mul_pos (mul_pos (abs_pos.2 hl) (lt_of_le_of_ne (rms_nonneg _) hy.symm))
      (lt_of_le_of_ne (rms_nonneg _) hu.symm)
  have hn' : (n : ℝ) ≠ 0 := (Nat.cast_pos.2 hn).ne'
  have hstep : ∀ j, S.step (xstar 2) (S.init (xstar 2) (hidAsm 0 r W)) (.inr (.inl (0, i, j))) =
      -(S.c (hidL 0, .mu) * (n : ℝ)⁻¹) * S.dnK (k2sgn S r (gW S r W) * (k2Y S r (gW S r W) i /
        rms (k2Y S r (gW S r W))) * (hidIn 0 S (xstar 2) r j / rms (hidIn 0 S (xstar 2) r))) := by
    intro j
    have h := S.step_hid hS (xstar 2) (S.init (xstar 2) (hidAsm 0 r W)) 0 i j
    change S.step (xstar 2) (S.init (xstar 2) (hidAsm 0 r W)) (.inr (.inl (0, i, j))) =
      -(S.c (hidL 0, .mu) * (n : ℝ) ^ xstar 2 (hidL 0, .mu)) * S.opt.dir S.ε₀
        (|deriv S.ℓ (S.f0 (xstar 2) (hidAsm 0 r W))| * rms (S.bp (S.init (xstar 2) (hidAsm 0 r W)) 1) *
          rms (S.φ ∘ S.hInit (xstar 2) (hidAsm 0 r W) 0))
        (deriv S.ℓ (S.f0 (xstar 2) (hidAsm 0 r W)) * (S.bp (S.init (xstar 2) (hidAsm 0 r W)) 1 i *
          (S.φ ∘ S.hInit (xstar 2) (hidAsm 0 r W) 0) j)) at h
    rw [bp_one_eq hn r W, hInit_zero_eq, f0_eq hn r W] at h
    change _ = _ * S.opt.dir S.ε₀ (_ * _ * rms (hidIn 0 S (xstar 2) r)) (_ * (_ * hidIn 0 S (xstar 2) r j)) at h
    rw [h, xstar_hid_mu, Real.rpow_neg_one]
    have harg : deriv S.ℓ (S.f0 (xstar 2) (k2z S r (gW S r W))) * (k2Y S r (gW S r W) i *
        hidIn 0 S (xstar 2) r j) / (|deriv S.ℓ (S.f0 (xstar 2) (k2z S r (gW S r W)))| * rms (k2Y S r (gW S r W)) *
        rms (hidIn 0 S (xstar 2) r)) = k2sgn S r (gW S r W) * (k2Y S r (gW S r W) i / rms (k2Y S r (gW S r W))) *
        (hidIn 0 S (xstar 2) r j / rms (hidIn 0 S (xstar 2) r)) := by
      nth_rewrite 1 [hsgn]
      field_simp
      unfold k2sgn
      ring
    rw [dir_div _ (by exact hρ), harg]
    rfl
  simp only [hstep, mul_assoc, ← Finset.mul_sum]
  ring

end Tuple

/-! ## T3a `K2StepBasic.lean`: the executed step at k = 2, exactly, off the NonDeg bad set -/

section Network

variable {d n : ℕ} (S : Setup 2 d)

/-- The input layer's step: h₀' = h₀ - s Λ(b̂). -/
lemma hStep_zero_k2 (hS : Hyp S) (hn : 0 < n) (z : Par 2 d n → ℝ) (hz : z ∉ k2BadZ S n) :
    S.hStep (xstar 2) z 0 = k2h0' S (k2Map S z).1.1.1 (k2Map S z).1.1.2 (k2Map S z).1.2 := by
  obtain ⟨r, W, rfl⟩ : ∃ r W, z = hidAsm 0 r W := ⟨_, _, (hidAsm_hidSplit 0 z).symm⟩
  rw [k2Map_asm]
  have hr : layerRms (S.grad (S.init (xstar 2) (hidAsm 0 r W))) 0 ≠ 0 := fun h => hz ⟨0, h⟩
  have hA := hid_scale_pos hS hn
  funext i
  rw [hStep_zero_gen S hS (xstar 2) (xstar_zero_mu 2) _ hr i, hInit_zero_eq, bp_zero_eq hn r W, f0_eq hn r W,
    rms_smul, abs_of_pos hA, mul_div_mul_left _ _ hA.ne']
  rfl

/-- The hidden layer's step: h₁' = c₁ n^-1/2 Z_h u' - c₁μ F_n(ŷ). -/
lemma hStep_one_k2 (hS : Hyp S) (hn : 0 < n) (z : Par 2 d n → ℝ) (hz : z ∉ k2BadZ S n) :
    S.hStep (xstar 2) z 1 = k2h1' S (k2Map S z) := by
  obtain ⟨r, W, rfl⟩ : ∃ r W, z = hidAsm 0 r W := ⟨_, _, (hidAsm_hidSplit 0 z).symm⟩
  have h0 := hStep_zero_k2 S hS hn _ hz
  rw [k2Map_asm] at h0 ⊢
  funext i
  have hpre : S.hStep (xstar 2) (hidAsm 0 r W) 1 i = ∑ j, (S.init (xstar 2) (hidAsm 0 r W) (.inr (.inl (0, i, j))) +
      S.step (xstar 2) (S.init (xstar 2) (hidAsm 0 r W)) (.inr (.inl (0, i, j)))) *
        S.φ (k2h0' S r (gW S r W) (xiW S r W) j) := by
    rw [Setup.hStep, S.pre_succ _ _ (m := 0) (by norm_num)]
    refine Finset.sum_congr rfl fun j _ => ?_
    have := congrFun h0 j
    rw [Setup.hStep] at this
    rw [this]
    rfl
  rw [hpre]
  simp only [add_mul, Finset.sum_add_distrib]
  rw [step_hid_sum hS hn r W hz i]
  have e1 : ∑ j, S.init (xstar 2) (hidAsm 0 r W) (.inr (.inl (0, i, j))) * S.φ (k2h0' S r (gW S r W) (xiW S r W) j) =
      S.c (hidL 0, .sigma) * (n : ℝ) ^ xstar 2 (hidL 0, .sigma) *
        ∑ j, W (i, j) * S.φ (k2h0' S r (gW S r W) (xiW S r W) j) := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by rw [init_hid_eq]; ring
  rw [e1]
  simp only [k2h1', k2F, k2U, Function.comp_apply]
  ring

lemma coh_k2 (hS : Hyp S) (hn : 0 < n) (z : Par 2 d n → ℝ) (hz : z ∉ k2BadZ S n) :
    S.coh (xstar 2) z = k2coh S (k2Map S z) := by
  obtain ⟨r, W, rfl⟩ : ∃ r W, z = hidAsm 0 r W := ⟨_, _, (hidAsm_hidSplit 0 z).symm⟩
  have h1 := hStep_one_k2 S hS hn _ hz
  rw [k2Map_asm] at h1 ⊢
  unfold Setup.coh k2coh
  change (∑ j, hidAsm 0 r W (.inr (.inr j)) * (S.φ (S.hStep (xstar 2) (hidAsm 0 r W) 1 j) -
    S.φ (S.hInit (xstar 2) (hidAsm 0 r W) 1 j))) / n = _
  rw [h1, hInit_one_eq hn r W]
  refine congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun j _ => ?_)
  rw [hidAsm_ne 0 r W (out_not_hid j)]
  rfl

lemma f1_sub_f0_k2 (hS : Hyp S) (hn : 0 < n) (z : Par 2 d n → ℝ) (hz : z ∉ k2BadZ S n) :
    S.f1 (xstar 2) z - S.f0 (xstar 2) z = k2out S (k2Map S z) := by
  obtain ⟨r, W, rfl⟩ : ∃ r W, z = hidAsm 0 r W := ⟨_, _, (hidAsm_hidSplit 0 z).symm⟩
  have hc := coh_k2 S hS hn _ hz
  have h1 := hStep_one_k2 S hS hn _ hz
  obtain ⟨hl, -, -, -, hh⟩ := nonzero hS hn r W hz
  rw [k2Map_asm] at hc h1 ⊢
  obtain ⟨hsgn, hs1⟩ := sign_mul_abs_eq hl
  have hdn : ∀ u, S.opt.dir S.ε₀ 1 (k2sgn S r (gW S r W) * u) = k2sgn S r (gW S r W) * S.dnK u := by
    intro u
    rcases hs1 with h | h
    · simp [k2sgn, h, Setup.dnK]
    · simp only [k2sgn, h, neg_one_mul]
      exact dnK_odd S u
  have hρ : 0 < |deriv S.ℓ (S.f0 (xstar 2) (k2z S r (gW S r W)))| * rms (S.φ ∘ k2h1 S r (gW S r W)) :=
    mul_pos (abs_pos.2 hl) (lt_of_le_of_ne (rms_nonneg _) hh.symm)
  have hstep : ∀ j, S.step (xstar 2) (S.init (xstar 2) (hidAsm 0 r W)) (.inr (.inr j)) =
      -(S.c (Fin.last 2, .mu) * (n : ℝ)⁻¹) * (k2sgn S r (gW S r W) *
        S.dnK (S.φ (k2h1 S r (gW S r W) j) / rms (S.φ ∘ k2h1 S r (gW S r W)))) := by
    intro j
    have h := S.step_out hS (xstar 2) (S.init (xstar 2) (hidAsm 0 r W)) j
    change S.step (xstar 2) (S.init (xstar 2) (hidAsm 0 r W)) (.inr (.inr j)) =
      -(S.c (Fin.last 2, .mu) * (n : ℝ) ^ xstar 2 (Fin.last 2, .mu)) * S.opt.dir S.ε₀
        (|deriv S.ℓ (S.f0 (xstar 2) (hidAsm 0 r W))| * rms (S.φ ∘ S.hInit (xstar 2) (hidAsm 0 r W) 1))
        (deriv S.ℓ (S.f0 (xstar 2) (hidAsm 0 r W)) * (S.φ ∘ S.hInit (xstar 2) (hidAsm 0 r W) 1) j) at h
    rw [hInit_one_eq hn r W, f0_eq hn r W] at h
    rw [h, xstar_last_mu (k := 2) (by norm_num), Real.rpow_neg_one, dir_div _ hρ]
    have harg : deriv S.ℓ (S.f0 (xstar 2) (k2z S r (gW S r W))) * (S.φ ∘ k2h1 S r (gW S r W)) j /
        (|deriv S.ℓ (S.f0 (xstar 2) (k2z S r (gW S r W)))| * rms (S.φ ∘ k2h1 S r (gW S r W))) =
        k2sgn S r (gW S r W) * (S.φ (k2h1 S r (gW S r W) j) / rms (S.φ ∘ k2h1 S r (gW S r W))) := by
      nth_rewrite 1 [hsgn]
      field_simp
      unfold k2sgn
      rfl
    rw [harg, hdn]
  have hsum : ∑ j, S.step (xstar 2) (S.init (xstar 2) (hidAsm 0 r W)) (.inr (.inr j)) *
      S.φ (S.hStep (xstar 2) (hidAsm 0 r W) (2 - 1) j) = -(S.c (Fin.last 2, .mu) * k2sgn S r (gW S r W)) *
        ((∑ j, S.dnK (S.φ (k2h1 S r (gW S r W) j) / rms (S.φ ∘ k2h1 S r (gW S r W))) *
          S.φ (k2h1' S (((r, gW S r W), xiW S r W),
            fun i => ∑ j, W (i, j) * k2U S ((r, gW S r W), xiW S r W) j) j)) / n) := by
    rw [show S.hStep (xstar 2) (hidAsm 0 r W) (2 - 1) = _ from h1]
    simp only [hstep, Finset.sum_div, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  rw [S.f1_sub_f0_coh (xstar 2) hn, hc, hsum, xstar_last_sigma (k := 2) (by norm_num),
    Real.rpow_neg_one]
  unfold k2out
  have hn' : (n : ℝ) ≠ 0 := (Nat.cast_pos.2 hn).ne'
  field_simp
  ring

/-- A vanishing normaliser of the tuple is a vanishing layer gradient. -/
lemma k2Map_bad (hS : Hyp S) (hn : 0 < n) (z : Par 2 d n → ℝ) (hz : k2Map S z ∈ k2Bad S) : z ∈ k2BadZ S n := by
  by_contra hzb
  obtain ⟨r, W, rfl⟩ : ∃ r W, z = hidAsm 0 r W := ⟨_, _, (hidAsm_hidSplit 0 z).symm⟩
  obtain ⟨h1, h2, h3, h4, h5⟩ := nonzero hS hn r W hzb
  rw [k2Map_asm] at hz
  rcases hz with h | h | h | h | h
  exacts [h4 h, h2 h, h3 h, h1 h, h5 h]

end Network

end TensorEngine.Soundness
