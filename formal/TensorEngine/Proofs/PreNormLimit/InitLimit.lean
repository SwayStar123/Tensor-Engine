/- The EXECUTED pre-norm stream at initialisation converges to N(0, q_l) with the explicit recursion `preQ`: the master theorem
   for the pre-norm program (`preT_limit`) applied to the degree-1 test function f ∘ x0Row, the law of the limit stream
   (`x0Row_law`), and the exact identification of the executed stream with the program (`rState_exec` at t = 0, `val_x0`).
   The program used is the T = 0 program with the backward functions dact = dl = 0 (they do not enter the forward
   stream; the master theorem needs them Lipschitz). -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.PreNormLimit.Init
import TensorEngine.Proofs.PreNormLimit.ExecLimit
import TensorEngine.Proofs.ResidualLimit.Gauss

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.PreNorm

open TensorEngine.Programs TensorEngine.Programs.GenX

section X0PL

lemma abs_eg_le {k : ℕ} (g : Fin k → ℝ) (i : ℕ) : |eg g i| ≤ ‖g‖ := by
  unfold eg
  split_ifs with h
  · rw [← Real.norm_eq_abs]
    exact norm_le_pi_norm g ⟨i, h⟩
  · simpa using norm_nonneg g

lemma eg_sub {k : ℕ} (g g' : Fin k → ℝ) (i : ℕ) : eg (g - g') i = eg g i - eg g' i := by
  unfold eg
  split_ifs <;> simp

lemma x0Row_sub (c : ℝ) (L T l : ℕ) {k : ℕ} (g g' : Fin k → ℝ) :
    x0Row c L T l (g - g') = x0Row c L T l g - x0Row c L T l g' := by
  unfold x0Row
  simp only [eg_sub, Finset.sum_sub_distrib]
  ring

/-- |x0Row g| ≤ (1 + |c| l) ‖g‖. -/
lemma abs_x0Row_le (c : ℝ) (L T l : ℕ) {k : ℕ} (g : Fin k → ℝ) :
    |x0Row c L T l g| ≤ (1 + |c| * l) * ‖g‖ := by
  unfold x0Row
  have h1 := abs_eg_le g 0
  have h2 : |c * ∑ j : Fin l, eg g (iF L T j 0)| ≤ |c| * l * ‖g‖ := by
    rw [abs_mul]
    have : |∑ j : Fin l, eg g (iF L T j 0)| ≤ l * ‖g‖ := by
      calc |∑ j : Fin l, eg g (iF L T j 0)| ≤ ∑ j : Fin l, |eg g (iF L T j 0)| := Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ _j : Fin l, ‖g‖ := Finset.sum_le_sum fun j _ => abs_eg_le g _
        _ = l * ‖g‖ := by simp
    calc |c| * |∑ j : Fin l, eg g (iF L T j 0)| ≤ |c| * (l * ‖g‖) := mul_le_mul_of_nonneg_left this (abs_nonneg c)
      _ = |c| * l * ‖g‖ := by ring
  calc |eg g 0 + c * ∑ j : Fin l, eg g (iF L T j 0)| ≤ |eg g 0| + |c * ∑ j : Fin l, eg g (iF L T j 0)| :=
        abs_add_le _ _
    _ ≤ ‖g‖ + |c| * l * ‖g‖ := add_le_add h1 h2
    _ = (1 + |c| * l) * ‖g‖ := by ring

/-- A degree-1 pseudo-Lipschitz function of the step-0 stream is a degree-1 pseudo-Lipschitz function of the G-var row. -/
lemma pl_x0Row {f : ℝ → ℝ} {Lf : ℝ} (hLf : 0 ≤ Lf) (hf : ResNet.PL1 f Lf 1) (c : ℝ) (L T l : ℕ) {k : ℕ} :
    Limits.PseudoLipschitz (fun g : Fin k → ℝ => f (x0Row c L T l g)) (Lf * (1 + |c| * l) ^ 2) 1 := by
  intro g g'
  set C : ℝ := 1 + |c| * l with hC
  have hC1 : 1 ≤ C := by have : 0 ≤ |c| * l := by positivity
                         linarith
  have hC0 : 0 ≤ C := by linarith
  have hd := hf (x0Row c L T l g) (x0Row c L T l g')
  have hsub : |x0Row c L T l g - x0Row c L T l g'| ≤ C * ‖g - g'‖ := by
    rw [← x0Row_sub]
    exact abs_x0Row_le c L T l (g - g')
  have ha := abs_x0Row_le c L T l g
  have hb := abs_x0Row_le c L T l g'
  have hs : 1 + |x0Row c L T l g| + |x0Row c L T l g'| ≤ C * (1 + ‖g‖ + ‖g'‖) := by
    have := norm_nonneg g
    have := norm_nonneg g'
    nlinarith
  calc |f (x0Row c L T l g) - f (x0Row c L T l g')|
      ≤ Lf * (1 + |x0Row c L T l g| + |x0Row c L T l g'|) ^ 1 * |x0Row c L T l g - x0Row c L T l g'| := hd
    _ ≤ Lf * (C * (1 + ‖g‖ + ‖g'‖)) ^ 1 * (C * ‖g - g'‖) := by
        rw [pow_one, pow_one]
        have h0 : 0 ≤ 1 + |x0Row c L T l g| + |x0Row c L T l g'| := by positivity
        calc Lf * (1 + |x0Row c L T l g| + |x0Row c L T l g'|) * |x0Row c L T l g - x0Row c L T l g'|
            ≤ Lf * (C * (1 + ‖g‖ + ‖g'‖)) * |x0Row c L T l g - x0Row c L T l g'| :=
              mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hs hLf) (abs_nonneg _)
          _ ≤ Lf * (C * (1 + ‖g‖ + ‖g'‖)) * (C * ‖g - g'‖) :=
              mul_le_mul_of_nonneg_left hsub (by positivity)
    _ = Lf * C ^ 2 * (1 + ‖g‖ + ‖g'‖) ^ 1 * ‖g - g'‖ := by ring

end X0PL

section InitLimit

variable (act : ℝ → ℝ) (c γ s0 σv ε : ℝ) (L : ℕ)

local notation "Z" => (fun _ : ℝ => (0 : ℝ))

lemma lip_zero : Lip (fun _ : ℝ => (0 : ℝ)) := ⟨0, le_rfl, fun x y => by simp⟩

/-- **The executed pre-norm stream at initialisation.** For ε > 0, act Lipschitz, every depth L, every l ≤ L and every degree-1
    pseudo-Lipschitz f: (1/n) Σ_i f(x_l,i) → E f(√q_l Z) in probability, q_l = `preQ`; the stream x_l is the executed
    network's (`netX`, from the program's arrays at t = 0: the T = 0 program with dact = dl = 0 and every learning rate 0). -/
theorem preInit_limit (hε : 0 < ε) (ha : Lip act) {f : ℝ → ℝ} {Lf : ℝ} (hLf : 0 ≤ Lf) (hf : ResNet.PL1 f Lf 1) {l : ℕ}
    (hl : l ≤ L) (ζ : ℝ) (hζ : 0 < ζ) :
    Tendsto (fun n => matsLaw (L + 3) n {Ws | ζ ≤ |(∑ i, f (netX act ε γ c
        (rState act Z Z (NormNet.sN ε) ε c 0 0 0 γ s0 σv L 0 Ws 0).2.1 (rState act Z Z (NormNet.sN ε) ε c 0 0 0 γ s0 σv L 0 Ws 0).1
        l i)) / n - Limits.gaussAvg f (preQ act ε γ s0 c l).toNNReal|}) atTop (𝓝 0) := by
  have hsc : ScaleLim (NormNet.sN ε) act ε γ s0 c L := by
    intro l' _
    exact NormNet.sN_of_nonneg ε (preQ_nonneg act ε γ s0 c l')
  have hcont : Continuous f := ResNet.PL1.continuous hLf hf
  have hlaw := x0Row_law (dact := Z) (dl := Z) (ηu := 0) (ηW := 0) (ηv := 0) act (NormNet.sN ε) c γ s0 σv ε L 0 ha hsc hε.le hl
    hcont.measurable
  have hmaster := (preT_limit (act := act) (dact := Z) (dl := Z) (sc := NormNet.sN ε) (B := 0) c 0 0 0 γ s0 σv L 0 ha lip_zero
    (fun x => by simp) lip_zero (NormNet.sN_lip hε)).1 (fun g => f (x0Row c L 0 l g)) _ (pl_x0Row hLf hf c L 0 l) ζ hζ
  refine hmaster.congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq]
  have hS := scaleOK_sN (act := act) (dact := Z) (dl := Z) c 0 0 0 γ s0 σv ε L 0 Ws
  have hX := (rState_exec hS (scalePos_of_eps hε) (Nat.zero_le 0)).2.1 l hl
  have hrow : ∀ i : Fin n, netX act ε γ c (rState act Z Z (NormNet.sN ε) ε c 0 0 0 γ s0 σv L 0 Ws 0).2.1
      (rState act Z Z (NormNet.sN ε) ε c 0 0 0 γ s0 σv L 0 Ws 0).1 l i
      = x0Row c L 0 l (rG act Z Z (NormNet.sN ε) c 0 0 0 γ s0 σv L 0 Ws i) := fun i => by
    rw [hX i]
    exact val_x0 (rRw act Z Z (NormNet.sN ε) c 0 0 0 γ s0 σv L 0 Ws i) _ hl
  simp only [hrow, hlaw]

/-- The mean square of the executed stream x_l at initialisation (l < L: the norm's input) → q_l = `preQ`. -/
theorem preInit_ms_limit (hε : 0 < ε) (ha : Lip act) {l : ℕ} (hl : l < L) (ζ : ℝ) (hζ : 0 < ζ) :
    Tendsto (fun n => matsLaw (L + 3) n {Ws | ζ ≤ |Ops.meanSquare n (netX act ε γ c
        (rState act Z Z (NormNet.sN ε) ε c 0 0 0 γ s0 σv L 0 Ws 0).2.1
        (rState act Z Z (NormNet.sN ε) ε c 0 0 0 γ s0 σv L 0 Ws 0).1 l) - preQ act ε γ s0 c l|}) atTop (𝓝 0) := by
  have hsc : ScaleLim (NormNet.sN ε) act ε γ s0 c L := by
    intro l' _
    exact NormNet.sN_of_nonneg ε (preQ_nonneg act ε γ s0 c l')
  have h := preExec_ms_limit (act := act) (dact := Z) (dl := Z) (B := 0) c 0 0 0 γ s0 σv ε L 0 ha lip_zero
    (fun x => by simp) lip_zero hε (Nat.zero_le 0) hl ζ hζ
  rwa [momStar_iM_preQ act Z Z (NormNet.sN ε) c 0 0 0 γ s0 σv ε L 0 ha hsc hε.le hl] at h

end InitLimit

end TensorEngine.Programs.PreNorm
