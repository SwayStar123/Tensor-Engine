/- The link from the proven claims to the per-op theorems' `hid` hypotheses, for the linear map: instead of a
   hand-restated identity, the hypothesis is discharged by the proven `linear_init_forward_identity_holds` /
   `linear_init_coherent_identity_holds` (area Linear) at every N, for a family of probability spaces, weights and
   inputs that meet the claims' own hypotheses. So a wrong restatement could not slip in here: the statement is about
   the real second moment of `Ops.linear` (the executable op GraphModel runs). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Linear
import TensorEngine.Proofs.RuleCheck.Forward
import TensorEngine.Proofs.RuleCheck.Sizes

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- `forward` of a linear op at init, from claims.LINEAR_INIT_FORWARD itself: for every N ≥ 1 a probability space
    Ω N, a row i of a random matrix W (orthogonal entries of second moment sd², in L²) independent of the input x
    (in L²), with n inputs, n of order N^fan_in (`SizeTheta`); the multiplier kf, the weight scale sd and the input's mean square have the
    model's scales. Then the output entry's second moment E[(Ops.linear kf W x)_i²] has the scale the model
    computes. -/
theorem forward_linear_init_of_claim (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "linear") (x σ k : Exp)
    (rest : List Exp) (μ g : Option Exp) (ctx : Ctx) (hf : ctx.factor = some k)
    (hcoh : initCoherent op ctx.assumptions = false) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) (some ⟨some σ, μ, g⟩) ctx).run s = .ok (ts, s'))
    (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (m nn : ℝ → ℕ) (kf sd : ℝ → ℝ) (W : ∀ N, Fin (m N) → Fin (nn N) → Ω N → ℝ) (xv : ∀ N, Fin (nn N) → Ω N → ℝ)
    (i : ∀ N, Fin (m N)) (hW2 : ∀ N j, MemLp (W N (i N) j) 2) (hx2 : ∀ N j, MemLp (xv N j) 2)
    (horth : ∀ N j j', j ≠ j' → ∫ ω, W N (i N) j ω * W N (i N) j' ω = 0)
    (hsd : ∀ N j, ∫ ω, (W N (i N) j ω) ^ 2 = sd N ^ 2)
    (hind : ∀ N, IndepFun (fun ω j => W N (i N) j ω) (fun ω j => xv N j ω))
    (hn : SizeTheta A r nn (fans op).1)
    (hs : Upper A r (fun N => sd N ^ 2) σ) (hk2 : Upper A r (fun N => kf N ^ 2) k)
    (hxs : Upper A r (fun N => (∑ j, ∫ ω, (xv N j ω) ^ 2) / nn N) x) :
    ∃ mm, maxList ts = some mm ∧
      Upper A r (fun N => ∫ ω, (Ops.linear (kf N) (fun i' j => W N i' j ω) (fun j => xv N j ω) (i N)) ^ 2) mm := by
  obtain ⟨c1, c2, hc1, hc2, hb⟩ := hn.ratio_bounds
  have hρ0 : ∀ N : ℝ, 1 ≤ N → 0 ≤ sizeRatio A r nn (fans op).1 N := fun N hN => (hn.ratio_pos hN).le
  have hm0 : ∀ N : ℝ, 1 ≤ N → 0 ≤ (∑ j, ∫ ω, (xv N j ω) ^ 2) / nn N := fun N _ =>
    div_nonneg (Finset.sum_nonneg fun j _ => integral_nonneg fun ω => sq_nonneg _) (Nat.cast_nonneg _)
  refine forward_linear_init_sound hr op hk x σ k rest μ g ctx hf hcoh s ts s' h _ (fun N => sd N ^ 2)
    (fun N => sizeRatio A r nn (fans op).1 N * ((∑ j, ∫ ω, (xv N j ω) ^ 2) / nn N)) (fun N => kf N ^ 2)
    (fun N => N ^ val A r (fans op).1) hs
    (upper_fmul (c := c2) (fun N hN => ⟨hρ0 N hN, (hb N hN).2⟩) hm0 hxs) hk2 (fun N _ => rfl)
    ⟨fun N _ => sq_nonneg _, fun N hN => mul_nonneg (hρ0 N hN) (hm0 N hN), fun N _ => sq_nonneg _⟩
    (fun N hN => ?_)
  have hnpos : (0 : ℝ) < nn N := count_pos_c hn N hN
  have hP : (0 : ℝ) < N ^ val A r (fans op).1 := Real.rpow_pos_of_pos (by linarith) _
  rw [linear_init_forward_identity_holds (m N) (nn N) (kf N) (sd N) (W N) (xv N) (i N) (hW2 N) (hx2 N) (horth N)
    (hsd N) (hind N)]
  unfold sizeRatio
  field_simp

/-- `forward` of an init-coherent linear op, from claims.LINEAR_INIT_COHERENT itself: the input is x_j = c W_ij + z_j
    (the row's own component plus a remainder independent of the row), with the claim's hypotheses at every N; the
    fourth moment is bounded by M sd⁴ (`hm4`, e.g. M = 3 for Gaussian weights), and the input's scale bounds both its
    own component (c sd)² and the remainder's mean square (`hxs`, on their sum). Whole coherence or a lookup only
    (`hwhole`, as `forward_linear_coherent_sound`). -/
theorem forward_linear_coherent_of_claim (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "linear") (x σ k : Exp)
    (rest : List Exp) (μ g : Option Exp) (ctx : Ctx) (hf : ctx.factor = some k)
    (hcoh : initCoherent op ctx.assumptions = true) (hwhole : (op.selects = true ∨
      (if op.transpose then op.paramFanOut else op.paramFanIn).le (coherentSizeOf op ctx.assumptions) = true))
    (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) (some ⟨some σ, μ, g⟩) ctx).run s = .ok (ts, s'))
    (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (m nn : ℝ → ℕ) (kf c sd m4 : ℝ → ℝ) (W : ∀ N, Fin (m N) → Fin (nn N) → Ω N → ℝ) (z : ∀ N, Fin (nn N) → Ω N → ℝ)
    (i : ∀ N, Fin (m N)) (hW4 : ∀ N j, MemLp (W N (i N) j) 4) (hz2 : ∀ N j, MemLp (z N j) 2)
    (horth : ∀ N j j', j ≠ j' → ∫ ω, W N (i N) j ω * W N (i N) j' ω = 0)
    (hsd : ∀ N j, ∫ ω, (W N (i N) j ω) ^ 2 = sd N ^ 2)
    (hsq : ∀ N j j', j ≠ j' → ∫ ω, (W N (i N) j ω) ^ 2 * (W N (i N) j' ω) ^ 2 = sd N ^ 4)
    (h4 : ∀ N j, ∫ ω, (W N (i N) j ω) ^ 4 = m4 N) (hz0 : ∀ N j, ∫ ω, z N j ω = 0)
    (hind : ∀ N, IndepFun (fun ω j => W N (i N) j ω) (fun ω j => z N j ω))
    (M : ℝ) (hm4 : ∀ N : ℝ, 1 ≤ N → m4 N ≤ M * sd N ^ 4)
    (hn : SizeTheta A r nn (fans op).1)
    (hs : Upper A r (fun N => sd N ^ 2) σ) (hk2 : Upper A r (fun N => kf N ^ 2) k)
    (hxs : Upper A r (fun N => c N ^ 2 * sd N ^ 2 + (∑ j, ∫ ω, (z N j ω) ^ 2) / nn N) x) :
    ∃ mm, maxList ts = some mm ∧
      Upper A r (fun N => ∫ ω, (Ops.linear (kf N) (fun i' j => W N i' j ω)
        (fun j => c N * W N (i N) j ω + z N j ω) (i N)) ^ 2) mm := by
  obtain ⟨c1, c2, hc1, hc2, hb⟩ := hn.ratio_bounds
  have hρ0 : ∀ N : ℝ, 1 ≤ N → 0 ≤ sizeRatio A r nn (fans op).1 N := fun N hN => (hn.ratio_pos hN).le
  have hm0 : ∀ N : ℝ, 1 ≤ N → 0 ≤ c N ^ 2 * sd N ^ 2 + (∑ j, ∫ ω, (z N j ω) ^ 2) / nn N := fun N _ =>
    add_nonneg (by positivity) (div_nonneg (Finset.sum_nonneg
      fun j _ => integral_nonneg fun ω => sq_nonneg _) (Nat.cast_nonneg _))
  refine forward_linear_coherent_sound hr op hk x σ k rest μ g ctx hf hcoh hwhole s ts s' h _ (fun N => sd N ^ 2)
    (fun N => sizeRatio A r nn (fans op).1 N ^ 2 * (c N ^ 2 * sd N ^ 2 + (∑ j, ∫ ω, (z N j ω) ^ 2) / nn N))
    (fun N => kf N ^ 2) (fun N => N ^ val A r (fans op).1)
    hs (upper_fmul (c := c2 ^ 2) (fun N hN => ⟨by have := hρ0 N hN; positivity,
      pow_le_pow_left₀ (hρ0 N hN) (hb N hN).2 2⟩) hm0 hxs) hk2 (fun N _ => rfl)
    ⟨fun N _ => sq_nonneg _, fun N hN => mul_nonneg (sq_nonneg _) (hm0 N hN), fun N _ => sq_nonneg _⟩
    (max M 0 + 2) (fun N hN => ?_)
  have hpos : (0 : ℝ) < nn N := count_pos_c hn N hN
  have hP : (0 : ℝ) < N ^ val A r (fans op).1 := Real.rpow_pos_of_pos (by linarith) _
  have hne : (N ^ val A r (fans op).1) ^ 2 * (sizeRatio A r nn (fans op).1 N ^ 2 *
      (c N ^ 2 * sd N ^ 2 + (∑ j, ∫ ω, (z N j ω) ^ 2) / nn N))
      = (nn N : ℝ) ^ 2 * (c N ^ 2 * sd N ^ 2 + (∑ j, ∫ ω, (z N j ω) ^ 2) / nn N) := by
    unfold sizeRatio
    field_simp
  have hn1 : (1 : ℝ) ≤ nn N := by
    have : 0 < nn N := by exact_mod_cast hpos
    exact_mod_cast this
  rw [(linear_init_coherent_identity_holds (m N) (nn N) (kf N) (c N) (sd N) (m4 N) (W N) (z N) (i N) (hW4 N)
    (hz2 N) (horth N) (hsd N) (hsq N) (h4 N) (hz0 N) (hind N)).2, hne]
  set n : ℝ := (nn N : ℝ)
  set Z : ℝ := ∑ j, ∫ ω, (z N j ω) ^ 2
  have hZ : 0 ≤ Z := Finset.sum_nonneg fun j _ => integral_nonneg fun ω => sq_nonneg _
  have hK : 0 ≤ kf N ^ 2 := sq_nonneg _
  have hC : 0 ≤ c N ^ 2 := sq_nonneg _
  have hS : 0 ≤ sd N ^ 2 := sq_nonneg _
  have hM : M ≤ max M 0 := le_max_left _ _
  have hM0 : 0 ≤ max M 0 := le_max_right _ _
  have h4' : m4 N ≤ max M 0 * (sd N ^ 2) ^ 2 := by
    have := hm4 N hN; have : M * sd N ^ 4 ≤ max M 0 * sd N ^ 4 := mul_le_mul_of_nonneg_right hM (by positivity)
    nlinarith
  have hZn : n ^ 2 * (c N ^ 2 * sd N ^ 2 + Z / n) = n ^ 2 * c N ^ 2 * sd N ^ 2 + n * Z := by
    field_simp
  rw [hZn]
  have a1 : n * m4 N ≤ n ^ 2 * (max M 0 * (sd N ^ 2) ^ 2) := by
    have : n * m4 N ≤ n * (max M 0 * (sd N ^ 2) ^ 2) := mul_le_mul_of_nonneg_left h4' (by linarith)
    have : n * (max M 0 * (sd N ^ 2) ^ 2) ≤ n ^ 2 * (max M 0 * (sd N ^ 2) ^ 2) := by
      apply mul_le_mul_of_nonneg_right _ (by positivity); nlinarith
    linarith
  have a2 : n * (n - 1) * sd N ^ 4 ≤ n ^ 2 * (sd N ^ 2) ^ 2 := by
    have : sd N ^ 4 = (sd N ^ 2) ^ 2 := by ring
    rw [this]; nlinarith [sq_nonneg (sd N ^ 2)]
  have a3 : sd N ^ 2 * Z ≤ n * (sd N ^ 2 * Z) := by nlinarith [mul_nonneg hS hZ]
  have inner : c N ^ 2 * (n * m4 N + n * (n - 1) * sd N ^ 4) + sd N ^ 2 * Z ≤
      (max M 0 + 2) * (sd N ^ 2 * (n ^ 2 * c N ^ 2 * sd N ^ 2 + n * Z)) := by
    have b1 := mul_le_mul_of_nonneg_left (add_le_add a1 a2) hC
    nlinarith [mul_nonneg hC (mul_nonneg hS hS), mul_nonneg (mul_nonneg hS hZ) (by linarith : (0:ℝ) ≤ n),
      mul_nonneg hM0 (mul_nonneg hS (mul_nonneg hS (mul_nonneg (sq_nonneg n) hC)))]
  calc kf N ^ 2 * (c N ^ 2 * (n * m4 N + n * (n - 1) * sd N ^ 4) + sd N ^ 2 * Z)
      ≤ kf N ^ 2 * ((max M 0 + 2) * (sd N ^ 2 * (n ^ 2 * c N ^ 2 * sd N ^ 2 + n * Z))) :=
        mul_le_mul_of_nonneg_left inner hK
    _ = (max M 0 + 2) * (kf N ^ 2 * sd N ^ 2 * (n ^ 2 * c N ^ 2 * sd N ^ 2 + n * Z)) := by ring

end TensorEngine.Rules
