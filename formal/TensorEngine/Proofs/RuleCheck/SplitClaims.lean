/- The split's decomposition (`SplitHyp`) from the proven claims, on the executed ops: a linear use's own split from
   `linear_init_coherent_identity_holds` (the input is the row's own component plus a remainder independent of the
   row: the coherent mean and the remainder's CLT noise add exactly), and a residual update's write split from
   `sum_of_mean_plus_noise_identity_holds` (writes identical in every block plus uncorrelated mean-zero rests). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Probability.Distributions.Uniform
import Mathlib.Probability.ProbabilityMassFunction.Integrals
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Linear
import TensorEngine.Proofs.Sums
import TensorEngine.OpsReal.Elementwise
import TensorEngine.Proofs.RuleCheck.SplitBasic
import TensorEngine.Proofs.RuleCheck.Sizes

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory
open scoped ENNReal

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- An own component plus an independent mean-zero remainder: E (c W + z)² = c² E W² + E z². -/
theorem integral_own_add_sq {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (c : ℝ) {W z : Ω → ℝ} (hW : MemLp W 2) (hz : MemLp z 2) (hind : IndepFun W z) (hz0 : ∫ ω, z ω = 0) :
    ∫ ω, (c * W ω + z ω) ^ 2 = c ^ 2 * (∫ ω, W ω ^ 2) + ∫ ω, z ω ^ 2 := by
  have hWz : ∫ ω, W ω * z ω = 0 := by
    rw [hind.integral_fun_mul_eq_mul_integral hW.aestronglyMeasurable hz.aestronglyMeasurable, hz0, mul_zero]
  have i1 : Integrable (fun ω => c ^ 2 * W ω ^ 2) := hW.integrable_sq.const_mul _
  have i2 : Integrable (fun ω => 2 * c * (W ω * z ω)) := (hW.integrable_mul hz).const_mul _
  calc ∫ ω, (c * W ω + z ω) ^ 2
      = ∫ ω, ((c ^ 2 * W ω ^ 2 + 2 * c * (W ω * z ω)) + z ω ^ 2) := by congr 1; ext ω; ring
    _ = _ := by
      have h1 := integral_add (i1.add i2) hz.integrable_sq
      have h2 := integral_add i1 i2
      simp only [Pi.add_apply] at h1 h2
      rw [h1, h2, integral_const_mul (c ^ 2), integral_const_mul (2 * c), hWz]
      ring

/-- The real inequality of the linear split: the output's second moment is at most a constant times the sum of the own
    reading's and the remainder reading's quantities. -/
theorem linear_split_bound {n P Z c2 M kf sd c m4 : ℝ} (hn1 : 1 ≤ n) (hnP : n ≤ c2 * P) (hc2 : 0 < c2) (hZ : 0 ≤ Z)
    (hm4 : m4 ≤ M * sd ^ 4) :
    kf ^ 2 * (c ^ 2 * (n * m4 + n * (n - 1) * sd ^ 4) + sd ^ 2 * Z) ≤
      ((max M 0 + 1) * c2 ^ 2 + c2) * (kf ^ 2 * sd ^ 2 * (P ^ 2 * (c ^ 2 * sd ^ 2)) +
        kf ^ 2 * sd ^ 2 * (P * (c ^ 2 * sd ^ 2 + Z / n))) := by
  have hn0 : 0 < n := by linarith
  have hP : 0 ≤ P := by nlinarith
  have hM : 0 ≤ max M 0 := le_max_right _ _
  have h4 : 0 ≤ sd ^ 4 := by positivity
  have hq : 0 ≤ kf ^ 2 * c ^ 2 * sd ^ 4 := by positivity
  have hZn : 0 ≤ Z / n := div_nonneg hZ hn0.le
  have t1 : n * m4 + n * (n - 1) * sd ^ 4 ≤ (max M 0 + 1) * c2 ^ 2 * P ^ 2 * sd ^ 4 := by
    have a : n * m4 ≤ max M 0 * n ^ 2 * sd ^ 4 := by
      have := mul_le_mul_of_nonneg_left (hm4.trans (mul_le_mul_of_nonneg_right (le_max_left M 0) h4)) hn0.le
      nlinarith [mul_nonneg (mul_nonneg hM h4) (by nlinarith : 0 ≤ n ^ 2 - n)]
    have b : n ^ 2 ≤ c2 ^ 2 * P ^ 2 := by rw [← mul_pow]; exact pow_le_pow_left₀ hn0.le hnP 2
    nlinarith [mul_nonneg (mul_nonneg hM h4) (sub_nonneg.2 hnP), mul_le_mul_of_nonneg_right b h4,
      mul_le_mul_of_nonneg_left b (mul_nonneg (add_nonneg hM zero_le_one) h4)]
  have t2 : Z ≤ c2 * P * (c ^ 2 * sd ^ 2 + Z / n) := by
    calc Z = n * (Z / n) := by field_simp
      _ ≤ n * (c ^ 2 * sd ^ 2 + Z / n) := by nlinarith [sq_nonneg c, sq_nonneg sd, mul_nonneg (sq_nonneg c) (sq_nonneg sd)]
      _ ≤ _ := mul_le_mul_of_nonneg_right hnP (by positivity)
  have q1 : 0 ≤ kf ^ 2 * sd ^ 2 * (P ^ 2 * (c ^ 2 * sd ^ 2)) := by positivity
  have q2 : 0 ≤ kf ^ 2 * sd ^ 2 * (P * (c ^ 2 * sd ^ 2 + Z / n)) := by positivity
  have e1 : kf ^ 2 * (c ^ 2 * (n * m4 + n * (n - 1) * sd ^ 4)) ≤
      (max M 0 + 1) * c2 ^ 2 * (kf ^ 2 * sd ^ 2 * (P ^ 2 * (c ^ 2 * sd ^ 2))) := by
    have := mul_le_mul_of_nonneg_left t1 (by positivity : 0 ≤ kf ^ 2 * c ^ 2)
    nlinarith
  have e2 : kf ^ 2 * (sd ^ 2 * Z) ≤ c2 * (kf ^ 2 * sd ^ 2 * (P * (c ^ 2 * sd ^ 2 + Z / n))) := by
    have := mul_le_mul_of_nonneg_left t2 (by positivity : 0 ≤ kf ^ 2 * sd ^ 2)
    nlinarith
  have k1 : (max M 0 + 1) * c2 ^ 2 ≤ (max M 0 + 1) * c2 ^ 2 + c2 := by linarith
  have k2 : c2 ≤ (max M 0 + 1) * c2 ^ 2 + c2 := by nlinarith [mul_nonneg (add_nonneg hM zero_le_one) (sq_nonneg c2)]
  nlinarith [mul_le_mul_of_nonneg_right k1 q1, mul_le_mul_of_nonneg_right k2 q2]

/-- An init-coherent linear use split at one own scale `o` (`Split.own`), from claims.LINEAR_INIT_COHERENT: for every
    N ≥ 1 the input is x_j = c W_ij + z_j with the claim's hypotheses (row i's entries orthogonal, second moment sd²,
    fourth moment m4 ≤ M sd⁴, squares uncorrelated; z mean zero, in L², independent of the row), n of order
    N^fan_in; solve's own scale `o` bounds the own component's mean square (c sd)², and the op reads the input's mean
    square. Then `SplitHyp` holds for the output entry's second moment E[(Ops.linear kf W x)_i²]. -/
theorem splitHyp_linear_own_of_claim (op : OpInfo) (hk : op.kind = "linear") (o σ k : Exp) (μ : Option Exp)
    (ctx : Ctx) (hf : ctx.factor = some k) (hcoh : initCoherent op ctx.assumptions = true) (qrest : List (ℝ → ℝ))
    (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (m nn : ℝ → ℕ) (kf c sd m4 : ℝ → ℝ) (W : ∀ N, Fin (m N) → Fin (nn N) → Ω N → ℝ) (z : ∀ N, Fin (nn N) → Ω N → ℝ)
    (i : ∀ N, Fin (m N)) (hW4 : ∀ N j, MemLp (W N (i N) j) 4) (hz2 : ∀ N j, MemLp (z N j) 2)
    (horth : ∀ N j j', j ≠ j' → ∫ ω, W N (i N) j ω * W N (i N) j' ω = 0)
    (hsd : ∀ N j, ∫ ω, (W N (i N) j ω) ^ 2 = sd N ^ 2)
    (hsq : ∀ N j j', j ≠ j' → ∫ ω, (W N (i N) j ω) ^ 2 * (W N (i N) j' ω) ^ 2 = sd N ^ 4)
    (h4 : ∀ N j, ∫ ω, (W N (i N) j ω) ^ 4 = m4 N) (hz0 : ∀ N j, ∫ ω, z N j ω = 0)
    (hind : ∀ N, IndepFun (fun ω j => W N (i N) j ω) (fun ω j => z N j ω))
    (M : ℝ) (hm4 : ∀ N : ℝ, 1 ≤ N → m4 N ≤ M * sd N ^ 4) (hn : SizeTheta A r nn (fans op).1)
    (hs : Upper A r (fun N => sd N ^ 2) σ) (hk2 : Upper A r (fun N => kf N ^ 2) k)
    (ho : Upper A r (fun N => c N ^ 2 * sd N ^ 2) o) :
    SplitHyp A r ⟨some [o], none⟩ op (some ⟨some σ, μ, none⟩) ctx
      ((fun N => (∑ j, ∫ ω, (c N * W N (i N) j ω + z N j ω) ^ 2) / nn N) :: qrest)
      (fun N => ∫ ω, (Ops.linear (kf N) (fun i' j => W N i' j ω)
        (fun j => c N * W N (i N) j ω + z N j ω) (i N)) ^ 2) := by
  obtain ⟨c2, hc2, hnle⟩ := hn.le_rpow
  have hpos := count_pos_c hn
  have hW2 : ∀ N j, MemLp (W N (i N) j) 2 := fun N j => (hW4 N j).mono_exponent (by norm_num)
  have hind1 : ∀ N j, IndepFun (W N (i N) j) (z N j) := fun N j =>
    (hind N).comp (φ := fun y : Fin (nn N) → ℝ => y j) (ψ := fun y : Fin (nn N) → ℝ => y j) (by fun_prop)
      (by fun_prop)
  have hsum : ∀ N, ∑ j, ∫ ω, (c N * W N (i N) j ω + z N j ω) ^ 2 =
      nn N * (c N ^ 2 * sd N ^ 2) + ∑ j, ∫ ω, (z N j ω) ^ 2 := fun N => by
    simp only [integral_own_add_sq (c N) (hW2 N _) (hz2 N _) (hind1 N _) (hz0 N _), hsd N,
      Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hZ : ∀ N, 0 ≤ ∑ j, ∫ ω, (z N j ω) ^ 2 := fun N =>
    Finset.sum_nonneg fun j _ => integral_nonneg fun ω => sq_nonneg _
  have hX : ∀ N : ℝ, 1 ≤ N → (∑ j, ∫ ω, (c N * W N (i N) j ω + z N j ω) ^ 2) / nn N =
      c N ^ 2 * sd N ^ 2 + (∑ j, ∫ ω, (z N j ω) ^ 2) / nn N := fun N hN => by
    have := (hpos N hN).ne'
    rw [hsum N]
    field_simp
  have hinc : initCoherent op (incoherentCtx op ctx).assumptions = false := by
    simp only [initCoherent, incoherentCtx]
    cases ctx.assumptions.initCoherent <;> simp
  have hng : pretrainedShape (some ⟨some σ, μ, none⟩) = false := by cases μ <;> rfl
  have hrd : readings ⟨some [o], none⟩ op ctx = [⟨[(0, o)], ctx⟩, ⟨[], incoherentCtx op ctx⟩] := by
    simp [readings]
  have hnn : ∀ N : ℝ, 0 ≤ (∑ j, ∫ ω, (c N * W N (i N) j ω + z N j ω) ^ 2) / nn N := fun N =>
    div_nonneg (Finset.sum_nonneg fun j _ => integral_nonneg fun ω => sq_nonneg _) (Nat.cast_nonneg _)
  simp only [SplitHyp, hrd]
  refine ⟨[([fun N => c N ^ 2 * sd N ^ 2], fun N => kf N ^ 2 * sd N ^ 2 *
      ((N ^ val A r (fans op).1) ^ 2 * (c N ^ 2 * sd N ^ 2))),
    ([], fun N => kf N ^ 2 * sd N ^ 2 * (N ^ val A r (fans op).1 *
      ((∑ j, ∫ ω, (c N * W N (i N) j ω + z N j ω) ^ 2) / nn N)))],
    (max M 0 + 1) * c2 ^ 2 + c2, ?_, fun N hN => ?_⟩
  · refine .cons ⟨.cons ho .nil, FwdHyp.prim (FwdHypPrim.linearCoherent (n := fun N => N ^ val A r (fans op).1) hk hf
      hcoh hs hk2 (fun N _ => rfl) ⟨fun N _ => sq_nonneg _, fun N _ => mul_nonneg (sq_nonneg _) (sq_nonneg _),
        fun N _ => sq_nonneg _⟩ 1 fun N _ => by simp) hng, fun N _ => by positivity⟩ (.cons ⟨.nil,
      FwdHyp.prim (FwdHypPrim.linearInit (n := fun N => N ^ val A r (fans op).1) hk hf hinc hs hk2 (fun N _ => rfl)
        ⟨fun N _ => sq_nonneg _, fun N _ => hnn N, fun N _ => sq_nonneg _⟩ fun N _ => rfl) hng,
      fun N hN => by
        have := Real.rpow_nonneg (by linarith : (0 : ℝ) ≤ N) (val A r (fans op).1)
        exact mul_nonneg (by positivity) (mul_nonneg this (hnn N))⟩ .nil)
  · rw [(linear_init_coherent_identity_holds (m N) (nn N) (kf N) (c N) (sd N) (m4 N) (W N) (z N) (i N) (hW4 N)
      (hz2 N) (horth N) (hsd N) (hsq N) (h4 N) (hz0 N) (hind N)).2]
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, hX N hN]
    exact linear_split_bound (by exact_mod_cast hpos N hN) (hnle N hN) hc2 (hZ N) (hm4 N hN)

/-- Every depth sum's aligned gain exists (the rule reads constants it has and adds exponents). -/
theorem sumGains_aligned_exists (d : Exp) : ∃ gs, sumGains d "aligned" one = pure gs := by
  unfold sumGains effectiveCount
  simp [Claims.EQUICORRELATED_SUM, Claim.value, Claim.exponent, Claim.termValue, List.foldlM]

/-- The executed stack's second moment: E (x0 + k S)² ≤ 2 E x0² + 2 k² (L² m² + L s²) with S the sum of the writes. -/
theorem residual_stack_bound {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {L : ℕ}
    (kf mean s : ℝ) (x0 : Ω → ℝ) (ξ : Fin L → Ω → ℝ) (hx0 : MemLp x0 2) (hξ2 : ∀ l, MemLp (ξ l) 2)
    (horth : ∀ l l', l ≠ l' → ∫ ω, ξ l ω * ξ l' ω = 0) (hξ0 : ∀ l, ∫ ω, ξ l ω = 0)
    (hs : ∀ l, ∫ ω, (ξ l ω) ^ 2 = s ^ 2) :
    ∫ ω, (Ops.residualStack kf (x0 ω) (fun l => mean + ξ l ω)) ^ 2 ≤
      2 * (∫ ω, (x0 ω) ^ 2) + 2 * kf ^ 2 * ((L : ℝ) ^ 2 * mean ^ 2 + (L : ℝ) * s ^ 2) := by
  have hS : MemLp (fun ω => ∑ l, (mean + ξ l ω)) 2 :=
    memLp_finset_sum (s := Finset.univ) (f := fun l ω => mean + ξ l ω) fun l _ => (memLp_const mean).add (hξ2 l)
  have hid := sum_of_mean_plus_noise_identity_holds L mean s ξ hξ2 horth hξ0 hs
  simp only [Ops.sumFin_eq_sum] at hid
  have hpt : ∀ ω, (Ops.residualStack kf (x0 ω) (fun l => mean + ξ l ω)) ^ 2 ≤
      2 * x0 ω ^ 2 + 2 * kf ^ 2 * (∑ l, (mean + ξ l ω)) ^ 2 := fun ω => by
    rw [Ops.residualStack_eq, ← Finset.sum_mul]
    nlinarith [sq_nonneg (x0 ω - (∑ l, (mean + ξ l ω)) * kf)]
  have hint : Integrable (fun ω => 2 * x0 ω ^ 2 + 2 * kf ^ 2 * (∑ l, (mean + ξ l ω)) ^ 2) :=
    (hx0.integrable_sq.const_mul 2).add (hS.integrable_sq.const_mul _)
  calc _ ≤ ∫ ω, (2 * x0 ω ^ 2 + 2 * kf ^ 2 * (∑ l, (mean + ξ l ω)) ^ 2) :=
        integral_mono_of_nonneg (Filter.Eventually.of_forall fun ω => sq_nonneg _) hint
          (Filter.Eventually.of_forall hpt)
    _ = _ := by
      rw [integral_add (hx0.integrable_sq.const_mul 2) (hS.integrable_sq.const_mul _), integral_const_mul,
        integral_const_mul, hid]

/-- A residual update whose branch input (index 1) is split at one identical-part scale `c` (`Split.means`), from
    claims.SUM_OF_MEAN_PLUS_NOISE: for every N ≥ 1, L blocks (L of order N^depth) write m + ξ_l per coordinate, m the
    part identical in every block, the ξ_l pairwise uncorrelated, mean zero, second moment s², in L², onto a start x0 in
    L²; solve's identical-part scale `c` bounds m², and the op reads the start's and one write's mean squares. Then
    `SplitHyp` holds for the second moment of the executed stack `Ops.residualStack`. -/
theorem splitHyp_residual_means_of_claim (op : OpInfo) (hk : op.kind = "residual") (hn : op.normalized = false)
    (c k d : Exp) (p : Option ParamScales) (hp : pretrainedShape p = false) (ctx : Ctx)
    (hu : op.outputName ∉ ctx.assumptions.depthTied) (hf : ctx.factor = some k) (hd : op.depth = some d)
    (qrest : List (ℝ → ℝ))
    (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (L : ℝ → ℕ) (kf mean s : ℝ → ℝ) (x0 : ∀ N, Ω N → ℝ) (ξ : ∀ N, Fin (L N) → Ω N → ℝ)
    (hx0 : ∀ N, MemLp (x0 N) 2) (hξ2 : ∀ N l, MemLp (ξ N l) 2)
    (horth : ∀ N l l', l ≠ l' → ∫ ω, ξ N l ω * ξ N l' ω = 0) (hξ0 : ∀ N l, ∫ ω, ξ N l ω = 0)
    (hs : ∀ N l, ∫ ω, (ξ N l ω) ^ 2 = s N ^ 2) (hL : SizeTheta A r L d)
    (hk2 : Upper A r (fun N => kf N ^ 2) k) (hc : Upper A r (fun N => mean N ^ 2) c) :
    SplitHyp A r ⟨none, some [(1, [c])]⟩ op p ctx
      ((fun N => ∫ ω, (x0 N ω) ^ 2) :: (fun N => mean N ^ 2 + s N ^ 2) :: qrest)
      (fun N => ∫ ω, (Ops.residualStack (kf N) (x0 N ω) (fun l => mean N + ξ N l ω)) ^ 2) := by
  obtain ⟨gs, hgs⟩ := sumGains_aligned_exists d
  obtain ⟨c2, hc2, hLle⟩ := hL.le_rpow
  have hrd : readings ⟨none, some [(1, [c])]⟩ op ctx = [⟨[], ctx⟩, ⟨[(1, c)], oneVectorCtx op ctx⟩] := by
    simp [readings, meanChoices]
  have hX : ∀ N, 0 ≤ ∫ ω, (x0 N ω) ^ 2 := fun N => integral_nonneg fun ω => sq_nonneg _
  simp only [SplitHyp, hrd]
  refine ⟨[([], fun N => (∫ ω, (x0 N ω) ^ 2) + N ^ val A r d * kf N ^ 2 * (mean N ^ 2 + s N ^ 2)),
    ([fun N => mean N ^ 2], fun N => (∫ ω, (x0 N ω) ^ 2) + kf N ^ 2 * (N ^ val A r d) ^ 2 * mean N ^ 2)],
    2 * (c2 ^ 2 + c2 + 1), ?_, fun N hN => ?_⟩
  · have hN0 : ∀ N : ℝ, 1 ≤ N → 0 ≤ N ^ val A r d := fun N hN =>
      Real.rpow_nonneg (by linarith : (0 : ℝ) ≤ N) _
    refine .cons ⟨.nil, FwdHyp.prim (FwdHypPrim.residual hk hn hu hf hd hk2 (fun N _ => rfl)
      ⟨fun N _ => hX N, fun N _ => by positivity, fun N _ => sq_nonneg _⟩ fun N _ => rfl) hp,
      fun N hN => add_nonneg (hX N) (by have := hN0 N hN; positivity)⟩ (.cons ⟨.cons hc .nil,
      FwdHyp.prim (FwdHypPrim.residualTied (gs := gs) hk hn (by simp [oneVectorCtx]) hf hd hgs hk2
        (fun N _ => rfl) ⟨fun N _ => hX N, fun N _ => sq_nonneg _, fun N _ => sq_nonneg _⟩ 1 fun N _ => by
          simp) hp, fun N _ => add_nonneg (hX N) (by positivity)⟩ .nil)
  · have hb := residual_stack_bound (kf N) (mean N) (s N) (x0 N) (ξ N) (hx0 N) (hξ2 N) (horth N) (hξ0 N) (hs N)
    have hl := hLle N hN
    have hLn : (0 : ℝ) ≤ L N := Nat.cast_nonneg _
    have hP : 0 ≤ N ^ val A r d := Real.rpow_nonneg (by linarith : (0 : ℝ) ≤ N) _
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
    have e1 : kf N ^ 2 * ((L N : ℝ) ^ 2 * mean N ^ 2) ≤ c2 ^ 2 * (kf N ^ 2 * (N ^ val A r d) ^ 2 * mean N ^ 2) := by
      have := pow_le_pow_left₀ hLn hl 2
      nlinarith [mul_le_mul_of_nonneg_left this (by positivity : 0 ≤ kf N ^ 2 * mean N ^ 2)]
    have e2 : kf N ^ 2 * ((L N : ℝ) * s N ^ 2) ≤ c2 * (N ^ val A r d * kf N ^ 2 * s N ^ 2) := by
      nlinarith [mul_le_mul_of_nonneg_left hl (by positivity : 0 ≤ kf N ^ 2 * s N ^ 2)]
    have hV : 0 ≤ N ^ val A r d * kf N ^ 2 * mean N ^ 2 := by positivity
    have hU : 0 ≤ N ^ val A r d * kf N ^ 2 * s N ^ 2 := by positivity
    have hT : 0 ≤ kf N ^ 2 * (N ^ val A r d) ^ 2 * mean N ^ 2 := by positivity
    have hX0 := hX N
    have hc0 := hc2.le
    refine hb.trans ?_
    nlinarith [mul_nonneg (sq_nonneg c2) hX0, mul_nonneg hc0 hX0, mul_nonneg (sq_nonneg c2) hV,
      mul_nonneg hc0 hV, mul_nonneg (sq_nonneg c2) hU, mul_nonneg hc0 hT, mul_nonneg hc0 hU]

end TensorEngine.Rules

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- The uniform probability space of a finite family of fair coins. -/
@[instance_reducible] noncomputable def splitSigns (n : ℕ) : MeasureSpace (Fin n → Bool) where
  toMeasurableSpace := inferInstance
  volume := Measure.pi fun _ => (PMF.uniformOfFintype Bool).toMeasure

/-- A fair coin's real sign. -/
def splitSign (b : Bool) : ℝ := if b then 1 else -1

section SignWitnesses

attribute [local instance] splitSigns

local instance (n : ℕ) : IsProbabilityMeasure (volume : Measure (Fin n → Bool)) := by
  change IsProbabilityMeasure (Measure.pi fun _ : Fin n => (PMF.uniformOfFintype Bool).toMeasure)
  infer_instance

private theorem splitSign_sq (b : Bool) : splitSign b ^ 2 = 1 := by
  cases b <;> norm_num [splitSign]

private theorem splitSign_four (b : Bool) : splitSign b ^ 4 = 1 := by
  cases b <;> norm_num [splitSign]

private theorem splitSign_memLp {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    [IsFiniteMeasure μ] (f : Ω → Bool) (hf : Measurable f) (p : ℝ≥0∞) :
    MemLp (fun ω => splitSign (f ω)) p μ := by
  apply MemLp.of_bound ((measurable_of_finite splitSign).comp hf).aestronglyMeasurable 1
  exact Filter.Eventually.of_forall fun ω => by cases h : f ω <;> simp [splitSign, h]

private theorem splitSigns_mean {n : ℕ} (j : Fin n) :
    ∫ ω : Fin n → Bool, splitSign (ω j) = 0 := by
  have he := (measurePreserving_eval
    (fun _ : Fin n => (PMF.uniformOfFintype Bool).toMeasure) j).map_eq
  have hm : AEStronglyMeasurable splitSign
      (Measure.map (fun ω : Fin n → Bool => ω j) volume) :=
    (measurable_of_finite splitSign).aestronglyMeasurable
  rw [← integral_map (measurable_pi_apply j).aemeasurable hm]
  change ∫ b, splitSign b ∂(Measure.map (fun ω : Fin n → Bool => ω j)
    (Measure.pi fun _ : Fin n => (PMF.uniformOfFintype Bool).toMeasure)) = 0
  rw [he, PMF.integral_eq_sum]
  simp [splitSign, PMF.uniformOfFintype_apply, Fintype.sum_bool]

private theorem integral_fst {n : ℕ} (g : (Fin n → Bool) → ℝ) :
    ∫ ω : (Fin n → Bool) × (Fin n → Bool), g ω.1 = ∫ x, g x := by
  rw [Measure.volume_eq_prod, integral_fun_fst]
  simp

private theorem integral_snd {n : ℕ} (g : (Fin n → Bool) → ℝ) :
    ∫ ω : (Fin n → Bool) × (Fin n → Bool), g ω.2 = ∫ x, g x := by
  rw [Measure.volume_eq_prod, integral_fun_snd]
  simp

private theorem splitSigns_orth {n : ℕ} {j j' : Fin n} (h : j ≠ j') :
    ∫ ω : Fin n → Bool, splitSign (ω j) * splitSign (ω j') = 0 := by
  have hi : iIndepFun (fun (j : Fin n) (ω : Fin n → Bool) => splitSign (ω j))
      (volume : Measure (Fin n → Bool)) :=
    iIndepFun_pi (X := fun _ : Fin n => splitSign)
      (fun _ => (measurable_of_finite splitSign).aemeasurable)
  rw [(hi.indepFun h).integral_fun_mul_eq_mul_integral
    (splitSign_memLp (fun ω : Fin n → Bool => ω j) (measurable_pi_apply j) 2).aestronglyMeasurable
    (splitSign_memLp (fun ω : Fin n → Bool => ω j') (measurable_pi_apply j') 2).aestronglyMeasurable,
    splitSigns_mean, zero_mul]

/-- Fair-sign branch noise gives a concrete residual means split on the executed stack. -/
theorem splitHyp_residual_means_signs (op : OpInfo) (hk : op.kind = "residual")
    (hn : op.normalized = false) (c k d : Exp) (p : Option ParamScales)
    (hp : pretrainedShape p = false) (ctx : Ctx) (hu : op.outputName ∉ ctx.assumptions.depthTied)
    (hf : ctx.factor = some k) (hd : op.depth = some d) (qrest : List (ℝ → ℝ))
    (kf mean : ℝ → ℝ) (hL : SizeTheta A r (fun N => ⌈N⌉₊) d)
    (hk2 : Upper A r (fun N => kf N ^ 2) k) (hc : Upper A r (fun N => mean N ^ 2) c) :
    SplitHyp A r ⟨none, some [(1, [c])]⟩ op p ctx
      ((fun _ => 1) :: (fun N => mean N ^ 2 + 1) :: qrest)
      (fun N => ∫ ω : Fin ⌈N⌉₊ → Bool,
        (Ops.residualStack (kf N) 1 (fun l => mean N + splitSign (ω l))) ^ 2) := by
  simpa only [one_pow, integral_const, probReal_univ, one_smul] using
    (splitHyp_residual_means_of_claim op hk hn c k d p hp ctx hu hf hd qrest
      (fun N => Fin ⌈N⌉₊ → Bool) (fun N => ⌈N⌉₊) kf mean (fun _ => 1)
      (fun _ _ => 1) (fun _ l ω => splitSign (ω l))
      (fun _ => memLp_const 1)
      (fun N l => splitSign_memLp (fun ω : Fin ⌈N⌉₊ → Bool => ω l) (measurable_pi_apply l) 2)
      (fun _ _ _ h => splitSigns_orth h) (fun _ l => splitSigns_mean l)
      (fun _ _ => by simp [splitSign_sq]) hL hk2 hc)

/-- An independent fair-sign row and remainder give a concrete linear own split. -/
theorem splitHyp_linear_own_signs (op : OpInfo) (hk : op.kind = "linear") (o σ k : Exp)
    (μ : Option Exp) (ctx : Ctx) (hf : ctx.factor = some k)
    (hcoh : initCoherent op ctx.assumptions = true) (qrest : List (ℝ → ℝ))
    (kf c sd : ℝ → ℝ) (hn : SizeTheta A r (fun N => ⌈N⌉₊) (fans op).1)
    (hs : Upper A r (fun N => sd N ^ 2) σ) (hk2 : Upper A r (fun N => kf N ^ 2) k)
    (ho : Upper A r (fun N => c N ^ 2 * sd N ^ 2) o) :
    SplitHyp A r ⟨some [o], none⟩ op (some ⟨some σ, μ, none⟩) ctx
      ((fun N => (∑ j : Fin ⌈N⌉₊, ∫ ω : (Fin ⌈N⌉₊ → Bool) × (Fin ⌈N⌉₊ → Bool),
        (c N * (sd N * splitSign (ω.1 j)) + splitSign (ω.2 j)) ^ 2) / ⌈N⌉₊) :: qrest)
      (fun N => ∫ ω : (Fin ⌈N⌉₊ → Bool) × (Fin ⌈N⌉₊ → Bool),
        (Ops.linear (kf N) (fun (_ : Fin 1) j => sd N * splitSign (ω.1 j))
          (fun j => c N * (sd N * splitSign (ω.1 j)) + splitSign (ω.2 j)) 0) ^ 2) := by
  refine splitHyp_linear_own_of_claim op hk o σ k μ ctx hf hcoh qrest
    (fun N => (Fin ⌈N⌉₊ → Bool) × (Fin ⌈N⌉₊ → Bool))
    (fun _ => 1) (fun N => ⌈N⌉₊) kf c sd (fun N => sd N ^ 4)
    (fun N _ j ω => sd N * splitSign (ω.1 j)) (fun _ j ω => splitSign (ω.2 j))
    (fun _ => 0) ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ 1 (fun _ _ => by simp) hn hs hk2 ho
  · intro N j
    exact (splitSign_memLp (fun ω : (Fin ⌈N⌉₊ → Bool) × (Fin ⌈N⌉₊ → Bool) => ω.1 j) ((measurable_pi_apply j).comp measurable_fst) 4).const_mul (sd N)
  · intro N j
    exact splitSign_memLp (fun ω : (Fin ⌈N⌉₊ → Bool) × (Fin ⌈N⌉₊ → Bool) => ω.2 j) ((measurable_pi_apply j).comp measurable_snd) 2
  · intro N j j' hj
    calc
      ∫ ω : (Fin ⌈N⌉₊ → Bool) × (Fin ⌈N⌉₊ → Bool),
          (sd N * splitSign (ω.1 j)) * (sd N * splitSign (ω.1 j')) =
          sd N ^ 2 * ∫ ω : (Fin ⌈N⌉₊ → Bool) × (Fin ⌈N⌉₊ → Bool),
            splitSign (ω.1 j) * splitSign (ω.1 j') := by
        rw [← integral_const_mul]
        congr 1
        ext ω
        ring
      _ = 0 := by
        rw [integral_fst (fun x => splitSign (x j) * splitSign (x j')), splitSigns_orth hj]
        simp
  · intro N j
    simp [mul_pow, splitSign_sq]
  · intro N j j' _
    simp [mul_pow, splitSign_sq, ← pow_add]
  · intro N j
    simp [mul_pow, splitSign_four]
  · intro N j
    rw [integral_snd (fun x => splitSign (x j)), splitSigns_mean]
  · intro N
    rw [Measure.volume_eq_prod]
    exact indepFun_prod (X := fun (x : Fin ⌈N⌉₊ → Bool) j => sd N * splitSign (x j))
      (Y := fun (x : Fin ⌈N⌉₊ → Bool) j => splitSign (x j))
      (measurable_of_finite _) (measurable_of_finite _)

end SignWitnesses

end TensorEngine.Rules
