/- Lower per-op hypotheses (`LowHyp`: the forward exponent attained, which the norms' deltas need) discharged from the
   proven claims, in the semantics of Link3.lean: the linear init identity (exact, so attained), ReLU of Gaussian
   entries (claims.ACT_RELU_FORWARD: E relu² = v/2), an RMS norm (claims.RMS_NORM_OUTPUT_LOWER), a gain with entries
   bounded below (claims.GAIN_FORWARD), and sums of orthogonal parts (claims.ADD_FORWARD: no cancellation). -/
import TensorEngine.Proofs.Core.MomentActs
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Elementwise
import TensorEngine.Proofs.Positivity
import TensorEngine.Proofs.RuleCheck.Link4Claims
import TensorEngine.Proofs.RuleCheck.LowerRule
import TensorEngine.Proofs.RuleCheck.Sizes

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- The linear map at init attains its scale: the identity of claims.LINEAR_INIT_FORWARD (`EQ_linear_init`) with the
    init variance and multiplier bounded below. -/
theorem lowHyp_linearInit_of_claim {op : OpInfo} (hk : op.kind = "linear") {σ k : Exp} {μ g : Option Exp}
    {ctx : Ctx} (hf : ctx.factor = some k) (hcoh : initCoherent op ctx.assumptions = false) {rest : List (ℝ → ℝ)}
    (m nn : ℝ → ℕ) (hm : ∀ N, 0 < m N) (kf sd : ℝ → ℝ) (W : ∀ N, Fin (m N) → Fin (nn N) → Ω N → ℝ)
    (X : ∀ N, Ω N → Fin (nn N) → ℝ) (hW2 : ∀ N i j, MemLp (W N i j) 2) (hX2 : ∀ N j, MemLp (fun ω => X N ω j) 2)
    (horth : ∀ N i j j', j ≠ j' → ∫ ω, W N i j ω * W N i j' ω = 0)
    (hsd : ∀ N i j, ∫ ω, (W N i j ω) ^ 2 = sd N ^ 2)
    (hind : ∀ N i, IndepFun (fun ω j => W N i j ω) (fun ω j => X N ω j))
    (hn : SizeTheta A r nn (fans op).1)
    (hs : Lower A r (fun N => sd N ^ 2) σ) (hk2 : Lower A r (fun N => kf N ^ 2) k) :
    LowHyp A r op (some ⟨some σ, μ, g⟩) ctx (EQ Ω nn X :: rest)
      (EQ Ω m fun N ω => Ops.linear (kf N) (fun i j => W N i j ω) (X N ω)) := by
  obtain ⟨c1, c2, hc1, hc2, hb⟩ := hn.ratio_bounds
  exact LowHyp.linearInit hk hf hcoh hs (lower_fmul hc1 (fun N hN => (hb N hN).1) hk2)
    (n := fun N => N ^ val A r (fans op).1) (fun N _ => rfl)
    (fun N hN => by
      rw [EQ_linear_init m nn kf sd W X N (by exact_mod_cast hm N) (count_pos_c hn N hN) (hW2 N) (hX2 N)
        (horth N) (hsd N) (hind N), sizeRatio_mul (A := A) (r := r) nn (fans op).1 hN]
      ring)

/-- E ms(X) = (Σ_j E X_j²) / n when every entry's square is integrable. -/
theorem EQ_eq_sum' (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (N : ℝ)
    (hX : ∀ j, Integrable (fun ω => (X N ω j) ^ 2)) :
    EQ Ω n X N = (∑ j, ∫ ω, (X N ω j) ^ 2) / n N := by
  unfold EQ
  simp only [Ops.meanSquare_eq]
  rw [integral_div, integral_finset_sum _ fun j _ => hX j]

/-- ReLU of Gaussian entries N(0, v) (the pre-activation's law; claims.ACT_RELU_FORWARD): E ms relu(X) = v/2 =
    E ms(X) / 2, so the output attains the input's scale. -/
theorem lowHyp_relu_of_claim {op : OpInfo} (hk : op.kind = "act") (hf : op.fn = "relu") {p : Option ParamScales}
    {ctx : Ctx} {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (v : ℝ → NNReal)
    (hlaw : ∀ N i, HasLaw (fun ω => X N ω i) (gaussianReal 0 (v N))) :
    LowHyp A r op p ctx (EQ Ω n X :: rest) (EQ Ω n fun N ω i => Ops.relu (X N ω i)) := by
  refine LowHyp.actRelu hk hf (1 / 2) (by norm_num) (fun N _ => ?_)
  set γ := gaussianReal 0 (v N)
  have hsq : Integrable (fun z : ℝ => z ^ 2) γ := (memLp_id_gaussianReal (μ := 0) (v := v N) 2).integrable_sq
  have hrel : Integrable (fun z : ℝ => (Ops.relu z) ^ 2) γ := by
    refine hsq.mono' (measurable_relu.pow_const 2).aestronglyMeasurable (Filter.Eventually.of_forall fun z => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
    nlinarith [relu_sq_add z, sq_nonneg (Ops.relu (-z))]
  have iX : ∀ i, Integrable (fun ω => (X N ω i) ^ 2) := fun i => (hlaw N i).integrable_comp (f := fun z => z ^ 2) hsq
  have iR : ∀ i, Integrable (fun ω => (Ops.relu (X N ω i)) ^ 2) := fun i =>
    (hlaw N i).integrable_comp (f := fun z => (Ops.relu z) ^ 2) hrel
  have eX : ∀ i, ∫ ω, (X N ω i) ^ 2 = v N := fun i => by
    have := (hlaw N i).integral_comp (f := fun z : ℝ => z ^ 2) (by fun_prop)
    simp only [Function.comp_def] at this
    rw [this, integral_sq_gaussianReal_zero]
  have eR : ∀ i, ∫ ω, (Ops.relu (X N ω i)) ^ 2 = (v N : ℝ) * (1 / 2) := fun i => by
    have := (hlaw N i).integral_comp (f := fun z : ℝ => (Ops.relu z) ^ 2)
      (measurable_relu.pow_const 2).aestronglyMeasurable
    simp only [Function.comp_def] at this
    rw [this, Core.Moment.relu_second]
  rw [EQ_eq_sum' n X N iX, EQ_eq_sum' n (fun N ω i => Ops.relu (X N ω i)) N iR]
  simp only [eX, eR, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  apply le_of_eq; ring

/-- An RMS norm with a uniform gain g, from claims.RMS_NORM_OUTPUT_LOWER: g²/2 ≤ ms(out) when the input's mean
    square is positive and at least eps for every draw (the output's mean square integrable). -/
theorem lowHyp_normRms_of_claim {op : OpInfo} (hk : op.kind = "norm") (hfb : op.floorBound = false)
    (hl : op.normKind ≠ "l2") {σ : Exp}
    {μ g : Option Exp} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (eps gv : ℝ → ℝ)
    (X : ∀ N, Ω N → Fin (n N) → ℝ) (heps : ∀ N, 0 ≤ eps N)
    (hpos : ∀ N ω, 0 < Ops.meanSquare (n N) (X N ω)) (hge : ∀ N ω, eps N ≤ Ops.meanSquare (n N) (X N ω))
    (hout : MsInt Ω n fun N ω => Ops.rmsnormGain (eps N) (fun _ => gv N) (X N ω))
    (hg : Lower A r (fun N => gv N ^ 2) σ) :
    LowHyp A r op (some ⟨some σ, μ, g⟩) ctx (qx :: rest)
      (EQ Ω n fun N ω => Ops.rmsnormGain (eps N) (fun _ => gv N) (X N ω)) := by
  refine LowHyp.normRms hk hfb hl hg (1 / 2) (by norm_num) (fun N _ => ?_)
  unfold EQ
  have h : ∀ ω, gv N ^ 2 / 2 ≤ Ops.meanSquare (n N) (Ops.rmsnormGain (eps N) (fun _ => gv N) (X N ω)) := fun ω =>
    ((rms_norm_output_lower_identity_holds.{0}.1 (n N) (eps N) (gv N ^ 2) (fun _ => gv N) (X N ω) (heps N) (hpos N ω)
      (sq_nonneg _) fun _ => le_rfl).2 (hge N ω))
  calc 1 / 2 * gv N ^ 2 = ∫ _ : Ω N, gv N ^ 2 / 2 := by simp; ring
    _ ≤ ∫ ω, Ops.meanSquare (n N) (Ops.rmsnormGain (eps N) (fun _ => gv N) (X N ω)) :=
        integral_mono (integrable_const _) (hout N) h

/-- A learned gain with squared entries ≥ lo (lo with the gain's scale from below), from claims.GAIN_FORWARD:
    lo ms x ≤ ms(x w) (both mean squares integrable). -/
theorem lowHyp_gain_of_claim {op : OpInfo} (hk : op.kind = "gain") {σ : Exp} {μ g : Option Exp} {ctx : Ctx}
    {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X w : ∀ N, Ω N → Fin (n N) → ℝ) (lo : ℝ → ℝ)
    (hw : ∀ N ω i, lo N ≤ w N ω i ^ 2) (hlo : Lower A r lo σ) (hX : MsInt Ω n X)
    (hout : MsInt Ω n fun N ω i => Ops.gainMul (X N ω i) (w N ω i)) :
    LowHyp A r op (some ⟨some σ, μ, g⟩) ctx (EQ Ω n X :: rest)
      (EQ Ω n fun N ω i => Ops.gainMul (X N ω i) (w N ω i)) := by
  refine LowHyp.gain hk hlo 1 one_pos (fun N _ => ?_)
  rw [one_mul]
  unfold EQ
  rw [← integral_const_mul]
  exact integral_mono ((hX N).const_mul _) (hout N) (fun ω =>
    (gain_forward_identity_holds (n N) (lo N) 0 (w N ω) (X N ω)).2.2.1 (hw N ω))

/-- A sum of orthogonal parts (every entry: E[x_i y_i] = 0, in L²), from claims.ADD_FORWARD: E ms(x + y) =
    E ms x + E ms y ≥ E ms x (no cancellation). -/
theorem lowHyp_add_of_claim {op : OpInfo} (hk : op.kind = "add") {p : Option ParamScales} {ctx : Ctx}
    {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X Y : ∀ N, Ω N → Fin (n N) → ℝ)
    (hX2 : ∀ N i, MemLp (fun ω => X N ω i) 2) (hY2 : ∀ N i, MemLp (fun ω => Y N ω i) 2)
    (horth : ∀ N i, ∫ ω, X N ω i * Y N ω i = 0) :
    LowHyp A r op p ctx (EQ Ω n X :: EQ Ω n Y :: rest) (EQ Ω n fun N ω i => Ops.biasAdd (X N ω i) (Y N ω i)) := by
  refine LowHyp.add hk 1 one_pos (fun N _ => ?_)
  rw [one_mul, EQ_eq_sum n X N (hX2 N),
    EQ_eq_sum n (fun N ω i => Ops.biasAdd (X N ω i) (Y N ω i)) N (fun i => (hX2 N i).add (hY2 N i))]
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  refine Finset.sum_le_sum fun i _ => ?_
  rw [(add_forward_identity_holds (fun ω => X N ω i) (fun ω => Y N ω i) 0).1 (hX2 N i) (hY2 N i) (horth N i)]
  linarith [integral_nonneg (μ := volume) (f := fun ω => (Y N ω i) ^ 2) (fun ω => sq_nonneg _)]

/-- A pre-norm residual x + a·b with the branch orthogonal to the stream entrywise, from claims.ADD_FORWARD (with
    y = a b): E ms(x + a b) ≥ E ms x. -/
theorem lowHyp_residual_of_claim {op : OpInfo} (hk : op.kind = "residual") (hn : op.normalized = false)
    {p : Option ParamScales} {ctx : Ctx} {k d : Exp} (hu : op.outputName ∉ ctx.assumptions.depthTied)
    (hf : ctx.factor = some k) (hd : op.depth = some d)
    {qy : ℝ → ℝ} {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X B : ∀ N, Ω N → Fin (n N) → ℝ) (kf : ℝ → ℝ)
    (hX2 : ∀ N i, MemLp (fun ω => X N ω i) 2) (hB2 : ∀ N i, MemLp (fun ω => B N ω i) 2)
    (horth : ∀ N i, ∫ ω, X N ω i * B N ω i = 0) :
    LowHyp A r op p ctx (EQ Ω n X :: qy :: rest)
      (EQ Ω n fun N ω i => Ops.residualAdd (X N ω i) (B N ω i) (kf N)) := by
  refine LowHyp.residual hk hn hu hf hd 1 one_pos (fun N _ => ?_)
  have hY2 : ∀ i, MemLp (fun ω => kf N * B N ω i) 2 := fun i => (hB2 N i).const_mul _
  have horth' : ∀ i, ∫ ω, X N ω i * (kf N * B N ω i) = 0 := fun i => by
    rw [show (fun ω => X N ω i * (kf N * B N ω i)) = fun ω => kf N * (X N ω i * B N ω i) by funext ω; ring,
      integral_const_mul, horth N i, mul_zero]
  rw [one_mul, EQ_eq_sum n X N (hX2 N),
    EQ_eq_sum n (fun N ω i => Ops.residualAdd (X N ω i) (B N ω i) (kf N)) N (fun i => (hX2 N i).add (hY2 i))]
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  refine Finset.sum_le_sum fun i _ => ?_
  have h := (add_forward_identity_holds (fun ω => X N ω i) (fun ω => kf N * B N ω i) 0).1 (hX2 N i) (hY2 i)
    (horth' i)
  simp only [Ops.biasAdd] at h
  simp only [Ops.residualAdd]
  rw [h]
  linarith [integral_nonneg (μ := volume) (f := fun ω => (kf N * B N ω i) ^ 2) (fun ω => sq_nonneg _)]

end TensorEngine.Rules
