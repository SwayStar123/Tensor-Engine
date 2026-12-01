/- Backward per-op hypotheses (`BwdHyp`) discharged from the proven claim identities. A gradient is a random vector
   (the gradient at the op's output, dy, and at its input the executed backward map applied to dy: `Ops.*Vjp`, or dy
   itself for ops whose input derivative is the identity, which claims.ADD_BACKWARD / RESIDUAL_BACKWARD prove by
   HasDerivAt); its quantity is its expected mean square (`EQ`, Link3.lean). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Linear
import TensorEngine.Proofs.Norm
import TensorEngine.Proofs.RuleCheck.Bridge3Rule
import TensorEngine.Proofs.RuleCheck.Link4Basic
import TensorEngine.Proofs.RuleCheck.Link6
import TensorEngine.Proofs.Routing

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]

/-- A quantity bounded below by a positive multiple of a power is positive. -/
theorem lower_pos' {q : ℝ → ℝ} {e : Exp} (h : Lower A r q e) : ∀ N : ℝ, 1 ≤ N → 0 < q N := by
  obtain ⟨c, hc, hq⟩ := h
  intro N hN
  exact lt_of_lt_of_le (mul_pos hc (Real.rpow_pos_of_pos (by linarith) _)) (hq N hN)

/-- The linear op's input gradient at init (or with no grown part), from claims.LINEAR_BACKWARD_RANDOM applied to
    every input coordinate j: each column of W (orthogonal entries of second moment sd², in L²) is independent of
    the output gradient g (entries in L²); E ms(k Wᵀ g) = k² sd² m E ms g over the m = fan_out outputs. -/
theorem bwdHyp_linearInit_of_claim [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {op : OpInfo}
    (hk : op.kind = "linear") {a : Assumptions} {st : String} {xs : List Exp} {σ k : Exp} {μ gr : Option Exp}
    (hst : structureOf op a = pure st) (hno : a.gradientScale ≠ "training" ∨ gr = none)
    (m nn : ℝ → ℕ) (hnn : ∀ N, 0 < nn N) (kf sd : ℝ → ℝ) (W : ∀ N, Fin (m N) → Fin (nn N) → Ω N → ℝ)
    (Gy : ∀ N, Ω N → Fin (m N) → ℝ) (hW2 : ∀ N i j, MemLp (W N i j) 2) (hG2 : ∀ N i, MemLp (fun ω => Gy N ω i) 2)
    (horth : ∀ N j i i', i ≠ i' → ∫ ω, W N i j ω * W N i' j ω = 0) (hsd : ∀ N i j, ∫ ω, (W N i j ω) ^ 2 = sd N ^ 2)
    (hind : ∀ N j, IndepFun (fun ω i => W N i j ω) (fun ω i => Gy N ω i))
    (hn : SizeTheta A r m (fans op).2)
    (hs : Upper A r (fun N => sd N ^ 2) σ) (hk2 : Upper A r (fun N => kf N ^ 2) k) :
    BwdHyp A r op xs (some ⟨some σ, μ, gr⟩) (some k) a (EQ Ω m Gy)
      [EQ Ω nn fun N ω => Ops.linearT (kf N) (fun i j => W N i j ω) (Gy N ω)] := by
  obtain ⟨c2, hc2, hle⟩ := hn.le_rpow
  refine BwdHyp.linearInit hk hst hno hs hk2 (n := fun N => N ^ val A r (fans op).2) (fun N _ => rfl)
    ⟨EQ_nonneg m Gy, fun N _ => sq_nonneg _, fun N _ => sq_nonneg _⟩ c2 (fun N hN => ?_)
  have hmpos : (0 : ℝ) < m N := count_pos_c hn N hN
  have hnpos : (0 : ℝ) < nn N := by exact_mod_cast hnn N
  have hX2 : ∀ j, MemLp (fun ω => Ops.linearT (kf N) (fun i j => W N i j ω) (Gy N ω) j) 2 := by
    intro j
    have hprod : ∀ i, MemLp (fun ω => Gy N ω i * W N i j ω) 2 := fun i =>
      memLp_two_mul_of_indep (hG2 N i) (hW2 N i j) ((hind N j).comp
        (φ := fun y : Fin (m N) → ℝ => y i) (ψ := fun y : Fin (m N) → ℝ => y i) (by fun_prop) (by fun_prop)).symm
    have hs := (memLp_finset_sum Finset.univ fun i _ => hprod i).mul_const (kf N)
    have he : (fun ω => Ops.linearT (kf N) (fun i j => W N i j ω) (Gy N ω) j)
        = fun ω => (∑ i, Gy N ω i * W N i j ω) * kf N := by
      funext ω; simp [Ops.linearT_apply]
    rw [he]; exact hs
  rw [EQ_eq_sum nn _ N hX2, EQ_eq_sum m Gy N (hG2 N)]
  have hcol : ∀ j, ∫ ω, (Ops.linearT (kf N) (fun i j => W N i j ω) (Gy N ω) j) ^ 2
      = kf N ^ 2 * (sd N ^ 2 * ∑ i, ∫ ω, (Gy N ω i) ^ 2) := fun j =>
    linear_backward_random_identity_holds (m N) (nn N) (kf N) (sd N) (W N) (fun i ω => Gy N ω i) j
      (fun i => hW2 N i j) (hG2 N) (horth N j) (fun i => hsd N i j) (hind N j)
  simp only [hcol, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, one_mul]
  have hS : 0 ≤ ∑ i, ∫ ω, (Gy N ω i) ^ 2 := Finset.sum_nonneg fun i _ => integral_nonneg fun ω => sq_nonneg _
  have hnn0 : (nn N : ℝ) ≠ 0 := hnpos.ne'
  have hP : (0 : ℝ) < N ^ val A r (fans op).2 := Real.rpow_pos_of_pos (by linarith) _
  rw [mul_div_cancel_left₀ _ hnn0]
  have h1 : ∑ i, ∫ ω, (Gy N ω i) ^ 2 ≤ c2 * N ^ val A r (fans op).2 * ((∑ i, ∫ ω, (Gy N ω i) ^ 2) / m N) := by
    rw [mul_div_assoc', le_div_iff₀ hmpos]
    have := mul_le_mul_of_nonneg_left (hle N hN) hS
    linarith
  calc kf N ^ 2 * (sd N ^ 2 * ∑ i, ∫ ω, (Gy N ω i) ^ 2)
      = kf N ^ 2 * sd N ^ 2 * ∑ i, ∫ ω, (Gy N ω i) ^ 2 := by ring
    _ ≤ kf N ^ 2 * sd N ^ 2 * (c2 * N ^ val A r (fans op).2 * ((∑ i, ∫ ω, (Gy N ω i) ^ 2) / m N)) :=
        mul_le_mul_of_nonneg_left h1 (by positivity)
    _ = c2 * (kf N ^ 2 * sd N ^ 2 * N ^ val A r (fans op).2 * ((∑ i, ∫ ω, (Gy N ω i) ^ 2) / m N)) := by ring

/-- A norm's input gradient V with ms(V) ≤ ms(dy ⊙ w) / D pointwise, D ≥ xlow > 0 and gain entries w_i² ≤ hi:
    E ms(V) ≤ E ms(dy) hi / xlow. -/
theorem EQ_norm_ratio_le (n : ℝ → ℕ) (Gy w V : ∀ N, Ω N → Fin (n N) → ℝ) (hGy : MsInt Ω n Gy) (hi xlow : ℝ → ℝ)
    (hw : ∀ N ω i, w N ω i ^ 2 ≤ hi N) (N : ℝ) (hxp : 0 < xlow N) (D : Ω N → ℝ) (hD : ∀ ω, xlow N ≤ D ω)
    (hV : ∀ ω, Ops.meanSquare (n N) (V N ω) ≤ Ops.meanSquare (n N) (fun i => Gy N ω i * w N ω i) / D ω) :
    EQ Ω n V N ≤ EQ Ω n Gy N * hi N / xlow N := by
  have hpt : ∀ ω, Ops.meanSquare (n N) (V N ω) ≤ hi N / xlow N * Ops.meanSquare (n N) (Gy N ω) := by
    intro ω
    have hu := (gain_forward_identity_holds (n N) 0 (hi N) (w N ω) (Gy N ω)).2.2.2 (hw N ω)
    have hu' : Ops.meanSquare (n N) (fun i => Gy N ω i * w N ω i) ≤ hi N * Ops.meanSquare (n N) (Gy N ω) := hu
    have hu0 := Ops.meanSquare_nonneg (n N) (fun i => Gy N ω i * w N ω i)
    calc Ops.meanSquare (n N) (V N ω)
        ≤ Ops.meanSquare (n N) (fun i => Gy N ω i * w N ω i) / D ω := hV ω
      _ ≤ Ops.meanSquare (n N) (fun i => Gy N ω i * w N ω i) / xlow N := div_le_div_of_nonneg_left hu0 hxp (hD ω)
      _ ≤ hi N * Ops.meanSquare (n N) (Gy N ω) / xlow N := div_le_div_of_nonneg_right hu' hxp.le
      _ = hi N / xlow N * Ops.meanSquare (n N) (Gy N ω) := by ring
  calc EQ Ω n V N ≤ hi N / xlow N * EQ Ω n Gy N := EQ_le_one _ Gy hGy _ N hpt
    _ = EQ Ω n Gy N * hi N / xlow N := by ring

/-- An RMS norm with a gain (entries w_i² ≤ hi, hi with the gain's scale), from claims.RMS_NORM_BACKWARD:
    ms(dx) ≤ ms(dy ⊙ w) / (ms x + eps) ≤ hi ms(dy) / ms x. Its input's mean square is bounded below for every draw by
    xlow (`hxlow`, the norm input's exact scale from below: `Lower xlow x`), eps ≥ 0. -/
theorem bwdHyp_normRms_of_claim {op : OpInfo} (hk : op.kind = "norm") (hfb : op.floorBound = false)
    (hl : op.normKind ≠ "l2")
    (hll : op.normKind ≠ "layer") {a : Assumptions}
    {x σ : Exp} {xr : List Exp} {μ gr f : Option Exp} (n : ℝ → ℕ) (hn : ∀ N, 0 < n N) (eps hi xlow : ℝ → ℝ)
    (heps : ∀ N, 0 ≤ eps N) (X Gy w : ∀ N, Ω N → Fin (n N) → ℝ) (hGy : MsInt Ω n Gy)
    (hw : ∀ N ω i, w N ω i ^ 2 ≤ hi N) (hhi : Upper A r hi σ) (hhi0 : Nonneg hi) (hx : Lower A r xlow x)
    (hxlow : ∀ N ω, xlow N ≤ Ops.meanSquare (n N) (X N ω)) :
    BwdHyp A r op (x :: xr) (some ⟨some σ, μ, gr⟩) f a (EQ Ω n Gy)
      [EQ Ω n fun N ω => Ops.rmsnormGainVjp (eps N) (w N ω) (Gy N ω) (X N ω)] := by
  refine BwdHyp.normRms hk hfb hl hll hhi hx ⟨EQ_nonneg n Gy, hhi0, fun N hN => (lower_pos' hx N hN).le⟩ 1
    (fun N hN => ?_)
  have hxp := lower_pos' hx N hN
  rw [one_mul, ← le_div_iff₀ hxp]
  refine EQ_norm_ratio_le n Gy w _ hGy hi xlow hw N hxp (fun ω => Ops.meanSquare (n N) (X N ω) + eps N)
    (fun ω => by linarith [hxlow N ω, heps N]) fun ω => ?_
  exact (rms_norm_backward_identity_holds (n N) (eps N) (fun i => Gy N ω i * w N ω i) (X N ω) (hn N) (heps N)
    (by linarith [hxlow N ω, heps N])).2.1

/-- A centred norm (LayerNorm) with a gain, from claims.LAYER_NORM_BACKWARD: ms(dx) ≤ ms(dy ⊙ w) / (ms(centre x) +
    eps) ≤ hi ms(dy) / ms(centre x); the centred input's mean square is bounded below for every draw by xlow. -/
theorem bwdHyp_normLayer_of_claim {op : OpInfo} (hk : op.kind = "norm") (hfb : op.floorBound = false)
    (hl : op.normKind = "layer")
    {a : Assumptions} {x σ : Exp} {xr : List Exp} {μ gr f : Option Exp} (n : ℝ → ℕ) (hn : ∀ N, 0 < n N)
    (eps hi xlow : ℝ → ℝ) (heps : ∀ N, 0 ≤ eps N) (X Gy w : ∀ N, Ω N → Fin (n N) → ℝ) (hGy : MsInt Ω n Gy)
    (hw : ∀ N ω i, w N ω i ^ 2 ≤ hi N) (hhi : Upper A r hi σ) (hhi0 : Nonneg hi) (hx : Lower A r xlow x)
    (hxlow : ∀ N ω, xlow N ≤ Ops.meanSquare (n N) (Ops.centre (n N) (X N ω))) :
    BwdHyp A r op (x :: xr) (some ⟨some σ, μ, gr⟩) f a (EQ Ω n Gy)
      [EQ Ω n fun N ω => Ops.layernormGainVjp (eps N) (w N ω) (Gy N ω) (X N ω)] := by
  refine BwdHyp.normLayer hk hfb hl hhi hx ⟨EQ_nonneg n Gy, hhi0, fun N hN => (lower_pos' hx N hN).le⟩ 1
    (fun N hN => ?_)
  have hxp := lower_pos' hx N hN
  rw [one_mul, ← le_div_iff₀ hxp]
  refine EQ_norm_ratio_le n Gy w _ hGy hi xlow hw N hxp
    (fun ω => Ops.meanSquare (n N) (Ops.centre (n N) (X N ω)) + eps N) (fun ω => by linarith [hxlow N ω, heps N])
    fun ω => ?_
  exact (layer_norm_backward_identity_holds (n N) (eps N) (fun i => Gy N ω i * w N ω i) (X N ω) (hn N) (heps N)
    (by linarith [hxlow N ω, heps N])).2.1

/-- The causal softmax row's input gradient, from claims.SOFTMAX_DERIVATIVE (spread part), as for its change. -/
theorem bwdHyp_softmax_of_claim {op : OpInfo} (hk : op.kind = "softmax") {kx : Exp} (hkeys : op.keys = some kx)
    {a : Assumptions} {xs : List Exp} {p : Option ParamScales} {f : Option Exp} (T : ℝ → ℕ) (q : ∀ N, Fin (T N))
    (s Gy : ∀ N, Ω N → Fin (T N) → ℝ) (hGy : MsInt Ω T Gy) (M cc : ℝ)
    (hM : ∀ N ω j k, j ≤ q N → k ≤ q N → s N ω j - s N ω k ≤ 2 * M)
    (hc : ∀ N, (T N : ℝ) ≤ cc * (((q N : ℕ) : ℝ) + 1)) (hT : SizeTheta A r T kx) :
    BwdHyp A r op xs p f a (EQ Ω T Gy) [EQ Ω T fun N ω => Ops.causalSoftmaxBackRow (q N) (s N ω) (Gy N ω)] := by
  obtain ⟨c1, c2, hc1, hc2, hb⟩ := hT
  exact BwdHyp.softmax hk hkeys (n := fun N => N ^ val A r kx) (fun N _ => rfl) (EQ_nonneg T Gy)
    (Real.exp (4 * M) * cc ^ 2 / c1 ^ 2)
    (fun N hN => EQ_softmaxBack_le_c T q s Gy hGy M cc hM hc c1 hc1 (fun N hN => (hb N hN).1) N hN)

/-- A learned gain (entries w_i² ≤ hi), from claims.GAIN_BACKWARD: ms(dy ⊙ w) ≤ hi ms dy. -/
theorem bwdHyp_gain_of_claim {op : OpInfo} (hk : op.kind = "gain") {a : Assumptions} {xs : List Exp} {σ : Exp}
    {μ gr f : Option Exp} (n : ℝ → ℕ) (Gy w : ∀ N, Ω N → Fin (n N) → ℝ) (hGy : MsInt Ω n Gy) (hi : ℝ → ℝ)
    (hw : ∀ N ω i, w N ω i ^ 2 ≤ hi N) (hhi : Upper A r hi σ) (hhi0 : Nonneg hi) :
    BwdHyp A r op xs (some ⟨some σ, μ, gr⟩) f a (EQ Ω n Gy)
      [EQ Ω n fun N ω i => Ops.gainVjpX (Gy N ω i) (w N ω i)] :=
  BwdHyp.gain hk hhi ⟨EQ_nonneg n Gy, hhi0⟩ 1 (fun N _ => by
    rw [one_mul, mul_comm]
    exact EQ_le_one _ Gy hGy (hi N) N (fun ω =>
      (gain_backward_identity_holds (n N) 0 (hi N) (Gy N ω) (w N ω) 0 0).2.2.2.2 (hw N ω)))

/-- A learned lerp (entries w_i² ≤ hi), from claims.LERP_BACKWARD: to the end ms(dy w) ≤ hi ms dy, to the start
    ms(dy (1 - w)) ≤ 2 (ms dy + hi ms dy). -/
theorem bwdHyp_lerp_of_claim {op : OpInfo} (hk : op.kind = "lerp") {a : Assumptions} {xs : List Exp} {σ : Exp}
    {μ gr f : Option Exp} (n : ℝ → ℕ) (Gy w : ∀ N, Ω N → Fin (n N) → ℝ) (hGy : MsInt Ω n Gy) (hi : ℝ → ℝ)
    (hw : ∀ N ω i, w N ω i ^ 2 ≤ hi N) (hhi : Upper A r hi σ) (hhi0 : Nonneg hi) :
    BwdHyp A r op xs (some ⟨some σ, μ, gr⟩) f a (EQ Ω n Gy)
      [EQ Ω n (fun N ω i => Ops.lerpVjpA (Gy N ω i) (w N ω i)),
       EQ Ω n (fun N ω i => Ops.lerpVjpB (Gy N ω i) (w N ω i))] := by
  have hB : ∀ N ω, Ops.meanSquare (n N) (fun i => Ops.lerpVjpB (Gy N ω i) (w N ω i))
      ≤ hi N * Ops.meanSquare (n N) (Gy N ω) := by
    intro N ω
    have h := (gain_backward_identity_holds (n N) 0 (hi N) (Gy N ω) (w N ω) 0 0).2.2.2.2 (hw N ω)
    simpa [Ops.gainVjpX, Ops.lerpVjpB] using h
  refine BwdHyp.lerp hk hhi ⟨EQ_nonneg n Gy, hhi0⟩ 2 (fun N hN => ?_) (fun N hN => ?_)
  · have := EQ_le_one (fun N ω i => Ops.lerpVjpA (Gy N ω i) (w N ω i)) Gy hGy (2 * (1 + hi N)) N (fun ω => by
      have hA := (lerp_backward_identity_holds (n N) (Gy N ω) 0 0 (w N ω) 0 0).2.2.2.2
      have := hB N ω
      nlinarith)
    nlinarith [this]
  · have := EQ_le_one (fun N ω i => Ops.lerpVjpB (Gy N ω i) (w N ω i)) Gy hGy (hi N) N (hB N)
    nlinarith [this, EQ_nonneg n Gy N hN, hhi0 N hN]

/-- The executed backward map (`Ops`, over ℝ) of each activation the act rule routes to a backward claim
    (ACT_BACKWARD, ACT_SOFTPLUS_BACKWARD, ACT_EXP_BACKWARD, ACT_SQRT_BACKWARD; identity: dy itself); none for the
    others. -/
@[simp] noncomputable def actVjp : String → Option (ℝ → ℝ → ℝ)
  | "relu" => some Ops.reluVjp
  | "tanh" => some Ops.tanhVjp
  | "sigmoid" => some Ops.sigmoidVjp
  | "silu" => some Ops.siluVjp
  | "gelu" => some Ops.geluVjp
  | "identity" => some fun dy _ => id dy
  | "relu6" => some Ops.relu6Vjp
  | "hardsigmoid" => some Ops.hardSigmoidVjp
  | "hardswish" => some Ops.hardswishVjp
  | "gelu_tanh" => some Ops.geluTanhVjp
  | "sin" => some Ops.sinVjp
  | "bounded_decay" => some Ops.boundedDecayVjp
  | "softplus" => some Ops.softplusVjp
  | "sqrt_softplus" => some Ops.sqrtSoftplusVjp
  | "abs" => some Ops.absVjp
  | "exp" => some Ops.expVjp
  | "sqrt" => some Ops.sqrtVjp
  | _ => none

/-- A covered activation's executed backward map, from claims.ACT_BACKWARD and ACT_SOFTPLUS_BACKWARD:
    ms(VJP) ≤ (7/4)² ms dy, one uniform bound at least every `k_backward_<fn>` and softplus' 1, 1/2 (checked per
    arm). exp and sqrt (`hu`) are bounded only on their input's range: `bwdHyp_act_exp_of_claim`,
    `bwdHyp_act_sqrt_of_claim`. -/
theorem act_vjp_le {f : String} {v : ℝ → ℝ → ℝ} (hf : actVjp f = some v) (hu : f ≠ "exp" ∧ f ≠ "sqrt") (n : ℕ)
    (dy x : Fin n → ℝ) :
    Ops.meanSquare n (fun i => v (dy i) (x i)) ≤ (7 / 4) ^ 2 * Ops.meanSquare n dy := by
  have h0 := Ops.meanSquare_nonneg n dy
  have key : ∀ {c A : ℝ}, 0 ≤ c → c ≤ 7 / 4 → A ≤ c ^ 2 * Ops.meanSquare n dy →
      A ≤ (7 / 4) ^ 2 * Ops.meanSquare n dy :=
    fun hc hc' h => h.trans (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hc hc' 2) h0)
  obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h15, -⟩ := act_backward_identity_holds n dy x
  obtain ⟨h13, h14⟩ := act_softplus_backward_identity_holds.2.2 n dy x
  unfold actVjp at hf
  split at hf <;> cases hf
  · exact key (by norm_num) (by norm_num) h1
  · exact key (by norm_num) (by norm_num) h2
  · exact key (by norm_num) (by norm_num) h3
  · exact key (by norm_num) (by norm_num) h4
  · exact key (by norm_num) (by norm_num) h5
  · exact key (by norm_num) (by norm_num) h6
  · exact key (by norm_num) (by norm_num) h7
  · exact key (by norm_num) (by norm_num) h8
  · exact key (by norm_num) (by norm_num) h9
  · exact key (by norm_num) (by norm_num) h10
  · exact key (by norm_num) (by norm_num) h11
  · exact key (by norm_num) (by norm_num) h12
  · exact key (c := 1) (by norm_num) (by norm_num) (h13.trans_eq (by rw [one_pow, one_mul]))
  · exact key (by norm_num) (by norm_num) h14
  · exact key (by norm_num) (by norm_num) h15
  · exact absurd rfl hu.1
  · exact absurd rfl hu.2

/-- An activation claims.ACT_BACKWARD or ACT_SOFTPLUS_BACKWARD covers (`actVjp op.fn = some v`, not exp or sqrt):
    the input gradient is its executed backward map at the input. -/
theorem bwdHyp_act_of_claim {op : OpInfo} (hk : op.kind = "act") {v : ℝ → ℝ → ℝ} (hf : actVjp op.fn = some v)
    (hu : op.fn ≠ "exp" ∧ op.fn ≠ "sqrt") {a : Assumptions} {xs : List Exp} {p : Option ParamScales}
    {f : Option Exp} (n : ℝ → ℕ)
    (X Gy : ∀ N, Ω N → Fin (n N) → ℝ) (hGy : MsInt Ω n Gy) :
    BwdHyp A r op xs p f a (EQ Ω n Gy) [EQ Ω n fun N ω i => v (Gy N ω i) (X N ω i)] :=
  BwdHyp.passthrough (Or.inr (Or.inl hk)) (EQ_nonneg n Gy) ((7 / 4) ^ 2) (fun N _ =>
    EQ_le_one _ Gy hGy ((7 / 4) ^ 2) N (fun ω => act_vjp_le hf hu (n N) (Gy N ω) (X N ω)))

/-- exp, from claims.ACT_EXP_BACKWARD: the input gradient is its executed backward map (`Ops.expVjp`), given every
    input entry in [-R, R] at every N ≥ 1 (`hR`: assumptions.bounded_input_range, as the engine states). -/
theorem bwdHyp_act_exp_of_claim {op : OpInfo} (hk : op.kind = "act") (hf : op.fn = "exp") {a : Assumptions}
    {xs : List Exp} {p : Option ParamScales} {f : Option Exp} (n : ℝ → ℕ) (X Gy : ∀ N, Ω N → Fin (n N) → ℝ)
    (hGy : MsInt Ω n Gy) (R : ℝ) (hR : ∀ N : ℝ, 1 ≤ N → ∀ ω i, |X N ω i| ≤ R) :
    BwdHyp A r op xs p f a (EQ Ω n Gy) [EQ Ω n fun N ω i => Ops.expVjp (Gy N ω i) (X N ω i)] :=
  BwdHyp.passthrough (Or.inr (Or.inl hk)) (EQ_nonneg n Gy) (Real.exp R ^ 2) (fun N hN =>
    EQ_le_one _ Gy hGy _ N (fun ω =>
      (act_exp_backward_identity_holds.2.2 (n N) R (Gy N ω) (X N ω) (hR N hN ω)).2))

/-- sqrt, from claims.ACT_SQRT_BACKWARD: the input gradient is its executed backward map (`Ops.sqrtVjp`), given
    every input entry at least m > 0 at every N ≥ 1 (`hm`: assumptions.positive_input_floor, as the engine states). -/
theorem bwdHyp_act_sqrt_of_claim {op : OpInfo} (hk : op.kind = "act") (hf : op.fn = "sqrt") {a : Assumptions}
    {xs : List Exp} {p : Option ParamScales} {f : Option Exp} (n : ℝ → ℕ) (X Gy : ∀ N, Ω N → Fin (n N) → ℝ)
    (hGy : MsInt Ω n Gy) (m : ℝ) (hm0 : 0 < m) (hm : ∀ N : ℝ, 1 ≤ N → ∀ ω i, m ≤ X N ω i) :
    BwdHyp A r op xs p f a (EQ Ω n Gy) [EQ Ω n fun N ω i => Ops.sqrtVjp (Gy N ω i) (X N ω i)] :=
  BwdHyp.passthrough (Or.inr (Or.inl hk)) (EQ_nonneg n Gy) (1 / (4 * m)) (fun N hN =>
    EQ_le_one _ Gy hGy _ N (fun ω =>
      act_sqrt_backward_identity_holds.2 (n N) m (Gy N ω) (X N ω) hm0 (hm N hN ω)))

/-- Ops whose input derivative is the identity (bias, offset, stream; claims.ADD_BACKWARD for x + b): the input
    gradient is the output gradient. -/
theorem bwdHyp_identity_of_claim {op : OpInfo}
    (hk : op.kind = "bias" ∨ op.kind = "offset" ∨ op.kind = "stream") {a : Assumptions} {xs : List Exp}
    {p : Option ParamScales} {f : Option Exp} (n : ℝ → ℕ) (Gy : ∀ N, Ω N → Fin (n N) → ℝ) :
    BwdHyp A r op xs p f a (EQ Ω n Gy) [EQ Ω n Gy] := by
  refine BwdHyp.passthrough ?_ (EQ_nonneg n Gy) 1 (fun N _ => by rw [one_mul])
  rcases hk with hk | hk | hk
  · exact Or.inl hk
  · exact Or.inr (Or.inr (Or.inl hk))
  · exact Or.inr (Or.inr (Or.inr (Or.inr hk)))

/-- A sum: both inputs' gradients are the output gradient (claims.ADD_BACKWARD). -/
theorem bwdHyp_add_of_claim {op : OpInfo} (hk : op.kind = "add") {a : Assumptions} {xs : List Exp}
    {p : Option ParamScales} {f : Option Exp} (n : ℝ → ℕ) (Gy : ∀ N, Ω N → Fin (n N) → ℝ) :
    BwdHyp A r op xs p f a (EQ Ω n Gy) [EQ Ω n Gy, EQ Ω n Gy] :=
  BwdHyp.add hk (EQ_nonneg n Gy) 1 (fun N _ => by rw [one_mul]) (fun N _ => by rw [one_mul])

/-- The pre-norm residual x + a·branch: the stream's gradient is dy and the branch's dy·a, with
    ms(dy a) = a² ms dy (claims.RESIDUAL_BACKWARD). -/
theorem bwdHyp_residual_of_claim {op : OpInfo} (hk : op.kind = "residual") (hn : op.normalized = false)
    {a : Assumptions} {xs : List Exp} {k : Exp} {p : Option ParamScales} (n : ℝ → ℕ) (Gy : ∀ N, Ω N → Fin (n N) → ℝ)
    (kf : ℝ → ℝ) (hkk : Upper A r (fun N => kf N ^ 2) k) :
    BwdHyp A r op xs p (some k) a (EQ Ω n Gy) [EQ Ω n Gy, EQ Ω n fun N ω i => Ops.scaleBy (Gy N ω i) (kf N)] :=
  BwdHyp.residual hk hn hkk ⟨EQ_nonneg n Gy, fun N _ => sq_nonneg _⟩ (fun N _ => rfl) (fun N _ =>
    EQ_eq_mul _ Gy (fun N => kf N ^ 2) N (fun ω =>
      (residual_backward_identity_holds (n N) (kf N) (Gy N ω) 0 0 0 0).2.2))

/-- An injective selection's backward scatter has mean square diluted by the selected-support ratio.  The two
    `SizeTheta` hypotheses connect the concrete cardinalities to the logical sizes read by the executable rule. -/
theorem bwdHyp_reshape_of_claim {op : OpInfo} (hk : op.kind = "reshape") {xin : Exp}
    (hin : op.inputSizes = [xin]) {a : Assumptions} {xs : List Exp} {p : Option ParamScales} {f : Option Exp}
    (m n : ℝ → ℕ) (σ : ∀ N, Fin (m N) → Fin (n N)) (hσ : ∀ N, Function.Injective (σ N))
    (hmTheta : SizeTheta A r m op.outputSize) (hnTheta : SizeTheta A r n xin)
    (Gy : ∀ N, Ω N → Fin (m N) → ℝ) :
    BwdHyp A r op xs p f a (EQ Ω m Gy) [EQ Ω n fun N ω => Ops.scatter (σ N) (Gy N ω)] := by
  obtain ⟨cm, hcm, hm⟩ := hmTheta.le_rpow
  obtain ⟨cn, hcn, hn⟩ := hnTheta.rpow_le
  refine BwdHyp.reshape (ratio := fun N => N ^ val A r (op.outputSize.sub xin)) hk hin
    (fun N _ => rfl) (EQ_nonneg m Gy) (cm * cn) (fun N hN => ?_)
  have hN0 : 0 < N := by linarith
  have hn0 : (0 : ℝ) < n N := count_pos_c hnTheta N hN
  have heq : EQ Ω n (fun N ω => Ops.scatter (σ N) (Gy N ω)) N =
      (m N : ℝ) / n N * EQ Ω m Gy N := by
    apply EQ_eq_mul
    intro ω
    beta_reduce
    have hid := reshape_backward_scatter_identity_holds (m N) (n N) (σ N) (Gy N ω) (hσ N)
    rw [div_mul_eq_mul_div (m N : ℝ) (n N : ℝ) _, eq_div_iff hn0.ne']
    linarith
  rw [heq]
  have hp : N ^ val A r (op.outputSize.sub xin) =
      N ^ val A r op.outputSize / N ^ val A r xin := by
    rw [val_sub, Real.rpow_sub hN0]
  beta_reduce
  rw [hp]
  have hmN := hm N hN
  have hnN := hn N hN
  have hq := EQ_nonneg m Gy N hN
  rw [div_mul_eq_mul_div (m N : ℝ) (n N : ℝ) _, div_le_iff₀ hn0]
  calc
    (m N : ℝ) * EQ Ω m Gy N ≤ cm * N ^ val A r op.outputSize * EQ Ω m Gy N :=
      mul_le_mul_of_nonneg_right hmN hq
    _ ≤ cm * cn * (N ^ val A r op.outputSize / N ^ val A r xin * EQ Ω m Gy N) * n N := by
      have hx : 0 < N ^ val A r xin := Real.rpow_pos_of_pos hN0 _
      calc
        cm * N ^ val A r op.outputSize * EQ Ω m Gy N
            = cm * (N ^ val A r op.outputSize / N ^ val A r xin * EQ Ω m Gy N) *
                N ^ val A r xin := by field_simp <;> ring
        _ ≤ cm * (N ^ val A r op.outputSize / N ^ val A r xin * EQ Ω m Gy N) * (cn * n N) :=
          mul_le_mul_of_nonneg_left hnN (mul_nonneg hcm.le (mul_nonneg
            (div_nonneg (Real.rpow_nonneg hN0.le _) (Real.rpow_nonneg hN0.le _)) hq))
        _ = _ := by ring

/-- A repeated table's backward scatter (`op.repeatedSelection`): every input named at most `rep` times, a fixed count
    (`hσ`, decided by the table), accumulates its copies, so its mean square is at most `rep` times the support ratio
    (claims.RESHAPE_BACKWARD_REPEATED); `hGy`: the output gradient's mean square is integrable. -/
theorem bwdHyp_reshape_repeated_of_claim {op : OpInfo} (hk : op.kind = "reshape") {xin : Exp}
    (hin : op.inputSizes = [xin]) {a : Assumptions} {xs : List Exp} {p : Option ParamScales} {f : Option Exp}
    (m n : ℝ → ℕ) (σ : ∀ N, Fin (m N) → Fin (n N)) (rep : ℕ)
    (hσ : ∀ N j, (Finset.univ.filter fun i => σ N i = j).card ≤ rep)
    (hmTheta : SizeTheta A r m op.outputSize) (hnTheta : SizeTheta A r n xin)
    (Gy : ∀ N, Ω N → Fin (m N) → ℝ) (hGy : MsInt Ω m Gy) :
    BwdHyp A r op xs p f a (EQ Ω m Gy) [EQ Ω n fun N ω => Ops.scatter (σ N) (Gy N ω)] := by
  obtain ⟨cm, hcm, hm⟩ := hmTheta.le_rpow
  obtain ⟨cn, hcn, hn⟩ := hnTheta.rpow_le
  refine BwdHyp.reshape (ratio := fun N => N ^ val A r (op.outputSize.sub xin)) hk hin
    (fun N _ => rfl) (EQ_nonneg m Gy) (rep * (cm * cn)) (fun N hN => ?_)
  have hN0 : 0 < N := by linarith
  have hn0 : (0 : ℝ) < n N := count_pos_c hnTheta N hN
  have hle : EQ Ω n (fun N ω => Ops.scatter (σ N) (Gy N ω)) N ≤
      ((rep : ℝ) * m N / n N) * EQ Ω m Gy N := by
    refine EQ_le_one _ Gy hGy _ N fun ω => ?_
    have hid := reshape_backward_repeated_identity_holds.1 (m N) (n N) rep (σ N) (Gy N ω) (hσ N)
    rw [div_mul_eq_mul_div ((rep : ℝ) * m N) (n N : ℝ), le_div_iff₀ hn0]
    linarith
  have hp : N ^ val A r (op.outputSize.sub xin) =
      N ^ val A r op.outputSize / N ^ val A r xin := by
    rw [val_sub, Real.rpow_sub hN0]
  beta_reduce
  rw [hp]
  have hmN := hm N hN
  have hnN := hn N hN
  have hq := EQ_nonneg m Gy N hN
  have hx : 0 < N ^ val A r xin := Real.rpow_pos_of_pos hN0 _
  have key : (m N : ℝ) * EQ Ω m Gy N ≤
      cm * cn * (N ^ val A r op.outputSize / N ^ val A r xin * EQ Ω m Gy N) * n N :=
    calc
      (m N : ℝ) * EQ Ω m Gy N ≤ cm * N ^ val A r op.outputSize * EQ Ω m Gy N :=
        mul_le_mul_of_nonneg_right hmN hq
      _ = cm * (N ^ val A r op.outputSize / N ^ val A r xin * EQ Ω m Gy N) * N ^ val A r xin := by
        field_simp
      _ ≤ cm * (N ^ val A r op.outputSize / N ^ val A r xin * EQ Ω m Gy N) * (cn * n N) :=
        mul_le_mul_of_nonneg_left hnN (mul_nonneg hcm.le (mul_nonneg
          (div_nonneg (Real.rpow_nonneg hN0.le _) (Real.rpow_nonneg hN0.le _)) hq))
      _ = _ := by ring
  refine hle.trans ?_
  rw [div_mul_eq_mul_div ((rep : ℝ) * m N) (n N : ℝ), div_le_iff₀ hn0]
  calc (rep : ℝ) * m N * EQ Ω m Gy N = rep * ((m N : ℝ) * EQ Ω m Gy N) := by ring
    _ ≤ rep * (cm * cn * (N ^ val A r op.outputSize / N ^ val A r xin * EQ Ω m Gy N) * n N) :=
      mul_le_mul_of_nonneg_left key (Nat.cast_nonneg _)
    _ = _ := by ring

/-- A product of two tensors with independent entries (every entry of the other factor with second moment so, every
    entry of dy with sg, and dy's entries independent of the other factor's), from claims.MUL_BACKWARD:
    E ms(dy ⊙ b) = sg so. -/
theorem bwdHyp_mul_of_claim [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {op : OpInfo}
    (hk : op.kind = "mul") {a : Assumptions} {x y : Exp} {xr : List Exp} {p : Option ParamScales} {f : Option Exp}
    (n : ℝ → ℕ) (hn : ∀ N, 0 < n N) (Gy X Y : ∀ N, Ω N → Fin (n N) → ℝ) (sg sx sy : ℝ → ℝ)
    (hx : Upper A r sx x) (hy : Upper A r sy y) (h0 : Nonneg sx ∧ Nonneg sy)
    (hG2 : ∀ N i, MemLp (fun ω => Gy N ω i) 2) (hX2 : ∀ N i, MemLp (fun ω => X N ω i) 2)
    (hY2 : ∀ N i, MemLp (fun ω => Y N ω i) 2)
    (hiX : ∀ N i, IndepFun (fun ω => Gy N ω i) (fun ω => X N ω i))
    (hiY : ∀ N i, IndepFun (fun ω => Gy N ω i) (fun ω => Y N ω i))
    (hsg : ∀ N i, ∫ ω, (Gy N ω i) ^ 2 = sg N) (hsx : ∀ N i, ∫ ω, (X N ω i) ^ 2 = sx N)
    (hsy : ∀ N i, ∫ ω, (Y N ω i) ^ 2 = sy N) :
    BwdHyp A r op (x :: y :: xr) p f a sg
      [EQ Ω n fun N ω i => Ops.mulElem (Gy N ω i) (Y N ω i), EQ Ω n fun N ω i => Ops.mulElem (Gy N ω i) (X N ω i)] := by
  have key : ∀ (Z : ∀ N, Ω N → Fin (n N) → ℝ) (sz : ℝ → ℝ), (∀ N i, MemLp (fun ω => Z N ω i) 2) →
      (∀ N i, IndepFun (fun ω => Gy N ω i) (fun ω => Z N ω i)) → (∀ N i, ∫ ω, (Z N ω i) ^ 2 = sz N) →
      ∀ N, EQ Ω n (fun N ω i => Ops.mulElem (Gy N ω i) (Z N ω i)) N = sg N * sz N := by
    intro Z sz hZ2 hiZ hsz N
    have hint : ∀ i, MemLp (fun ω => Ops.mulElem (Gy N ω i) (Z N ω i)) 2 := fun i =>
      memLp_two_mul_of_indep (hG2 N i) (hZ2 N i) (hiZ N i)
    rw [EQ_eq_sum n _ N hint]
    have hi : ∀ i, ∫ ω, (Ops.mulElem (Gy N ω i) (Z N ω i)) ^ 2 = sg N * sz N := by
      intro i
      rw [mul_backward_identity_holds _ _ (hG2 N i) (hZ2 N i) (hiZ N i), hsg, hsz]
    simp only [hi, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have : (n N : ℝ) ≠ 0 := by exact_mod_cast (hn N).ne'
    field_simp
  refine BwdHyp.mul hk hx hy ⟨fun N _ => (hsg N ⟨0, hn N⟩) ▸ integral_nonneg fun _ => sq_nonneg _, h0.1, h0.2⟩
    (fun N _ => key Y sy hY2 hiY hsy N) (fun N _ => key X sx hX2 hiX hsx N)

end TensorEngine.Rules
