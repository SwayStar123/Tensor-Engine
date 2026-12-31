/- Delta per-op hypotheses discharged from the proven claims, continued: a learned gain (claims.GAIN_DELTA), the
   softmax row (claims.SOFTMAX_DERIVATIVE, the change to first order), a product of independent factors
   (claims.MUL_DELTA + MUL_FORWARD). Semantics as in Link5.lean. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Attention
import TensorEngine.Proofs.Elementwise
import TensorEngine.Proofs.RuleCheck.ChannelBridgeRule
import TensorEngine.Proofs.RuleCheck.Link5Basic
import TensorEngine.Proofs.RuleCheck.Sizes

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]

/-- A gain w with entries w_i² ≤ B and step Δw in the shared channel (entries Δw_i² ≤ qmu ≤ qG), its whole change in
    channel c, from claims.GAIN_DELTA (and GAIN_FORWARD for each term): at most 6 (B ms dx_c + qmu ms x [shared only]
    + qG ms dx_c). -/
theorem EQ_gain_whole_le {n : ℝ → ℕ} (X W ΔW : ∀ N, Ω N → Fin (n N) → ℝ) (DX : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ)
    (hX : MsInt Ω n X) (hDX : ∀ c, MsInt Ω n (DX c)) (B qmu qG : ℝ → ℝ) (nB : Nonneg B) (nmu : Nonneg qmu)
    (nG : Nonneg qG) (hW : ∀ N ω i, W N ω i ^ 2 ≤ B N) (hΔW : ∀ N ω i, ΔW N ω i ^ 2 ≤ qmu N) (hstep : ∀ N : ℝ, 1 ≤ N → qmu N ≤ qG N)
    (c : Fin 4) (N : ℝ) (hN : 1 ≤ N) :
    EQ Ω n (fun N ω i => Ops.gainMul (X N ω i + DX c N ω i) (W N ω i + stepIn ΔW c N ω i)
        - Ops.gainMul (X N ω i) (W N ω i)) N
      ≤ 6 * (B N * EQ Ω n (DX c) N + muQ qmu c N * EQ Ω n X N + qG N * EQ Ω n (DX c) N) := by
  have hG0 := nG N hN
  -- the step's squared entries in channel c are at most muQ qmu c
  have hst : ∀ ω i, stepIn ΔW c N ω i ^ 2 ≤ muQ qmu c N := by
    intro ω i
    match c with
    | 0 => exact hΔW N ω i
    | 1 => simp [stepIn, muQ]
    | 2 => simp [stepIn, muQ]
    | 3 => simp [stepIn, muQ]
  have hmuQ : muQ qmu c N ≤ qG N := by
    match c with
    | 0 => exact hstep N hN
    | 1 => simpa [muQ] using hG0
    | 2 => simpa [muQ] using hG0
    | 3 => simpa [muQ] using hG0
  have hpt : ∀ ω, Ops.meanSquare (n N) (fun i => Ops.gainMul (X N ω i + DX c N ω i)
      (W N ω i + stepIn ΔW c N ω i) - Ops.gainMul (X N ω i) (W N ω i))
      ≤ 6 * (B N * Ops.meanSquare (n N) (DX c N ω) + muQ qmu c N * Ops.meanSquare (n N) (X N ω)
        + qG N * Ops.meanSquare (n N) (DX c N ω)) := by
    intro ω
    have hsplit := (gain_delta_identity_holds).2 (n N) (X N ω) (W N ω) (DX c N ω) (stepIn ΔW c N ω)
    have g1 := (gain_forward_identity_holds 0 (B N) (n N) (W N ω) (DX c N ω)).2.2.2.1 (hW N ω)
    have g2 := (gain_forward_identity_holds 0 (muQ qmu c N) (n N) (stepIn ΔW c N ω) (X N ω)).2.2.2.1 (hst ω)
    have g3 := (gain_forward_identity_holds 0 (muQ qmu c N) (n N) (stepIn ΔW c N ω) (DX c N ω)).2.2.2.1 (hst ω)
    have hD := Ops.meanSquare_nonneg (n N) (DX c N ω)
    have hX0 := Ops.meanSquare_nonneg (n N) (X N ω)
    have g3' : muQ qmu c N * Ops.meanSquare (n N) (DX c N ω) ≤ qG N * Ops.meanSquare (n N) (DX c N ω) :=
      mul_le_mul_of_nonneg_right hmuQ hD
    nlinarith [mul_nonneg (nB N hN) hD, mul_nonneg (muQ_nonneg nmu c N hN) hX0, mul_nonneg hG0 hD]
  have hint : Integrable (fun ω => 6 * (B N * Ops.meanSquare (n N) (DX c N ω)
      + muQ qmu c N * Ops.meanSquare (n N) (X N ω) + qG N * Ops.meanSquare (n N) (DX c N ω))) :=
    ((((hDX c N).const_mul _).add ((hX N).const_mul _)).add ((hDX c N).const_mul _)).const_mul 6
  have := E_le (fun _ => Ops.meanSquare_nonneg _ _) hint hpt
  have i1 : Integrable (fun ω => B N * Ops.meanSquare (n N) (DX c N ω)
      + muQ qmu c N * Ops.meanSquare (n N) (X N ω)) := ((hDX c N).const_mul _).add ((hX N).const_mul _)
  rw [integral_const_mul, integral_add i1 ((hDX c N).const_mul _), integral_add ((hDX c N).const_mul _)
    ((hX N).const_mul _), integral_const_mul, integral_const_mul, integral_const_mul] at this
  unfold EQ
  exact this

/-- E ms F ≤ a E ms X + b E ms Y from the same bound per draw. -/
theorem EQ_le_lin2 {n m : ℝ → ℕ} (F : ∀ N, Ω N → Fin (m N) → ℝ) (X Y : ∀ N, Ω N → Fin (n N) → ℝ)
    (hX : MsInt Ω n X) (hY : MsInt Ω n Y) (a b N : ℝ)
    (h : ∀ ω, Ops.meanSquare (m N) (F N ω) ≤ a * Ops.meanSquare (n N) (X N ω) + b * Ops.meanSquare (n N) (Y N ω)) :
    EQ Ω m F N ≤ a * EQ Ω n X N + b * EQ Ω n Y N := by
  unfold EQ
  rw [← integral_const_mul, ← integral_const_mul, ← integral_add ((hX N).const_mul a) ((hY N).const_mul b)]
  exact E_le (fun _ => Ops.meanSquare_nonneg _ _) (((hX N).const_mul a).add ((hY N).const_mul b)) h

/-- The change of a learned gain w = w0 + g (the init part and the grown part) per channel, its parts routed as
    `actingRoutes` routes claims.GAIN_DELTA's (the gain's init map does not decorrelate: w0 keeps a prop_grown change
    in prop_grown): shared and local the whole change (the step Δw in shared); prop the init part on dx_P;
    prop_grown the init part on dx_PG plus the grown part on both propagated changes. -/
noncomputable def gainChange {n : ℝ → ℕ} (X W0 G ΔW : ∀ N, Ω N → Fin (n N) → ℝ)
    (DX : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ) : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ
  | 2 => fun N ω i => Ops.gainMul (DX 2 N ω i) (W0 N ω i)
  | 3 => fun N ω i => Ops.gainMul (DX 3 N ω i) (W0 N ω i) + Ops.gainMul (DX 2 N ω i + DX 3 N ω i) (G N ω i)
  | c => fun N ω i => Ops.gainMul (X N ω i + DX c N ω i) (W0 N ω i + G N ω i + stepIn ΔW c N ω i)
      - Ops.gainMul (X N ω i) (W0 N ω i + G N ω i)

/-- A learned gain w = w0 + g (init entries w0_i² ≤ qw, grown entries g_i² ≤ qG), with step Δw in the shared channel
    (entries Δw_i² ≤ qmu, a step no larger than the grown part: qmu ≤ qG), from claims.GAIN_DELTA (and GAIN_FORWARD
    for each term): its change per channel (`gainChange`) is at most 18 times the routed reading of
    `DeltaHyp.gain` (qw on the init part's changes, qG on the grown part's, qmu ms x in shared). -/
theorem deltaHyp_gain_of_claim {op : OpInfo} (hk : op.kind = "gain") {σ mu gr : Option Exp} {ctx : Ctx}
    {rest : List ChangeQ} (n : ℝ → ℕ) (X W0 G ΔW : ∀ N, Ω N → Fin (n N) → ℝ)
    (DX : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ) (hX : MsInt Ω n X) (hDX : ∀ c, MsInt Ω n (DX c)) (qw qmu qG : ℝ → ℝ)
    (hw : OptScale A r qw σ) (hmu : OptScale A r qmu mu) (hG : OptScale A r qG gr)
    (h0 : Nonneg qw ∧ Nonneg qmu ∧ Nonneg qG) (hW0 : ∀ N ω i, W0 N ω i ^ 2 ≤ qw N)
    (hGsq : ∀ N ω i, G N ω i ^ 2 ≤ qG N) (hΔW : ∀ N ω i, ΔW N ω i ^ 2 ≤ qmu N)
    (hstep : ∀ N : ℝ, 1 ≤ N → qmu N ≤ qG N) :
    DeltaHyp A r op (some ⟨σ, mu, gr⟩) ctx (CQ Ω n X DX :: rest)
      (CQ Ω n (fun N ω i => Ops.gainMul (X N ω i) (W0 N ω i + G N ω i)) (gainChange X W0 G ΔW DX)) := by
  obtain ⟨nw, nmu, nG⟩ := h0
  refine DeltaHyp.gain hk hw hmu hG ⟨nw, nmu, nG, EQ_nonneg n X, fun c => CQ_nonneg n X DX c⟩ 18
    (fun c N hN => ?_)
  have hw0 := nw N hN
  have hG0 := nG N hN
  have hD : ∀ c, 0 ≤ EQ Ω n (DX c) N := fun c => EQ_nonneg n (DX c) N hN
  have hX0 := EQ_nonneg n X N hN
  have hW : ∀ N ω i, (W0 N ω i + G N ω i) ^ 2 ≤ 2 * (qw N + qG N) := fun N ω i => by
    nlinarith [hW0 N ω i, hGsq N ω i, sq_nonneg (W0 N ω i - G N ω i)]
  have whole := EQ_gain_whole_le X (fun N ω i => W0 N ω i + G N ω i) ΔW DX hX hDX (fun N => 2 * (qw N + qG N))
    qmu qG (fun N hN => by have := nw N hN; have := nG N hN; positivity) nmu nG hW hΔW hstep
  match c with
  | 0 =>
    have h : EQ Ω n (gainChange X W0 G ΔW DX 0) N ≤ _ := whole 0 N hN
    have hm := muQ_nonneg nmu 0 N hN
    simp only [chq_CQ, CQ_fst, actedQ]
    nlinarith [mul_nonneg hm hX0, mul_nonneg hw0 (hD 0), mul_nonneg hG0 (hD 0)]
  | 1 =>
    have h : EQ Ω n (gainChange X W0 G ΔW DX 1) N ≤ _ := whole 1 N hN
    have hm := muQ_nonneg nmu 1 N hN
    simp only [chq_CQ, CQ_fst, actedQ]
    nlinarith [mul_nonneg hm hX0, mul_nonneg hw0 (hD 1), mul_nonneg hG0 (hD 1)]
  | 2 =>
    have h := EQ_le_one (gainChange X W0 G ΔW DX 2) (DX 2) (hDX 2) (qw N) N fun ω =>
      (gain_forward_identity_holds 0 (qw N) (n N) (W0 N ω) (DX 2 N ω)).2.2.2.1 (hW0 N ω)
    simp only [chq_CQ, CQ_fst, actedQ, muQ, if_true, if_false, Bool.false_eq_true]
    nlinarith [mul_nonneg hw0 (hD 2)]
  | 3 =>
    -- ms(w0 dx_PG + g (dx_P + dx_PG)) ≤ 2 qw ms dx_PG + 4 qG (ms dx_P + ms dx_PG)
    have hpt : ∀ ω, Ops.meanSquare (n N) (gainChange X W0 G ΔW DX 3 N ω)
        ≤ 2 * (qw N * Ops.meanSquare (n N) (DX 3 N ω)) + 4 * (qG N * Ops.meanSquare (n N) (DX 2 N ω))
          + 4 * (qG N * Ops.meanSquare (n N) (DX 3 N ω)) := by
      intro ω
      have hs := add_bound_identity_holds.2.2 (n N) (fun i => Ops.gainMul (DX 3 N ω i) (W0 N ω i))
        (fun i => Ops.gainMul (DX 2 N ω i + DX 3 N ω i) (G N ω i))
      have hd := add_bound_identity_holds.2.2 (n N) (DX 2 N ω) (DX 3 N ω)
      have g1 := (gain_forward_identity_holds 0 (qw N) (n N) (W0 N ω) (DX 3 N ω)).2.2.2.1 (hW0 N ω)
      have g2 := (gain_forward_identity_holds 0 (qG N) (n N) (G N ω)
        (fun i => DX 2 N ω i + DX 3 N ω i)).2.2.2.1 (hGsq N ω)
      simp only [Ops.biasAdd] at hs hd
      have hG2 : qG N * Ops.meanSquare (n N) (fun i => DX 2 N ω i + DX 3 N ω i)
          ≤ qG N * (2 * (Ops.meanSquare (n N) (DX 2 N ω) + Ops.meanSquare (n N) (DX 3 N ω))) :=
        mul_le_mul_of_nonneg_left hd hG0
      change Ops.meanSquare (n N) (fun i => Ops.gainMul (DX 3 N ω i) (W0 N ω i)
        + Ops.gainMul (DX 2 N ω i + DX 3 N ω i) (G N ω i)) ≤ _
      nlinarith
    have h := EQ_le_lin2 _ (DX 2) (DX 3) (hDX 2) (hDX 3) (4 * qG N) (2 * qw N + 4 * qG N) N fun ω =>
      (hpt ω).trans_eq (by ring)
    simp only [chq_CQ, CQ_fst, actedQ, muQ, if_true, if_false, Bool.false_eq_true]
    nlinarith [mul_nonneg hw0 (hD 3), mul_nonneg hG0 (hD 2), mul_nonneg hG0 (hD 3)]

/-- The first-order change of a causal softmax row under a score change dP: the Jacobian applied to dP. The softmax
    Jacobian is symmetric, so this is the executed backward map `causalSoftmaxBackRow` applied to dP (that the
    executed backward map is the Jacobian is not proved here; claims.SOFTMAX_DERIVATIVE is about that map). -/
noncomputable def softmaxJvp {T : ℕ} (q : Fin T) (s dP : Fin T → ℝ) : Fin T → ℝ := Ops.causalSoftmaxBackRow q s dP

/-- claims.SOFTMAX_DERIVATIVE (spread part), as expected mean squares: with the attended scores differing by at most
    2M for every draw and T ≤ c (q + 1), E ms(back(G)) T² ≤ e^(4M) c² E ms(G) for the softmax row's backward map. -/
theorem EQ_softmaxBack_le (T : ℝ → ℕ) (q : ∀ N, Fin (T N)) (s G : ∀ N, Ω N → Fin (T N) → ℝ) (hG : MsInt Ω T G)
    (M cc : ℝ) (hM : ∀ N ω j k, j ≤ q N → k ≤ q N → s N ω j - s N ω k ≤ 2 * M)
    (hc : ∀ N, (T N : ℝ) ≤ cc * (((q N : ℕ) : ℝ) + 1)) (N : ℝ) (hTpos : (0 : ℝ) < T N) :
    EQ Ω T (fun N ω => Ops.causalSoftmaxBackRow (q N) (s N ω) (G N ω)) N * (T N : ℝ) ^ 2
      ≤ Real.exp (4 * M) * cc ^ 2 * EQ Ω T G N := by
  have hQpos : (0 : ℝ) < ((q N : ℕ) : ℝ) + 1 := by positivity
  have hpt : ∀ ω, Ops.meanSquare (T N) (Ops.causalSoftmaxBackRow (q N) (s N ω) (G N ω))
      ≤ Real.exp (4 * M) * cc ^ 2 / (T N : ℝ) ^ 2 * Ops.meanSquare (T N) (G N ω) := by
    intro ω
    have h := ((softmax_derivative_identity_holds).2.2.2.2.1 (T N) (q N) (s N ω) (G N ω) M (hM N ω)).1
    have hle : ∑ k, (if k ≤ q N then G N ω k ^ 2 else 0) ≤ ∑ k, G N ω k ^ 2 :=
      Finset.sum_le_sum fun k _ => by split_ifs; exact le_rfl; exact sq_nonneg _
    have hQ : (T N : ℝ) ^ 2 ≤ cc ^ 2 * (((q N : ℕ) : ℝ) + 1) ^ 2 := by
      have := hc N
      exact (pow_le_pow_left₀ hTpos.le this 2).trans_eq (mul_pow _ _ _)
    rw [Ops.meanSquare_eq, Ops.meanSquare_eq]
    have hS0 : 0 ≤ ∑ k, G N ω k ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hE0 : 0 < Real.exp (4 * M) := Real.exp_pos _
    rw [div_le_iff₀ hTpos]
    calc ∑ k, Ops.causalSoftmaxBackRow (q N) (s N ω) (G N ω) k ^ 2
        ≤ Real.exp (4 * M) / (((q N : ℕ) : ℝ) + 1) ^ 2 * ∑ k, G N ω k ^ 2 :=
          h.trans (mul_le_mul_of_nonneg_left hle (by positivity))
      _ ≤ Real.exp (4 * M) * cc ^ 2 / (T N : ℝ) ^ 2 * ((∑ k, G N ω k ^ 2) / T N) * T N := by
          rw [show Real.exp (4 * M) * cc ^ 2 / (T N : ℝ) ^ 2 * ((∑ k, G N ω k ^ 2) / T N) * T N
              = Real.exp (4 * M) * cc ^ 2 / (T N : ℝ) ^ 2 * ∑ k, G N ω k ^ 2 by field_simp]
          apply mul_le_mul_of_nonneg_right _ hS0
          rw [div_le_div_iff₀ (by positivity) (by positivity)]
          nlinarith [mul_le_mul_of_nonneg_left hQ hE0.le]
  have := EQ_le_one (Ω := Ω) (m := T) (fun N ω => Ops.causalSoftmaxBackRow (q N) (s N ω) (G N ω)) G hG (Real.exp (4 * M) * cc ^ 2 / (T N : ℝ) ^ 2) N hpt
  rw [← le_div_iff₀ (by positivity : (0 : ℝ) < (T N : ℝ) ^ 2)]
  calc EQ Ω T (fun N ω => Ops.causalSoftmaxBackRow (q N) (s N ω) (G N ω)) N
      ≤ Real.exp (4 * M) * cc ^ 2 / (T N : ℝ) ^ 2 * EQ Ω T G N := this
    _ = Real.exp (4 * M) * cc ^ 2 * EQ Ω T G N / (T N : ℝ) ^ 2 := by ring


/-- `EQ_softmaxBack_le` with T ≥ cT N^kx keys (cT > 0), the power N^kx in place of T. -/
theorem EQ_softmaxBack_le_c (T : ℝ → ℕ) (q : ∀ N, Fin (T N)) (s G : ∀ N, Ω N → Fin (T N) → ℝ) (hG : MsInt Ω T G)
    (M cc : ℝ) (hM : ∀ N ω j k, j ≤ q N → k ≤ q N → s N ω j - s N ω k ≤ 2 * M)
    (hc : ∀ N, (T N : ℝ) ≤ cc * (((q N : ℕ) : ℝ) + 1)) {kx : Exp} (cT : ℝ) (hcT : 0 < cT)
    (hT : ∀ N : ℝ, 1 ≤ N → cT * N ^ val A r kx ≤ (T N : ℝ)) (N : ℝ) (hN : 1 ≤ N) :
    EQ Ω T (fun N ω => Ops.causalSoftmaxBackRow (q N) (s N ω) (G N ω)) N * (N ^ val A r kx) ^ 2
      ≤ Real.exp (4 * M) * cc ^ 2 / cT ^ 2 * EQ Ω T G N := by
  have hP : (0 : ℝ) < N ^ val A r kx := Real.rpow_pos_of_pos (by linarith) _
  have hlow := hT N hN
  have hTpos : (0 : ℝ) < T N := lt_of_lt_of_le (by positivity) hlow
  have h := EQ_softmaxBack_le T q s G hG M cc hM hc N hTpos
  have h0 := EQ_nonneg T (fun N ω => Ops.causalSoftmaxBackRow (q N) (s N ω) (G N ω)) N hN
  rw [div_mul_eq_mul_div, le_div_iff₀ (by positivity)]
  calc EQ Ω T (fun N ω => Ops.causalSoftmaxBackRow (q N) (s N ω) (G N ω)) N * (N ^ val A r kx) ^ 2 * cT ^ 2
      = EQ Ω T (fun N ω => Ops.causalSoftmaxBackRow (q N) (s N ω) (G N ω)) N * (cT * N ^ val A r kx) ^ 2 := by ring
    _ ≤ EQ Ω T (fun N ω => Ops.causalSoftmaxBackRow (q N) (s N ω) (G N ω)) N * (T N : ℝ) ^ 2 :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hlow 2) h0
    _ ≤ Real.exp (4 * M) * cc ^ 2 * EQ Ω T G N := h

/-- A causal softmax row, its first-order change in each channel, from claims.SOFTMAX_DERIVATIVE (spread part): with
    the attended scores differing by at most 2M and T ≤ c (q + 1), ms(J dP) T² ≤ e^(4M) c² ms(dP). -/
theorem deltaHyp_softmax_of_claim {op : OpInfo} (hk : op.kind = "softmax") {kx : Exp} (hkeys : op.keys = some kx)
    {p : Option ParamScales} {ctx : Ctx} {rest : List ChangeQ} (T : ℝ → ℕ) (q : ∀ N, Fin (T N))
    (s : ∀ N, Ω N → Fin (T N) → ℝ) (DS : Fin 4 → ∀ N, Ω N → Fin (T N) → ℝ) (hDS : ∀ c, MsInt Ω T (DS c))
    (M cc : ℝ) (hM : ∀ N ω j k, j ≤ q N → k ≤ q N → s N ω j - s N ω k ≤ 2 * M)
    (hc : ∀ N, (T N : ℝ) ≤ cc * (((q N : ℕ) : ℝ) + 1)) (hT : SizeTheta A r T kx) :
    DeltaHyp A r op p ctx (CQ Ω T s DS :: rest)
      (CQ Ω T (fun N ω => Ops.causalSoftmaxRow (q N) (s N ω)) fun c N ω => softmaxJvp (q N) (s N ω) (DS c N ω)) := by
  obtain ⟨c1, c2, hc1, hc2, hb⟩ := hT
  refine DeltaHyp.softmax hk hkeys (n := fun N => N ^ val A r kx) (fun N _ => rfl) (fun c => CQ_nonneg T s DS c)
    (Real.exp (4 * M) * cc ^ 2 / c1 ^ 2) (fun c N hN => ?_)
  simp only [chq_CQ]
  exact EQ_softmaxBack_le_c T q s (DS c) (hDS c) M cc hM hc c1 hc1 (fun N hN => (hb N hN).1) N hN

end TensorEngine.Rules
