/- Forward per-op hypotheses discharged from the proven claim identities, continued (the semantics of Link3.lean:
   a tensor's quantity is its expected mean square `EQ`): the linear map at init, the score contraction at init (one
   query row of scores), the causal softmax row under spread (bounded-score) attention, attention over
   mean-plus-noise values, attention read coherent (weights depending on the values), and a two-part concatenation.
   The claims' own hypotheses remain hypotheses (stated in each docstring). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Elementwise
import TensorEngine.Proofs.RuleBundles.Attend
import TensorEngine.Proofs.RuleCheck.Link4Claims
import TensorEngine.Proofs.RuleCheck.Link4Rule

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- The linear map at init (fan-in nn of order N^fi: `SizeTheta`), from claims.LINEAR_INIT_FORWARD applied to every
    output row: each row of W (orthogonal
    entries of second moment sd², in L²) is independent of the input x (entries in L²), m ≥ 1 rows. The quantities
    are the expected mean squares of x and of y = k W x. -/
theorem fwdHyp_linearInit_of_claim {op : OpInfo} (hk : op.kind = "linear") {σ k : Exp} {μ g : Option Exp}
    {ctx : Ctx} (hf : ctx.factor = some k) (hcoh : initCoherent op ctx.assumptions = false) {rest : List (ℝ → ℝ)}
    (m nn : ℝ → ℕ) (hm : ∀ N, 0 < m N) (kf sd : ℝ → ℝ) (W : ∀ N, Fin (m N) → Fin (nn N) → Ω N → ℝ)
    (X : ∀ N, Ω N → Fin (nn N) → ℝ) (hW2 : ∀ N i j, MemLp (W N i j) 2) (hX2 : ∀ N j, MemLp (fun ω => X N ω j) 2)
    (horth : ∀ N i j j', j ≠ j' → ∫ ω, W N i j ω * W N i j' ω = 0)
    (hsd : ∀ N i j, ∫ ω, (W N i j ω) ^ 2 = sd N ^ 2)
    (hind : ∀ N i, IndepFun (fun ω j => W N i j ω) (fun ω j => X N ω j))
    (hn : SizeTheta A r nn (fans op).1)
    (hs : Upper A r (fun N => sd N ^ 2) σ) (hk2 : Upper A r (fun N => kf N ^ 2) k) :
    FwdHypPrim A r op (some ⟨some σ, μ, g⟩) ctx (EQ Ω nn X :: rest)
      (EQ Ω m fun N ω => Ops.linear (kf N) (fun i j => W N i j ω) (X N ω)) := by
  obtain ⟨c1, c2, hc1, hc2, hb⟩ := hn.ratio_bounds
  have hρ0 : ∀ N : ℝ, 1 ≤ N → 0 ≤ sizeRatio A r nn (fans op).1 N := fun N hN => (hn.ratio_pos hN).le
  refine FwdHypPrim.linearInit hk hf hcoh hs
    (upper_fmul (c := c2) (fun N hN => ⟨hρ0 N hN, (hb N hN).2⟩) (fun N _ => sq_nonneg _) hk2)
    (n := fun N => N ^ val A r (fans op).1)
    (fun N _ => rfl) ⟨fun N _ => sq_nonneg _, EQ_nonneg nn X, fun N hN => mul_nonneg (hρ0 N hN) (sq_nonneg _)⟩
    1 (fun N hN => ?_)
  rw [one_mul]
  refine le_of_eq ?_
  rw [EQ_linear_init m nn kf sd W X N (by exact_mod_cast hm N) (count_pos_c hn N hN) (hW2 N) (hX2 N) (horth N)
    (hsd N) (hind N), sizeRatio_mul (A := A) (r := r) nn (fans op).1 hN]
  ring

/-- A causal softmax row, from claims.SOFTMAX_UNIFORM_INIT: if the attended scores differ by at most 2M for every
    draw (spread attention, M fixed along the ray) and the query attends at least a fraction 1/c of the
    T keys, T of order N^keys (`SizeTheta`; T ≤ c (q + 1)), the row's expected mean square is at most e^(4M) |c| / T².
    These two are the claim's hypotheses, not consequences of the rule's x ≤ 1 requirement. -/
theorem fwdHyp_softmax_of_claim {op : OpInfo} (hk : op.kind = "softmax") {kx : Exp} (hkeys : op.keys = some kx)
    {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} (T : ℝ → ℕ) (q : ∀ N, Fin (T N))
    (s : ∀ N, Ω N → Fin (T N) → ℝ) (M c : ℝ) (hM : ∀ N ω j k, j ≤ q N → k ≤ q N → s N ω j - s N ω k ≤ 2 * M)
    (hc : ∀ N, (T N : ℝ) ≤ c * (((q N : ℕ) : ℝ) + 1)) (hT : SizeTheta A r T kx) :
    FwdHypPrim A r op p ctx (qx :: rest) (EQ Ω T fun N ω => Ops.causalSoftmaxRow (q N) (s N ω)) := by
  obtain ⟨c1, c2, hc1, hc2, hb⟩ := hT
  refine FwdHypPrim.softmax hk hkeys (n := fun N => N ^ val A r kx) (fun N _ => rfl)
    (Real.exp (4 * M) * |c| / c1 ^ 2)
    (fun N hN => EQ_softmax_row_le_c T q s M c hM hc c1 hc1 (fun N hN => (hb N hN).1) N hN)

/-- One output row of attention over values v_kc = m + ξ_kc (a common part m and, per feature c, uncorrelated
    mean-zero noise ξ_·c of second moment s²), from claims.ATTEND_MEAN_PLUS_NOISE applied to every feature c, with the
    weights p FIXED (not random: the claim's hypothesis; a softmax of random scores is not covered). The output's
    expected mean square is at most T² ms(p) m² + T ms(p) (m² + s²) over the T keys, T of order N^keys (`SizeTheta`); the
    values' common part is read with the effective count `eff` (`hcommon`: m² N^eff ≤ Km (m² + s²), the value-independence
    assumption). An average read coherent, whose weights may depend on the values: `fwdHyp_attend_coherent_of_claim`.
    The inputs' quantities: ms(p) and the values' second moment m² + s². -/
theorem fwdHyp_attend_of_claim {op : OpInfo} (hk : op.kind = "attend") {kx eff : Exp} (hkeys : op.keys = some kx)
    {p : Option ParamScales} {ctx : Ctx}
    (heff : effectiveCount kx (averageCoherence op ctx.assumptions ctx.assumptions.valueIndependence) = pure eff)
    (hao : acrossOverlapOf op ctx.assumptions = none) {rest : List (ℝ → ℝ)} (T d : ℝ → ℕ) (hd : ∀ N, 0 < d N) (pw : ∀ N, Fin (T N) → ℝ) (mv sv : ℝ → ℝ)
    (ξ : ∀ N, Fin (T N) → Fin (d N) → Ω N → ℝ)
    (hξ2 : ∀ N k c, MemLp (ξ N k c) 2) (horth : ∀ N c k k', k ≠ k' → ∫ ω, ξ N k c ω * ξ N k' c ω = 0)
    (hξ0 : ∀ N k c, ∫ ω, ξ N k c ω = 0) (hξs : ∀ N k c, ∫ ω, (ξ N k c ω) ^ 2 = sv N ^ 2)
    (hout2 : ∀ N c, MemLp (fun ω => Ops.attend (pw N) fun k => mv N + ξ N k c ω) 2)
    (hT : SizeTheta A r T kx) (Km : ℝ)
    (hcommon : ∀ N : ℝ, 1 ≤ N → mv N ^ 2 * N ^ val A r eff ≤ Km * (mv N ^ 2 + sv N ^ 2)) :
    FwdHypPrim A r op p ctx ((fun N => Ops.meanSquare (T N) (pw N)) :: (fun N => mv N ^ 2 + sv N ^ 2) :: rest)
      (EQ Ω d fun N ω c => Ops.attend (pw N) fun k => mv N + ξ N k c ω) := by
  obtain ⟨c1, cT, hc1, hcT, hb⟩ := hT
  refine FwdHypPrim.attend hk hkeys heff hao (n := fun N => N ^ val A r kx) (qm := fun N => mv N ^ 2) (fun N _ => rfl)
    ⟨fun N _ => Ops.meanSquare_nonneg _ _, fun N _ => sq_nonneg _, fun N _ => by positivity⟩ Km hcommon
    (cT ^ 2 + cT) (fun N hN => ?_)
  have hTpos : (0 : ℝ) < T N := lt_of_lt_of_le
    (mul_pos hc1 (Real.rpow_pos_of_pos (by linarith) _)) (hb N hN).1
  have hdpos : (0 : ℝ) < d N := by exact_mod_cast hd N
  rw [EQ_eq_sum d _ N (hout2 N)]
  set P2 : ℝ := ∑ k, pw N k ^ 2
  have hP2 : 0 ≤ P2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hms : Ops.meanSquare (T N) (pw N) = P2 / T N := Ops.meanSquare_eq _ _
  have hcs : (∑ k, pw N k) ^ 2 ≤ (T N : ℝ) * P2 := by
    have h2 := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun _ : Fin (T N) => (1 : ℝ)) (pw N)
    simpa [P2] using h2
  have hm := sq_nonneg (mv N)
  have hs := sq_nonneg (sv N)
  have hc : ∀ c, ∫ ω, (Ops.attend (pw N) fun k => mv N + ξ N k c ω) ^ 2
      ≤ (T N : ℝ) ^ 2 * (P2 / T N) * mv N ^ 2 + T N * (P2 / T N) * (mv N ^ 2 + sv N ^ 2) := by
    intro c
    rw [attend_mean_plus_noise_identity_holds (T N) (pw N) (mv N) (sv N) (fun k => ξ N k c) (fun k => hξ2 N k c)
      (horth N c) (fun k => hξ0 N k c) (fun k => hξs N k c)]
    have e1 : (∑ k, pw N k) ^ 2 * mv N ^ 2 ≤ (T N : ℝ) ^ 2 * (P2 / T N) * mv N ^ 2 := by
      rw [show (T N : ℝ) ^ 2 * (P2 / T N) = T N * P2 by field_simp]
      exact mul_le_mul_of_nonneg_right hcs hm
    have e2 : P2 * sv N ^ 2 ≤ (T N : ℝ) * (P2 / T N) * (mv N ^ 2 + sv N ^ 2) := by
      rw [show (T N : ℝ) * (P2 / T N) = P2 by field_simp]
      nlinarith [mul_nonneg hP2 hm]
    linarith
  rw [hms]
  have hB : (∑ c, ∫ ω, (Ops.attend (pw N) fun k => mv N + ξ N k c ω) ^ 2) / d N
      ≤ (T N : ℝ) ^ 2 * (P2 / T N) * mv N ^ 2 + T N * (P2 / T N) * (mv N ^ 2 + sv N ^ 2) := by
    calc (∑ c, ∫ ω, (Ops.attend (pw N) fun k => mv N + ξ N k c ω) ^ 2) / d N
        ≤ (∑ _c : Fin (d N), ((T N : ℝ) ^ 2 * (P2 / T N) * mv N ^ 2 + T N * (P2 / T N) * (mv N ^ 2 + sv N ^ 2)))
          / d N := div_le_div_of_nonneg_right (Finset.sum_le_sum fun c _ => hc c) hdpos.le
      _ = _ := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        field_simp
  refine hB.trans ?_
  have hP : (0 : ℝ) < N ^ val A r kx := Real.rpow_pos_of_pos (by linarith) _
  have hq : 0 ≤ P2 / T N := div_nonneg hP2 hTpos.le
  set Q := P2 / (T N : ℝ)
  set n := N ^ val A r kx
  have hTn : (T N : ℝ) ≤ cT * n := (hb N hN).2
  have hT0 : (0 : ℝ) ≤ T N := hTpos.le
  have a1 : 0 ≤ n ^ 2 * Q * mv N ^ 2 := by positivity
  have a2 : 0 ≤ n * Q * (mv N ^ 2 + sv N ^ 2) := by positivity
  have b1 : (T N : ℝ) ^ 2 * Q * mv N ^ 2 ≤ (cT * n) ^ 2 * Q * mv N ^ 2 :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hT0 hTn 2) hq) (sq_nonneg _)
  have b2 : (T N : ℝ) * Q * (mv N ^ 2 + sv N ^ 2) ≤ cT * n * Q * (mv N ^ 2 + sv N ^ 2) :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hTn hq) (by positivity)
  have e : (cT * n) ^ 2 * Q * mv N ^ 2 + cT * n * Q * (mv N ^ 2 + sv N ^ 2)
      = cT ^ 2 * (n ^ 2 * Q * mv N ^ 2) + cT * (n * Q * (mv N ^ 2 + sv N ^ 2)) := by ring
  nlinarith [mul_nonneg hcT.le a1, mul_nonneg (sq_nonneg cT) a2, mul_nonneg hcT.le a2]

/-- One output row of attention read coherent (the rule model's `averageCoherence` aligned, K_eff = 1: the values'
    common part is their whole second moment, `hcommon`; `hcoh`), the weights depending on the values, from
    claims.ATTEND_COHERENT_BOUND (its lemmas `Bundles.attend_ms_le`, `ms_prob_ge`, imported without the claim bundle,
    whose witnesses would put this module among Rules.Forward's importers) and SOFTMAX_UNIFORM_INIT
    (`softmax_row_ms_le`): for every draw ms(z) ≤ T² ms(P) avgMs(V), and the causal softmax row P of scores within 2M
    on the q + 1 keys it attends (`hM`) with T ≤ c (q + 1) (`hc`) has T² ms(P) ≤ e^(4M) |c|; as a probability row
    T² ms(P) ≥ 1. So E ms(z) ≤ K n² E ms(P) E avgMs(V), T of order N^keys (`SizeTheta`), for ANY joint law of scores
    and values. Both `hM` and `hc` are hypotheses that can fail at a Gaussian init: its scores are unbounded (`hM`
    fails without QK-norm or softcapping) and `hc` leaves out the first ~T/c rows of a causal mask. The inputs'
    quantities: E ms(P) and E avgMs(V). -/
theorem fwdHyp_attend_coherent_of_claim {op : OpInfo} (hk : op.kind = "attend") {kx : Exp} (hkeys : op.keys = some kx)
    {p : Option ParamScales} {ctx : Ctx}
    (hcoh : averageCoherence op ctx.assumptions ctx.assumptions.valueIndependence = "aligned")
    (hao : acrossOverlapOf op ctx.assumptions = none) {rest : List (ℝ → ℝ)} (T d : ℝ → ℕ) (hd : ∀ N, 0 < d N)
    (q : ∀ N, Fin (T N))
    (s : ∀ N, Ω N → Fin (T N) → ℝ) (V : ∀ N, Ω N → Fin (T N) → Fin (d N) → ℝ) (M c : ℝ)
    (hM : ∀ N ω j k, j ≤ q N → k ≤ q N → s N ω j - s N ω k ≤ 2 * M)
    (hc : ∀ N, (T N : ℝ) ≤ c * (((q N : ℕ) : ℝ) + 1)) (hT : SizeTheta A r T kx)
    (hP : MsInt Ω T fun N ω => Ops.causalSoftmaxRow (q N) (s N ω))
    (hV : ∀ N, Integrable fun ω => Bundles.avgMs (V N ω)) :
    FwdHypPrim A r op p ctx
      ((EQ Ω T fun N ω => Ops.causalSoftmaxRow (q N) (s N ω)) :: (fun N => ∫ ω, Bundles.avgMs (V N ω)) :: rest)
      (EQ Ω d fun N ω j => Ops.attend (Ops.causalSoftmaxRow (q N) (s N ω)) fun k => V N ω k j) := by
  obtain ⟨c1, cT, hc1, hcT, hb⟩ := hT
  have heff : effectiveCount kx (averageCoherence op ctx.assumptions ctx.assumptions.valueIndependence)
      = pure (kx.smul 0) := by
    rw [hcoh]
    simp [effectiveCount, Claim.value, EQUICORRELATED_SUM]
  have hqs : Nonneg fun N => ∫ ω, Bundles.avgMs (V N ω) :=
    fun N _ => integral_nonneg fun ω => Bundles.avgMs_nonneg _
  refine FwdHypPrim.attend hk hkeys heff hao (n := fun N => N ^ val A r kx)
    (qm := fun N => ∫ ω, Bundles.avgMs (V N ω))
    (fun N _ => rfl) ⟨EQ_nonneg T _, hqs, hqs⟩ 1 (fun N _ => by simp) (Real.exp (4 * M) * |c| * cT ^ 2)
    (fun N hN => ?_)
  have hn : (0 : ℝ) < N ^ val A r kx := Real.rpow_pos_of_pos (by linarith) _
  have hTpos : (0 : ℝ) < T N := lt_of_lt_of_le (mul_pos hc1 hn) (hb N hN).1
  have hTn : (T N : ℝ) ≤ cT * N ^ val A r kx := (hb N hN).2
  have hT0 : 0 < T N := by exact_mod_cast hTpos
  have hB : 0 ≤ Real.exp (4 * M) * |c| := by positivity
  set qs := ∫ ω, Bundles.avgMs (V N ω)
  set qw := EQ Ω T (fun N ω => Ops.causalSoftmaxRow (q N) (s N ω)) N
  have h0s : 0 ≤ qs := hqs N hN
  -- pathwise: ms(z) ≤ T² ms(P) avgMs(V) ≤ e^(4M) |c| avgMs(V)
  have hz : EQ Ω d (fun N ω j => Ops.attend (Ops.causalSoftmaxRow (q N) (s N ω)) fun k => V N ω k j) N
      ≤ Real.exp (4 * M) * |c| * qs := by
    rw [← integral_const_mul]
    refine E_le (fun ω => Ops.meanSquare_nonneg _ _) ((hV N).const_mul _) fun ω => ?_
    have h1 := Bundles.attend_ms_le hT0 (hd N) (Ops.causalSoftmaxRow (q N) (s N ω)) (V N ω)
    have h2 := softmax_row_ms_le (q N) (s N ω) M c (hM N ω) (hc N)
    calc _ ≤ (T N : ℝ) ^ 2 * Ops.meanSquare (T N) (Ops.causalSoftmaxRow (q N) (s N ω)) * Bundles.avgMs (V N ω) := h1
      _ ≤ Real.exp (4 * M) * |c| * Bundles.avgMs (V N ω) :=
          mul_le_mul_of_nonneg_right (by linarith) (Bundles.avgMs_nonneg _)
  -- a probability row: E ms(P) ≥ 1 / T²
  have hw : 1 / (T N : ℝ) ^ 2 ≤ qw := by
    have hlow : ∀ ω, 1 / (T N : ℝ) ^ 2 ≤ Ops.meanSquare (T N) (Ops.causalSoftmaxRow (q N) (s N ω)) := fun ω =>
      Bundles.ms_prob_ge hT0 _ (Ops.causalSoftmaxRow_sum _ _)
    have := integral_mono (integrable_const (1 / (T N : ℝ) ^ 2)) (hP N) hlow
    simpa [qw, EQ] using this
  have hnw : 1 ≤ cT ^ 2 * ((N ^ val A r kx) ^ 2 * qw) := by
    have hsq : (T N : ℝ) ^ 2 ≤ cT ^ 2 * (N ^ val A r kx) ^ 2 := by
      rw [← mul_pow]
      exact pow_le_pow_left₀ hTpos.le hTn 2
    have hq0 : 0 ≤ qw := EQ_nonneg T _ N hN
    calc (1 : ℝ) = (T N : ℝ) ^ 2 * (1 / (T N : ℝ) ^ 2) := by field_simp
      _ ≤ cT ^ 2 * (N ^ val A r kx) ^ 2 * qw :=
          mul_le_mul hsq hw (by positivity) (by positivity)
      _ = cT ^ 2 * ((N ^ val A r kx) ^ 2 * qw) := by ring
  have hq0 : 0 ≤ qw := EQ_nonneg T _ N hN
  have hextra : 0 ≤ N ^ val A r kx * qw * qs := by positivity
  calc _ ≤ Real.exp (4 * M) * |c| * qs := hz
    _ ≤ Real.exp (4 * M) * |c| * (cT ^ 2 * ((N ^ val A r kx) ^ 2 * qw) * qs) :=
        mul_le_mul_of_nonneg_left (le_mul_of_one_le_left h0s hnw) hB
    _ ≤ Real.exp (4 * M) * |c| * cT ^ 2 * ((N ^ val A r kx) ^ 2 * qw * qs + N ^ val A r kx * qw * qs) := by
        nlinarith [mul_nonneg (mul_nonneg hB (sq_nonneg cT)) hextra]

/-- A concatenation of two parts of sizes m, n of orders N^sa and N^sb (`op.inputSizes = [sa, sb]`, `SizeTheta`),
    from claims.CONCAT_FORWARD: (m + n) ms(cat) = m ms a + n ms b, and N^total is at most a constant times m + n
    (the total is a part's size). -/
theorem fwdHyp_concat_of_claim {op : OpInfo} (hk : op.kind = "concat") {p : Option ParamScales} {ctx : Ctx}
    {sa sb tot : Exp} (hsz : op.inputSizes = [sa, sb]) (htot : dominantInputSize op = pure tot) (m n : ℝ → ℕ)
    (hm : SizeTheta A r m sa) (hn : SizeTheta A r n sb)
    (X : ∀ N, Ω N → Fin (m N) → ℝ) (Y : ∀ N, Ω N → Fin (n N) → ℝ) (hX : MsInt Ω m X) (hY : MsInt Ω n Y) :
    FwdHypPrim A r op p ctx [EQ Ω m X, EQ Ω n Y]
      (EQ Ω (fun N => m N + n N) fun N ω => Ops.concat2 (X N ω) (Y N ω)) := by
  obtain ⟨a1, a2, ha1, ha2, ha⟩ := hm
  obtain ⟨b1, b2, hb1, hb2, hb⟩ := hn
  have hns : List.Forall₂ (fun (nf : ℝ → ℝ) sz => ∀ N : ℝ, 1 ≤ N → nf N = N ^ val A r sz)
      [fun N => N ^ val A r sa, fun N => N ^ val A r sb] op.inputSizes := by
    rw [hsz]
    exact List.Forall₂.cons (fun _ _ => rfl) (List.Forall₂.cons (fun _ _ => rfl) List.Forall₂.nil)
  refine FwdHypPrim.concat hk htot [fun N => N ^ val A r sa, fun N => N ^ val A r sb] hns
    (by simp only [List.mem_cons, List.mem_nil_iff, or_false]; rintro q (rfl | rfl) <;> exact EQ_nonneg _ _)
    (max a2 b2 / min a1 b1) (fun N hN => ?_)
  have hmem := dominantInputSize_mem htot
  rw [hsz] at hmem
  have hN0 : (0 : ℝ) < N := by linarith
  have hPa : 0 < N ^ val A r sa := Real.rpow_pos_of_pos hN0 _
  have hPb : 0 < N ^ val A r sb := Real.rpow_pos_of_pos hN0 _
  have hm0 : (0 : ℝ) ≤ m N := Nat.cast_nonneg _
  have hn0 : (0 : ℝ) ≤ n N := Nat.cast_nonneg _
  obtain ⟨ma1, ma2⟩ := ha N hN
  obtain ⟨mb1, mb2⟩ := hb N hN
  have hmin : 0 < min a1 b1 := lt_min ha1 hb1
  have htotle : min a1 b1 * N ^ val A r tot ≤ (m N : ℝ) + n N := by
    simp only [List.mem_cons, List.mem_nil_iff, or_false] at hmem
    rcases hmem with rfl | rfl
    · have := mul_le_mul_of_nonneg_right (min_le_left a1 b1) hPa.le
      linarith
    · have := mul_le_mul_of_nonneg_right (min_le_right a1 b1) hPb.le
      linarith
  -- the claim, integrated
  have hid : ((m N : ℝ) + n N) * EQ Ω (fun N => m N + n N) (fun N ω => Ops.concat2 (X N ω) (Y N ω)) N
      = m N * EQ Ω m X N + n N * EQ Ω n Y N := by
    unfold EQ
    rw [← integral_const_mul, ← integral_const_mul, ← integral_const_mul,
      ← integral_add ((hX N).const_mul _) ((hY N).const_mul _)]
    refine integral_congr_ae (ae_of_all _ fun ω => ?_)
    have := concat_forward_identity_holds.1 (m N) (n N) (X N ω) (Y N ω)
    push_cast at this ⊢
    exact this
  have hq0 := EQ_nonneg (Ω := Ω) (fun N => m N + n N) (fun N ω => Ops.concat2 (X N ω) (Y N ω)) N hN
  have hq1 := EQ_nonneg (Ω := Ω) m X N hN
  have hq2 := EQ_nonneg (Ω := Ω) n Y N hN
  simp only [List.zip_cons_cons, List.zip_nil_right, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    add_zero]
  set Q := EQ Ω (fun N => m N + n N) (fun N ω => Ops.concat2 (X N ω) (Y N ω)) N
  have hUa : (m N : ℝ) ≤ max a2 b2 * N ^ val A r sa :=
    ma2.trans (mul_le_mul_of_nonneg_right (le_max_left _ _) hPa.le)
  have hUb : (n N : ℝ) ≤ max a2 b2 * N ^ val A r sb :=
    mb2.trans (mul_le_mul_of_nonneg_right (le_max_right _ _) hPb.le)
  have hU : (m N : ℝ) * EQ Ω m X N + n N * EQ Ω n Y N
      ≤ max a2 b2 * (N ^ val A r sa * EQ Ω m X N + N ^ val A r sb * EQ Ω n Y N) := by
    have e1 := mul_le_mul_of_nonneg_right hUa hq1
    have e2 := mul_le_mul_of_nonneg_right hUb hq2
    nlinarith
  rw [div_mul_eq_mul_div, le_div_iff₀ hmin]
  calc Q * N ^ val A r tot * min a1 b1 = Q * (min a1 b1 * N ^ val A r tot) := by ring
    _ ≤ Q * ((m N : ℝ) + n N) := mul_le_mul_of_nonneg_left htotle hq0
    _ = (m N : ℝ) * EQ Ω m X N + n N * EQ Ω n Y N := by rw [mul_comm]; exact hid
    _ ≤ _ := hU

end TensorEngine.Rules
