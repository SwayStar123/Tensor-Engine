/- A linear layer's node hypotheses for a TRAINED network: the init part's propagation action on every channel's
   change is bounded by the init matrix's operator norm, whatever the change depends on (`gradient independence`
   dropped). The changes are those of the trained network on the event E on which the init matrices have the
   operator-norm bound, zero off E (the network's trained quantities, multiplied by 1_E: `mlp2Trunc` in `Trunc.lean`).
   The forward value at the base point is as in `LinLayer.Claims` (claims.LINEAR_INIT_FORWARD: the base point's input
   independent of the layer's init rows: true at initialisation, not for a grown bias that was trained through the
   layer's own init weights). Sizes are Θ-bounds (`ThetaSize`), not exact powers. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleCheck.BridgeRule
import TensorEngine.Proofs.RuleCheck.Link4Claims
import TensorEngine.Proofs.RuleCheck.Link7
import TensorEngine.Proofs.TrainedRules.OpNorm
import TensorEngine.Proofs.TrainedRules.Theta

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp Claims TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- The spectral gain n + n^2/m (times 64) of an m x n matrix has the scale of the model's spectral propagation
    gain: any `pg` with pg >= fan_in / 2 and pg >= fan_in - fan_out / 2 (the model's value is the max of the two),
    for sizes n = Θ(N^fi) (upper bound used) and m = Θ(N^fo) (lower bound used). -/
theorem upper_spectral_gain {nn m : ℝ → ℕ} {fi fo pg : Exp} (hr : ∀ a, 0 ≤ r a) (hn : ThetaSize A r nn fi)
    (hmN : ThetaSize A r m fo) (h1 : ∀ x, get (fi.smul (1 / 2)) x ≤ get pg x)
    (h2 : ∀ x, get (fi.sub (fo.smul (1 / 2))) x ≤ get pg x) :
    Upper A r (fun N => 64 * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N)) pg := by
  obtain ⟨cn, hcn, hnu⟩ := hn.upper
  obtain ⟨cm, hcm, hml⟩ := hmN.lower
  have v1 := val_mono A r hr h1
  have v2 := val_mono A r hr h2
  simp only [val_smul, val_sub] at v1 v2
  push_cast at v1 v2
  refine ⟨64 * cn + 64 * (cn ^ 2 / cm), fun N hN => ?_⟩
  have hN0 : (0 : ℝ) < N := by linarith
  set a := val A r fi
  set b := val A r fo
  set p := val A r pg
  have e1 : N ^ a ≤ N ^ (2 * p) := Real.rpow_le_rpow_of_exponent_le hN (by linarith)
  have e2 : N ^ (a + a - b) ≤ N ^ (2 * p) := Real.rpow_le_rpow_of_exponent_le hN (by linarith)
  have hb : (0 : ℝ) < N ^ b := Real.rpow_pos_of_pos hN0 _
  have hnn0 : (0 : ℝ) ≤ nn N := Nat.cast_nonneg _
  have hmpos : 0 < cm * N ^ b := mul_pos hcm hb
  have hsq : (nn N : ℝ) ^ 2 / m N ≤ cn ^ 2 / cm * N ^ (a + a - b) := by
    have h1' : (nn N : ℝ) ^ 2 ≤ (cn * N ^ a) ^ 2 := pow_le_pow_left₀ hnn0 (hnu N hN) 2
    calc (nn N : ℝ) ^ 2 / m N ≤ (cn * N ^ a) ^ 2 / (cm * N ^ b) :=
          div_le_div₀ (by positivity) h1' hmpos (hml N hN)
      _ = cn ^ 2 / cm * N ^ (a + a - b) := by
          rw [Real.rpow_sub hN0, Real.rpow_add hN0]
          field_simp
  have hnle : (nn N : ℝ) ≤ cn * N ^ a := hnu N hN
  show 64 * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N) ≤ _
  have p1 : 0 ≤ 64 * cn := by positivity
  have p2 : 0 ≤ 64 * (cn ^ 2 / cm) := by positivity
  calc 64 * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N)
      ≤ 64 * (cn * N ^ a + cn ^ 2 / cm * N ^ (a + a - b)) := by linarith
    _ = 64 * cn * N ^ a + 64 * (cn ^ 2 / cm) * N ^ (a + a - b) := by ring
    _ ≤ 64 * cn * N ^ (2 * p) + 64 * (cn ^ 2 / cm) * N ^ (2 * p) :=
        add_le_add (mul_le_mul_of_nonneg_left e1 p1) (mul_le_mul_of_nonneg_left e2 p2)
    _ = _ := by ring

/-- The init part's propagation action on a change that vanishes off the event E on which the matrix has the
    operator-norm bound: E ms(k W0 v) <= 64 k^2 sd^2 (n + n^2/m) E ms(v), for ANY dependence of v and W0. -/
theorem EQ_linRV_le_opBound (m nn : ℝ → ℕ) (kf sd : ℝ → ℝ) (W : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℝ)
    (V : ∀ N, Ω N → Fin (nn N) → ℝ) (E : ∀ N, Set (Ω N)) (N : ℝ) (hm : 0 < m N) (hnn : 0 < nn N)
    (hV : MsInt Ω nn V) (hop : ∀ ω ∈ E N, OpBound (m N) (nn N) (64 * sd N ^ 2) (W N ω))
    (hz : ∀ ω, ω ∉ E N → V N ω = 0) :
    EQ Ω m (linRV m nn kf W V) N
      ≤ kf N ^ 2 * sd N ^ 2 * (64 * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N)) * EQ Ω nn V N := by
  have h := EQ_le_one (linRV m nn kf W V) V hV (kf N ^ 2 * (64 * sd N ^ 2) * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N)) N
    (fun ω => by
      by_cases hω : ω ∈ E N
      · exact ms_linear_le_of_opBound hm hnn (kf N) _ (W N ω) (hop ω hω) (V N ω)
      · have h0 := hz ω hω
        have : linRV m nn kf W V N ω = fun i => 0 := by
          funext i; simp [linRV, h0]
        simp only [this, h0, ms_zero]
        exact mul_nonneg (by positivity) (Ops.meanSquare_nonneg _ _))
  calc _ ≤ _ := h
    _ = _ := by ring

/-- The forward claim of the linear layer at the base point (claims.LINEAR_INIT_FORWARD on every output row: rows of
    W0 with orthogonal entries of second moment sd^2, independent of the input x), with the fan-in only Θ(N^fi): the
    exact identity E ms(k W0 x) = k^2 sd^2 n E ms x with the count n(N) is rewritten with the multiplier
    k^2 n(N) / N^fi, which has the scale of k^2 up to the constant of n <= c N^fi. -/
theorem fwdHyp_linearInit_theta {op : OpInfo} (hk : op.kind = "linear") {σ k : Exp} {μ g : Option Exp}
    {ctx : Ctx} (hf : ctx.factor = some k) (hcoh : initCoherent op ctx.assumptions = false) {rest : List (ℝ → ℝ)}
    (m nn : ℝ → ℕ) (hm : ∀ N, 0 < m N) (kf sd : ℝ → ℝ) (W : ∀ N, Fin (m N) → Fin (nn N) → Ω N → ℝ)
    (X : ∀ N, Ω N → Fin (nn N) → ℝ) (hW2 : ∀ N i j, MemLp (W N i j) 2) (hX2 : ∀ N j, MemLp (fun ω => X N ω j) 2)
    (horth : ∀ N i j j', j ≠ j' → ∫ ω, W N i j ω * W N i j' ω = 0)
    (hsd : ∀ N i j, ∫ ω, (W N i j ω) ^ 2 = sd N ^ 2)
    (hind : ∀ N i, IndepFun (fun ω j => W N i j ω) (fun ω j => X N ω j))
    (hn : ThetaSize A r nn (fans op).1)
    (hs : Upper A r (fun N => sd N ^ 2) σ) (hk2 : Upper A r (fun N => kf N ^ 2) k) :
    FwdHypPrim A r op (some ⟨some σ, μ, g⟩) ctx (EQ Ω nn X :: rest)
      (EQ Ω m fun N ω => Ops.linear (kf N) (fun i j => W N i j ω) (X N ω)) := by
  obtain ⟨cn, hcn, hnu⟩ := hn.upper
  obtain ⟨C, hC⟩ := hk2
  have hpow : ∀ N : ℝ, 1 ≤ N → 0 < N ^ val A r (fans op).1 := fun N hN => Real.rpow_pos_of_pos (by linarith) _
  have hkk : Upper A r (fun N => kf N ^ 2 * ((nn N : ℝ) / N ^ val A r (fans op).1)) k := by
    refine ⟨cn * C, fun N hN => ?_⟩
    have h1 : (nn N : ℝ) / N ^ val A r (fans op).1 ≤ cn := by
      rw [div_le_iff₀ (hpow N hN)]; exact hnu N hN
    calc kf N ^ 2 * ((nn N : ℝ) / N ^ val A r (fans op).1) ≤ kf N ^ 2 * cn :=
          mul_le_mul_of_nonneg_left h1 (sq_nonneg _)
      _ = cn * kf N ^ 2 := by ring
      _ ≤ cn * (C * N ^ (2 * val A r k)) := mul_le_mul_of_nonneg_left (hC N hN) hcn.le
      _ = _ := by ring
  refine FwdHypPrim.linearInit hk hf hcoh hs hkk (n := fun N => N ^ val A r (fans op).1) (fun N _ => rfl)
    ⟨fun N _ => sq_nonneg _, EQ_nonneg nn X, fun N hN => ?_⟩ 1 (fun N hN => ?_)
  · exact mul_nonneg (sq_nonneg _) (div_nonneg (Nat.cast_nonneg _) (hpow N hN).le)
  · rw [one_mul]
    refine le_of_eq ?_
    rw [EQ_linear_init m nn kf sd W X N (by exact_mod_cast hm N) (hn.pos hN) (hW2 N) (hX2 N) (horth N) (hsd N)
      (hind N)]
    have := (hpow N hN).ne'
    field_simp

end TensorEngine.Rules.Trained
