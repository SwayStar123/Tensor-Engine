/- The rule model's attention read coherent (`averageCoherence` aligned: the average's operands meet at init,
   `Assumptions.coherent_averages`), its forward hypotheses discharged from claims.ATTEND_COHERENT_BOUND for weights
   that may depend on the values (Link3's semantics: expected mean squares of random tensors on Ω N along the ray). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import TensorEngine.Proofs.RuleBundles

open MeasureTheory

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- One output row of attention read coherent (`hcoh`: the model's K_eff for the keys is 1), from
    claims.ATTEND_COHERENT_BOUND for ANY joint law of scores and values: for every draw ms(z) ≤ T² ms(P) avgMs(V), the
    causal softmax row P of scores within 2M on the q + 1 keys it attends (T ≤ c (q + 1)) has T² ms(P) ≤ e^(4M) |c|
    (`softmax_row_ms_le`), and as a probability row T² ms(P) ≥ 1; so E ms(z) ≤ K n² E ms(P) E avgMs(V), T of order
    N^keys (`SizeTheta`). The values' common part is their whole second moment (`hcommon` with K_eff = 1). The
    inputs' quantities: E ms(P) and E avgMs(V). -/
theorem fwdHyp_attend_coherent_of_claim {op : OpInfo} (hk : op.kind = "attend") {kx : Exp} (hkeys : op.keys = some kx)
    {p : Option ParamScales} {ctx : Ctx}
    (hcoh : averageCoherence op ctx.assumptions ctx.assumptions.valueIndependence = "aligned")
    {rest : List (ℝ → ℝ)} (T d : ℝ → ℕ) (hd : ∀ N, 0 < d N) (q : ∀ N, Fin (T N))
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
  refine FwdHypPrim.attend hk hkeys heff (n := fun N => N ^ val A r kx) (qm := fun N => ∫ ω, Bundles.avgMs (V N ω))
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
    have h1 := attend_coherent_bound_identity_holds.1 (T N) (d N) hT0 (hd N)
      (Ops.causalSoftmaxRow (q N) (s N ω)) (V N ω)
    have h2 := softmax_row_ms_le (q N) (s N ω) M c (hM N ω) (hc N)
    calc _ ≤ (T N : ℝ) ^ 2 * Ops.meanSquare (T N) (Ops.causalSoftmaxRow (q N) (s N ω)) * Bundles.avgMs (V N ω) := h1
      _ ≤ Real.exp (4 * M) * |c| * Bundles.avgMs (V N ω) :=
          mul_le_mul_of_nonneg_right (by linarith) (Bundles.avgMs_nonneg _)
  -- a probability row: E ms(P) ≥ 1 / T²
  have hw : 1 / (T N : ℝ) ^ 2 ≤ qw := by
    have hlow : ∀ ω, 1 / (T N : ℝ) ^ 2 ≤ Ops.meanSquare (T N) (Ops.causalSoftmaxRow (q N) (s N ω)) := fun ω =>
      (attend_coherent_bound_identity_holds.2.1 (T N) hT0 _
        (fun k => (softmax_uniform_init_identity_holds.2.1 (T N) (q N) (s N ω) k).1)
        (Ops.causalSoftmaxRow_sum _ _)).1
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

end TensorEngine.Rules
