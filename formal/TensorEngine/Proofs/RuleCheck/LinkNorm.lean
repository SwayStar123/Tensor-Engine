/- The RMS norm's change (`DeltaHyp.normRms`) for a real norm with a uniform gain g and a step Δg of the gain in the
   shared channel, from the norm's Lipschitz bound (NormLip.lean) and claims.RMS_NORM_OUTPUT (the saturated reading).
   The model reads the norm input's forward scale as exact; here that is: the input's mean square is at least xlow
   for every draw and its expectation at most Cx xlow (it concentrates within a constant factor), with xlow having the
   input's scale from below. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleCheck.NormLip

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- The gain's step in channel c (a scalar: the step in the shared channel, 0 in the others). -/
def gstep (dg : ℝ → ℝ) : Fin 3 → ℝ → ℝ
  | 0 => dg
  | _ => fun _ => 0

/-- The norm's relative change in channel c (the input moves by dx_c, the gain stays). -/
noncomputable def normRel (n : ℝ → ℕ) (eps gv : ℝ → ℝ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (DX : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ) (c : Fin 3) : ∀ N, Ω N → Fin (n N) → ℝ :=
  fun N ω i => Ops.rmsnormGain (eps N) (fun _ => gv N) (fun j => X N ω j + DX c N ω j) i
    - Ops.rmsnormGain (eps N) (fun _ => gv N) (X N ω) i

/-- The norm's change in channel c (the input moves by dx_c, the gain by its step in the shared channel). -/
noncomputable def normChg (n : ℝ → ℕ) (eps gv dg : ℝ → ℝ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (DX : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ) (c : Fin 3) : ∀ N, Ω N → Fin (n N) → ℝ :=
  fun N ω i => Ops.rmsnormGain (eps N) (fun _ => gv N + gstep dg c N) (fun j => X N ω j + DX c N ω j) i
    - Ops.rmsnormGain (eps N) (fun _ => gv N) (X N ω) i

theorem ms_rmsnorm_le_one (n : ℕ) (eps : ℝ) (heps : 0 ≤ eps) (x : Fin n → ℝ) :
    Ops.meanSquare n (Ops.rmsnorm eps x) ≤ 1 := by
  have h := (rms_norm_output_identity_holds n eps 1 x heps).2
  have hgn : Ops.rmsnormGain eps (fun _ => (1 : ℝ)) x = Ops.rmsnorm eps x := by funext i; simp [Ops.rmsnormGain]
  rw [hgn] at h; simpa using h

theorem ms_mul_const (n : ℕ) (x : Fin n → ℝ) (c : ℝ) :
    Ops.meanSquare n (fun i => x i * c) = c ^ 2 * Ops.meanSquare n x := by
  simp only [Ops.meanSquare_eq, mul_pow, ← Finset.sum_mul]; ring

/-- The three readings of the RMS norm's change (relative, saturated, the change itself with the gain's step), the
    content of `deltaHyp_normRms_of_lip`. -/
theorem normChange_bounds (n : ℝ → ℕ) (eps gv dg xlow : ℝ → ℝ) (heps : ∀ N, 0 ≤ eps N) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (DX : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ) (hDX : ∀ c, MsInt Ω n (DX c))
    (hrel : ∀ c, MsInt Ω n (normRel n eps gv X DX c)) (hxlow : ∀ N ω, xlow N ≤ Ops.meanSquare (n N) (X N ω))
    (hxpos : ∀ N : ℝ, 1 ≤ N → 0 < xlow N) (Cx : ℝ) (hconc : ∀ N : ℝ, 1 ≤ N → EQ Ω n X N ≤ Cx * xlow N) :
    (∀ c (N : ℝ), 1 ≤ N → 2 * EQ Ω n (normRel n eps gv X DX c) N * EQ Ω n X N
      ≤ 8 * |Cx| * (gv N ^ 2 * EQ Ω n (DX c) N)) ∧
    (∀ c (N : ℝ), 1 ≤ N → 2 * EQ Ω n (normRel n eps gv X DX c) N ≤ 8 * gv N ^ 2) ∧
    (∀ c (N : ℝ), 1 ≤ N → EQ Ω n (normChg n eps gv dg X DX c) N
      ≤ 2 * EQ Ω n (normRel n eps gv X DX c) N + muQ (fun N => 2 * dg N ^ 2) c N) := by
  refine ⟨fun c N hN => ?_, fun c N hN => ?_, fun c N hN => ?_⟩
  · -- relative reading: ms(rel) ≤ 4 g² ms(d) / ms(x) ≤ 4 g² ms d / xlow, and E ms x ≤ Cx xlow
    have hxp := hxpos N hN
    have hpt : ∀ ω, Ops.meanSquare (n N) (normRel n eps gv X DX c N ω)
        ≤ 4 * gv N ^ 2 / xlow N * Ops.meanSquare (n N) (DX c N ω) := by
      intro ω
      have hvpos : 0 < Ops.meanSquare (n N) (X N ω) + eps N := by linarith [hxlow N ω, heps N]
      have hL := rmsnorm_change_le (n N) (eps N) (heps N) (fun j => X N ω j + DX c N ω j) (X N ω) hvpos
      have e : normRel n eps gv X DX c N ω = fun i => (Ops.rmsnorm (eps N) (fun j => X N ω j + DX c N ω j) i
          - Ops.rmsnorm (eps N) (X N ω) i) * gv N := by
        funext i; simp only [normRel, Ops.rmsnormGain]; ring
      have ed : (fun i => (X N ω i + DX c N ω i) - X N ω i) = DX c N ω := by funext i; ring
      rw [e, ms_mul_const]
      simp only [ed] at hL
      have hd0 := Ops.meanSquare_nonneg (n N) (DX c N ω)
      calc gv N ^ 2 * Ops.meanSquare (n N) (fun i => Ops.rmsnorm (eps N) (fun j => X N ω j + DX c N ω j) i
            - Ops.rmsnorm (eps N) (X N ω) i)
          ≤ gv N ^ 2 * (4 * Ops.meanSquare (n N) (DX c N ω) / (Ops.meanSquare (n N) (X N ω) + eps N)) :=
            mul_le_mul_of_nonneg_left hL (sq_nonneg _)
        _ ≤ gv N ^ 2 * (4 * Ops.meanSquare (n N) (DX c N ω) / xlow N) := by
            apply mul_le_mul_of_nonneg_left _ (sq_nonneg _)
            exact div_le_div_of_nonneg_left (by positivity) hxp (by linarith [hxlow N ω, heps N])
        _ = 4 * gv N ^ 2 / xlow N * Ops.meanSquare (n N) (DX c N ω) := by ring
    have hE := EQ_le_one (normRel n eps gv X DX c) (DX c) (hDX c) (4 * gv N ^ 2 / xlow N) N hpt
    have hX0 := EQ_nonneg n X N hN
    have hD0 := EQ_nonneg n (DX c) N hN
    have hR0 := EQ_nonneg n (normRel n eps gv X DX c) N hN
    have hconcN := hconc N hN
    calc 2 * EQ Ω n (normRel n eps gv X DX c) N * EQ Ω n X N
        ≤ 2 * (4 * gv N ^ 2 / xlow N * EQ Ω n (DX c) N) * (Cx * xlow N) := by
          apply mul_le_mul (by linarith) hconcN hX0 (by positivity)
      _ = 8 * Cx * (gv N ^ 2 * EQ Ω n (DX c) N) := by field_simp; ring
      _ ≤ 8 * |Cx| * (gv N ^ 2 * EQ Ω n (DX c) N) := by
          apply mul_le_mul_of_nonneg_right _ (by positivity)
          linarith [le_abs_self Cx]
  · -- saturated reading: ms(rel) ≤ 2 (g² + g²)
    have hpt : ∀ ω, Ops.meanSquare (n N) (normRel n eps gv X DX c N ω) ≤ 4 * gv N ^ 2 := by
      intro ω
      have h1 := ms_rmsnorm_le_one (n N) (eps N) (heps N) (fun j => X N ω j + DX c N ω j)
      have h2 := ms_rmsnorm_le_one (n N) (eps N) (heps N) (X N ω)
      have hsub : ∀ a b : Fin (n N) → ℝ, Ops.meanSquare (n N) (fun i => a i - b i)
          ≤ 2 * (Ops.meanSquare (n N) a + Ops.meanSquare (n N) b) := by
        intro a b
        have := add_bound_identity_holds.2.2 (n N) a (fun i => -b i)
        have en : Ops.meanSquare (n N) (fun i => -b i) = Ops.meanSquare (n N) b := by simp [Ops.meanSquare_eq]
        simpa [Ops.biasAdd, sub_eq_add_neg, en] using this
      have e : normRel n eps gv X DX c N ω = fun i => (Ops.rmsnorm (eps N) (fun j => X N ω j + DX c N ω j) i
          - Ops.rmsnorm (eps N) (X N ω) i) * gv N := by
        funext i; simp only [normRel, Ops.rmsnormGain]; ring
      rw [e, ms_mul_const]
      have := hsub (Ops.rmsnorm (eps N) (fun j => X N ω j + DX c N ω j)) (Ops.rmsnorm (eps N) (X N ω))
      nlinarith [sq_nonneg (gv N)]
    have := EQ_le_const (normRel n eps gv X DX c) (4 * gv N ^ 2) N hpt
    linarith
  · -- the change: ms(rel + N(x + d) Δg) ≤ 2 ms(rel) + 2 Δg²
    have hpt : ∀ ω, Ops.meanSquare (n N) (normChg n eps gv dg X DX c N ω)
        ≤ 2 * (Ops.meanSquare (n N) (normRel n eps gv X DX c N ω) + muQ (fun N => dg N ^ 2) c N) := by
      intro ω
      have e : normChg n eps gv dg X DX c N ω = fun i => Ops.biasAdd (normRel n eps gv X DX c N ω i)
          (Ops.rmsnorm (eps N) (fun j => X N ω j + DX c N ω j) i * gstep dg c N) := by
        funext i; simp only [normChg, normRel, Ops.rmsnormGain, Ops.biasAdd]; ring
      rw [e]
      have h := add_bound_identity_holds.2.2 (n N) (normRel n eps gv X DX c N ω)
        (fun i => Ops.rmsnorm (eps N) (fun j => X N ω j + DX c N ω j) i * gstep dg c N)
      have h1 := ms_rmsnorm_le_one (n N) (eps N) (heps N) (fun j => X N ω j + DX c N ω j)
      have h2 : Ops.meanSquare (n N) (fun i => Ops.rmsnorm (eps N) (fun j => X N ω j + DX c N ω j) i * gstep dg c N)
          ≤ muQ (fun N => dg N ^ 2) c N := by
        rw [ms_mul_const]
        match c with
        | 0 => simp only [gstep, muQ]; nlinarith [sq_nonneg (dg N)]
        | 1 => simp [gstep, muQ]
        | 2 => simp [gstep, muQ]
      linarith
    have hint : Integrable (fun ω => 2 * (Ops.meanSquare (n N) (normRel n eps gv X DX c N ω)
        + muQ (fun N => dg N ^ 2) c N)) := ((hrel c N).add (integrable_const _)).const_mul 2
    have := E_le (fun _ => Ops.meanSquare_nonneg _ _) hint hpt
    rw [integral_const_mul, integral_add (hrel c N) (integrable_const _)] at this
    have hmuQ : muQ (fun N => 2 * dg N ^ 2) c N = 2 * muQ (fun N => dg N ^ 2) c N := by
      match c with
      | 0 => rfl
      | 1 => simp [muQ]
      | 2 => simp [muQ]
    rw [hmuQ]
    unfold EQ
    simp only [integral_const, smul_eq_mul, probReal_univ, one_mul] at this
    linarith


/-- **The RMS norm's change from its Lipschitz bound**: `DeltaHyp.normRms` for a real norm (uniform gain gv ~ σ,
    gain step dg ~ μ in the shared channel, ε ≥ 0), given that its input's mean square is at least xlow > 0 for every
    draw and at most Cx xlow in expectation (`hxlow`, `hconc`), its expectation attaining the input's exact scale xe
    (`hx`), and the integrability of the mean squares involved. -/
theorem deltaHyp_normRms_of_lip {op : OpInfo} (hk : op.kind = "norm") (hl : op.normKind ≠ "l2") {σ μ xe : Exp}
    {gr : Option Exp} {ctx : Ctx} (hxe : ctx.exact = some xe) {rest : List ChangeQ} (n : ℝ → ℕ)
    (eps gv dg xlow : ℝ → ℝ) (heps : ∀ N, 0 ≤ eps N) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (DX : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ) (hDX : ∀ c, MsInt Ω n (DX c)) (hrel : ∀ c, MsInt Ω n (normRel n eps gv X DX c))
    (hx : Lower A r (EQ Ω n X) xe) (hxlow : ∀ N ω, xlow N ≤ Ops.meanSquare (n N) (X N ω))
    (hxpos : ∀ N : ℝ, 1 ≤ N → 0 < xlow N) (Cx : ℝ) (hconc : ∀ N : ℝ, 1 ≤ N → EQ Ω n X N ≤ Cx * xlow N)
    (hg : Upper A r (fun N => gv N ^ 2) σ) (hmu : Upper A r (fun N => dg N ^ 2) μ) :
    DeltaHyp A r op (some ⟨some σ, some μ, gr⟩) ctx (CQ Ω n X DX :: rest)
      (CQ Ω n (fun N ω => Ops.rmsnormGain (eps N) (fun _ => gv N) (X N ω)) (normChg n eps gv dg X DX)) := by
  obtain ⟨hb1, hb2, hb3⟩ := normChange_bounds n eps gv dg xlow heps X DX hDX hrel hxlow hxpos Cx hconc
  refine DeltaHyp.normRms (qg := fun N => gv N ^ 2) (qmu := fun N => 2 * dg N ^ 2)
    (qrel := fun c N => 2 * EQ Ω n (normRel n eps gv X DX c) N) hk hl hxe hx hg
    (by obtain ⟨C, hC⟩ := hmu; exact ⟨2 * C, fun N hN => by have := hC N hN; show 2 * dg N ^ 2 ≤ _; nlinarith⟩)
    ⟨fun N _ => sq_nonneg _, fun N _ => by positivity, fun c => ⟨fun N hN => by
      have := EQ_nonneg n (normRel n eps gv X DX c) N hN; linarith, CQ_nonneg n X DX c⟩⟩
    (8 * |Cx|) 8 (fun c N hN => by simpa [chq_CQ, CQ_fst] using hb1 c N hN) (fun c N hN => hb2 c N hN)
    (fun c N hN => by simpa [chq_CQ, CQ_fst] using hb3 c N hN)

end TensorEngine.Rules
