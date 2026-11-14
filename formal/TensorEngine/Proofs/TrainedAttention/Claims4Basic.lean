/- The part of `Proofs/TrainedAttention/Claims4.lean` with the lemmas that use neither the proven claims nor the rule
   model. -/
import TensorEngine.Proofs.TrainedAttention.Integ
import TensorEngine.Proofs.TrainedAttention.Quant3

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Finset MeasureTheory

namespace TensorEngine.Rules.TrainedAttn

open Exp TensorEngine.Rules Ops

variable {A : Finset String} {r : String → ℝ} {p : Par} {V H D T : ℝ → ℕ} {ed hk : Exp}
variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- The attention output's base-point bound as `AttendOverlapClaims` reads it: the values' common part q_v / T plus
    the score-value covariance term q_v q_s N^(2e) (q_s the scores' quantity, e = width^-1/2 the overlap exponent of
    distinct tokens; the rule model's fixed vocabulary reads e = 1, `zBound_le_one`). -/
noncomputable def zBound (A : Finset String) (r : String → ℝ) (p : Par) (V H D T : ℝ → ℕ) (β KS N : ℝ) : ℝ :=
  (q5 A r p V H D).1 N / T N + (q5 A r p V H D).1 N * (q6 β KS p.κ D (q3 A r p V H D) (q4 A r p V H D)).1 N
    * N ^ (2 * val A r (Attn.width (-1/2)))

/-- The common part alone is below `zBound` (the covariance term is nonnegative). -/
theorem common_le_zBound {β KS : ℝ} (hKS : 0 ≤ KS) (h3 : Nonneg (q3 A r p V H D).1)
    (h4 : Nonneg (q4 A r p V H D).1) (h5 : Nonneg (q5 A r p V H D).1) (N : ℝ) (hN : 1 ≤ N) :
    (q5 A r p V H D).1 N / T N ≤ zBound A r p V H D T β KS N := by
  have h3' := h3 N hN
  have h4' := h4 N hN
  have h5' := h5 N hN
  have hN0 : 0 ≤ N ^ (2 * val A r (Attn.width (-1/2))) := Real.rpow_nonneg (by linarith) _
  have hc : 0 ≤ (q5 A r p V H D).1 N * (KS * p.κ N ^ 2 * D N * ((q3 A r p V H D).1 N * (q4 A r p V H D).1 N))
      * N ^ (2 * val A r (Attn.width (-1/2))) := by positivity
  show _ ≤ (q5 A r p V H D).1 N / T N + (q5 A r p V H D).1 N
    * (KS * p.κ N ^ 2 * D N * ((q3 A r p V H D).1 N * (q4 A r p V H D).1 N))
    * N ^ (2 * val A r (Attn.width (-1/2)))
  linarith

/-- `zBound` is below its bound at overlap exponent 1 (the rule model's `Attn.assumptions`): N^(2 width^-1/2) ≤ 1. -/
theorem zBound_le_one {β KS N : ℝ} (hr : ∀ a, 0 ≤ r a)
    (h56 : 0 ≤ (q5 A r p V H D).1 N * (q6 β KS p.κ D (q3 A r p V H D) (q4 A r p V H D)).1 N) (hN : 1 ≤ N) :
    zBound A r p V H D T β KS N ≤ (q5 A r p V H D).1 N / T N
      + (q5 A r p V H D).1 N * (q6 β KS p.κ D (q3 A r p V H D) (q4 A r p V H D)).1 N * N ^ (2 * val A r one) := by
  have hv : val A r (Attn.width (-1/2)) ≤ 0 := Finset.sum_nonpos fun x _ => by
    rw [Attn.width, get_cons]
    by_cases h : "width" = x <;> simp [h, get_nil] <;> linarith [hr x]
  have hNe : N ^ (2 * val A r (Attn.width (-1/2))) ≤ 1 := Real.rpow_le_one_of_one_le_of_nonpos hN (by linarith)
  have h := mul_le_mul_of_nonneg_left hNe h56
  rw [mul_one] at h
  rw [val_one, mul_zero, Real.rpow_zero, mul_one]
  unfold zBound
  linarith

/-- The random realisation's hypotheses: the event (measurable) on which every realisation satisfies `Cond` and the
    per-head conditions; the base point's three forward claims (scores: the CLT bound E[1_E ms S] ≤ K_S κ² D q_q q_k;
    attention output: E[1_E ms attn] ≤ K_Z `zBound`, the common part and the score-value covariance; logits: the CLT
    bound E[1_E ms logits] ≤ K_U ku² sU² d_model γf²); the truncations of the downstream mean squares integrable. -/
structure RandHyps (A : Finset String) (r : String → ℝ) (p : Par) (V H D T : ℝ → ℕ)
    (net : ∀ N, Ω N → Inst (V N) (H N) (D N) (T N)) (E : ∀ N, Set (Ω N)) (β KS KZ KU : ℝ) : Prop where
  meas : ∀ N, MeasurableSet (E N)
  cond : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, Cond p N (net N ω)
  head : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, HeadSup β (q3 A r p V H D) (q4 A r p V H D) (q5 A r p V H D) N (net N ω)
  fS : ∀ N : ℝ, 1 ≤ N → tE E (fun N ω => msHT (net N ω).S) N
    ≤ KS * p.κ N ^ 2 * D N * ((q3 A r p V H D).1 N * (q4 A r p V H D).1 N)
  fZ : ∀ N : ℝ, 1 ≤ N → Zf V H D T net E N ≤ KZ * zBound A r p V H D T β KS N
  fU : ∀ N : ℝ, 1 ≤ N → tE E (fun N ω => meanSquare (V N) (net N ω).lg) N
    ≤ KU * p.ku N ^ 2 * p.sU N ^ 2 * (nd H D N : ℝ) * p.γf N ^ 2
  iZ : ∀ N, Integrable ((E N).indicator fun ω => meanSquare (H N * D N) (net N ω).Z)
  iO : ∀ N c, Integrable ((E N).indicator fun ω => meanSquare (H N * D N) ((net N ω).dO c))
  iR : ∀ N c, Integrable ((E N).indicator fun ω => meanSquare (H N * D N) ((net N ω).dres c))
  iY : ∀ N c, Integrable ((E N).indicator fun ω => meanSquare (H N * D N) ((net N ω).dy c))
  hβ : 0 ≤ β
  hKS : 0 < KS
  hKZ : 0 ≤ KZ
  hKU : 0 ≤ KU

section Down

variable {net : ∀ N, Ω N → Inst (V N) (H N) (D N) (T N)} {E : ∀ N, Set (Ω N)} {β KS KZ KU : ℝ}

theorem Zf_nonneg : Nonneg (Zf V H D T net E) := fun N _ => tE_nonneg _ _ fun _ => meanSquare_nonneg _ _

theorem tE_nonneg' (f : ∀ N, Ω N → ℝ) (hf : ∀ N ω, 0 ≤ f N ω) : Nonneg (tE E f) :=
  fun N _ => tE_nonneg _ _ (hf N)

end Down

end TensorEngine.Rules.TrainedAttn
