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

/-- The random realisation's hypotheses: the event (measurable) on which every realisation satisfies `Cond` and the
    per-head conditions; the base point's three forward claims (scores: the CLT bound E[1_E ms S] ≤ K_S κ² D q_q q_k;
    attention output: value independence E[1_E ms attn] ≤ K_Z q_v / T; logits: the CLT bound
    E[1_E ms logits] ≤ K_U ku² sU² d_model γf²); the truncations of the downstream mean squares integrable. -/
structure RandHyps (A : Finset String) (r : String → ℝ) (p : Par) (V H D T : ℝ → ℕ)
    (net : ∀ N, Ω N → Inst (V N) (H N) (D N) (T N)) (E : ∀ N, Set (Ω N)) (β KS KZ KU : ℝ) : Prop where
  meas : ∀ N, MeasurableSet (E N)
  cond : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, Cond p N (net N ω)
  head : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, HeadSup β (q3 A r p V H D) (q4 A r p V H D) (q5 A r p V H D) N (net N ω)
  fS : ∀ N : ℝ, 1 ≤ N → tE E (fun N ω => msHT (net N ω).S) N
    ≤ KS * p.κ N ^ 2 * D N * ((q3 A r p V H D).1 N * (q4 A r p V H D).1 N)
  fZ : ∀ N : ℝ, 1 ≤ N → Zf V H D T net E N ≤ KZ * (q5 A r p V H D).1 N / T N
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
