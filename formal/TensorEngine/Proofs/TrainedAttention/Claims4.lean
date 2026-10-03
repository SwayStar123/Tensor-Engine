/- The downstream ops' per-op claims (W_o, res, ln_f, unembed) for `qAll`, from the realisation: pointwise bounds on E
   (the chain through the prefix and the attention part) integrated against the event (`tE_le*`). -/
import TensorEngine.Proofs.TrainedAttention.Claims3

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Finset MeasureTheory

namespace TensorEngine.Rules.TrainedAttn

open Exp Claims TensorEngine.Rules Ops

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

/-- The pointwise facts downstream of the attention output, on E. -/
theorem down_pointwise (S : Scales A r p V H D T ed hk) (R : RandHyps A r p V H D T net E β KS KZ KU) (M0 M1 : ℝ)
    (hM0 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ hd s, |(net N ω).S hd s| ≤ M0)
    (hM1 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ c hd s, |(net N ω).dS c hd s| ≤ M1) (N : ℝ) (hN : 1 ≤ N)
    (ω : Ω N) (hω : ω ∈ E N) :
    meanSquare (H N * D N) (net N ω).Z ≤ Real.exp (2 * M0) * (q5 A r p V H D).1 N ∧
    (∀ c, meanSquare (H N * D N) ((net N ω).dZ c) ≤ chq (q9 A r p V H D T net E β KS M0 M1) c N) ∧
    meanSquare (H N * D N) (net N ω).o ≤ p.ko N ^ 2 * rho (PS H D) (NW A r) N * p.sO N ^ 2 *
      (NW A r N * meanSquare (H N * D N) (net N ω).Z) ∧
    meanSquare (H N * D N) ((net N ω).dO 0) ≤ 3 * ((nd H D N : ℝ) ^ 2 * (p.ko N ^ 2 * rho (PS H D) (NW A r) N *
      p.aO N ^ 2 * meanSquare (H N * D N) (net N ω).Z) + (nd H D N : ℝ) ^ 2 * (p.ko N ^ 2 * rho (PS H D) (NW A r) N
      * (p.aO N ^ 2 + p.gO N ^ 2) * chq (q9 A r p V H D T net E β KS M0 M1) 0 N)) ∧
    meanSquare (H N * D N) ((net N ω).dO 1) ≤ 3 * (p.ko N ^ 2 * rho (PS H D) (NW A r) N * p.sO N ^ 2 * PS H D N *
      chq (q9 A r p V H D T net E β KS M0 M1) 1 N + (nd H D N : ℝ) ^ 2 * (p.ko N ^ 2 * rho (PS H D) (NW A r) N *
      (p.aO N ^ 2 + p.gO N ^ 2) * chq (q9 A r p V H D T net E β KS M0 M1) 1 N) + p.ko N ^ 2 *
      rho (PS H D) (NW A r) N * p.sO N ^ 2 * PS H D N * chq (q9 A r p V H D T net E β KS M0 M1) 0 N) ∧
    meanSquare (H N * D N) ((net N ω).dO 2) ≤ 3 * (p.ko N ^ 2 * rho (PS H D) (NW A r) N * p.sO N ^ 2 * PS H D N *
      chq (q9 A r p V H D T net E β KS M0 M1) 2 N + (nd H D N : ℝ) ^ 2 * (p.ko N ^ 2 * rho (PS H D) (NW A r) N *
      (p.aO N ^ 2 + p.gO N ^ 2) * chq (q9 A r p V H D T net E β KS M0 M1) 2 N)) := by
  have hC := R.cond N hN ω hω
  have hNW := NW_pos (A := A) (r := r) N hN
  obtain ⟨-, -, -, -, hZ, hdZ⟩ := attn_chain A r p V H D T N β KS M0 M1 (Zf V H D T net E) hNW (net N ω) hC
    (R.head N hN ω hω) R.hβ (hM0 N hN ω hω) (hM1 N hN ω hω)
  obtain ⟨hV, hH, hD⟩ := hC.pos
  have hn : 0 < H N * D N := Nat.mul_pos hH hD
  have hko : (net N ω).ko = p.ko N := hC.mult.2.2.2.2.1
  have hPS : PS H D N = 64 * (((H N * D N : ℕ) : ℝ) + ((H N * D N : ℕ) : ℝ) ^ 2 / ((H N * D N : ℕ) : ℝ)) := rfl
  obtain ⟨h1, h2, h3, h4⟩ := linQ_dominates hn hn (net N ω).ko (p.sO N) (p.aO N) (p.gO N) (net N ω).Wo (net N ω).Go
    (net N ω).dWo hC.opO hC.eO.1 hC.eO.2 (net N ω).Z (net N ω).dZ (rho (PS H D) (NW A r) N) (PS H D N) (NW A r N)
    (meanSquare (H N * D N) (net N ω).Z) (fun c => chq (q9 A r p V H D T net E β KS M0 M1) c N) le_rfl hdZ hPS
    (one_le_rho _ _ _) (P_le_rho _ _ N hNW)
  rw [hko] at h1 h2 h3 h4
  refine ⟨hZ, hdZ, ?_, ?_, ?_, ?_⟩
  · simp only [Inst.o, hko]; exact h1
  · simp only [Inst.dO, hko]; exact h2
  · simp only [Inst.dO, hko]; exact h3
  · simp only [Inst.dO, hko]; exact h4

end Down

end TensorEngine.Rules.TrainedAttn
