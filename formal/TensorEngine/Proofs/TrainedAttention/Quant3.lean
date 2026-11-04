/- The trained block along a ray, as random realisations: for every width N a probability space Ω N, a realisation
   `net N ω` of the block and its training state, and an event E N (on which `Cond` holds). The quantities downstream of
   the attention output (W_o, res, ln_f, unembed) read the attention output's forward scale, which is an EXPECTATION
   (the base point's value-independence claim makes it seq^-1/2; its pointwise worst case is O(1)), so their changes are
   the realisation's truncated expectations E[1_E ms(change)], bounded by integrating the pointwise bounds on E. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Analysis.InnerProductSpace.Basic
import TensorEngine.Proofs.TrainedAttention.Quant
import TensorEngine.Proofs.TrainedAttention.Quant2Basic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Finset MeasureTheory

namespace TensorEngine.Rules.TrainedAttn

open Exp TensorEngine.Rules Ops

section Random

variable (A : Finset String) (r : String → ℝ) (p : Par) (V H D T : ℝ → ℕ)
variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]
variable (net : ∀ N, Ω N → Inst (V N) (H N) (D N) (T N)) (E : ∀ N, Set (Ω N))

/-- The truncated expectation E[1_E f] along the ray. -/
noncomputable def tE (f : ∀ N, Ω N → ℝ) : ℝ → ℝ := fun N => ∫ ω, (E N).indicator (f N) ω

/-- The attention output's forward quantity: E[1_E ms(attn)]. -/
noncomputable def Zf : ℝ → ℝ := tE E fun N ω => meanSquare (H N * D N) (net N ω).Z

/-- attn = merge: `q8` with the forward quantity `Zf`. -/
noncomputable def q9 (β KS M0 M1 : ℝ) : ChangeQ :=
  q8 β T (q5 A r p V H D) (q7 M0 M1 T (q6 β KS p.κ D (q3 A r p V H D) (q4 A r p V H D))) (Zf V H D T net E)

/-- W_o: forward k² ρ s² N^w Zf (the model's linear forward), changes the realisation's truncated expectations. -/
noncomputable def q10 (β KS M0 M1 : ℝ) : ChangeQ :=
  (fun N => p.ko N ^ 2 * rho (PS H D) (NW A r) N * p.sO N ^ 2 * (NW A r N * (q9 A r p V H D T net E β KS M0 M1).1 N),
   tE E fun N ω => meanSquare (H N * D N) ((net N ω).dO 0),
   tE E fun N ω => meanSquare (H N * D N) ((net N ω).dO 1),
   tE E fun N ω => meanSquare (H N * D N) ((net N ω).dO 2),
   tE E fun N ω => meanSquare (H N * D N) ((net N ω).dO 3))

/-- res: forward 2 (embed + W_o), changes the realisation's truncated expectations. -/
noncomputable def q11 (β KS M0 M1 : ℝ) : ChangeQ :=
  (fun N => 2 * ((q1 p V H D).1 N + (q10 A r p V H D T net E β KS M0 M1).1 N),
   tE E fun N ω => meanSquare (H N * D N) ((net N ω).dres 0),
   tE E fun N ω => meanSquare (H N * D N) ((net N ω).dres 1),
   tE E fun N ω => meanSquare (H N * D N) ((net N ω).dres 2),
   tE E fun N ω => meanSquare (H N * D N) ((net N ω).dres 3))

/-- ln_f: forward γf², changes the realisation's truncated expectations. -/
noncomputable def q12 : ChangeQ :=
  (fun N => p.γf N ^ 2,
   tE E fun N ω => meanSquare (H N * D N) ((net N ω).dy 0),
   tE E fun N ω => meanSquare (H N * D N) ((net N ω).dy 1),
   tE E fun N ω => meanSquare (H N * D N) ((net N ω).dy 2),
   tE E fun N ω => meanSquare (H N * D N) ((net N ω).dy 3))

/-- The spectral gain count of the unembedding (d_model → V) and its forward factor max(1, K_U n / N^w) (the readout's
    forward is the base point's CLT claim, not its operator norm). -/
noncomputable def PU : ℝ → ℝ := fun N => 64 * ((nd H D N : ℝ) + (nd H D N : ℝ) ^ 2 / (V N : ℝ))
noncomputable def rhoU (KU : ℝ) : ℝ → ℝ := fun N => max 1 (KU * (nd H D N : ℝ) / NW A r N)

/-- unembed: forward ku² ρU sU² N^w γf², changes the realisation's truncated expectations. -/
noncomputable def q13 (KU : ℝ) : ChangeQ :=
  (fun N => p.ku N ^ 2 * rhoU A r H D KU N * p.sU N ^ 2 * (NW A r N * p.γf N ^ 2),
   tE E fun N ω => meanSquare (V N) ((net N ω).dlg 0),
   tE E fun N ω => meanSquare (V N) ((net N ω).dlg 1),
   tE E fun N ω => meanSquare (V N) ((net N ω).dlg 2),
   tE E fun N ω => meanSquare (V N) ((net N ω).dlg 3))

/-- All the block's quantities, indexed by the graph's tensors (tokens, embed, ln, W_q, W_k, W_v, scores, probs, attn,
    merge, W_o, res, ln_f, unembed). -/
noncomputable def qAll (β KS KU M0 M1 : ℝ) : Nat → ChangeQ
  | 0 => q0 V
  | 1 => q1 p V H D
  | 2 => q2 p V H D
  | 3 => q3 A r p V H D
  | 4 => q4 A r p V H D
  | 5 => q5 A r p V H D
  | 6 => q6 β KS p.κ D (q3 A r p V H D) (q4 A r p V H D)
  | 7 => q7 M0 M1 T (q6 β KS p.κ D (q3 A r p V H D) (q4 A r p V H D))
  | 8 => q9 A r p V H D T net E β KS M0 M1
  | 9 => q9 A r p V H D T net E β KS M0 M1
  | 10 => q10 A r p V H D T net E β KS M0 M1
  | 11 => q11 A r p V H D T net E β KS M0 M1
  | 12 => q12 p V H D T net E
  | _ => q13 A r p V H D T net E KU

end Random

end TensorEngine.Rules.TrainedAttn
