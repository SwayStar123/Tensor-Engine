/- alpha = 1/2 with the SIGN SYMMETRY of the blocks' second init matrices in place of HORTH and HDEPTH: under the
   layers' gains the symmetry gives both (`PNHalfS.toHalf`, HDEPTH with κ = 1 by `E_ms_Sw`), hence the engine's
   exponents (`prenorm_trained_half_sym`) and its Gaussian natural form. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedDeep.Gauss
import TensorEngine.Proofs.TrainedDeep.Sym

set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 1000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n m d3 : ℝ → ℕ} {A : Finset String} {r : String → ℝ}

/-- The alpha = 1/2 hypotheses with the sign symmetry: the matrices' measurability, the event's, and for every block
    the sign symmetry of its second init matrix (`BSym`). HORTH and HDEPTH are consequences. -/
structure PNHalfS (M : PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) (E : ∀ N, Set (Ω N)) : Prop where
  meas : PNMeas M
  hEm : ∀ N, MeasurableSet (E N)
  sym : ∀ N, ∀ l < Lb N, BSym M E N l

/-- HORTH, derived. -/
theorem horth_gen {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} (Hs : PNHalfS M Lb E) (N : ℝ) {l : ℕ}
    (hl : l < Lb N) : ∫ ω, (E N).indicator (fun ω => crossN (M.xs N ω l) (M.b N ω l)) ω = 0 := by
  obtain ⟨τ, hτ⟩ := Hs.sym N l hl
  exact horth_of_sym hτ

/-- **HDEPTH and HORTH derived**: under the layers' gains on E, the sign symmetry gives `PNHalf` with κ = 1 (the
    init-map parts are exactly orthogonal over depth, `E_ms_Sw`). -/
theorem PNHalfS.toHalf {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    {uS : ℝ} {gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ} (Hs : PNHalfS M Lb E)
    (hX : ∃ Cx, ∀ N ω, ms (d0 N) (M.X0 N ω) ≤ Cx) (heps : 0 < M.eps)
    (G : Gs M Lb E uS gE sE tE gA sA tA gB sB tB gO sO tO) : PNHalf M Lb E := by
  refine ⟨⟨Hs.meas, fun N l hl => horth_gen Hs N hl, ⟨1, zero_le_one, fun N _ j hj => ?_⟩⟩, Hs.hEm⟩
  obtain ⟨Bs, hBs0, hBs⟩ := ss_bdd hX heps G N
  obtain ⟨_, _, _⟩ := G.nA N
  have hgB := (G.nB N).1
  have hGc0 : 0 ≤ 3 * (gA N + tA N) * (4 / M.eps) := by positivity
  have hbw : ∀ ω ∈ E N, ∀ l < Lb N, ms (n N) (M.dbW N ω l) ≤ gB N * (3 * (gA N + tA N) * (4 / M.eps) * Bs) :=
    fun ω hω l hl => (M.dbW_le heps (G.gb N ω hω l hl) hgB).trans
      (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (hBs ω hω l hl.le) hGc0) hgB)
  rw [one_mul]
  exact le_of_eq (E_ms_Sw Hs.meas Hs.hEm heps N (fun l hl => Hs.sym N l hl) (by positivity) hbw j hj).2

/-- **alpha = 1/2: the engine's exponents bound the trained pre-norm stack under the sign symmetry** (no HDEPTH, no
    HORTH): for every network of the shape whose base hypotheses `PNBase` hold with the engine's alpha = 1/2 scales and
    whose histories are invariant under the sign flip of each block's second init matrix (`PNHalfS`), every tensor's and
    channel change's truncated expected mean square is at most a constant times N^(2 e) for the exponent e the kernel
    computes (`PreNorm.valsHalf`). -/
theorem prenorm_trained_half_sym (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    (H : PNBase M Lb E A r muHalf (PreNorm.depth (-1/2))) (Hs : PNHalfS M Lb E) :
    ∀ i (hi : i < PreNorm.valsHalf.length), ChangeR A r (M.q E Lb i) PreNorm.valsHalf[i] := by
  obtain ⟨gE, sE, tE, gA, sA, tA, gB, sB, tB, gO, sO, tO, G⟩ := gs_of_base hr H
  exact prenorm_trained_half hr H (Hs.toHalf H.hX H.heps G)

/-- **alpha = 1/2, Gaussian init, sign-symmetric history** (natural form). -/
theorem prenorm_trained_half_sym_natural (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ}
    (H0 : PNBase0 M Lb A r muHalf (PreNorm.depth (-1/2)))
    {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ} {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ}
    {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ} {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ}
    (hg : PNIsGauss M Lb Ze Za Zb Zo)
    (hme : ∀ N i j, Measurable (Ze N i j)) (hma : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Za l N i j))
    (hmb : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Zb l N i j)) (hmo : ∀ N i j, Measurable (Zo N i j))
    (hinde : ∀ N, iIndepFun (fun q : Fin (n N) × Fin (d0 N) => Ze N q.1 q.2))
    (hlawe : ∀ N i j, HasLaw (Ze N i j) (gaussianReal 0 1))
    (hinda : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (m N) × Fin (n N) => Za l N q.1 q.2))
    (hlawa : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Za l N i j) (gaussianReal 0 1))
    (hindb : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (n N) × Fin (m N) => Zb l N q.1 q.2))
    (hlawb : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Zb l N i j) (gaussianReal 0 1))
    (hindo : ∀ N, iIndepFun (fun q : Fin (d3 N) × Fin (n N) => Zo N q.1 q.2))
    (hlawo : ∀ N i j, HasLaw (Zo N i j) (gaussianReal 0 1))
    (hmeas : PNMeas M) (hsym : ∀ N, ∀ l < Lb N, BSym M (PNEvent Lb Ze Za Zb Zo) N l) :
    (∀ i (hi : i < PreNorm.valsHalf.length),
      ChangeR A r (M.q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.valsHalf[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  ⟨prenorm_trained_half_sym hr ⟨H0, pnHop_of_gauss hg⟩ ⟨hmeas, measurableSet_pnEvent hme hma hmb hmo, hsym⟩,
    measure_pnEvent_compl hinde hlawe hinda hlawa hindb hlawb hindo hlawo⟩

end TensorEngine.Rules.TrainedDeep
