/- alpha = 1/2 with the SIGN SYMMETRY of the blocks' second init matrices in place of HORTH and HDEPTH: both follow
   (`pnHalf_of_sym`: HORTH from `horth_of_sym`, HDEPTH with kappa = 1 from the exact orthogonality `E_ms_Sw` of the
   blocks' prop changes), so `stream_half` gives the stream controls and `prenorm_trained_half_sym` the engine's
   exponents, with its Gaussian natural form. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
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

/-- Block l's prop change through the init matrix of its second layer is at most gB Gc times the stream change it reads,
    Gc = 2 (3 (gA + tA) (4/eps)) the gain of the relu's propagated change. -/
theorem dbW_le {M : PNNet Ω d0 n m d3} (heps : 0 < M.eps) {N : ℝ} {ω : Ω N} {l : ℕ} {gA sA tA gB sB tB : ℝ}
    (hg : M.BlockGains N ω l gA sA tA gB sB tB) :
    ms (n N) (M.dbW N ω l) ≤ gB * (2 * (3 * (gA + tA) * (4 / M.eps))) * ms (n N) (M.ss N ω l) := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, ⟨h2, h3⟩, -⟩ := M.blk_at heps hg
  have hs := ms_add2 (m N) (M.dh N ω l 2) (M.dh N ω l 3)
  have hdh : ms (m N) (propSum (M.dh N ω l)) ≤ 2 * (3 * (gA + tA) * (4 / M.eps)) * ms (n N) (M.ss N ω l) := by
    show ms (m N) (fun i => M.dh N ω l 2 i + M.dh N ω l 3 i) ≤ _
    linarith
  calc ms (n N) (M.dbW N ω l) ≤ gB * ms (m N) (propSum (M.dh N ω l)) := hg.2.g0 _
    _ ≤ gB * (2 * (3 * (gA + tA) * (4 / M.eps)) * ms (n N) (M.ss N ω l)) := mul_le_mul_of_nonneg_left hdh hg.2.n0
    _ = _ := by ring

/-- On the event the stream's change is bounded pointwise at every width (the discrete Gronwall bound `ss_bound`). -/
theorem ss_pt {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {uS : ℝ}
    {gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ} (hX : ∃ Cx, ∀ N ω, ms (d0 N) (M.X0 N ω) ≤ Cx) (heps : 0 < M.eps)
    (G : Gs M Lb E uS gE sE tE gA sA tA gB sB tB gO sO tO) (N : ℝ) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ ω ∈ E N, ∀ l ≤ Lb N, ms (n N) (M.ss N ω l) ≤ B := by
  obtain ⟨Cx0, hCx0⟩ := hX
  set Cx := max Cx0 0
  have hCx : ∀ N ω, ms (d0 N) (M.X0 N ω) ≤ Cx := fun N ω => (hCx0 N ω).trans (le_max_left _ _)
  set L := Lb N
  set U0 := blkU0 (gA N) (sA N) (tA N) (gB N) (sB N) (tB N)
  set U1 := blkU1 (gA N) (sA N) (tA N) (gB N) (sB N) (tB N)
  set GG := blkG M.eps (gA N) (sA N) (tA N) (gB N) (sB N) (tB N)
  have nU0 : 0 ≤ U0 := by
    simp only [U0]; unfold blkU0; obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity
  have nU1 : 0 ≤ U1 := by
    simp only [U1]; unfold blkU1; obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity
  have nG : 0 ≤ GG := by simp only [GG]; unfold blkG; obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity
  set A0 := 4 * (9 * (sE N * Cx)) + 4 * (M.kres N ^ 2 * ((L : ℝ) ^ 2 * (U0 + U1)))
  have hA0 : 0 ≤ A0 := by have := (G.nE N).2.1; have := le_max_right Cx0 0; positivity
  have hbase : (1 : ℝ) ≤ 1 + 4 * M.kres N ^ 2 * L * GG := by
    have : 0 ≤ 4 * M.kres N ^ 2 * (L : ℝ) * GG := by positivity
    linarith
  refine ⟨A0 * (1 + 4 * M.kres N ^ 2 * L * GG) ^ L, mul_nonneg hA0 (pow_nonneg (by linarith) _), ?_⟩
  intro ω hω l hl
  have h := M.ss_bound heps (fun l hl => G.gb N ω hω l hl) nU0 nU1 nG hl
  have h0 := M.ss0_bound (G.ge N ω hω) (hCx N ω)
  have hA : 4 * ms (n N) (M.ss N ω 0) + 4 * (M.kres N ^ 2 * ((L : ℝ) ^ 2 * (U0 + U1))) ≤ A0 := by
    simp only [A0]; linarith
  calc _ ≤ _ := h
    _ ≤ _ := mul_le_mul hA (pow_le_pow_right₀ hbase hl) (pow_nonneg (by linarith) _) hA0

/-- **HORTH and HDEPTH (kappa = 1) derived from the sign symmetry**: the blocks' prop changes are orthogonal on the
    event (`E_ms_Sw`, `db_two`), with the pointwise bound `ss_pt` for integrability. -/
theorem pnHalf_of_sym {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {uS : ℝ}
    {gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ} (Hs : PNHalfS M Lb E)
    (hX : ∃ Cx, ∀ N ω, ms (d0 N) (M.X0 N ω) ≤ Cx) (heps : 0 < M.eps)
    (G : Gs M Lb E uS gE sE tE gA sA tA gB sB tB gO sO tO) : PNHalf M Lb E where
  meas := Hs.meas
  horth := fun N l hl => horth_gen Hs N hl
  hdepth := ⟨1, zero_le_one, fun N _ j hj => by
    obtain ⟨B, hB0, hB⟩ := ss_pt hX heps G N
    have nc : 0 ≤ gB N * (2 * (3 * (gA N + tA N) * (4 / M.eps))) := by
      have := heps; obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity
    obtain ⟨-, hsw⟩ := E_ms_Sw Hs.meas Hs.hEm heps N (fun l hl => Hs.sym N l hl) (mul_nonneg nc hB0)
      (fun ω hω l hl => (dbW_le heps (G.gb N ω hω l hl)).trans
        (mul_le_mul_of_nonneg_left (hB ω hω l hl.le) nc)) j hj
    simp only [M.db_two]
    rw [hsw, one_mul]⟩
  hEm := Hs.hEm

/-- **alpha = 1/2: the engine's exponents bound the trained pre-norm stack under the sign symmetry** (no HDEPTH, no
    HORTH): for every network of the shape whose base hypotheses `PNBase` hold with the engine's alpha = 1/2 scales and
    whose histories are invariant under the sign flip of each block's second init matrix (`PNHalfS`), every tensor's and
    channel change's truncated expected mean square is at most a constant times N^(2 e) for the exponent e the kernel
    computes (`PreNorm.valsHalf`). -/
theorem prenorm_trained_half_sym (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    (H : PNBase M Lb E A r muHalf (PreNorm.depth (-1/2))) (Hs : PNHalfS M Lb E) :
    ∀ i (hi : i < PreNorm.valsHalf.length), ChangeR A r (M.q E Lb i) PreNorm.valsHalf[i] := by
  obtain ⟨gE, sE, tE, gA, sA, tA, gB, sB, tB, gO, sO, tO, G⟩ := gs_of_base hr H
  have hvm : val A r muHalf = -1/2 * val A r (PreNorm.depth 1) + -1 * val A r (PreNorm.width 1) := by
    unfold muHalf
    have := val_pair (A := A) (r := r) "depth" "width" (by decide) (-1/2) (-1)
    push_cast at this
    exact this
  have hvd : val A r (PreNorm.depth (-1/2)) = -1/2 * val A r (PreNorm.depth 1) := by
    rw [val_depth]; push_cast; ring
  have hu : 2 * val A r muHalf + 2 * val A r (PreNorm.width 1) = 2 * val A r (PreNorm.depth (-1/2)) := by
    rw [hvm, hvd]; ring
  rw [hu] at G
  have hnd : 0 ≤ val A r (PreNorm.depth 1) := val_nonneg_single hr "depth"
  have huS0 : 2 * val A r (PreNorm.depth (-1/2)) ≤ 0 := by rw [hvd]; linarith
  have hk : UB (fun N => M.kres N ^ 2 * (Lb N : ℝ)) 0 := by
    have a := ub_of_upper H.kres
    have b := ub_size H.hL
    exact (UB.mul a b (fun N _ => sq_nonneg _) (fun N _ => Nat.cast_nonneg _)).mono (by rw [hvd]; linarith)
  have hLU : UB (fun N => (Lb N : ℝ) * (sA N + tA N + sB N + tB N)) 0 := by
    have s1 : UB (fun N => sA N + tA N + sB N + tB N) (2 * val A r (PreNorm.depth (-1/2))) :=
      ((G.uA.2.1.add G.uA.2.2).add G.uB.2.1).add G.uB.2.2
    have := UB.mul (ub_size H.hL) s1 (fun N _ => Nat.cast_nonneg _) (fun N _ => by
      obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity)
    exact this.mono (by rw [hvd]; linarith)
  obtain ⟨S, Xs, hS, hX, hSc, hXc⟩ := stream_half hr H.toCore G huS0 (pnHalf_of_sym Hs H.hX H.heps G) hk hLU
  rw [valsHalf_eq]
  exact core_bounds hr H G rfl huS0 hS hX hSc hXc _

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
