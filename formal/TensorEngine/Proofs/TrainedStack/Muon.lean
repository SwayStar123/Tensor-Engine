/- Muon in the trained pre-norm stack: the layers' steps and grown parts are Muon's executed directions
   (`Ops.orthogonalise`, the Newton-Schulz output of ANY matrix, operator norm at most 1.21) instead of Adam's
   bounded-entry directions. The stack theorems of `TrainedDeep` read the optimizer only through the layers' gains on arbitrary
   vectors (`Gains`: ms(k dW x) <= sW ms x, ms(k G x) <= tW ms x): for Adam the gain of a bounded-entry matrix k² B² n²,
   for Muon the operator-norm gain k² (1.21 η)² (fan_in / fan_out). This file derives the gains from a Muon history
   (`gains_of_muon`), and `PNCore` is `PNBase` without its Adam field, so the same proofs apply.

   The engine's exponents for the stack under Muon equal those under Adam (`PreNorm.vals` / `valsHalf`: the engine's rules
   scale the Muon steps so that every layer's update is maximal, `tests/test_claims_trained_stack.py` checks the evaluation). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedDeep.GainsRay
import TensorEngine.Proofs.UpdateActions.NewtonSchulz

set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n m d3 : ℝ → ℕ}

/-! ### the base hypotheses without the optimizer -/

/-- `PNBase` without its Adam field (and without the learning-rate scale): sizes, scales, the bounded input, the readout's
    forward claim and the operator-norm event E. The optimizer enters through `Gs` only. -/
structure PNCore0 (M : PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) (A : Finset String) (r : String → ℝ) (kexp : Exp) : Prop where
  pos : ∀ N, 0 < d0 N ∧ 0 < n N ∧ 0 < m N ∧ 0 < d3 N ∧ 0 < Lb N
  hd0 : SizeTheta A r d0 one
  hn : SizeTheta A r n (PreNorm.width 1)
  hm : SizeTheta A r m (PreNorm.width 1)
  hd3 : SizeTheta A r d3 one
  hL : SizeTheta A r Lb (PreNorm.depth 1)
  blkA : ∀ l, (M.Wa l).kf = (M.Wa 0).kf ∧ (M.Wa l).sd = (M.Wa 0).sd
  blkB : ∀ l, (M.Wb l).kf = (M.Wb 0).kf ∧ (M.Wb l).sd = (M.Wb 0).sd
  kE : Upper A r (fun N => M.We.kf N ^ 2) one
  kA : Upper A r (fun N => (M.Wa 0).kf N ^ 2) one
  kB : Upper A r (fun N => (M.Wb 0).kf N ^ 2) one
  kO : Upper A r (fun N => M.Wo.kf N ^ 2) one
  sE : Upper A r (fun N => M.We.sd N ^ 2) one
  sA : Upper A r (fun N => (M.Wa 0).sd N ^ 2) (PreNorm.width (-1/2))
  sB : Upper A r (fun N => (M.Wb 0).sd N ^ 2) (PreNorm.width (-1/2))
  sO : Upper A r (fun N => M.Wo.sd N ^ 2) (PreNorm.width (-1))
  kres : Upper A r (fun N => M.kres N ^ 2) kexp
  heps : 0 < M.eps
  hX : ∃ Cx, ∀ N ω, ms (d0 N) (M.X0 N ω) ≤ Cx
  hWo2 : ∀ N i j, MemLp (M.Wo.W0 N i j) 2
  horthO : ∀ N i j j', j ≠ j' → ∫ ω, M.Wo.W0 N i j ω * M.Wo.W0 N i j' ω = 0
  hsdO : ∀ N i j, ∫ ω, (M.Wo.W0 N i j ω) ^ 2 = M.Wo.sd N ^ 2
  hindO : ∀ N i, IndepFun (fun ω j => M.Wo.W0 N i j ω) (fun ω j => M.f (Lb N) N ω j)
  hfm : ∀ N j, AEStronglyMeasurable (fun ω => M.f (Lb N) N ω j) volume

/-- With the operator-norm event E. -/
structure PNCore (M : PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) (E : ∀ N, Set (Ω N)) (A : Finset String) (r : String → ℝ)
    (kexp : Exp) : Prop extends PNCore0 M Lb A r kexp where
  hop : PNHop M Lb E

/-- Every `PNBase` is a `PNCore`. -/
theorem PNBase.toCore {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {A : Finset String}
    {r : String → ℝ} {mu kexp : Exp} (H : PNBase M Lb E A r mu kexp) : PNCore M Lb E A r kexp :=
  ⟨⟨H.pos, H.hd0, H.hn, H.hm, H.hd3, H.hL, H.blkA, H.blkB, H.kE, H.kA, H.kB, H.kO, H.sE, H.sA, H.sB, H.sO, H.kres,
    H.heps, H.hX, H.hWo2, H.horthO, H.hsdO, H.hindO, H.hfm⟩, H.hop⟩

/-! ### Muon's step and grown part -/

/-- A layer's step at count t >= 1 is dW = -eta_t `Ops.orthogonalise` of some matrix d_t (ANY matrix: in the optimizer
    the Nesterov combination of the gradient and the momentum) and its grown part the sum of the earlier steps. -/
def MuonStep {m' nn : ℝ → ℕ} (L : LinLayer Ω m' nn) (ks : ℕ) (ε : ℝ) (t : ℕ) (η : ℕ → ℝ → ℝ) : Prop :=
  ∃ d : ∀ N, Ω N → ℕ → Fin (m' N) → Fin (nn N) → ℝ,
    (∀ N ω i j, L.ΔW N ω i j = -(η t N) * Ops.orthogonalise ks ε (d N ω t) i j) ∧
    (∀ N ω i j, L.G N ω i j = -∑ s ∈ Finset.Ico 1 t, η s N * Ops.orthogonalise ks ε (d N ω s) i j)

/-- **Muon's step and grown part have squared operator norm at most (1.21 ηm)² resp. Tg² (1.21 ηm)²**, Tg = max 1 (t − 1),
    for every draw (the executed Newton-Schulz direction has operator norm at most 1.21 for every input matrix). -/
theorem muonStep_opBound {m' nn : ℝ → ℕ} {L : LinLayer Ω m' nn} {ks : ℕ} {ε : ℝ} {t : ℕ} {η : ℕ → ℝ → ℝ}
    (h : MuonStep L ks ε t η) (hε : 0 ≤ ε) (ht : 1 ≤ t) (ηm : ℝ → ℝ)
    (hη : ∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N) (N : ℝ) (ω : Ω N) :
    Actions.OpBound (L.ΔW N ω) ((121 / 100 * ηm N) ^ 2) ∧
    Actions.OpBound (L.G N ω) ((max 1 ((t : ℝ) - 1)) ^ 2 * (121 / 100 * ηm N) ^ 2) := by
  obtain ⟨d, hΔ, hG⟩ := h
  set Tg : ℝ := max 1 ((t : ℝ) - 1) with hTg
  have hη0 : 0 ≤ ((t : ℝ) - 1) := by
    rcases eq_or_lt_of_le ht with h | h
    · rw [← h]; simp
    · have : (1 : ℝ) < t := by exact_mod_cast h
      linarith
  have hO : ∀ s, Actions.OpBound (Ops.orthogonalise ks ε (d N ω s)) ((121 / 100) ^ 2) := fun s =>
    Actions.orthogonalise_opBound ks ε hε _
  have hsq : ∀ s, 1 ≤ s → s ≤ t → (η s N) ^ 2 ≤ ηm N ^ 2 := fun s h1 h2 => by
    calc (η s N) ^ 2 = |η s N| ^ 2 := (sq_abs _).symm
      _ ≤ ηm N ^ 2 := pow_le_pow_left₀ (abs_nonneg _) (hη s h1 h2 N) 2
  refine ⟨?_, ?_⟩
  · have h1 := Actions.opBound_smul (-(η t N)) (hO t)
    have e : L.ΔW N ω = fun i j => -(η t N) * Ops.orthogonalise ks ε (d N ω t) i j :=
      funext fun i => funext fun j => hΔ N ω i j
    rw [e]
    refine h1.mono ?_
    calc (-(η t N)) ^ 2 * (121 / 100) ^ 2 = (η t N) ^ 2 * (121 / 100) ^ 2 := by ring
      _ ≤ ηm N ^ 2 * (121 / 100) ^ 2 := mul_le_mul_of_nonneg_right (hsq t ht le_rfl) (sq_nonneg _)
      _ = (121 / 100 * ηm N) ^ 2 := by ring
  · have hs : ∀ s ∈ Finset.Ico 1 t, Actions.OpBound (fun i j => -(η s N) * Ops.orthogonalise ks ε (d N ω s) i j)
        ((121 / 100 * ηm N) ^ 2) := fun s hs => by
      obtain ⟨h1, h2⟩ := Finset.mem_Ico.1 hs
      refine (Actions.opBound_smul (-(η s N)) (hO s)).mono ?_
      calc (-(η s N)) ^ 2 * (121 / 100) ^ 2 = (η s N) ^ 2 * (121 / 100) ^ 2 := by ring
        _ ≤ ηm N ^ 2 * (121 / 100) ^ 2 := mul_le_mul_of_nonneg_right (hsq s h1 h2.le) (sq_nonneg _)
        _ = (121 / 100 * ηm N) ^ 2 := by ring
    have h1 := Actions.opBound_sum (Finset.Ico 1 t) (fun s i j => -(η s N) * Ops.orthogonalise ks ε (d N ω s) i j)
      (fun _ => (121 / 100 * ηm N) ^ 2) hs
    have e : L.G N ω = fun i j => ∑ s ∈ Finset.Ico 1 t,
        -(η s N) * Ops.orthogonalise ks ε (d N ω s) i j := funext fun i => funext fun j => by
      rw [hG N ω i j, ← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun s _ => by ring
    rw [e]
    refine h1.mono ?_
    rw [Finset.sum_const, nsmul_eq_mul, Nat.card_Ico, Nat.cast_sub ht]
    have hle : ((t : ℝ) - 1) ≤ Tg := le_max_right _ _
    have hc : ((t : ℝ) - 1) ^ 2 ≤ Tg ^ 2 := pow_le_pow_left₀ hη0 hle 2
    calc (((t : ℝ) - ((1 : ℕ) : ℝ)) * (((t : ℝ) - ((1 : ℕ) : ℝ)) * (121 / 100 * ηm N) ^ 2))
        = ((t : ℝ) - 1) ^ 2 * (121 / 100 * ηm N) ^ 2 := by push_cast; ring
      _ ≤ Tg ^ 2 * (121 / 100 * ηm N) ^ 2 := mul_le_mul_of_nonneg_right hc (sq_nonneg _)

/-- A matrix with squared operator norm at most s2 acts on every vector with ms(k W v) <= k² s2 (nn/m) ms v. -/
theorem ms_linear_le_of_actOpBound {m' nn : ℕ} (hm : 0 < m') (hnn : 0 < nn) (k s2 : ℝ) (W : Fin m' → Fin nn → ℝ)
    (hW : Actions.OpBound W s2) (v : Fin nn → ℝ) :
    ms m' (Ops.linear k W v) ≤ k ^ 2 * s2 * ((nn : ℝ) / m') * ms nn v := by
  have hmR : (0 : ℝ) < m' := by exact_mod_cast hm
  have hnR : (0 : ℝ) < nn := by exact_mod_cast hnn
  simp only [ms, Ops.meanSquare_eq]
  have h1 : ∑ i, (Ops.linear k W v i) ^ 2 = k ^ 2 * ∑ i, (∑ j, W i j * v j) ^ 2 := by
    simp only [Ops.linear_apply, mul_pow, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [h1, div_le_iff₀ hmR]
  have h2 := hW v
  have h3 : k ^ 2 * s2 * ((nn : ℝ) / m') * ((∑ j, v j ^ 2) / nn) * m' = k ^ 2 * (s2 * ∑ j, v j ^ 2) := by
    field_simp
  rw [h3]
  exact mul_le_mul_of_nonneg_left h2 (sq_nonneg k)

/-- The gains of one layer from an operator-norm bound of its init matrix (the event) and operator-norm bounds of its
    step and grown part. -/
theorem gains_of_opb {m' nn : ℕ} (hm : 0 < m') (hnn : 0 < nn) (k sd b2s b2t : ℝ) (W0 G ΔW : Fin m' → Fin nn → ℝ)
    (hop : Trained.OpBound m' nn (64 * sd ^ 2) W0) (hΔ : Actions.OpBound ΔW b2s) (hG : Actions.OpBound G b2t)
    (hs : 0 ≤ b2s) (ht : 0 ≤ b2t) :
    Gains k W0 G ΔW (k ^ 2 * (64 * sd ^ 2) * ((nn : ℝ) + (nn : ℝ) ^ 2 / m')) (k ^ 2 * b2s * ((nn : ℝ) / m'))
      (k ^ 2 * b2t * ((nn : ℝ) / m')) :=
  ⟨fun v => Trained.ms_linear_le_of_opBound hm hnn k _ W0 hop v, fun v => ms_linear_le_of_actOpBound hm hnn k _ ΔW hΔ v,
    fun v => ms_linear_le_of_actOpBound hm hnn k _ G hG v, by positivity, by positivity, by positivity⟩


/-! ### the Muon hypothesis and the gains it gives -/

variable {A : Finset String} {r : String → ℝ}

/-- Every layer is trained by Muon for t >= 1 steps (`MuonStep`, one configuration: Newton-Schulz steps `ks`, ε >= 0), with
    learning rates |η_s| <= m of each group (embedding, the blocks' two layers, readout) whose FLAT GAINS (1.21 m)² k² fan_in /
    fan_out have the engine's scales: embedding 1, blocks N^uS (0 at alpha = 1, depth^-1 at alpha = 1/2), readout 1. -/
def PNMuon (M : PNNet Ω d0 n m d3) (A : Finset String) (r : String → ℝ) (uS : ℝ) : Prop :=
  ∃ (ks : ℕ) (ε : ℝ) (t : ℕ) (ηE ηA ηB ηO : ℕ → ℝ → ℝ) (mE mA mB mO : ℝ → ℝ),
    0 ≤ ε ∧ 1 ≤ t ∧
    (∀ s, 1 ≤ s → s ≤ t → ∀ N, |ηE s N| ≤ mE N ∧ |ηA s N| ≤ mA N ∧ |ηB s N| ≤ mB N ∧ |ηO s N| ≤ mO N) ∧
    MuonStep M.We ks ε t ηE ∧ (∀ l, MuonStep (M.Wa l) ks ε t ηA) ∧ (∀ l, MuonStep (M.Wb l) ks ε t ηB) ∧
    MuonStep M.Wo ks ε t ηO ∧
    UB (fun N => M.We.kf N ^ 2 * (121 / 100 * mE N) ^ 2 * ((d0 N : ℝ) / n N)) 0 ∧
    UB (fun N => (M.Wa 0).kf N ^ 2 * (121 / 100 * mA N) ^ 2 * ((n N : ℝ) / m N)) uS ∧
    UB (fun N => (M.Wb 0).kf N ^ 2 * (121 / 100 * mB N) ^ 2 * ((m N : ℝ) / n N)) uS ∧
    UB (fun N => M.Wo.kf N ^ 2 * (121 / 100 * mO N) ^ 2 * ((n N : ℝ) / d3 N)) 0

/-- **The gains of every layer from the base hypotheses and a Muon history**: the init matrices' operator-norm gains are as
    for Adam (`gs_of_base`), the steps' and grown parts' are the Muon flat gains. -/
theorem gs_of_muon (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {kexp : Exp} {uS : ℝ}
    (H : PNCore M Lb E A r kexp) (hM : PNMuon M A r uS) :
    ∃ gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ, Gs M Lb E uS gE sE tE gA sA tA gB sB tB gO sO tO := by
  obtain ⟨ks, ε, t, ηE, ηA, ηB, ηO, mE, mA, mB, mO, hε, ht, hη, aE, aA, aB, aO, uE', uA', uB', uO'⟩ := hM
  set Tg : ℝ := max 1 ((t : ℝ) - 1) with hTg
  have vw0 : 0 ≤ val A r (PreNorm.width 1) := val_nonneg_single hr "width"
  have v1 : val A r (PreNorm.width (-1/2)) = -1/2 * val A r (PreNorm.width 1) := by
    rw [val_width]; push_cast; ring
  have v2 : val A r (PreNorm.width (-1)) = -1 * val A r (PreNorm.width 1) := by
    rw [val_width]; push_cast; ring
  have v0 : val A r one = 0 := val_one A r
  have hEe := fun N ω => muonStep_opBound aE hε ht mE (fun s h1 h2 N => (hη s h1 h2 N).1) N ω
  have hAe := fun l N ω => muonStep_opBound (aA l) hε ht mA (fun s h1 h2 N => (hη s h1 h2 N).2.1) N ω
  have hBe := fun l N ω => muonStep_opBound (aB l) hε ht mB (fun s h1 h2 N => (hη s h1 h2 N).2.2.1) N ω
  have hOe := fun N ω => muonStep_opBound aO hε ht mO (fun s h1 h2 N => (hη s h1 h2 N).2.2.2) N ω
  have hT0 : 0 ≤ Tg ^ 2 := sq_nonneg _
  refine ⟨gOp M.We, fun N => M.We.kf N ^ 2 * (121 / 100 * mE N) ^ 2 * ((d0 N : ℝ) / n N),
    fun N => M.We.kf N ^ 2 * (Tg ^ 2 * (121 / 100 * mE N) ^ 2) * ((d0 N : ℝ) / n N),
    gOp (M.Wa 0), fun N => (M.Wa 0).kf N ^ 2 * (121 / 100 * mA N) ^ 2 * ((n N : ℝ) / m N),
    fun N => (M.Wa 0).kf N ^ 2 * (Tg ^ 2 * (121 / 100 * mA N) ^ 2) * ((n N : ℝ) / m N),
    gOp (M.Wb 0), fun N => (M.Wb 0).kf N ^ 2 * (121 / 100 * mB N) ^ 2 * ((m N : ℝ) / n N),
    fun N => (M.Wb 0).kf N ^ 2 * (Tg ^ 2 * (121 / 100 * mB N) ^ 2) * ((m N : ℝ) / n N),
    gOp M.Wo, fun N => M.Wo.kf N ^ 2 * (121 / 100 * mO N) ^ 2 * ((n N : ℝ) / d3 N),
    fun N => M.Wo.kf N ^ 2 * (Tg ^ 2 * (121 / 100 * mO N) ^ 2) * ((n N : ℝ) / d3 N), ?_, ?_, ?_, ?_, ?_, ?_, ?_,
    ?_, ?_, ?_, ?_⟩
  · intro N ω hω
    exact gains_of_opb (H.pos N).2.1 (H.pos N).1 (M.We.kf N) (M.We.sd N) _ _ _ _ _ (H.hop N ω hω).1 (hEe N ω).1
      (hEe N ω).2 (sq_nonneg _) (mul_nonneg hT0 (sq_nonneg _))
  · intro N ω hω l hl
    obtain ⟨hopA, hopB⟩ := (H.hop N ω hω).2.1 l hl
    have kA : (M.Wa l).kf N = (M.Wa 0).kf N := congrFun (H.blkA l).1 N
    have sA : (M.Wa l).sd N = (M.Wa 0).sd N := congrFun (H.blkA l).2 N
    have kB : (M.Wb l).kf N = (M.Wb 0).kf N := congrFun (H.blkB l).1 N
    have sB : (M.Wb l).sd N = (M.Wb 0).sd N := congrFun (H.blkB l).2 N
    refine ⟨?_, ?_⟩
    · rw [kA]
      rw [sA] at hopA
      exact gains_of_opb (H.pos N).2.2.1 (H.pos N).2.1 ((M.Wa 0).kf N) ((M.Wa 0).sd N) _ _ _ _ _ hopA
        (by rw [kA] at *; exact (hAe l N ω).1) (hAe l N ω).2 (sq_nonneg _) (mul_nonneg hT0 (sq_nonneg _))
    · rw [kB]
      rw [sB] at hopB
      exact gains_of_opb (H.pos N).2.1 (H.pos N).2.2.1 ((M.Wb 0).kf N) ((M.Wb 0).sd N) _ _ _ _ _ hopB
        (hBe l N ω).1 (hBe l N ω).2 (sq_nonneg _) (mul_nonneg hT0 (sq_nonneg _))
  · intro N ω hω
    exact gains_of_opb (H.pos N).2.2.2.1 (H.pos N).2.1 (M.Wo.kf N) (M.Wo.sd N) _ _ _ _ _ (H.hop N ω hω).2.2
      (hOe N ω).1 (hOe N ω).2 (sq_nonneg _) (mul_nonneg hT0 (sq_nonneg _))
  · exact fun N => ⟨gOp_nonneg _ _, by positivity, by positivity⟩
  · exact fun N => ⟨gOp_nonneg _ _, by positivity, by positivity⟩
  · exact fun N => ⟨gOp_nonneg _ _, by positivity, by positivity⟩
  · exact fun N => ⟨gOp_nonneg _ _, by positivity, by positivity⟩
  · -- embedding
    have hk := ub_of_upper H.kE
    have hs := ub_of_upper H.sE
    rw [v0] at hk hs
    have hf := ub_fan H.hd0 H.hn (w := 0) (by rw [v0]) (by rw [v0]; linarith)
    refine ⟨(ub_gOp M.We hk hs hf).mono (by norm_num), uE', ?_⟩
    exact (UB.const_mul (Tg ^ 2) hT0 uE').of_le fun N _ => le_of_eq (by ring)
  · -- the blocks' first layer
    have hk := ub_of_upper H.kA
    rw [v0] at hk
    have hs := ub_of_upper H.sA
    rw [v1] at hs
    have hf := ub_fan H.hn H.hm (w := val A r (PreNorm.width 1)) le_rfl (by linarith)
    refine ⟨(ub_gOp (M.Wa 0) hk hs hf).mono (by linarith), uA', ?_⟩
    exact (UB.const_mul (Tg ^ 2) hT0 uA').of_le fun N _ => le_of_eq (by ring)
  · -- the blocks' second layer
    have hk := ub_of_upper H.kB
    rw [v0] at hk
    have hs := ub_of_upper H.sB
    rw [v1] at hs
    have hf := ub_fan H.hm H.hn (w := val A r (PreNorm.width 1)) le_rfl (by linarith)
    refine ⟨(ub_gOp (M.Wb 0) hk hs hf).mono (by linarith), uB', ?_⟩
    exact (UB.const_mul (Tg ^ 2) hT0 uB').of_le fun N _ => le_of_eq (by ring)
  · -- the readout
    have hk := ub_of_upper H.kO
    rw [v0] at hk
    have hs := ub_of_upper H.sO
    rw [v2] at hs
    have hf := ub_fan H.hn H.hd3 (w := 2 * val A r (PreNorm.width 1)) (by linarith) (by rw [v0]; linarith)
    refine ⟨(ub_gOp M.Wo hk hs hf).mono (by linarith), uO', ?_⟩
    exact (UB.const_mul (Tg ^ 2) hT0 uO').of_le fun N _ => le_of_eq (by ring)

end TensorEngine.Rules.TrainedDeep
