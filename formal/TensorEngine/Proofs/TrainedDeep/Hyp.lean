/- The hypotheses of the trained pre-norm stack theorems (`PNBase`): sizes Θ along the ray (L(N) blocks of order
   N^depth), the engine's init and learning-rate scales, the norms' ε > 0, a bounded input, the operator-norm event E of
   the 2L + 2 init matrices, every layer's step and grown part Adam's executed directions of ARBITRARY gradient
   sequences, and the base point's forward claim at the readout (its rows independent of the final norm's output at the
   base point: true at initialisation). Nothing is assumed about how any change depends on the init weights.
   From them: each layer's gains at every draw on E, and their bounds along the ray. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedDeep.Ray
import TensorEngine.Proofs.TrainedRules.OpNorm
import TensorEngine.Proofs.UpdateActions.AdamSharp

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- A layer's step at count t ≥ 1 is ΔW = -η_t adamDir(g) and its grown part G = -Σ_{1≤s<t} η_s adamDir_s(g), for
    some gradient sequence g of each entry (ANY sequence: not required to be gradients of anything). -/
def AdamStep {m nn : ℝ → ℕ} (L : LinLayer Ω m nn) (b1 b2 ε : ℝ) (t : ℕ) (η : ℕ → ℝ → ℝ) : Prop :=
  ∃ g : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℕ → ℝ,
    (∀ N ω i j, L.ΔW N ω i j = -(η t N) * Actions.adamDir b1 b2 ε (g N ω i j) t) ∧
    (∀ N ω i j, L.G N ω i j = -∑ s ∈ Finset.Ico 1 t, η s N * Actions.adamDir b1 b2 ε (g N ω i j) s)

theorem adamStep_entries {m nn : ℝ → ℕ} {L : LinLayer Ω m nn} {b1 b2 ε : ℝ} {t : ℕ} {η : ℕ → ℝ → ℝ}
    (h : AdamStep L b1 b2 ε t η) (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1)
    (hε : 0 ≤ ε) (ht : 1 ≤ t)
    (ηm : ℝ → ℝ) (hη : ∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N) (N : ℝ) (ω : Ω N) :
    (∀ i j, |L.ΔW N ω i j| ≤ ηm N * Actions.adamCSMax b1 b2 t) ∧
    (∀ i j, |L.G N ω i j| ≤ t * ηm N * Actions.adamCSMax b1 b2 t) := by
  obtain ⟨g, hΔ, hG⟩ := h
  have hB : 0 ≤ Actions.adamCSMax b1 b2 t :=
    (Real.sqrt_nonneg _).trans (Actions.adamCS_le_adamCSMax le_rfl)
  have hm0 : 0 ≤ ηm N := le_trans (abs_nonneg _) (hη t ht le_rfl N)
  refine ⟨fun i j => ?_, fun i j => ?_⟩
  · rw [hΔ, abs_mul, abs_neg]
    exact mul_le_mul (hη t ht le_rfl N)
      ((Actions.abs_adamDir_le_cs hb1 hb1' hb2 hb2' hε _ ht).trans (Actions.adamCS_le_adamCSMax le_rfl))
      (abs_nonneg _) hm0
  · rw [hG, abs_neg]
    calc |∑ s ∈ Finset.Ico 1 t, η s N * Actions.adamDir b1 b2 ε (g N ω i j) s|
        ≤ ∑ s ∈ Finset.Ico 1 t, |η s N * Actions.adamDir b1 b2 ε (g N ω i j) s| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _s ∈ Finset.Ico 1 t, ηm N * Actions.adamCSMax b1 b2 t := Finset.sum_le_sum fun s hs => by
          rw [abs_mul]
          have hs' := Finset.mem_Ico.1 hs
          exact mul_le_mul (hη s hs'.1 hs'.2.le N)
            ((Actions.abs_adamDir_le_cs hb1 hb1' hb2 hb2' hε _ hs'.1).trans
              (Actions.adamCS_le_adamCSMax hs'.2.le)) (abs_nonneg _) hm0
      _ = (t - 1 : ℕ) * (ηm N * Actions.adamCSMax b1 b2 t) := by simp
      _ ≤ t * ηm N * Actions.adamCSMax b1 b2 t := by
          have : ((t - 1 : ℕ) : ℝ) ≤ t := by exact_mod_cast Nat.sub_le t 1
          have := mul_nonneg hm0 hB
          nlinarith

variable {d0 n m d3 : ℝ → ℕ}

/-- Adam's executed steps for every layer (one optimizer configuration, a learning-rate schedule per group: embedding,
    the blocks' first and second layers, readout), with |η_s| ≤ ηm and ηm² of the engine's scales: embedding 1,
    blocks `mu`, readout width^-1. -/
def PNAdam (M : PNNet Ω d0 n m d3) (A : Finset String) (r : String → ℝ) (mu : Exp) : Prop :=
  ∃ (b1 b2 ε : ℝ) (t : ℕ) (ηE ηA ηB ηO : ℕ → ℝ → ℝ) (mE mA mB mO : ℝ → ℝ),
    0 ≤ b1 ∧ b1 < 1 ∧ 0 < b2 ∧ b2 < 1 ∧ 0 ≤ ε ∧ 1 ≤ t ∧
    (∀ s, 1 ≤ s → s ≤ t → ∀ N, |ηE s N| ≤ mE N ∧ |ηA s N| ≤ mA N ∧ |ηB s N| ≤ mB N ∧ |ηO s N| ≤ mO N) ∧
    AdamStep M.We b1 b2 ε t ηE ∧ (∀ l, AdamStep (M.Wa l) b1 b2 ε t ηA) ∧ (∀ l, AdamStep (M.Wb l) b1 b2 ε t ηB) ∧
    AdamStep M.Wo b1 b2 ε t ηO ∧
    Upper A r (fun N => mE N ^ 2) one ∧ Upper A r (fun N => mA N ^ 2) mu ∧ Upper A r (fun N => mB N ^ 2) mu ∧
    Upper A r (fun N => mO N ^ 2) (PreNorm.width (-1))

/-- The structural hypotheses: sizes, init and multiplier scales, the norms' ε > 0 and the bounded input. `kexp`: the
    branch multiplier's scale. -/
structure PNStruct (M : PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) (A : Finset String) (r : String → ℝ) (kexp : Exp) : Prop where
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

/-- The base point's forward claim at the readout: its init rows have second moments sd², orthogonal entries, and are
    independent of the final norm's output at the base point. -/
structure PNReadout (M : PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) : Prop where
  hWo2 : ∀ N i j, MemLp (M.Wo.W0 N i j) 2
  horthO : ∀ N i j j', j ≠ j' → ∫ ω, M.Wo.W0 N i j ω * M.Wo.W0 N i j' ω = 0
  hsdO : ∀ N i j, ∫ ω, (M.Wo.W0 N i j ω) ^ 2 = M.Wo.sd N ^ 2
  hindO : ∀ N i, IndepFun (fun ω j => M.Wo.W0 N i j ω) (fun ω j => M.f (Lb N) N ω j)
  hfm : ∀ N j, AEStronglyMeasurable (fun ω => M.f (Lb N) N ω j) volume

/-- The base hypotheses without the operator-norm event (both alphas): structure, the readout's forward claim and
    Adam's steps. `mu`: the blocks' learning-rate scale. -/
structure PNBase0 (M : PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) (A : Finset String) (r : String → ℝ) (mu kexp : Exp) : Prop
    extends PNStruct M Lb A r kexp, PNReadout M Lb where
  adam : PNAdam M A r mu

/-- The operator-norm event: on E every init matrix of the 2L + 2 (embedding, the blocks' two, readout) has its
    operator-norm bound with constant 64 sd². -/
def PNHop (M : PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) (E : ∀ N, Set (Ω N)) : Prop :=
  ∀ N, ∀ ω ∈ E N, Trained.OpBound (n N) (d0 N) (64 * M.We.sd N ^ 2) (M.We.W0' N ω) ∧
    (∀ l < Lb N, Trained.OpBound (m N) (n N) (64 * (M.Wa l).sd N ^ 2) ((M.Wa l).W0' N ω) ∧
      Trained.OpBound (n N) (m N) (64 * (M.Wb l).sd N ^ 2) ((M.Wb l).W0' N ω)) ∧
    Trained.OpBound (d3 N) (n N) (64 * M.Wo.sd N ^ 2) (M.Wo.W0' N ω)

/-- The base hypotheses (both alphas) with the operator-norm event E. -/
structure PNBase (M : PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) (E : ∀ N, Set (Ω N)) (A : Finset String) (r : String → ℝ)
    (mu kexp : Exp) : Prop extends PNBase0 M Lb A r mu kexp where
  hop : PNHop M Lb E

/-! ### gains along the ray -/

/-- The operator-norm gain k² 64 sd² (n + n²/m) of an m x n layer. -/
noncomputable def gOp {m' nn : ℝ → ℕ} (L : LinLayer Ω m' nn) (N : ℝ) : ℝ :=
  L.kf N ^ 2 * (64 * L.sd N ^ 2) * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m' N)

/-- The gain k² B² n² of a matrix with entries at most B. -/
noncomputable def gEnt {m' nn : ℝ → ℕ} (L : LinLayer Ω m' nn) (B : ℝ → ℝ) (N : ℝ) : ℝ :=
  L.kf N ^ 2 * B N ^ 2 * (nn N : ℝ) ^ 2

theorem gOp_nonneg {m' nn : ℝ → ℕ} (L : LinLayer Ω m' nn) (N : ℝ) : 0 ≤ gOp L N := by
  unfold gOp; positivity

theorem gEnt_nonneg {m' nn : ℝ → ℕ} (L : LinLayer Ω m' nn) (B : ℝ → ℝ) (N : ℝ) : 0 ≤ gEnt L B N := by
  unfold gEnt; positivity

variable {A : Finset String} {r : String → ℝ}

/-- UB of n + n²/m from the sizes' exponents (any upper exponent w ≥ val fi, w ≥ 2 val fi - val fo). -/
theorem ub_fan {nn m' : ℝ → ℕ} {fi fo : Exp} (hn : SizeTheta A r nn fi) (hm : SizeTheta A r m' fo) {w : ℝ}
    (h1 : val A r fi ≤ w) (h2 : 2 * val A r fi - val A r fo ≤ w) :
    UB (fun N => (nn N : ℝ) + (nn N : ℝ) ^ 2 / m' N) w := by
  have a := (ub_size hn).mono h1
  have b := UB.mul ((ub_size hn).pow_two (size_nonneg nn)) (ub_size_inv hm) (fun N _ => by positivity)
    (fun N _ => by positivity)
  have b' := b.mono (show 2 * val A r fi + -val A r fo ≤ w by linarith)
  refine (UB.add a b').of_le fun N _ => le_of_eq ?_
  simp [div_eq_mul_inv]

end TensorEngine.Rules.TrainedDeep
