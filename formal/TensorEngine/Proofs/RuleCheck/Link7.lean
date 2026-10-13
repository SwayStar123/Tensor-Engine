/- The linear op's change (`DeltaHyp.linear`) from the actions of its parts. The weight is W = W0 + G (the init part
   and the grown part, the sum of the past steps) with step ΔW in the shared channel; the model's channel
   decomposition of the change of y = k W x is
     shared: k ΔW x + k ΔW dx_S + k G dx_S,   local: k W0 dx_L + k G dx_L + k W0 dx_S,   prop: k W0 dx_P + k G dx_P
   (a random W0 rotates a shared change into the local channel; ΔW dx_L and ΔW dx_P are second order). Given the
   bounds on the parts' actions (the step's update action and the grown part's action with the update gain Gq, the
   init part's propagation gain P), the channel bounds follow (ms of a sum of three ≤ 3 × the sum). The propagation
   action is derived from claims.LINEAR_INIT_FORWARD when the change is independent of W0's rows (independent
   propagation, P = fan_in: `propAction_of_claim`); the update and grown actions are hypotheses here (the update
   structure's claim). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleCheck.Link6

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]

/-- ms(a + b + c) ≤ 3 (ms a + ms b + ms c). -/
theorem ms_add3_le (n : ℕ) (a b c : Fin n → ℝ) :
    Ops.meanSquare n (fun i => a i + b i + c i)
      ≤ 3 * (Ops.meanSquare n a + Ops.meanSquare n b + Ops.meanSquare n c) := by
  simp only [Ops.meanSquare_eq]
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg _
  rw [← add_div, ← add_div, mul_div_assoc']
  apply div_le_div_of_nonneg_right _ hn
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib, Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  nlinarith [sq_nonneg (a i - b i), sq_nonneg (b i - c i), sq_nonneg (a i - c i)]

/-- The expected form of `ms_add3_le`. -/
theorem EQ_add3_le {m : ℝ → ℕ} (a b c : ∀ N, Ω N → Fin (m N) → ℝ) (ha : MsInt Ω m a) (hb : MsInt Ω m b)
    (hc : MsInt Ω m c) (N : ℝ) :
    EQ Ω m (fun N ω i => a N ω i + b N ω i + c N ω i) N ≤ 3 * (EQ Ω m a N + EQ Ω m b N + EQ Ω m c N) := by
  unfold EQ
  have i2 : Integrable (fun ω => Ops.meanSquare (m N) (a N ω) + Ops.meanSquare (m N) (b N ω)) := (ha N).add (hb N)
  have i3 : Integrable (fun ω => Ops.meanSquare (m N) (a N ω) + Ops.meanSquare (m N) (b N ω)
      + Ops.meanSquare (m N) (c N ω)) := i2.add (hc N)
  have := E_le (fun _ => Ops.meanSquare_nonneg _ _) (i3.const_mul 3)
    (fun ω => ms_add3_le (m N) (a N ω) (b N ω) (c N ω))
  rw [integral_const_mul, integral_add i2 (hc N), integral_add (ha N) (hb N)] at this
  exact this

/-- The executed linear map applied at a draw, as a random vector. -/
noncomputable def linRV (m nn : ℝ → ℕ) (kf : ℝ → ℝ) (W : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℝ)
    (V : ∀ N, Ω N → Fin (nn N) → ℝ) : ∀ N, Ω N → Fin (m N) → ℝ :=
  fun N ω => Ops.linear (kf N) (W N ω) (V N ω)

/-- The model's channel decomposition of the linear op's change (see the file header). -/
noncomputable def linearChange (m nn : ℝ → ℕ) (kf : ℝ → ℝ) (W0 G ΔW : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℝ)
    (X : ∀ N, Ω N → Fin (nn N) → ℝ) (DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ) :
    Fin 3 → ∀ N, Ω N → Fin (m N) → ℝ
  | 0 => fun N ω i => linRV m nn kf ΔW X N ω i + linRV m nn kf ΔW (DX 0) N ω i + linRV m nn kf G (DX 0) N ω i
  | 1 => fun N ω i => linRV m nn kf W0 (DX 1) N ω i + linRV m nn kf G (DX 1) N ω i + linRV m nn kf W0 (DX 0) N ω i
  | 2 => fun N ω i => linRV m nn kf W0 (DX 2) N ω i + linRV m nn kf G (DX 2) N ω i + 0

/-- The three channel bounds of the linear op's change from its parts' actions (the content of
    `deltaHyp_linear_of_actions`, without the model's side conditions). -/
theorem linearChange_bounds (m nn : ℝ → ℕ) (kf : ℝ → ℝ) (W0 G ΔW : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℝ)
    (X : ∀ N, Ω N → Fin (nn N) → ℝ) (DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ) (qmu qG s2 P Gq : ℝ → ℝ)
    (h0 : Nonneg qmu ∧ Nonneg qG ∧ Nonneg s2 ∧ Nonneg Gq ∧ Nonneg P)
    (iUA : MsInt Ω m (linRV m nn kf ΔW X)) (iUA2 : MsInt Ω m (linRV m nn kf ΔW (DX 0)))
    (iGA : ∀ c, MsInt Ω m (linRV m nn kf G (DX c))) (iPA : ∀ c, MsInt Ω m (linRV m nn kf W0 (DX c)))
    (Ka : ℝ) (hKa : 0 ≤ Ka)
    (hUA : ∀ N : ℝ, 1 ≤ N → EQ Ω m (linRV m nn kf ΔW X) N ≤ Ka * (Gq N * (kf N ^ 2 * qmu N * EQ Ω nn X N)))
    (hUA2 : ∀ N : ℝ, 1 ≤ N →
      EQ Ω m (linRV m nn kf ΔW (DX 0)) N ≤ Ka * (Gq N * (kf N ^ 2 * qG N * EQ Ω nn (DX 0) N)))
    (hGA : ∀ c (N : ℝ), 1 ≤ N →
      EQ Ω m (linRV m nn kf G (DX c)) N ≤ Ka * (Gq N * (kf N ^ 2 * qG N * EQ Ω nn (DX c) N)))
    (hPA : ∀ c (N : ℝ), 1 ≤ N →
      EQ Ω m (linRV m nn kf W0 (DX c)) N ≤ Ka * (kf N ^ 2 * s2 N * P N * EQ Ω nn (DX c) N)) :
    (∀ N : ℝ, 1 ≤ N → EQ Ω m (linearChange m nn kf W0 G ΔW X DX 0) N
      ≤ 6 * Ka * (Gq N * (kf N ^ 2 * qmu N * EQ Ω nn X N) + Gq N * (kf N ^ 2 * qG N * EQ Ω nn (DX 0) N))) ∧
    (∀ N : ℝ, 1 ≤ N → EQ Ω m (linearChange m nn kf W0 G ΔW X DX 1) N
      ≤ 6 * Ka * (kf N ^ 2 * s2 N * P N * EQ Ω nn (DX 1) N + Gq N * (kf N ^ 2 * qG N * EQ Ω nn (DX 1) N)
          + kf N ^ 2 * s2 N * P N * EQ Ω nn (DX 0) N)) ∧
    (∀ N : ℝ, 1 ≤ N → EQ Ω m (linearChange m nn kf W0 G ΔW X DX 2) N
      ≤ 6 * Ka * (kf N ^ 2 * s2 N * P N * EQ Ω nn (DX 2) N + Gq N * (kf N ^ 2 * qG N * EQ Ω nn (DX 2) N))) := by
  obtain ⟨nmu, nG, ns2, nGq, nP⟩ := h0
  have i0 : MsInt Ω m (fun _ _ _ => (0 : ℝ)) := fun N => by simp [Ops.meanSquare_eq]
  refine ⟨fun N hN => ?_, fun N hN => ?_, fun N hN => ?_⟩
  · have h := EQ_add3_le _ _ _ iUA iUA2 (iGA 0) N
    have a1 := hUA N hN
    have a2 := hUA2 N hN
    have a3 := hGA 0 N hN
    have p1 : 0 ≤ Gq N * (kf N ^ 2 * qG N * EQ Ω nn (DX 0) N) :=
      mul_nonneg (nGq N hN) (mul_nonneg (mul_nonneg (sq_nonneg _) (nG N hN)) (EQ_nonneg nn (DX 0) N hN))
    calc EQ Ω m (linearChange m nn kf W0 G ΔW X DX 0) N
        ≤ 3 * (EQ Ω m (linRV m nn kf ΔW X) N + EQ Ω m (linRV m nn kf ΔW (DX 0)) N
          + EQ Ω m (linRV m nn kf G (DX 0)) N) := h
      _ ≤ 6 * Ka * (Gq N * (kf N ^ 2 * qmu N * EQ Ω nn X N) + Gq N * (kf N ^ 2 * qG N * EQ Ω nn (DX 0) N)) := by
          have p0 : 0 ≤ Gq N * (kf N ^ 2 * qmu N * EQ Ω nn X N) :=
            mul_nonneg (nGq N hN) (mul_nonneg (mul_nonneg (sq_nonneg _) (nmu N hN)) (EQ_nonneg nn X N hN))
          nlinarith [mul_nonneg hKa p1, mul_nonneg hKa p0]
  · have h := EQ_add3_le _ _ _ (iPA 1) (iGA 1) (iPA 0) N
    have a1 := hPA 1 N hN
    have a2 := hGA 1 N hN
    have a3 := hPA 0 N hN
    calc EQ Ω m (linearChange m nn kf W0 G ΔW X DX 1) N
        ≤ 3 * (EQ Ω m (linRV m nn kf W0 (DX 1)) N + EQ Ω m (linRV m nn kf G (DX 1)) N
          + EQ Ω m (linRV m nn kf W0 (DX 0)) N) := h
      _ ≤ 6 * Ka * (kf N ^ 2 * s2 N * P N * EQ Ω nn (DX 1) N + Gq N * (kf N ^ 2 * qG N * EQ Ω nn (DX 1) N)
          + kf N ^ 2 * s2 N * P N * EQ Ω nn (DX 0) N) := by
          have q1 : 0 ≤ kf N ^ 2 * s2 N * P N * EQ Ω nn (DX 1) N :=
            mul_nonneg (mul_nonneg (mul_nonneg (sq_nonneg _) (ns2 N hN)) (nP N hN)) (EQ_nonneg _ _ N hN)
          have q2 : 0 ≤ Gq N * (kf N ^ 2 * qG N * EQ Ω nn (DX 1) N) :=
            mul_nonneg (nGq N hN) (mul_nonneg (mul_nonneg (sq_nonneg _) (nG N hN)) (EQ_nonneg _ _ N hN))
          have q3 : 0 ≤ kf N ^ 2 * s2 N * P N * EQ Ω nn (DX 0) N :=
            mul_nonneg (mul_nonneg (mul_nonneg (sq_nonneg _) (ns2 N hN)) (nP N hN)) (EQ_nonneg _ _ N hN)
          nlinarith [mul_nonneg hKa q1, mul_nonneg hKa q2, mul_nonneg hKa q3]
  · have h := EQ_add3_le _ _ _ (iPA 2) (iGA 2) i0 N
    have a1 := hPA 2 N hN
    have a2 := hGA 2 N hN
    have hz : EQ Ω m (fun _ _ _ => (0 : ℝ)) N = 0 := by unfold EQ; simp [Ops.meanSquare_eq]
    calc EQ Ω m (linearChange m nn kf W0 G ΔW X DX 2) N
        ≤ 3 * (EQ Ω m (linRV m nn kf W0 (DX 2)) N + EQ Ω m (linRV m nn kf G (DX 2)) N
          + EQ Ω m (fun _ _ _ => (0 : ℝ)) N) := h
      _ ≤ 6 * Ka * (kf N ^ 2 * s2 N * P N * EQ Ω nn (DX 2) N + Gq N * (kf N ^ 2 * qG N * EQ Ω nn (DX 2) N)) := by
          have q1 : 0 ≤ kf N ^ 2 * s2 N * P N * EQ Ω nn (DX 2) N :=
            mul_nonneg (mul_nonneg (mul_nonneg (sq_nonneg _) (ns2 N hN)) (nP N hN)) (EQ_nonneg _ _ N hN)
          have q2 : 0 ≤ Gq N * (kf N ^ 2 * qG N * EQ Ω nn (DX 2) N) :=
            mul_nonneg (nGq N hN) (mul_nonneg (mul_nonneg (sq_nonneg _) (nG N hN)) (EQ_nonneg _ _ N hN))
          rw [hz] at h
          nlinarith [mul_nonneg hKa q1, mul_nonneg hKa q2]


/-- **The linear op's change from its parts' actions** (`DeltaHyp.linear`). Hypotheses: the actions, each at most a
    constant Ka times its model value (N ≥ 1): the step on the input (`hUA`: Gq kk qmu ms x) and on the shared change
    (`hUA2`: the step no larger than the grown part, Gq kk qG ms dx_S), the grown part on each channel's change
    (`hGA`: Gq kk qG ms dx_c), the init part on each channel's change (`hPA`: kk s2 P ms dx_c); the actions' mean
    squares integrable; the model's side conditions (structure, update gains gs, propagation gain pg) as computed. -/
theorem deltaHyp_linear_of_actions {op : OpInfo} (hk : op.kind = "linear") {σ : Exp} {mu gr : Option Exp}
    {ctx : Ctx} {rest : List ChangeQ} {st : String} {rk : Option Exp} {gs : List Exp} {pg k : Exp}
    (hst : structureOf op ctx.assumptions = pure st) (hrank : rankOf op ctx.assumptions = pure rk)
    (hug : updateGains (fans op).1 (fans op).2 st (positionsOf op) rk = pure gs) (hf : ctx.factor = some k)
    (hpg : propagationGain (fans op).1 (fans op).2 (shareOf op ctx.assumptions) = pure pg)
    (m nn : ℝ → ℕ) (kf : ℝ → ℝ) (W0 G ΔW : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℝ)
    (X : ∀ N, Ω N → Fin (nn N) → ℝ) (DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ)
    (qmu qG s2 P Gq : ℝ → ℝ) (hmu : OptScale A r qmu mu) (hG : OptScale A r qG gr) (hs2 : Upper A r s2 σ)
    (hkk : Upper A r (fun N => kf N ^ 2) k) (hP : Upper A r P pg) (hGq : UpperSum A r Gq gs)
    (h0 : Nonneg qmu ∧ Nonneg qG ∧ Nonneg s2 ∧ Nonneg Gq ∧ Nonneg P)
    (iUA : MsInt Ω m (linRV m nn kf ΔW X)) (iUA2 : MsInt Ω m (linRV m nn kf ΔW (DX 0)))
    (iGA : ∀ c, MsInt Ω m (linRV m nn kf G (DX c))) (iPA : ∀ c, MsInt Ω m (linRV m nn kf W0 (DX c)))
    (Ka : ℝ) (hKa : 0 ≤ Ka)
    (hUA : ∀ N : ℝ, 1 ≤ N → EQ Ω m (linRV m nn kf ΔW X) N ≤ Ka * (Gq N * (kf N ^ 2 * qmu N * EQ Ω nn X N)))
    (hUA2 : ∀ N : ℝ, 1 ≤ N →
      EQ Ω m (linRV m nn kf ΔW (DX 0)) N ≤ Ka * (Gq N * (kf N ^ 2 * qG N * EQ Ω nn (DX 0) N)))
    (hGA : ∀ c (N : ℝ), 1 ≤ N →
      EQ Ω m (linRV m nn kf G (DX c)) N ≤ Ka * (Gq N * (kf N ^ 2 * qG N * EQ Ω nn (DX c) N)))
    (hPA : ∀ c (N : ℝ), 1 ≤ N →
      EQ Ω m (linRV m nn kf W0 (DX c)) N ≤ Ka * (kf N ^ 2 * s2 N * P N * EQ Ω nn (DX c) N)) :
    DeltaHyp A r op (some ⟨some σ, mu, gr⟩) ctx (CQ Ω nn X DX :: rest)
      (CQ Ω m (linRV m nn kf W0 X) (linearChange m nn kf W0 G ΔW X DX)) := by
  obtain ⟨hbS, hbL, hbP⟩ := linearChange_bounds m nn kf W0 G ΔW X DX qmu qG s2 P Gq h0 iUA iUA2 iGA iPA Ka hKa
    hUA hUA2 hGA hPA
  obtain ⟨nmu, nG, ns2, nGq, nP⟩ := h0
  exact DeltaHyp.linear hk hst hrank hug hf hpg hmu hG hs2 hkk hP hGq
    ⟨EQ_nonneg nn X, CQ_nonneg nn X DX 0, CQ_nonneg nn X DX 1, CQ_nonneg nn X DX 2, nmu, nG, ns2,
      fun N _ => sq_nonneg _, nGq, nP⟩ (6 * Ka) hbS hbL hbP

/-- The init part's propagation action, from claims.LINEAR_INIT_FORWARD: when the change v is independent of each row
    of W0 (independent propagation; rows with orthogonal entries of second moment sd², in L²), E ms(k W0 v) =
    k² sd² n E ms v, i.e. the action bound with P = n (fan_in) and Ka = 1. -/
theorem propAction_of_claim [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] (m nn : ℝ → ℕ) (kf sd : ℝ → ℝ)
    (W0 : ∀ N, Fin (m N) → Fin (nn N) → Ω N → ℝ) (V : ∀ N, Ω N → Fin (nn N) → ℝ) (N : ℝ) (hm : (0 : ℝ) < m N)
    (hn : (0 : ℝ) < nn N) (hW2 : ∀ i j, MemLp (W0 N i j) 2) (hV2 : ∀ j, MemLp (fun ω => V N ω j) 2)
    (horth : ∀ i j j', j ≠ j' → ∫ ω, W0 N i j ω * W0 N i j' ω = 0) (hsd : ∀ i j, ∫ ω, (W0 N i j ω) ^ 2 = sd N ^ 2)
    (hind : ∀ i, IndepFun (fun ω j => W0 N i j ω) (fun ω j => V N ω j)) :
    EQ Ω m (linRV m nn kf (fun N ω i j => W0 N i j ω) V) N
      ≤ 1 * (kf N ^ 2 * sd N ^ 2 * (nn N : ℝ) * EQ Ω nn V N) := by
  have := EQ_linear_init m nn kf sd W0 V N hm hn hW2 hV2 horth hsd hind
  unfold linRV
  rw [this]; ring_nf; exact le_rfl

end TensorEngine.Rules
