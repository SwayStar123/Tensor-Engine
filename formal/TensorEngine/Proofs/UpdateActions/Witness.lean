/- Non-vacuity witnesses: the hypotheses of `actions_of_adam` and `actions_of_muon` are satisfiable on a GROWING ray.
   Axes "width" with rate 1 and "seq" with rate 1/2 (an exact rank below the fans); the layer has fan-in = fan-out = ⌈N⌉₊ (for N ≥ 1; 1 below), a one-point
   probability space, zero init part, zero input and changes, zero grown part (an empty history before the one step),
   and ONE real executed step: Adam's step at count 1 on a gradient sequence (β₁ = 1/2, β₂ = 9/10, ε = 0), resp. Muon's
   `Ops.orthogonalise` of the all-ones matrix (5 steps, eps = 0), with learning rate 1. The sizes satisfy `SizeTheta`
   (`sizeTheta_ceil`: no exact power law is asked for); the gains are the engine's `updateGains` ("aligned", "flat"),
   evaluated by the kernel. The conclusions are the `actions` fields (`ActionsField`) with the model's scales. The
   one-point space makes input and changes trivial; it does not exercise the probabilistic content, only that no
   hypothesis is contradictory (in particular none about sizes). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleCheck.ConcreteRule
import TensorEngine.Proofs.UpdateActions.Statements

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Actions.Witness

open Exp

noncomputable local instance instMS : MeasureSpace Unit := ⟨Measure.dirac ()⟩
local instance instProb : IsProbabilityMeasure (volume : Measure Unit) := by
  show IsProbabilityMeasure (Measure.dirac ())
  infer_instance

/-- The ray: axis "width" grows with rate 1, "seq" (the positions) with rate 1/2. -/
def A : Finset String := {"width", "seq"}
noncomputable def r : String → ℝ := fun a => if a = "seq" then 1 / 2 else 1
def fi : Exp := [("width", 1)]

theorem val_fi : val A r fi = 1 := by simp [val, A, r, fi, Exp.get]

theorem hr : ∀ a, 0 ≤ r a := fun a => by unfold r; split_ifs <;> norm_num

/-- The fan-in and fan-out: ⌈N⌉₊ on the ray (N ≥ 1), 1 below. -/
noncomputable def nn : ℝ → ℕ := fun N => if 1 ≤ N then ⌈N ^ val A r fi⌉₊ else 1

theorem nn_theta : SizeTheta A r nn fi := by
  obtain ⟨c1, c2, h1, h2, h⟩ := sizeTheta_ceil (A := A) (r := r) (e := fi) (by rw [val_fi]; norm_num)
  exact ⟨c1, c2, h1, h2, fun N hN => by simpa [nn, if_pos hN] using h N hN⟩

theorem nn_pos : ∀ N, 0 < nn N := fun N => by
  unfold nn
  split_ifs with h
  · exact Nat.ceil_pos.2 (Real.rpow_pos_of_pos (by linarith) _)
  · exact one_pos

/-- A layer with zero init part, zero grown part and the given step. -/
def layer (dW : ∀ N, Unit → Fin (nn N) → Fin (nn N) → ℝ) : LinLayer (fun _ => Unit) nn nn where
  kf := fun _ => 1
  sd := fun _ => 0
  W0 := fun _ _ _ _ => 0
  G := fun _ _ _ _ => 0
  ΔW := dW

def X0 : ∀ N, Unit → Fin (nn N) → ℝ := fun _ _ _ => 0
def DX0 : Fin 4 → ∀ N, Unit → Fin (nn N) → ℝ := fun _ _ _ _ => 0

theorem ctx (dW : ∀ N, Unit → Fin (nn N) → Fin (nn N) → ℝ) : LayerCtx (layer dW) X0 DX0 where
  hm := nn_pos
  hn := nn_pos
  hX2 := fun N j => memLp_const 0
  hD2 := fun c N j => memLp_const 0
  hW2 := fun N i j => memLp_const 0
  hindD := fun c N i => by
    have h := indepFun_const_left (μ := (volume : Measure Unit)) (mβ := MeasurableSpace.pi) (mβ' := MeasurableSpace.pi)
      (fun _ : Fin (nn N) => (0 : ℝ))
      (fun ω (j : Fin (nn N)) => DX0 c N ω j)
    exact h
  hΔm := fun N i j => (Measurable.of_discrete).aestronglyMeasurable
  hGm := fun N i j => aestronglyMeasurable_const

/-! ### Adam: one real step on a growing ray -/

/-- Adam's step at count 1 on the constant gradient sequence 1 (β₁ = 1/2, β₂ = 9/10, ε = 0), learning rate 1. -/
noncomputable def adamStep : ∀ N, Unit → Fin (nn N) → Fin (nn N) → ℝ :=
  fun _ _ _ _ => -(1 : ℝ) * adamDir (1 / 2) (9 / 10) 0 (fun _ => 1) 1

/-- **`actions_of_adam` is not vacuous**: on the growing ray (fan-in ⌈N⌉₊, `SizeTheta`) one executed Adam step, with
    the engine's aligned gains, has the `actions` field. -/
theorem actions_of_adam_witness :
    ∃ gs : List Exp, ActionsField (layer adamStep) A r X0 DX0 Exp.one Exp.one gs := by
  obtain ⟨gs, hug⟩ : ∃ gs, updateGains fi fi "aligned" Exp.one none = pure gs :=
    ⟨[Exp.smul 1 fi], eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)⟩
  refine ⟨gs, ?_⟩
  have hc := ctx adamStep
  refine actions_of_adam (b1 := 1 / 2) (b2 := 9 / 10) (ε := 0) (layer adamStep) X0 DX0 hc.hm hc.hn hc.hX2 hc.hD2
    hc.hW2 hc.hindD hc.hΔm hc.hGm (by norm_num) (by norm_num) (by norm_num) le_rfl (fun N ω i j s => 1) 1 le_rfl
    (fun s N => 1) (fun N => 1) (fun s h1 h2 N => by simp) (fun N ω i j => by simp [layer, adamStep])
    (fun N ω i j => by simp [layer]) ⟨1, fun N hN => by simp⟩ ⟨1, fun N hN => by simp⟩ ?_
  exact upperSum_sq_aligned hug nn_theta.upper'

/-! ### Muon: one real step on a growing ray -/

/-- Muon's step at count 1: `Ops.orthogonalise` (5 Newton-Schulz steps, eps = 0) of the all-ones matrix, learning rate 1. -/
noncomputable def muonStep : ∀ N, Unit → Fin (nn N) → Fin (nn N) → ℝ :=
  fun _ _ i j => -(1 : ℝ) * Ops.orthogonalise 5 0 (fun (_ : Fin _) (_ : Fin _) => (1 : ℝ)) i j

/-- **`actions_of_muon` is not vacuous**: on the growing ray (fan-in = fan-out = ⌈N⌉₊, `SizeTheta`) one executed Muon
    step, with the engine's flat gains and the flat entry scale μ = width^(-1/2). -/
theorem actions_of_muon_witness :
    ∃ gs : List Exp, ActionsField (layer muonStep) A r X0 DX0 [("width", -1 / 2)] [("width", -1 / 2)] gs := by
  obtain ⟨gs, hug⟩ : ∃ gs, updateGains fi fi "flat" Exp.one none = pure gs :=
    ⟨[[("width", 1 / 2)]], eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)⟩
  refine ⟨gs, ?_⟩
  have hc := ctx muonStep
  have hmin : fi.min fi = fi := by decide +kernel
  have hμ : 2 * val A r Exp.one + flatRankVal A r fi fi none - val A r fi - val A r fi
      ≤ 2 * val A r [("width", -1 / 2)] := by
    simp only [flatRankVal, hmin, val_fi, val_one]
    have : val A r [("width", (-1 / 2 : ℚ))] = -1 / 2 := by simp [val, A, r, Exp.get]
    rw [this]; norm_num
  have hent := upper_flatEntry (A := A) (r := r) (fi := fi) (fo := fi) (rkc := none) (m := nn) (nn := nn) hr
    (ηm := fun _ => 1) (s := Exp.one) ⟨1, fun N hN => by simp⟩ nn_theta.lower' nn_theta.lower' hμ
  refine actions_of_muon (layer muonStep) X0 DX0 hc.hm hc.hn hc.hX2 hc.hD2 hc.hW2 hc.hindD hc.hΔm hc.hGm 5
    (fun _ => 0) (fun _ => le_rfl) (fun N ω s i j => 1) 1 le_rfl (fun s N => 1) (fun N => 1)
    (fun s h1 h2 N => by simp) (fun N ω i j => by simp [layer, muonStep]) (fun N ω i j => by simp [layer])
    (flatRank A r fi fi none) (fun N hN => flatRank_pos fi fi none hN) hent hent ?_
  exact upperSum_flat hr hug nn_theta.upper'

/-- The positions: an exact rank (`assumptions.ExactRank`) below the fans. -/
def sq : Exp := [("seq", 1)]

/-- **The exact-rank branch is not vacuous**: the same step at the exact rank r = positions (N^(1/2), below the fans
    ⌈N⌉₊, so not re-minned with them), with the engine's flat gains at that rank and the entry scale
    μ = seq^(1/2) width^(-1) (`Orthogonal.entry`: (rank − fan_in − fan_out)/2). -/
theorem actions_of_muon_exact_witness :
    ∃ gs : List Exp, ActionsField (layer muonStep) A r X0 DX0 [("seq", 1 / 2), ("width", -1)]
      [("seq", 1 / 2), ("width", -1)] gs := by
  obtain ⟨gs, hug⟩ : ∃ gs, updateGains fi fi "flat" sq (some (.exact sq)) = pure gs :=
    ⟨[[("seq", -1 / 2), ("width", 1)]], eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)⟩
  refine ⟨gs, ?_⟩
  have hc := ctx muonStep
  have hμ : 2 * val A r Exp.one + flatRankVal A r fi fi (some (.exact sq)) - val A r fi - val A r fi
      ≤ 2 * val A r [("seq", 1 / 2), ("width", -1)] := by
    simp only [flatRankVal, val_fi, val_one]
    have h1 : val A r sq = 1 / 2 := by simp [val, A, r, sq, Exp.get]
    have h2 : val A r [("seq", (1 / 2 : ℚ)), ("width", -1)] = -3 / 4 := by simp [val, A, r, Exp.get]; norm_num
    rw [h1, h2]; norm_num
  have hent := upper_flatEntry (A := A) (r := r) (fi := fi) (fo := fi) (rkc := some (.exact sq)) (m := nn) (nn := nn)
    hr (ηm := fun _ => 1) (s := Exp.one) ⟨1, fun N hN => by simp⟩ nn_theta.lower' nn_theta.lower' hμ
  refine actions_of_muon (layer muonStep) X0 DX0 hc.hm hc.hn hc.hX2 hc.hD2 hc.hW2 hc.hindD hc.hΔm hc.hGm 5
    (fun _ => 0) (fun _ => le_rfl) (fun N ω s i j => 1) 1 le_rfl (fun s N => 1) (fun N => 1)
    (fun s h1 h2 N => by simp) (fun N ω i j => by simp [layer, muonStep]) (fun N ω i j => by simp [layer])
    (flatRank A r fi fi (some (.exact sq))) (fun N hN => flatRank_pos fi fi _ hN) hent hent ?_
  exact upperSum_flat hr hug nn_theta.upper'

end TensorEngine.Rules.Actions.Witness
