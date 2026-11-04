/- Static (zero-change) instances of the per-op bundles (round 4, non-vacuity witnesses of the rule-level corollaries).

   A tensor with no training history has quantities `st f = (f, 0, 0, 0)`: forward scale f, every change channel 0.
   For such tensors each bundle of `Concrete*.lean` reduces to its forward identity or bound (the change inequalities
   hold with K = 0 and zero action quantities). These lemmas build the bundles for given forward functions; they are
   used to exhibit, on a growing ray, a full set of hypotheses of `attn_plain_adam_bounds_derived` and
   `deep_adam_bounds_derived`. A zero-history witness shows that the hypotheses (their sizes, exponents, equalities and
   lower bounds) are satisfiable together; it does not show that a trained network meets the independence
   hypotheses. -/
import TensorEngine.Proofs.RuleCheck.ConcreteAttnBasic
import TensorEngine.Proofs.RuleCheck.ConcreteAttnRule
import TensorEngine.Proofs.RuleCheck.ConcreteDeepBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules.Bundles

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- No training history: forward scale f, no change in any channel. -/
def st (f : ℝ → ℝ) : ChangeQ := (f, fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0)

theorem chq_st (f : ℝ → ℝ) (c : Fin 4) : chq (st f) c = fun _ => 0 := by
  match c with
  | 0 => rfl
  | 1 => rfl
  | 2 => rfl
  | 3 => rfl

theorem nonneg_zero : Nonneg (fun _ : ℝ => (0 : ℝ)) := fun _ _ => le_rfl

theorem upper_zero (e : Exp) : Upper A r (fun _ => (0 : ℝ)) e := ⟨0, fun N hN => by simp⟩

theorem upperSum_zero (ts : List Exp) : UpperSum A r (fun _ => (0 : ℝ)) ts := ⟨0, fun N hN => by simp⟩

/-- The exact power function N^(2 val e) (the scale of exponent e) as a quantity. -/
noncomputable def pw (A : Finset String) (r : String → ℝ) (e : Exp) : ℝ → ℝ := fun N => N ^ (2 * val A r e)

theorem upper_pw (e : Exp) : Upper A r (pw A r e) e := ⟨1, fun N hN => by simp [pw]⟩

theorem lower_pw (e : Exp) : Lower A r (pw A r e) e := ⟨1, one_pos, fun N hN => by simp [pw]⟩

theorem nonneg_pw (e : Exp) : Nonneg (pw A r e) := fun N hN => Real.rpow_nonneg (by linarith) _

/-- A linear layer with no training history: y = kk s2 n x, any exponents. -/
theorem linearInit_static (σ μ gr k fi pg : Exp) (gs : List Exp) (fx fy : ℝ → ℝ) (hfx : Nonneg fx)
    (hfy : ∀ N : ℝ, 1 ≤ N → fy N = pw A r k N * pw A r σ N * (N ^ val A r fi * fx N)) :
    LinearInitClaims A r (st fx) (st fy) σ μ gr k fi pg gs := by
  refine ⟨pw A r σ, pw A r k, fun N => N ^ val A r fi, fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0, 0,
    upper_pw σ, upper_pw k, fun N _ => rfl, upper_zero _, upper_zero _, upper_zero _, upperSum_zero _,
    ⟨nonneg_pw σ, nonneg_pw k, nonneg_zero, nonneg_zero, nonneg_zero, nonneg_zero⟩,
    ⟨hfx, fun c => by rw [chq_st]; exact nonneg_zero⟩, fun c => by rw [chq_st]; exact nonneg_zero, hfy, ?_, ?_, ?_,
    ?_⟩
  all_goals intro N hN; simp [st]

/-- The lower-bound companion of `linearInit_static`. -/
theorem linearInitLower_static (σ k fi : Exp) (fx fy : ℝ → ℝ)
    (hfy : ∀ N : ℝ, 1 ≤ N → fy N = pw A r k N * pw A r σ N * (N ^ val A r fi * fx N)) :
    LinearInitLower A r (st fx) (st fy) σ k fi :=
  ⟨pw A r σ, pw A r k, fun N => N ^ val A r fi, lower_pw σ, lower_pw k, fun N _ => rfl, hfy⟩

/-- An RMS norm with no training history: the output is bounded by a scale-σ quantity. -/
theorem norm_static (σ μ : Exp) (fx fy : ℝ → ℝ) (hfx : Nonneg fx) (hfy : Nonneg fy) (g : ℝ → ℝ)
    (hg : Upper A r g σ) (hg0 : Nonneg g) (K : ℝ) (hy : ∀ N : ℝ, 1 ≤ N → fy N ≤ K * g N) :
    NormClaims A r (st fx) (st fy) σ μ := by
  refine ⟨g, fun _ => 0, fun _ _ => 0, K, 0, 0, hg, upper_zero _, ⟨hg0, nonneg_zero, fun c => ⟨nonneg_zero, ?_⟩⟩,
    ⟨nonneg_zero, nonneg_zero, nonneg_zero, nonneg_zero⟩, hy, ?_, ?_, ?_⟩
  · rw [chq_st]; exact nonneg_zero
  · intro c N hN; simp [chq_st]
  · intro c N hN; simp [hg0 N hN]
  · intro c N hN; simp [chq_st, muQ]; cases c using Fin.cases <;> simp [muQ]

theorem normLower_static (σ : Exp) (fy : ℝ → ℝ) (qg : ℝ → ℝ) (c : ℝ) (hq : Lower A r qg σ) (hc : 0 < c)
    (h : ∀ N : ℝ, 1 ≤ N → c * qg N ≤ fy N) : NormLower A r (st fy) σ :=
  ⟨qg, c, hq, hc, h⟩

theorem contract_static (o k ag : Exp) (fa fb fz : ℝ → ℝ) (hfa : Nonneg fa) (hfb : Nonneg fb)
    (hfz : ∀ N : ℝ, 1 ≤ N → fz N = pw A r k N * N ^ val A r o * fa N * fb N) (hz : Nonneg fz) :
    ContractClaims A r (st fa) (st fb) (st fz) o k ag := by
  refine ⟨pw A r k, fun N => N ^ val A r o, fun _ => 0, 0, upper_pw k, fun N _ => rfl, upper_zero _,
    ⟨nonneg_zero, nonneg_pw k, hfa, hfb, fun c => ⟨?_, ?_⟩⟩, ⟨nonneg_zero, nonneg_zero, nonneg_zero, nonneg_zero⟩, hfz, ?_⟩
  · rw [chq_st]; exact nonneg_zero
  · rw [chq_st]; exact nonneg_zero
  · intro c N hN; simp [chq_st]

theorem softmax_static (keys : Exp) (fx fz : ℝ → ℝ) (K : ℝ) (hz : ∀ N : ℝ, 1 ≤ N → fz N * (N ^ val A r keys) ^ 2 ≤ K) :
    SoftmaxClaims A r (st fx) (st fz) keys := by
  refine ⟨fun N => N ^ val A r keys, K, fun N _ => rfl, fun c => ?_, ⟨nonneg_zero, nonneg_zero, nonneg_zero, nonneg_zero⟩, hz, ?_⟩
  · rw [chq_st]; exact nonneg_zero
  · intro c N hN; simp [chq_st]

theorem reshape_static (fx fy : ℝ → ℝ) (K : ℝ) (hfx : Nonneg fx) (hy : ∀ N : ℝ, 1 ≤ N → fy N ≤ K * fx N) :
    ReshapeClaims A r (st fx) (st fy) := by
  refine ⟨K, hfx, fun c => ?_, ⟨nonneg_zero, nonneg_zero, nonneg_zero, nonneg_zero⟩, hy, ?_⟩
  · rw [chq_st]; exact nonneg_zero
  · intro c N hN; simp [chq_st]

theorem add_static (fx fy fz : ℝ → ℝ) (K : ℝ) (hfx : Nonneg fx) (hfy : Nonneg fy)
    (hz : ∀ N : ℝ, 1 ≤ N → fz N ≤ K * (fx N + fy N)) : AddClaims A r (st fx) (st fy) (st fz) := by
  refine ⟨K, ⟨hfx, hfy⟩, fun c => ⟨?_, ?_⟩, ⟨nonneg_zero, nonneg_zero, nonneg_zero, nonneg_zero⟩, hz, ?_⟩
  · rw [chq_st]; exact nonneg_zero
  · rw [chq_st]; exact nonneg_zero
  · intro c N hN; simp [chq_st]

theorem relu_static (fx fy : ℝ → ℝ) (K : ℝ) (hfx : Nonneg fx) (hy : ∀ N : ℝ, 1 ≤ N → fy N ≤ K * fx N) :
    ReluClaims A r (st fx) (st fy) :=
  ⟨K, ⟨hfx, fun c => by rw [chq_st]; exact nonneg_zero⟩, fun c => by rw [chq_st]; exact nonneg_zero, hy,
    fun c N hN => by simp [chq_st]⟩

theorem stream_static (fx : ℝ → ℝ) (hfx : Nonneg fx) : StreamClaims A r (st fx) (st fx) :=
  ⟨st 0, 0, fun N _ => rfl, fun c N hN => by simp [chq_st],
    ⟨fun c => by rw [chq_st]; exact nonneg_zero, nonneg_zero, nonneg_zero⟩, fun N hN => ⟨rfl, rfl⟩,
    fun N hN => by simp [st], fun N hN => by simp [st]⟩

end TensorEngine.Rules.Bundles
