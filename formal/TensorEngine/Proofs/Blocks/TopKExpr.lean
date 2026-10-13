/- Top-k selections and gates of logits that are themselves piecewise expressions (round 4, T10): the logits of a
   trained router after an SGD step are piecewise (they depend on the step-0 selection), so the step-1 selection is a
   step of a piecewise expression. `selPE`, `gatePE`; the softmax-over-the-selected-set Jacobian `jacN` (Lipschitz) and
   its selection mixture `jacMix`, and `mixE`: a pseudo-Lipschitz function of (selection indicators, variables). -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.TopK

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX Programs.GenX.NonSmooth
open Limits (PseudoLipschitz)

variable {N d : ℕ}

/-- The difference node L₁ − L₂. -/
def diffE (L₁ L₂ : PExpr d) : PExpr d := .comp (fun x : Fin 2 → ℝ => x 0 + (-1) * x 1) ![L₁, L₂]

lemma eval_diffE (L₁ L₂ : PExpr d) (v : Fin d → ℝ) : (diffE L₁ L₂).eval v = L₁.eval v + (-1) * L₂.eval v := by
  simp [diffE, PExpr.eval]

lemma wf_diffE {L₁ L₂ : PExpr d} (h₁ : L₁.WF) (h₂ : L₂.WF) : (diffE L₁ L₂).WF := by
  refine ⟨(PLx.coord 0).add ((PLx.coord 1).const_mul (-1)), fun i => ?_⟩
  fin_cases i
  · exact h₁
  · exact h₂

lemma noKink_diffE {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {u : Ω → Fin d → ℝ} {L₁ L₂ : PExpr d}
    (h₁ : L₁.NoKinkAtom μ u) (h₂ : L₂.NoKinkAtom μ u) : (diffE L₁ L₂).NoKinkAtom μ u := by
  intro i
  fin_cases i
  · exact h₁
  · exact h₂

/-- The selection indicator of expert e from logit EXPRESSIONS L. -/
def selPE (k : ℕ) (L : Fin N → PExpr d) (e : Fin N) : PExpr d :=
  .step (.comp (fun c : Fin N → ℝ => ((k : ℝ) - 1 / 2) + (-1) * ∑ e' ∈ Finset.univ, c e')
    (fun e' => if e' = e then zeroE else .step (diffE (L e') (L e))))

lemma eval_selPE_inner (k : ℕ) (L : Fin N → PExpr d) (e : Fin N) (v : Fin d → ℝ) :
    (PExpr.comp (fun c : Fin N → ℝ => ((k : ℝ) - 1 / 2) + (-1) * ∑ e' ∈ Finset.univ, c e')
      (fun e' => if e' = e then zeroE else .step (diffE (L e') (L e)))).eval v
      = ((k : ℝ) - 1 / 2) + (-1) * (topCnt (fun a => (L a).eval v) e : ℝ) := by
  simp only [PExpr.eval]
  rw [← sum_steps_cnt (fun a => (L a).eval v) e]
  congr 2
  refine Finset.sum_congr rfl fun e' _ => ?_
  by_cases h : e' = e
  · simp only [if_pos h]
    rfl
  · simp only [if_neg h, PExpr.eval, eval_diffE]

lemma eval_selPE (k : ℕ) (L : Fin N → PExpr d) (e : Fin N) (v : Fin d → ℝ) :
    (selPE k L e).eval v = selInd k (fun a => (L a).eval v) e := by
  show heav (PExpr.eval _ v) = _
  rw [eval_selPE_inner, heav_half]
  simp [selInd, topSet]

lemma wf_selPE (k : ℕ) {L : Fin N → PExpr d} (hL : ∀ e, (L e).WF) (e : Fin N) : (selPE k L e).WF := by
  refine ⟨(PLx.const _).add ((PLx.sum _ fun i _ => PLx.coord i).const_mul (-1)), fun e' => ?_⟩
  by_cases h : e' = e
  · simp only [if_pos h]
    exact wf_zeroE
  · simp only [if_neg h]
    exact wf_diffE (hL e') (hL e)

lemma noKink_selPE {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (u : Ω → Fin d → ℝ) (k : ℕ)
    {L : Fin N → PExpr d} (hL : ∀ e, (L e).NoKinkAtom μ u) (e : Fin N)
    (hties : ∀ e', e' ≠ e → μ {ω | (L e').eval (u ω) + (-1) * (L e).eval (u ω) = 0} = 0) :
    (selPE k L e).NoKinkAtom μ u := by
  refine ⟨fun e' => ?_, ?_⟩
  · by_cases h : e' = e
    · simp only [if_pos h]
      exact noKink_zeroE _ _
    · simp only [if_neg h]
      refine ⟨noKink_diffE (hL e') (hL e), ?_⟩
      simp only [eval_diffE]
      exact hties e' h
  · have : {ω | (PExpr.comp (fun c : Fin N → ℝ => ((k : ℝ) - 1 / 2) + (-1) * ∑ e' ∈ Finset.univ, c e')
        (fun e' => if e' = e then zeroE else .step (diffE (L e') (L e)))).eval (u ω) = 0} = ∅ := by
      ext ω
      simp only [Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false]
      rw [eval_selPE_inner]
      exact half_ne _ _
    rw [this, measure_empty]

/-- The top-k gate of expert e (gate family h) from logit expressions L. -/
def gatePE (k : ℕ) (h : Finset (Fin N) → Fin N → (Fin N → ℝ) → ℝ) (L : Fin N → PExpr d) (e : Fin N) : PExpr d :=
  .comp (gateMix h e) (Fin.append (fun a => selPE k L a) L)

lemma eval_gatePE (k : ℕ) (h : Finset (Fin N) → Fin N → (Fin N → ℝ) → ℝ) (L : Fin N → PExpr d) (e : Fin N)
    (v : Fin d → ℝ) :
    (gatePE k h L e).eval v = h (topSet k (fun a => (L a).eval v)) e (fun a => (L a).eval v) := by
  rw [← gateMix_sel h k (fun a => (L a).eval v) e]
  show gateMix h e (fun i => (Fin.append (fun a => selPE k L a) L i).eval v) = _
  congr 1
  funext i
  refine Fin.addCases (fun a => ?_) (fun a => ?_) i
  · simp only [Fin.append_left, eval_selPE]
  · simp only [Fin.append_right]

lemma wf_gatePE (k : ℕ) {h : Finset (Fin N) → Fin N → (Fin N → ℝ) → ℝ}
    (hh : ∀ A e, ∃ C, ∀ r r', |h A e r - h A e r'| ≤ C * ‖r - r'‖) {L : Fin N → PExpr d} (hL : ∀ e, (L e).WF)
    (e : Fin N) : (gatePE k h L e).WF := by
  refine ⟨plx_gateMix h hh e, fun i => ?_⟩
  refine Fin.addCases (fun a => ?_) (fun a => ?_) i
  · simp only [Fin.append_left]
    exact wf_selPE k hL a
  · simp only [Fin.append_right]
    exact hL a

lemma noKink_gatePE {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (u : Ω → Fin d → ℝ) (k : ℕ)
    (h : Finset (Fin N) → Fin N → (Fin N → ℝ) → ℝ) {L : Fin N → PExpr d} (hL : ∀ e, (L e).NoKinkAtom μ u)
    (e : Fin N) (hties : ∀ a e', e' ≠ a → μ {ω | (L e').eval (u ω) + (-1) * (L a).eval (u ω) = 0} = 0) :
    (gatePE k h L e).NoKinkAtom μ u := by
  intro i
  refine Fin.addCases (fun a => ?_) (fun a => ?_) i
  · simp only [Fin.append_left]
    exact noKink_selPE μ u k hL a (hties a)
  · simp only [Fin.append_right]
    exact hL a

/-! ### Pseudo-Lipschitz functions of (selection indicators, variables) -/

/-- G evaluated at (the selection indicators s, the variables). -/
def mixE (G : (Fin (N + d) → ℝ) → ℝ) (s : Fin N → PExpr d) : PExpr d := .comp G (Fin.append s PExpr.var)

lemma eval_mixE (G : (Fin (N + d) → ℝ) → ℝ) (s : Fin N → PExpr d) (v : Fin d → ℝ) :
    (mixE G s).eval v = G (Fin.append (fun a => (s a).eval v) v) := by
  show G (fun i => (Fin.append s PExpr.var i).eval v) = _
  congr 1
  funext i
  refine Fin.addCases (fun a => ?_) (fun a => ?_) i
  · simp only [Fin.append_left]
  · simp only [Fin.append_right]
    rfl

lemma wf_mixE {G : (Fin (N + d) → ℝ) → ℝ} (hG : PLx G) {s : Fin N → PExpr d} (hs : ∀ a, (s a).WF) :
    (mixE G s).WF := by
  refine ⟨hG, fun i => ?_⟩
  refine Fin.addCases (fun a => ?_) (fun a => ?_) i
  · simp only [Fin.append_left]
    exact hs a
  · simp only [Fin.append_right]
    trivial

lemma noKink_mixE {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {u : Ω → Fin d → ℝ}
    (G : (Fin (N + d) → ℝ) → ℝ) {s : Fin N → PExpr d} (hs : ∀ a, (s a).NoKinkAtom μ u) :
    (mixE G s).NoKinkAtom μ u := by
  intro i
  refine Fin.addCases (fun a => ?_) (fun a => ?_) i
  · simp only [Fin.append_left]
    exact hs a
  · simp only [Fin.append_right]
    trivial

/-! ### The softmax-over-the-selected-set Jacobian -/

/-- ∂ gate_e' / ∂ r_e of the softmax over the selected set A: g_e' (δ_e'e − g_e) on A, 0 elsewhere. -/
def jacN (A : Finset (Fin N)) (e' e : Fin N) (r : Fin N → ℝ) : ℝ :=
  if e' ∈ A ∧ e ∈ A then normGate Real.exp A e' r * ((if e' = e then 1 else 0) - normGate Real.exp A e r) else 0

lemma plx_normGate_exp (A : Finset (Fin N)) (e : Fin N) : PLx (normGate Real.exp A e) := by
  refine ⟨Real.exp 1 * (2 * 1), 0, fun u u' => ?_⟩
  simpa using normGate_lip Real.exp Real.exp_pos zero_le_one log_exp_lip A e u u'

lemma PLx.sub {n : ℕ} {f g : (Fin n → ℝ) → ℝ} (hf : PLx f) (hg : PLx g) : PLx (fun v => f v - g v) := by
  have e : (fun v => f v - g v) = fun v => f v + (-1) * g v := by
    funext v
    ring
  rw [e]
  exact hf.add (hg.const_mul (-1))

lemma plx_jacN (A : Finset (Fin N)) (e' e : Fin N) : PLx (jacN A e' e) := by
  unfold jacN
  by_cases h : e' ∈ A ∧ e ∈ A
  · simp only [if_pos h]
    exact (plx_normGate_exp A e').mul ((PLx.const _).sub (plx_normGate_exp A e))
  · simp only [if_neg h]
    exact PLx.const 0

end TensorEngine.Blocks
