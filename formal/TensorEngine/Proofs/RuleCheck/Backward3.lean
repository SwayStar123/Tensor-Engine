/- Soundness of the model's backward rule for `concat`, and graph-level soundness of the backward pass (reverse
   order: a tensor's gradient sums the contributions of the ops that read it, each computed from the op's output
   gradient). -/
import TensorEngine.Proofs.RuleCheck.BackwardBasic
import TensorEngine.Proofs.RuleCheck.Present

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 2000000

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

theorem upper_div_lower {q1 q2 : ℝ → ℝ} {e1 e2 : Exp} (h1 : Upper A r q1 e1) (h2 : Lower A r q2 e2)
    (n1 : Nonneg q1) : Upper A r (fun N => q1 N / q2 N) (e1.sub e2) := by
  obtain ⟨C, hC0, hC⟩ := upper_nonneg_const h1
  obtain ⟨c, hc, hcq⟩ := h2
  refine ⟨C / c, fun N hN => ?_⟩
  have hN0 : 0 < N := by linarith
  have hp : 0 < c * N ^ (2 * val A r e2) := mul_pos hc (Real.rpow_pos_of_pos hN0 _)
  have hq2 : 0 < q2 N := lt_of_lt_of_le hp (hcq N hN)
  calc q1 N / q2 N ≤ q1 N / (c * N ^ (2 * val A r e2)) := div_le_div_of_nonneg_left (n1 N hN) hp (hcq N hN)
    _ ≤ (C * N ^ (2 * val A r e1)) / (c * N ^ (2 * val A r e2)) := div_le_div_of_nonneg_right (hC N hN) hp.le
    _ = C / c * N ^ (2 * val A r (e1.sub e2)) := by
        rw [val_sub, show 2 * (val A r e1 - val A r e2) = 2 * val A r e1 - 2 * val A r e2 by ring,
          Real.rpow_sub hN0]; field_simp

/-! ### graph-level soundness of the backward pass -/

/-- One op of the backward pass, abstractly: the tensors it reads, the tensor it writes, and its rule from the
    output's gradient exponent to one optional exponent per input slot (the model's `backward`). -/
structure BNode where
  inputs : List Nat
  output : Nat
  rule : Exp → List (Option Exp)

/-- The contributions of one op to tensor t's gradient: its rule's entries for the slots that read t (none if the op's
    output has no gradient). -/
def bcontrib (G : Nat → Option Exp) (nd : BNode) (t : Nat) : List Exp :=
  match G nd.output with
  | none => []
  | some g => (nd.inputs.zip (nd.rule g)).filterMap fun (j, c) => if j = t then c else none

theorem mem_inputs_of_bcontrib {G : Nat → Option Exp} {nd : BNode} {t : Nat} {e : Exp} (h : e ∈ bcontrib G nd t) :
    t ∈ nd.inputs := by
  unfold bcontrib at h
  cases hg : G nd.output with
  | none => rw [hg] at h; simp at h
  | some g =>
    rw [hg] at h
    obtain ⟨⟨j, c⟩, hjc, hf⟩ := List.mem_filterMap.mp h
    simp only at hf
    split_ifs at hf with hj
    · subst hj; exact (List.of_mem_zip hjc).1

theorem output_some_of_bcontrib {G : Nat → Option Exp} {nd : BNode} {t : Nat} {e : Exp}
    (h : e ∈ bcontrib G nd t) : ∃ g, G nd.output = some g := by
  unfold bcontrib at h
  cases hg : G nd.output with
  | none => rw [hg] at h; simp at h
  | some g => exact ⟨g, rfl⟩

theorem upperSum_of_mem {q : ℝ → ℝ} {e : Exp} {ts : List Exp} (h : Upper A r q e) (he : e ∈ ts) :
    UpperSum A r q ts := by
  obtain ⟨C, hC0, hC⟩ := upper_nonneg_const h
  refine ⟨C, fun N hN => (hC N hN).trans (mul_le_mul_of_nonneg_left ?_ hC0)⟩
  exact List.single_le_sum (fun y hy => by
    obtain ⟨u, _, rfl⟩ := List.mem_map.mp hy
    exact Real.rpow_nonneg (by linarith) _) _ (List.mem_map.mpr ⟨e, he, rfl⟩)

theorem upperSum_sum_flatMap {α : Type} (L : List α) (qc : α → ℝ → ℝ) (f : α → List Exp)
    (h : ∀ x ∈ L, UpperSum A r (qc x) (f x)) (n : ∀ x ∈ L, Nonneg (qc x)) :
    UpperSum A r (fun N => (L.map fun x => qc x N).sum) (L.flatMap f) := by
  induction L with
  | nil => exact upperSum_nil fun N _ => by simp
  | cons x L ih =>
    have := upperSum_append (h x List.mem_cons_self) (ih (fun y hy => h y (List.mem_cons_of_mem _ hy))
      (fun y hy => n y (List.mem_cons_of_mem _ hy))) (q := fun N => ((x :: L).map fun x => qc x N).sum)
      (fun N _ => by simp)
    simpa [List.flatMap_cons] using this

/-- The backward pass's gradient exponents: tensor t's is the max of its seeds (the loss inputs: O(1)) and of the
    contributions of the ops reading it (`solve._backward`). -/
def BackwardConsistent (nodes : List BNode) (seed : Nat → List Exp) (G : Nat → Option Exp) : Prop :=
  ∀ t, G t = maxList (seed t ++ nodes.flatMap (bcontrib G · t))

/-- **Graph soundness of the backward pass.** Ops read only earlier tensors (`htopo`); a tensor's gradient is at
    most a constant times its seed plus the sum of the contributions of the ops reading it (`hsum`, the chain rule:
    the gradient is the sum of the vector-Jacobian products, ms(Σ_k v_k) ≤ m Σ_k ms(v_k)); an op that contributes
    nothing to t contributes a zero quantity (`hzero`); every op is locally sound (`hloc`: if its output gradient has
    the scale g, each contribution has the scale its rule computes, the per-op `backward_*_sound` theorems); the
    seeds have their scales. Then every tensor's gradient has the scale the backward pass computes. -/
theorem backward_graph_sound (hr : ∀ a, 0 ≤ r a) (nodes : List BNode) (seed : Nat → List Exp)
    (G : Nat → Option Exp) (hG : BackwardConsistent nodes seed G)
    (htopo : ∀ nd ∈ nodes, ∀ j ∈ nd.inputs, j < nd.output)
    (q : Nat → ℝ → ℝ) (seedQ : Nat → ℝ → ℝ) (qc : BNode → Nat → ℝ → ℝ) (K : ℝ)
    (hsum : ∀ t (N : ℝ), 1 ≤ N → q t N ≤ K * (seedQ t N + (nodes.map fun nd => qc nd t N).sum))
    (hseed : ∀ t, UpperSum A r (seedQ t) (seed t)) (nseed : ∀ t, Nonneg (seedQ t))
    (nqc : ∀ nd t, Nonneg (qc nd t))
    (hzero : ∀ nd ∈ nodes, ∀ t, bcontrib G nd t = [] → ∀ N : ℝ, 1 ≤ N → qc nd t N = 0)
    (hloc : ∀ nd ∈ nodes, ∀ g, G nd.output = some g → Upper A r (q nd.output) g →
      ∀ t, ∀ e ∈ bcontrib G nd t, Upper A r (qc nd t) e) :
    ∀ t e, G t = some e → Upper A r (q t) e := by
  -- a bound above every op's output
  let B : Nat := (nodes.map BNode.output).foldr Nat.max 0 + 1
  have hB : ∀ nd ∈ nodes, nd.output < B := by
    intro nd hnd
    have : nd.output ≤ (nodes.map BNode.output).foldr Nat.max 0 := by
      have key : ∀ (l : List Nat) (x : Nat), x ∈ l → x ≤ l.foldr Nat.max 0 := by
        intro l
        induction l with
        | nil => simp
        | cons y l ih =>
          intro x hx
          simp only [List.foldr_cons]
          rcases List.mem_cons.mp hx with rfl | hx
          · exact Nat.le_max_left _ _
          · exact le_trans (ih x hx) (Nat.le_max_right _ _)
      exact key _ _ (List.mem_map.mpr ⟨nd, hnd, rfl⟩)
    omega
  -- strong induction on B - t
  suffices hP : ∀ (n t : Nat), B - t = n → ∀ e, G t = some e → Upper A r (q t) e from fun t e he => hP _ t rfl e he
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro t ht e he
    -- every contribution to t is sound
    have hcon : ∀ nd ∈ nodes, UpperSum A r (qc nd t) (bcontrib G nd t) := by
      intro nd hnd
      by_cases hemp : bcontrib G nd t = []
      · rw [hemp]; exact upperSum_nil fun N hN => (hzero nd hnd t hemp N hN).le
      · obtain ⟨c, hc⟩ := List.exists_mem_of_ne_nil _ hemp
        obtain ⟨g, hg⟩ := output_some_of_bcontrib hc
        have hlt : t < nd.output := htopo nd hnd t (mem_inputs_of_bcontrib hc)
        have hout : Upper A r (q nd.output) g := ih (B - nd.output) (by have := hB nd hnd; omega) nd.output rfl g hg
        exact upperSum_of_mem (hloc nd hnd g hg hout t c hc) hc
    have hall : UpperSum A r (fun N => seedQ t N + (nodes.map fun nd => qc nd t N).sum)
        (seed t ++ nodes.flatMap (bcontrib G · t)) :=
      upperSum_append (hseed t) (upperSum_sum_flatMap nodes (fun nd => qc nd t) (bcontrib G · t) hcon
        (fun nd _ => nqc nd t)) (fun N _ => le_refl _)
    have hq : UpperSum A r (q t) (seed t ++ nodes.flatMap (bcontrib G · t)) :=
      upperSum_of_le hall K (hsum t) (fun N hN => add_nonneg (nseed t N hN)
        (List.sum_nonneg fun y hy => by
          obtain ⟨nd, _, rfl⟩ := List.mem_map.mp hy
          exact nqc nd t N hN))
    exact upper_of_upperSum hr hq (by rw [← hG t]; exact he)

end TensorEngine.Rules
