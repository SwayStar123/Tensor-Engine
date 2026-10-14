/- An abstract derivative lemma for the forward pivots with a nonsingular Gram matrix.

   If the limit input of a use u is, at every row of a one-parameter family of rows τ ↦ ξ_τ, a fixed linear combination
   (coefficients β, the relation of `limit_span_of_pivot_zero`) of the limit inputs of the earlier uses of its class; if
   the earlier uses outside a list idx 0, ..., idx (b − 1) have inputs constant along the family; and if the inputs of
   u and of the listed uses are act(H_b'(τ)) with H_b' differentiable at 0, then differentiating the relation at τ = 0
   gives act'(H_b(0)) H_b'(0) − Σ_(b'' < b) β_(idx b'') act'(H_b''(0)) H_b''(0)' = 0. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Topology.Algebra.Module.ModuleTopology

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch

lemma span_deriv {u : ℕ} (I : ℝ → ℕ → ℝ) (cl : ℕ → Prop) [DecidablePred cl] (β : ℕ → ℝ) (idx : ℕ → ℕ) (b : ℕ)
    (act dact : ℝ → ℝ) (hact : ∀ x, HasDerivAt act (dact x) x)
    (hβ : ∀ τ, I τ u = ∑ s : Fin u, if cl s then β s * I τ s else 0)
    (hidx_lt : ∀ b'' < b, idx b'' < u) (hidx_cl : ∀ b'' < b, cl (idx b''))
    (hidx_inj : ∀ b₁ b₂, b₁ < b → b₂ < b → idx b₁ = idx b₂ → b₁ = b₂)
    (hconst : ∀ s : Fin u, cl s → (∀ b'' < b, (s : ℕ) ≠ idx b'') → ∀ τ, I τ s = I 0 s)
    (Hf : ℕ → ℝ → ℝ) (hI : ∀ b'' < b, ∀ τ, I τ (idx b'') = act (Hf b'' τ))
    (hIu : ∀ τ, I τ u = act (Hf b τ)) (hd : ℕ → ℝ) (hH : ∀ b'' ≤ b, HasDerivAt (Hf b'') (hd b'') 0) :
    dact (Hf b 0) * hd b - ∑ b'' ∈ range b, β (idx b'') * (dact (Hf b'' 0) * hd b'') = 0 := by
  -- the relation along the family
  have hpt : ∀ τ (s : Fin u), (if cl s then β s * I τ s else 0)
      = (if cl s then β s * I 0 s else 0) + ∑ b'' ∈ range b,
        (if (s : ℕ) = idx b'' then β (idx b'') * (I τ (idx b'') - I 0 (idx b'')) else 0) := by
    intro τ s
    by_cases hcs : cl s
    · rw [if_pos hcs, if_pos hcs]
      by_cases hex : ∃ b'' < b, (s : ℕ) = idx b''
      · obtain ⟨b1, hb1, hs1⟩ := hex
        rw [Finset.sum_eq_single b1]
        · rw [if_pos hs1, ← hs1]
          have : (⟨idx b1, hidx_lt b1 hb1⟩ : Fin u) = s := Fin.ext hs1.symm
          ring
        · intro b2 hb2 hne
          have hb2' := mem_range.1 hb2
          rw [if_neg]
          intro h
          exact hne (hidx_inj b2 b1 hb2' hb1 (h.symm.trans hs1))
        · intro h; exact absurd (mem_range.2 hb1) h
      · push_neg at hex
        rw [hconst s hcs hex τ, Finset.sum_eq_zero, add_zero]
        intro b2 hb2
        rw [if_neg (hex b2 (mem_range.1 hb2))]
    · rw [if_neg hcs, if_neg hcs, zero_add, Finset.sum_eq_zero]
      intro b2 hb2
      have hb2' := mem_range.1 hb2
      rw [if_neg]
      intro h
      apply hcs
      have : cl (idx b2) := hidx_cl b2 hb2'
      rwa [← h] at this
  have hrel : ∀ τ, act (Hf b τ) = act (Hf b 0) + ∑ b'' ∈ range b, β (idx b'') * (act (Hf b'' τ) - act (Hf b'' 0)) := by
    intro τ
    have h1 := hβ τ
    have h0 := hβ 0
    rw [hIu] at h1 h0
    rw [h1]
    simp only [Finset.sum_congr rfl fun s _ => hpt τ s, Finset.sum_add_distrib]
    rw [← h0]
    congr 1
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun b'' hb'' => ?_
    have hb2 := mem_range.1 hb''
    rw [Finset.sum_eq_single ⟨idx b'', hidx_lt b'' hb2⟩]
    · simp only [if_true]
      rw [hI b'' hb2, hI b'' hb2]
    · intro s _ hs
      rw [if_neg]
      intro h
      exact hs (Fin.ext h)
    · intro h; exact absurd (mem_univ _) h
  -- differentiate
  have hF : HasDerivAt (fun τ => act (Hf b τ) - ∑ b'' ∈ range b, β (idx b'') * act (Hf b'' τ))
      (dact (Hf b 0) * hd b - ∑ b'' ∈ range b, β (idx b'') * (dact (Hf b'' 0) * hd b'')) 0 := by
    refine HasDerivAt.sub ?_ (HasDerivAt.fun_sum fun b'' hb'' => ?_)
    · exact (hact (Hf b 0)).comp_of_eq 0 (hH b le_rfl) rfl
    · have hb2 := mem_range.1 hb''
      exact ((hact (Hf b'' 0)).comp_of_eq 0 (hH b'' hb2.le) rfl).const_mul _
  have hconst' : (fun τ => act (Hf b τ) - ∑ b'' ∈ range b, β (idx b'') * act (Hf b'' τ))
      = fun _ => act (Hf b 0) - ∑ b'' ∈ range b, β (idx b'') * act (Hf b'' 0) := by
    funext τ
    rw [hrel τ]
    simp only [mul_sub, Finset.sum_sub_distrib]
    ring
  rw [hconst'] at hF
  exact ((hasDerivAt_const (0 : ℝ) _).unique hF).symm

end TensorEngine.Programs.AdamBatch
