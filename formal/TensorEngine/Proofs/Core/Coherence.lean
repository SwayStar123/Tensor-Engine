/- A sum read CLT at init pairs each summed coordinate with a slice-flip symmetric parameter whose draw cannot affect
   the inputs, including through stream carries, or with an input sliced by such a draw (`Proofs/Core/Slices.lean`);
   with one-coordinate slices the sum reads CLT on both sides (`exact_sound`).
   Trusted: the bound ops, blocks and draw laws. -/
import TensorEngine.Core.Coherence
import TensorEngine.Proofs.Core.Dependence
import TensorEngine.Proofs.Core.Slices
import TensorEngine.Rules.Read

namespace TensorEngine.Core.Coherence

open Dependence

universe u v

private theorem clt_sound {ns : List Node} {cs : List Carry} {j : Nat} (h : cltAt ns (analyse ns cs) j = true) :
    ∃ n, ns[j]? = some n ∧ wellFormed ns cs = true ∧ ∃ p, n.param = some p ∧ n.draw = true ∧ n.psum = true ∧
      Independent.{u, v} ns cs n p := by
  simp only [cltAt, Option.any_eq_true, Bool.and_eq_true] at h
  obtain ⟨n, hn, p, hp, hs, hf⟩ := h
  have facts := fresh_facts hf
  have hd := facts.2.1 n (List.mem_iff_getElem?.mpr ⟨j, hn⟩) hp
  exact ⟨n, hn, facts.1, p, hp, hd.1, hs, fresh_independent hf⟩

private theorem decided_sound {single : Bool} {ns : List Node} {cs : List Carry} {j : Nat}
    (h : (cltAt ns (analyse ns cs) j || (ns[j]?).any
      (Slices.slicedSum single (analyse ns cs) (Slices.facts ns cs (analyse ns cs)))) = true) :
    ∃ n, ns[j]? = some n ∧
      ((wellFormed ns cs = true ∧ ∃ p, n.param = some p ∧ n.draw = true ∧ n.psum = true ∧ Independent.{u, v} ns cs n p) ∨
        (n.sums ≠ [] ∧ ∀ comp ∈ n.sums, ∃ i ax t p b, (i, ax) ∈ comp ∧ n.ins[i]? = some t ∧
          Slices.Sliced.{u, v} ns cs t ax p b ∧ (single = true → b = 1) ∧ n.param ≠ some p ∧
          Independent.{u, v} ns cs (Slices.without n i) p ∧ Slices.Drawn ns p)) := by
  rcases Bool.or_eq_true_iff.mp h with hcl | hs
  · obtain ⟨n, hn, hw⟩ := clt_sound hcl
    exact ⟨n, hn, .inl hw⟩
  · simp only [Option.any_eq_true] at hs
    obtain ⟨n, hn, hsum⟩ := hs
    exact ⟨n, hn, .inr (Slices.slicedSum_sound hsum)⟩

private theorem op_at {f : Nat → Bool} {ns : List Node} {j : Nat}
    (h : ((List.range ns.length).map f)[j]? = some true) : f j = true := by
  obtain ⟨k, hk, hf⟩ : ∃ k, (List.range ns.length)[j]? = some k ∧ f k = true := by
    simpa [List.getElem?_map] using h
  have hj : j < ns.length := by simpa using (List.getElem?_eq_some_iff.mp hk).1
  rw [List.getElem?_range hj] at hk
  cases hk
  exact hf

theorem decide_sound {ns : List Node} {cs : List Carry} {j : Nat} (h : (decide ns cs).1[j]? = some true) :
    ∃ n, ns[j]? = some n ∧
      ((wellFormed ns cs = true ∧ ∃ p, n.param = some p ∧ n.draw = true ∧ n.psum = true ∧ Independent.{u, v} ns cs n p) ∨
        (n.sums ≠ [] ∧ ∀ comp ∈ n.sums, ∃ i ax t p b, (i, ax) ∈ comp ∧ n.ins[i]? = some t ∧
          Slices.Sliced.{u, v} ns cs t ax p b ∧ n.param ≠ some p ∧ Independent.{u, v} ns cs (Slices.without n i) p ∧
          Slices.Drawn ns p)) := by
  obtain ⟨n, hn, hn'⟩ := decided_sound (single := false) (op_at h)
  refine ⟨n, hn, hn'.imp_right fun ⟨hne, hall⟩ => ⟨hne, fun comp hc => ?_⟩⟩
  obtain ⟨i, ax, t, p, b, h1, h2, h3, -, h5, h6, h7⟩ := hall comp hc
  exact ⟨i, ax, t, p, b, h1, h2, h3, h5, h6, h7⟩

/-- Every slice is of one-coordinate classes: the sum's terms are single, so it reads CLT on both sides. -/
theorem exact_sound {ns : List Node} {cs : List Carry} {j : Nat} (h : (decide ns cs).2.1[j]? = some true) :
    ∃ n, ns[j]? = some n ∧
      ((wellFormed ns cs = true ∧ ∃ p, n.param = some p ∧ n.draw = true ∧ n.psum = true ∧ Independent.{u, v} ns cs n p) ∨
        (n.sums ≠ [] ∧ ∀ comp ∈ n.sums, ∃ i ax t p, (i, ax) ∈ comp ∧ n.ins[i]? = some t ∧
          Slices.Sliced.{u, v} ns cs t ax p 1 ∧ n.param ≠ some p ∧ Independent.{u, v} ns cs (Slices.without n i) p ∧
          Slices.Drawn ns p)) := by
  obtain ⟨n, hn, hn'⟩ := decided_sound (single := true) (op_at h)
  refine ⟨n, hn, hn'.imp_right fun ⟨hne, hall⟩ => ⟨hne, fun comp hc => ?_⟩⟩
  obtain ⟨i, ax, t, p, b, h1, h2, h3, hb, h5, h6, h7⟩ := hall comp hc
  obtain rfl := hb rfl
  exact ⟨i, ax, t, p, h1, h2, h3, h5, h6, h7⟩

open TensorEngine.Rules in
/-- `Cert.replay`'s override for an op whose coherence the core decides: no sum of it is read coherent. -/
theorem initCoherent_decided (op : OpInfo) (a : Assumptions) :
    initCoherent op { a with initCoherent := a.initCoherent.map ((op.outputName, []) :: ·) } = false ∧
      averagedCoherent op { a with initCoherent := a.initCoherent.map ((op.outputName, []) :: ·) } = false := by
  cases a.initCoherent <;> simp [initCoherent, averagedCoherent, coherentSummed, coherentEntry]

end TensorEngine.Core.Coherence
