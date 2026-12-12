/- A sum read CLT at init pairs each summed coordinate with a slice-flip symmetric parameter whose draw cannot affect
   the inputs, including through stream carries, or with an input sliced by such a draw (`Proofs/Core/Slices.lean`).
   Trusted: the bound ops, blocks and draw laws. -/
import TensorEngine.Core.Coherence
import TensorEngine.Proofs.Core.Dependence
import TensorEngine.Proofs.Core.Slices
import TensorEngine.Rules.Read

namespace TensorEngine.Core.Coherence

open Dependence

universe u v

theorem decide_sound {ns : List Node} {cs : List Carry} {j : Nat} (h : (decide ns cs).1[j]? = some true) :
    ∃ n, ns[j]? = some n ∧
      ((wellFormed ns cs = true ∧ ∃ p, n.param = some p ∧ n.draw = true ∧ n.psum = true ∧ Independent.{u, v} ns cs n p) ∨
        (n.sums ≠ [] ∧ ∀ comp ∈ n.sums, ∃ i ax t p, (i, ax) ∈ comp ∧ n.ins[i]? = some t ∧
          Slices.Sliced.{u, v} ns cs t ax p ∧ n.param ≠ some p ∧ Independent.{u, v} ns cs (Slices.without n i) p ∧
          Slices.Drawn ns p)) := by
  obtain ⟨k, hk, hor⟩ : ∃ k, (List.range ns.length)[j]? = some k ∧
      (cltAt ns (analyse ns cs) k || (ns[k]?).any (Slices.sumAt (analyse ns cs) (Slices.facts ns cs (analyse ns cs)))) = true := by
    simpa [decide, List.getElem?_map] using h
  have hj : j < ns.length := by simpa using (List.getElem?_eq_some_iff.mp hk).1
  rw [List.getElem?_range hj] at hk
  cases hk
  rcases Bool.or_eq_true_iff.mp hor with hcl | hs
  · simp only [cltAt, Option.any_eq_true, Bool.and_eq_true] at hcl
    obtain ⟨n, hn, p, hp, hs, hf⟩ := hcl
    have facts := fresh_facts hf
    have hd := facts.2.1 n (List.mem_iff_getElem?.mpr ⟨j, hn⟩) hp
    exact ⟨n, hn, .inl ⟨facts.1, p, hp, hd.1, hs, fresh_independent hf⟩⟩
  · simp only [Option.any_eq_true] at hs
    obtain ⟨n, hn, hsum⟩ := hs
    exact ⟨n, hn, .inr (Slices.sumAt_sound hsum)⟩

open TensorEngine.Rules in
/-- `Cert.replay`'s override for an op whose coherence the core decides: no sum of it is read coherent. -/
theorem initCoherent_decided (op : OpInfo) (a : Assumptions) :
    initCoherent op { a with initCoherent := a.initCoherent.map ((op.outputName, []) :: ·) } = false ∧
      averagedCoherent op { a with initCoherent := a.initCoherent.map ((op.outputName, []) :: ·) } = false := by
  cases a.initCoherent <;> simp [initCoherent, averagedCoherent, coherentSummed, coherentEntry]

end TensorEngine.Core.Coherence
