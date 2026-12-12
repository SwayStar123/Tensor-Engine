/- A sum read CLT at init pairs each summed coordinate with a slice-flip symmetric parameter whose draw cannot affect
   the inputs, including through stream carries. Trusted: the bound ops, blocks and draw laws. -/
import TensorEngine.Core.Coherence
import TensorEngine.Proofs.Core.Dependence
import TensorEngine.Rules.Read

namespace TensorEngine.Core.Coherence

open Dependence

theorem decide_sound {ns : List Node} {cs : List Carry} {j : Nat} (h : (decide ns cs).1[j]? = some true) :
    wellFormed ns cs = true ∧ ∃ n p, ns[j]? = some n ∧ n.param = some p ∧ n.draw = true ∧ n.psum = true ∧
      Independent ns cs n p := by
  obtain ⟨k, hk, hcl⟩ : ∃ k, (List.range ns.length)[j]? = some k ∧ cltAt ns (analyse ns cs) k = true := by
    simpa [decide, List.getElem?_map] using h
  have hj : j < ns.length := by simpa using (List.getElem?_eq_some_iff.mp hk).1
  rw [List.getElem?_range hj] at hk
  cases hk
  simp only [cltAt, Option.any_eq_true, Bool.and_eq_true] at hcl
  obtain ⟨n, hn, p, hp, hs, hf⟩ := hcl
  have facts := fresh_facts hf
  have hd := facts.2.1 n (List.mem_iff_getElem?.mpr ⟨j, hn⟩) hp
  exact ⟨facts.1, n, p, hn, hp, hd.1, hs, fresh_independent hf⟩

open TensorEngine.Rules in
/-- `Cert.replay`'s override for an op whose coherence the core decides: no sum of it is read coherent. -/
theorem initCoherent_decided (op : OpInfo) (a : Assumptions) :
    initCoherent op { a with initCoherent := a.initCoherent.map ((op.outputName, []) :: ·) } = false ∧
      averagedCoherent op { a with initCoherent := a.initCoherent.map ((op.outputName, []) :: ·) } = false := by
  cases a.initCoherent <;> simp [initCoherent, averagedCoherent, coherentSummed, coherentEntry]

end TensorEngine.Core.Coherence
