/- Soundness of the derivation's chain of solves (`Core/Chain.lean`). -/
import TensorEngine.Proofs.Core.Cert
import TensorEngine.Proofs.Core.Pins
import TensorEngine.Proofs.Core.StepCoef

namespace TensorEngine.Core.Cert

/-- Even with pins alone, the original point satisfies every recipe entry
    (including enabled desiderata and requires) and the shared lead check. -/
theorem settle_point {prior : List Solved} {c : Cert} {l : Lift}
    (h : (settle prior c l).pointFault = none) :
    ledFault c (replays c) (scales c (replays c) (exacts c)) = none ∧
    ∀ e ∈ entries c (replays c), ∃ what r, e = .ok (what, r) ∧ Solver.eval r.form c.lp.at ≤ r.bound := by
  change ((unmet c).orElse fun _ => useFault c) = none at h
  simp only [Option.orElse_eq_or, Option.or_eq_none_iff] at h
  have h := h.1
  refine ⟨unmet_led c h, fun e he => ?_⟩
  obtain ⟨rows, hr, feasible⟩ := unmet_none c h
  obtain ⟨what, r, rfl, hm⟩ := required_ok c _ rows hr e he
  refine ⟨what, r, rfl, ?_⟩
  have bound := feasible r (List.mem_map_of_mem (f := Prod.snd) hm)
  rw [Solver.evalR_cast] at bound
  exact_mod_cast bound

/-- Even an ordinary (non-product) step verdict needs a unique nonzero
    literal at every parameter use. No training or claim-name hypothesis. -/
theorem step_uses {prior : List Solved} {c : Cert} {l : Lift}
    {stated : Option Rat} {r : Checked Derived}
    (ok : let s := settle prior c l
          coefVerdict c.offMinima s.settled s.refusal s.pointFault stated r = none)
    (g : GOp) (hg : g ∈ c.ops) (hp : g.param.isSome) :
    ∃ a, AdamCompile.useLiteral g = some a ∧ a ≠ 0 := by
  obtain ⟨_,_,_,_,_,h⟩ := coefVerdict_sound ok
  change ((unmet c).orElse fun _ => useFault c) = none at h
  simp only [Option.orElse_eq_or, Option.or_eq_none_iff] at h
  have he := h.2
  simp only [useFault, Option.map_eq_none_iff] at he
  simpa [hp, Option.any_eq_true] using List.find?_eq_none.mp he g hg

#print axioms step_uses

private theorem checkedPin_ok {fault : Option Rejection} {pin : Checked String}
    (h : (checkedPin fault pin).toOption.isSome = true) :
    fault = none ∧ ∃ how, pin = .ok how := by
  cases pin <;> cases fault <;> simp [checkedPin, Except.bind, Except.toOption] at *

private theorem chain_length (cs : List (Cert × Lift)) : (chain cs).length = cs.length := by
  induction cs using List.reverseRec with
  | nil => rfl
  | append_singleton cs c ih =>
    have step : chain (cs ++ [c]) = chain cs ++ [settle (chain cs) c.1 c.2] := by simp [chain]
    simp [step, ih]

/-- Each solve sees just its strict prefix, never its own or a later verdict. -/
private theorem chain_at {cs : List (Cert × Lift)} {k : Nat} {s : Solved} (hs : (chain cs)[k]? = some s) :
    ∃ c l, cs[k]? = some (c, l) ∧ s = settle ((chain cs).take k) c l := by
  induction cs using List.reverseRec with
  | nil => simp [chain] at hs
  | append_singleton cs c ih =>
    have step : chain (cs ++ [c]) = chain cs ++ [settle (chain cs) c.1 c.2] := by simp [chain]
    rw [step] at hs ⊢
    by_cases hk : k < (chain cs).length
    · rw [List.take_append_of_le_length hk.le]
      rw [List.getElem?_append_left (by simpa [chain_length] using hk)]
      exact ih (by rwa [List.getElem?_append_left hk] at hs)
    · have hlt := (List.getElem?_eq_some_iff.mp hs).1
      simp only [List.length_append, List.length_singleton] at hlt
      have he : k = (chain cs).length := by omega
      rw [he, List.getElem?_append_right le_rfl, Nat.sub_self] at hs
      rw [he, List.take_append_length]
      refine ⟨c.1, c.2, ?_, (Option.some.inj hs).symm⟩
      simp [chain_length]

/-- Across *all* returned solves, including unrelated steps and earlier factors of product pins:
    one record of global, op-local and scoped statements and decisions. `chain_sound` applies to this very list. -/
theorem checkedChain_records {cs : List (Cert × Lift)} {ss : List Solved} (h : checkedChain cs = .ok ss) :
    ss = chain cs ∧ (∀ s ∈ ss, RecordsValid s.cert) ∧
      ∀ s ∈ ss, ∀ t ∈ ss, obligations s.cert = obligations t.cert := by
  unfold checkedChain at h
  split at h
  · cases h
  rename_i checked
  have records : ∀ p ∈ cs, RecordsValid p.1 := by
    have hc : cs.all (fun p => validRecords p.1) = true := by simpa using checked
    exact fun p hp => validRecords_sound (List.all_eq_true.mp hc p hp)
  split at h
  · rename_i valid
    cases h
    refine ⟨rfl, ?_⟩
    have mem : ∀ s ∈ chain cs, ∃ l, (s.cert, l) ∈ cs := by
      intro s hs
      obtain ⟨k, hk⟩ := List.mem_iff_getElem?.mp hs
      obtain ⟨c, l, hc, rfl⟩ := chain_at hk
      exact ⟨l, List.mem_iff_getElem?.mpr ⟨k, hc⟩⟩
    constructor
    · intro s hs
      obtain ⟨l, hl⟩ := mem s hs
      exact records _ hl
    intro s hs t ht
    obtain ⟨l, hl⟩ := mem s hs
    obtain ⟨m, hm⟩ := mem t ht
    cases cs with
    | nil => simp at hl
    | cons p ps =>
      change ((p :: ps).all fun q => obligations q.1 == obligations p.1) = true at valid
      have he := List.all_eq_true.mp valid
      exact (beq_iff_eq.mp (he _ hl)).trans (beq_iff_eq.mp (he _ hm)).symm
  · cases h

/-- Every settled coefficient has a justification in the derivation up to this solve. For a step, both
    lexicographic maxima include the target, with precisely the pins read by the closure fixed.
    In a what-if, settled means conditional on the accepted families, not a strict verdict. -/
theorem chain_sound {cs : List (Cert × Lift)} {k i : Nat} {s : Solved}
    (hs : (chain cs)[k]? = some s) (hi : i ∈ s.settled) :
    ∃ l, cs[k]? = some (s.cert, l) ∧ (Given s.cert i ∨ Product ((chain cs).take k) s.cert i ∨
      ∃ n pins, (∃ t, s.cert.lp.steps[n]? = some t ∧ t.target = i ∧
        i ∈ (sub s.cert (splitsOf s.cert (replays s.cert)) (masked s.cert.lp.rows (errors s.cert)) n).order) ∧
        pins = pinReads s.cert (splitsOf s.cert (replays s.cert)) n ∧ pins ⊆ s.cert.lp.pins ∧
        (∀ p ∈ pins, Given s.cert p ∨ Product ((chain cs).take k) s.cert p) ∧ Certified s.cert n pins) := by
  obtain ⟨c, l, hc, rfl⟩ := chain_at hs
  refine ⟨l, hc, ?_⟩
  rcases List.mem_append.mp hi with step | pin
  · obtain ⟨_, hm, rfl⟩ := List.mem_map.mp step
    obtain ⟨hm, hok⟩ := List.mem_filter.mp hm
    obtain ⟨⟨t, n⟩, ht, rfl⟩ := List.mem_map.mp hm
    have hn' : n < c.lp.steps.length := (List.getElem?_eq_some_iff.mp (List.mem_zipIdx_iff_getElem?.mp ht)).1
    have hv : verdict c (splitsOf c (replays c)) (errors c) (unmet c) (pinWhy ((chain cs).take k) c) n = none := by
      rw [verdict, prefixVerdict_congr (own' := (List.range c.lp.steps.length).map
        (stepVerdict c (splitsOf c (replays c)) (errors c) (unmet c) (pinWhy ((chain cs).take k) c))) fun j hj => by
          simp [List.getD_eq_getElem?_getD, List.getElem?_range (show j < n + 1 by omega),
            List.getElem?_range (show j < c.lp.steps.length by omega)]]
      simpa using hok
    obtain ⟨hp, hcert⟩ := certified c n hv
    have hn : c.lp.steps[n]? = some t := List.mem_zipIdx_iff_getElem?.mp ht
    obtain ⟨u, hu, hm⟩ := hcert.1
    have hu' : u = t := Option.some.inj (hu.symm.trans hn)
    refine Or.inr (Or.inr ⟨n, pinReads c (splitsOf c (replays c)) n, ⟨t, hn, rfl, hu' ▸ hm⟩, rfl,
      fun p h => (List.mem_filter.mp h).1, fun p h => pinWhy_none (hp p h), hcert⟩)
  · obtain ⟨_, hm, rfl⟩ := List.mem_map.mp pin
    obtain ⟨hm, hok⟩ := List.mem_filter.mp hm
    obtain ⟨p, _, rfl⟩ := List.mem_map.mp hm
    obtain ⟨_, how, hj⟩ := checkedPin_ok hok
    exact (justify_ok hj).imp_right Or.inl

end TensorEngine.Core.Cert
