/- Soundness of the derivation's chain of solves (`Core/Chain.lean`). -/
import TensorEngine.Proofs.Core.Cert
import TensorEngine.Proofs.Core.Pins
import TensorEngine.Proofs.Core.StepCoef

namespace TensorEngine.Core.Cert

private theorem checkedPin_ok {fault : Option Rejection} {pin : Checked String}
    (h : (checkedPin fault pin).toOption.isSome = true) :
    fault = none ∧ ∃ how, pin = .ok how := by
  cases pin <;> cases fault <;> simp [checkedPin, Except.bind, Except.toOption] at *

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

/-- No use fault: every parameter use carries a unique nonzero literal (`adUse`), and so does every parameter-free op
    that states one (`adFactor`). -/
theorem useFault_none {c : Cert} (h : useFault c = none) (g : GOp) (hg : g ∈ c.ops) :
    (g.param.isSome → ∃ a, AdamCompile.useLiteral g = some a ∧ a ≠ 0) ∧
    (g.param = none → g.fields.any (·.1 == "adFactor") → ∃ a, factorLiteral g = some a ∧ a ≠ 0) := by
  simp only [useFault, Option.map_eq_none_iff] at h
  have he := List.find?_eq_none.mp h g hg
  refine ⟨fun hp => ?_, fun hp hf => ?_⟩
  · simpa [hp, Option.any_eq_true] using he
  · simpa [hp, hf, Option.any_eq_true] using he

private theorem fault_none {c : Cert} (h : fault c = none) : unmet c = none ∧ useFault c = none := by
  simpa only [fault, Option.orElse_eq_or, Option.or_eq_none_iff] using h

/-- Every verdict of a solve, settled exponents, pins and bounds included, rests on the recipe and the uses
    (`fault`): a reported step, pin or bound implies both. -/
theorem settle_fault {prior : List Solved} {c : Cert} {l : Lift}
    (h : (∃ i : Nat, i ∈ (settle prior c l).settled) ∨ ∃ j : Nat, (settle prior c l).ubs[j]? = some none) :
    unmet c = none ∧ useFault c = none := by
  apply fault_none
  rcases h with ⟨i, hi⟩ | ⟨j, hj⟩
  · rcases List.mem_append.mp hi with step | pin
    · obtain ⟨_, hm, -⟩ := List.mem_map.mp step
      obtain ⟨hm, hok⟩ := List.mem_filter.mp hm
      obtain ⟨⟨_, n⟩, ht, rfl⟩ := List.mem_map.mp hm
      have hn' : n < c.lp.steps.length := (List.getElem?_eq_some_iff.mp (List.mem_zipIdx_iff_getElem?.mp ht)).1
      have hv : verdict c (splitsOf c (replays c)) (errors c) (fault c) (pinWhy prior c) n = none := by
        rw [verdict, prefixVerdict_congr (own' := (List.range c.lp.steps.length).map
          (stepVerdict c (splitsOf c (replays c)) (errors c) (fault c) (pinWhy prior c))) fun j hj => by
            simp [List.getD_eq_getElem?_getD, List.getElem?_range (show j < n + 1 by omega),
              List.getElem?_range (show j < c.lp.steps.length by omega)]]
        simpa using hok
      exact (verdict_none_lexMax c _ _ _ n hv).2.2.1
    · obtain ⟨_, hm, -⟩ := List.mem_map.mp pin
      obtain ⟨hm, hok⟩ := List.mem_filter.mp hm
      obtain ⟨p, _, rfl⟩ := List.mem_map.mp hm
      cases hf : fault c with
      | none => rfl
      | some e =>
        change (checkedPin (fault c) _).toOption.isSome = true at hok
        rw [hf] at hok
        exact absurd (checkedPin_ok hok).1 (by simp)
  · simp only [settle, List.getElem?_map] at hj
    by_cases hlt : j < c.ubs.length
    · simp only [List.getElem?_range hlt, Option.map_some, Option.some.injEq, Option.orElse_eq_or,
        Option.or_eq_none_iff] at hj
      exact (ubVerdict_none_bound c _ _ _ hj.1).1
    · rw [List.getElem?_eq_none (by simpa using hlt)] at hj
      cases hj

/-- Even an ordinary (non-product) step verdict needs a unique nonzero literal at every parameter use and at every
    parameter-free op that states one. No training or claim-name hypothesis. -/
theorem step_uses {prior : List Solved} {c : Cert} {l : Lift}
    {stated : Option Rat} {r : Checked Derived}
    (ok : let s := settle prior c l
          coefVerdict c.offMinima s.settled s.refusal s.pointFault stated r = none)
    (g : GOp) (hg : g ∈ c.ops) :
    (g.param.isSome → ∃ a, AdamCompile.useLiteral g = some a ∧ a ≠ 0) ∧
    (g.param = none → g.fields.any (·.1 == "adFactor") → ∃ a, factorLiteral g = some a ∧ a ≠ 0) := by
  obtain ⟨_,_,_,_,_,h⟩ := coefVerdict_sound ok
  exact useFault_none (fault_none h).2 g hg

#print axioms step_uses

/-- A settled exponent, a justified pin or a certified bound needs the same literals as a step coefficient
    (`step_uses`). -/
theorem settled_uses {prior : List Solved} {c : Cert} {l : Lift}
    (h : (∃ i : Nat, i ∈ (settle prior c l).settled) ∨ ∃ j : Nat, (settle prior c l).ubs[j]? = some none)
    (g : GOp) (hg : g ∈ c.ops) :
    (g.param.isSome → ∃ a, AdamCompile.useLiteral g = some a ∧ a ≠ 0) ∧
    (g.param = none → g.fields.any (·.1 == "adFactor") → ∃ a, factorLiteral g = some a ∧ a ≠ 0) :=
  useFault_none (settle_fault h).2 g hg

#print axioms settled_uses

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
    have hv : verdict c (splitsOf c (replays c)) (errors c) (fault c) (pinWhy ((chain cs).take k) c) n = none := by
      rw [verdict, prefixVerdict_congr (own' := (List.range c.lp.steps.length).map
        (stepVerdict c (splitsOf c (replays c)) (errors c) (fault c) (pinWhy ((chain cs).take k) c))) fun j hj => by
          simp [List.getD_eq_getElem?_getD, List.getElem?_range (show j < n + 1 by omega),
            List.getElem?_range (show j < c.lp.steps.length by omega)]]
      simpa using hok
    have hf := (verdict_none_lexMax c _ _ _ n hv).2.2.1
    have hv' : verdict c (splitsOf c (replays c)) (errors c) (unmet c) (pinWhy ((chain cs).take k) c) n = none := by
      rw [(fault_none hf).1]
      rwa [hf] at hv
    obtain ⟨hp, hcert⟩ := certified c n hv'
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
