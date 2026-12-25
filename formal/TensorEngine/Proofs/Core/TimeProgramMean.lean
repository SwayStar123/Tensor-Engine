/- Mean-dominated fixed memory. The covariance law read at the dominant moment matches the family's horizon at
   every regime, and `Input.susceptible` decides by Euler's identity whether it is an equality (joint match)
   or a bound (drift row alone, no diffusion issued). The law itself stays stated (`CENTRED_RESPONSE_LAW`). -/
import TensorEngine.Proofs.Core.TimeProgramPremises
import TensorEngine.Proofs.Schedules

namespace TensorEngine.Core.Time.Program

open TensorEngine.Rules Exp Forms

variable {i : Input} {o : Output} {r : Reading} {x : Exp}

/-- `susceptible` answers only for a readout homogeneous in its states (no co-scaled eps), by its total grade. -/
theorem susceptible_spec (i : Input) (g : Grade) :
    match i.susceptible g with
    | some true => g.1 + g.2 ≠ 0
    | some false => g.1 + g.2 = 0 ∧ i.entrywise
    | none => True := by
  unfold Input.susceptible readsGradient
  split_ifs <;> simp_all

/-- The decision is the Euler slope: every readout homogeneous of the step's total grade along its states' ray
    answers their common relative shift with slope zero where `susceptible` says false, and with a nonzero
    slope where it says true and the readout does not vanish there. -/
theorem susceptible_sound {g : Grade} {chi : Bool} (h : i.susceptible g = some chi) (φ : ℝ → ℝ → ℝ) (a b : ℝ)
    (hφ : ∀ t, 0 < t → φ (t * a) (t * b) = t ^ ((g.1 + g.2 : ℚ) : ℝ) * φ a b) :
    ∃ s, HasDerivAt (fun x => φ ((1 + x) * a) ((1 + x) * b)) s 0 ∧
      (chi = false → s = 0) ∧ (chi = true → φ a b ≠ 0 → s ≠ 0) := by
  refine ⟨_, sde_fixed_integrated_covariance_identity_holds.2.2.2 φ _ a b hφ, ?_, ?_⟩
  all_goals
    intro hc
    have spec := susceptible_spec i g
    rw [h, hc] at spec
  · simp [spec.1]
  · intro hv
    exact mul_ne_zero (by exact_mod_cast spec) hv

/-- A derived fixed-memory covariance meets the matching row at every dominant moment: the row's left side is
    the family's horizon B/D at the parameter's own batch and tokens. -/
theorem fixed_match (hs : ReadingSpec i r) (hf : i.fixed) (hd : ¬i.declared) (hm : regime i r.b ≠ .off)
    {c : Exp} (hc : r.cov = some c) (a : String) :
    (fixed_matching r.meanResponse c).get a = i.batch.get a - i.tokens.get a := by
  obtain ⟨a', _, _, _, _, p⟩ := hs
  have family : i.mean = moment_candidate i.noise i.tokens := by
    by_contra hne
    exact hm (by simp [regime, hd, hne])
  have cov : c = fixed_integrated_covariance (response i r a') r.b i.stepNoise (r.v.getD []) := by
    have cov := p.covariance
    rw [hc, ite_eq_right hd] at cov
    split at cov
    · exact Option.some.inj cov
    · exact absurd cov (Option.some_ne_none c)
  have mean : r.meanResponse = fixed_mean_response i.mean r.gain (filtered i r a') (response i r a') := by
    rw [p.mean, ite_eq_right hd, ite_eq_left (by simp [hf])]
  have state : (filtered i r a').get a = r.b.get a + 1 / 2 * (r.v.getD []).get a + r.gain.get a := by
    cases hv : r.v <;> simp [filtered, filtered_noise, hv, hf, get_plus, get_smul, get_nil]
  rw [mean, cov, family]
  simp only [fixed_matching, fixed_mean_response, fixed_integrated_covariance, moment_candidate, Input.stepNoise,
    get_plus, get_minus, get_smul, state]
  ring

/-- At the mean state the reading states what its covariance rests on: a vanishing response drops the covariance
    row and states the bound, an undecided one states the response. -/
theorem schedule_mean_state (h : Emitted i (schedule i) r x) :
    (i.atMean r.b r.g (some false) → r.cov = none ∧ .covarianceBound ∈ (schedule i).rests) ∧
    (i.atMean r.b r.g none → .noiseResponse ∈ (schedule i).rests) := by
  obtain ⟨_, _, _, _, _, p⟩ := h.spec
  have sub : r.rests ⊆ (schedule i).rests := fun _ ht => prefix_rest h (List.mem_append_left _ ht)
  refine ⟨fun hb => ⟨?_, sub (by simp [p.premises, whenP, hb])⟩, fun hn => sub (by simp [p.premises, whenP, hn])⟩
  have hd : ¬i.declared := by
    intro hd
    simp [Input.atMean, regime, hd] at hb
  rw [p.covariance, ite_eq_right hd]
  simp [hb]

/-- The only diffusion refused as bounded is the mean-dominated fixed-memory reading whose noise response
    vanishes: its lr meets the drift row alone (`schedule_lr` at `r.cov = none`). -/
theorem schedule_bounded (hu : (schedule i).diffusion = .error .bounded) :
    ∃ r x l, Emitted i (schedule i) r x ∧ (schedule i).lr = .ok l ∧ r.cov = none ∧
      i.atMean r.b r.g (some false) ∧ .covarianceBound ∈ (schedule i).rests := by
  rcases schedule_trace i with ⟨e, he, _, _, hs⟩ | ⟨_, _, _, _, _, ⟨_, _, hs⟩, _⟩ | ⟨r, x, h⟩
  · rw [hs] at hu
    cases hu
    exact he.elim
  · rw [hs] at hu
    cases hu
  have hq := h.fields.diffusion
  rw [hq] at hu
  cases hl : (schedule i).lr with
  | error e =>
    have lr := h.fields.lr
    rw [hl] at hu lr
    cases hu
    split at lr
    · cases lr
    split at lr <;> cases lr
  | ok l =>
    rw [hl] at hu
    obtain ⟨_, _, _, _, _, p⟩ := h.spec
    have joint_none : joint i r ∧ r.cov = none := by
      simp only [Except.bind] at hu
      split at hu
      · rename_i hj
        cases hc : r.cov <;> rw [hc] at hu <;> cases hu
        exact ⟨hj, rfl⟩
      · split at hu <;> cases hu
    obtain ⟨hj, hc⟩ := joint_none
    have hd : ¬i.declared := fun hd => by simpa [hc] using (h.complete hd).2
    have at_mean : i.atMean r.b r.g (some false) := by
      have j : r.v.isSome || i.fixed := by
        simp only [joint, Reading.limitOf, limit, hd] at hj
        cases hv : r.v <;> cases hf : i.fixed <;> simp [hv, hf] at hj ⊢
        split at hj <;> simp at hj
      have cov := p.covariance
      rw [hc, ite_eq_right hd] at cov
      by_contra hn
      simp [j, hn] at cov
    exact ⟨r, x, l, h, rfl, hc, at_mean, ((schedule_mean_state h).1 at_mean).2⟩

end TensorEngine.Core.Time.Program
