/- Exact trainer guard. The two banks share both the normalized learning
   rate and the clock; their retention factors are identical in storage. -/
import TensorEngine.Core.AdamSupport
import TensorEngine.Proofs.Core.AdamCompileExec
import TensorEngine.Proofs.TrainedSupport.ScheduledRays
import TensorEngine.Proofs.Core.Divisor

noncomputable section

namespace TensorEngine.Core.AdamCompile.Plan

open Programs.AdamNet

variable {p : Plan}

/-- Precisely the bad-rate test on the bound rational fields. -/
theorem checkRetention_iff :
    p.checkRetention ↔ ∀ (i : p.Key) (t : ℕ), t < p.run.steps →
      let g := (p.layer i).group
      1 - g.lr0 * p.run.rate t * g.wd0 ≠ 0 := by
  have index := (materialized (((List.finRange p.run.steps).map p.run.rates).map (·, ()))).property
  simp only [checkRetention, index, List.all_eq_true, List.mem_finRange, forall_true_left,
    Bool.or_eq_true, beq_iff_eq, Bool.not_eq_true', ← Bool.not_eq_true,
    Cert.indexed_mem, List.contains_iff_mem, List.mem_map, true_and]
  apply forall_congr'
  intro i
  let g := (p.layer i).group
  by_cases h : g.lr0 * g.wd0 = 0
  · refine iff_of_true (.inl h) (fun t _ => ?_)
    change 1 - g.lr0 * p.run.rate t * g.wd0 ≠ 0
    rw [mul_right_comm, h, zero_mul, sub_zero]
    exact one_ne_zero
  rw [or_iff_right h]
  constructor
  · intro hm t ht he
    apply hm
    refine ⟨⟨t,ht⟩, ?_⟩
    rw [eq_div_iff h]
    have eq := (sub_eq_zero.mp he).symm
    rw [Run.rate, dite_eq_left ht] at eq
    convert eq using 1
    unfold g
    ring
  · rintro hn ⟨t,he⟩
    apply hn t t.isLt
    rw [Run.rate, dite_eq_left t.isLt, sub_eq_zero]
    convert ((eq_div_iff h).mp he).symm using 1
    unfold g
    ring

theorem retained (L : p.Library) (ok : p.checkRetention) {s : ℕ} (hs : s ≤ p.run.steps) :
    (net L).Retained p.schedule s := by
  have keep (k : p.Tile) (r : ℕ) (hr : r < p.run.steps) :
      (p.clock k).keep (p.group k).lr r ≠ 0 := by
    have hz : ((p.group k).σ : ℝ) ≠ 0 := by exact_mod_cast (p.group k).pos.ne'
    have h : (1 : ℝ) - (p.group k).lr0 * (p.run.rate r : ℝ) * (p.group k).wd0 ≠ 0 := by
      exact_mod_cast checkRetention_iff.mp ok k.1 r hr
    simp only [Clock.keep, clock, Group.lr, Group.decay, Rat.cast_div, Rat.cast_mul]
    convert h using 1
    field_simp
  have ret (k : p.Tile) : (p.clock k).retain (p.group k).lr s ≠ 0 := by
    induction s with
    | zero => exact one_ne_zero
    | succ s ih => exact mul_ne_zero (keep k s hs) (ih (Nat.le_of_succ_le hs))
  exact ⟨ret,ret⟩

/-- Vary the global schedule multiplier on a fixed typed plan. This
    does not transport certificate provenance to the modified plan. -/
def scaledRates (p : Plan) (z : ℚ) : Plan :=
  { p with run := { p.run with rates := fun t => z * p.run.rates t }
           checked := p.checked
           sized := p.sized }

/-- Only finitely many global multipliers fail the retention test.
    This is not a claim that every rejected trajectory loses support. -/
theorem finite_erasures (p : Plan) :
    Set.Finite {z : ℚ | ¬ (p.scaledRates z).checkRetention} := by
  let d := fun q : p.Key × Fin p.run.steps =>
    let g := (p.layer q.1).group
    g.lr0 * p.run.rates q.2 * g.wd0
  refine (Set.finite_range fun q => (d q)⁻¹).subset ?_
  intro z hz
  change ¬ (p.scaledRates z).checkRetention at hz
  rw [checkRetention_iff] at hz
  push Not at hz
  obtain ⟨i,t,ht,h⟩ := hz
  refine ⟨(i,⟨t,ht⟩), (eq_inv_of_mul_eq_one_left ?_).symm⟩
  rw [Run.rate, dite_eq_left ht] at h
  have he := (sub_eq_zero.mp (not_ne_iff.mp h)).symm
  change (p.layer i).group.lr0 * (z * p.run.rates ⟨t,ht⟩) * (p.layer i).group.wd0 = 1 at he
  simpa only [d, mul_assoc, mul_comm, mul_left_comm] using he

#print axioms finite_erasures
#print axioms checkRetention_iff
#print axioms retained

end TensorEngine.Core.AdamCompile.Plan
