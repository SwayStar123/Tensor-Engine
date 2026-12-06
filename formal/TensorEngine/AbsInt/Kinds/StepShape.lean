/- Local soundness at step t of the shape-preserving kinds under `Pre/StepShape.lean`: the init part from
   `Kinds/Shape.lean`, the change part from the generated change rules (`change 0`; reshape:
   `RESHAPE_FORWARD` of the change; scale: `GAIN_FORWARD` of the factor and the change, each channel shifted by the
   factor) and the executed op acting on the change as on the input. -/
import TensorEngine.AbsInt.Kinds.Shape
import TensorEngine.AbsInt.StepLocal

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ} {asm : String → Prop}
  {S : String → ℝ → MeasurableSpace Ω}

section rule

variable {op : OpInfo} {inputs : List ℕ} {p : Option ParamScales} {ctx : Ctx}

theorem scale_deltaChannels (hk : op.kind = "scale") {k : Exp} (hf : ctx.factor = some k) (xs : List Exp)
    (a b c e : Option Exp) :
    (deltaChannels op xs [a] [b] [c] [e] p ctx).run {} = .ok (((a.map ((one.add k).add ·)).toList,
      (b.map ((one.add k).add ·)).toList, (c.map ((one.add k).add ·)).toList, (e.map ((one.add k).add ·)).toList),
      {}) := by
  rcases a with _ | a <;> rcases b with _ | b <;> rcases c with _ | c <;> rcases e with _ | e <;>
    simp [deltaChannels, delta, hk, RuleSet.runDelta, eval, nth, need, hf, evalArgs, claimTerms, Claims.GAIN_FORWARD,
      combinations, Claim.present, Claim.exponent, Claim.termValue] <;> rfl

end rule

/-- **A kind whose forward rule is `input 0` and change rule `change 0` at step t** (`Gen`'s rule tables), executed
    as the identity at init and at step t: the input's init and change certificates hold unchanged. -/
theorem identity_stepKindSound (k : String) (hf : ∃ rs, Gen.forwardRules k = some rs ∧ rs.forward = .input 0)
    (hd : ∃ rs, Gen.deltaRules k = some rs ∧ rs.delta = .change 0) :
    StepKindSound k (Pre.identityStep (Ω := Ω)) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨j, t, rfl, hpre, hexT, hκΔ, hneeds, hpos⟩ - - cs c hcs hm hc
  obtain ⟨c0, f, ch, κ, rfl, h0, hd0, hord, he, hfr, hk, rfl⟩ := stepCertify_one hcs hm hc
  have hinit := step_init (identity_kindSound k hf A r hr asm S n.toNode μ _ od hkind hpre)
    h0 (StepNode.missing_init hm) hfr he
  obtain ⟨dd, v, hdd, hv, -, hexec, -, -, hod⟩ := hpre
  cases hdd
  subst hod
  refine ⟨by simpa using hinit, dconc_pass hκΔ hk hd0 hord hneeds hpos (fun k N ω => ?_) id (fun _ => rfl)
    ((step_chans id he fun a b c e => ⟨_, by simpa using identity_deltaChannels (hkind ▸ hd) _ a b c e⟩).trans
      (by simp))⟩
  simp [dmom, hexT, hexec]

/-- The sum over the first `m` entries reindexed by a bijection `σ : Fin m → Fin n` is the sum over the first `n`. -/
theorem sum_range_reindex {m n : ℕ} (σ : Fin m → Fin n) (hσ : Function.Bijective σ) (w : ℕ → ℝ) :
    ∑ i ∈ Finset.range m, (if h : i < m then w (σ ⟨i, h⟩) else 0) = ∑ j ∈ Finset.range n, w j := by
  rw [Finset.sum_range, Finset.sum_range]
  simp only [Fin.is_lt, dite_true, Fin.eta]
  exact (Equiv.ofBijective σ hσ).sum_comp (fun j : Fin n => w j)

/-- **`reshape` at step t**, executed as `Ops.reindex` by a bijection at init and at step t: the change is reindexed
    too, so its moments are kept and the input's change certificate holds unchanged at the rule's channels
    (`RESHAPE_FORWARD` of the change). -/
theorem reshape_stepKindSound : StepKindSound "reshape" (Pre.reshapeStep (Ω := Ω)) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨j, t, rfl, hpre, hexT, hκΔ, hneeds, hpos⟩ - - cs c hcs hm hc
  obtain ⟨c0, f, ch, κ, rfl, h0, hd0, hord, he, hfr, hk, rfl⟩ := stepCertify_one hcs hm hc
  have hinit := step_init (reshape_kindSound A r hr asm S n.toNode μ _ od hkind hpre)
    h0 (StepNode.missing_init hm) hfr he
  obtain ⟨dd, v, hd, hv, -, hsel, σ, hσ, hexec, -, -⟩ := hpre
  cases hd
  have hbij : ∀ N, od N = t.dim N := fun N => by simpa using Fintype.card_congr (Equiv.ofBijective _ (hσ N))
  have hch := step_chans (n := n) (one.add ·) he fun a b c e => by
    refine ⟨{}, ?_⟩
    rcases a with _ | a <;> rcases b with _ | b <;> rcases c with _ | c <;> rcases e with _ | e <;>
      simp [deltaChannels, delta, hkind, hsel, RuleSet.runDelta, eval, holds, Env.flag, nth, need, evalArgs,
        claimTerms, Claims.RESHAPE_FORWARD, combinations, Claim.present, Claim.exponent, Claim.termValue] <;> rfl
  refine ⟨by simpa using hinit, dconc_pass hκΔ hk hd0 hord hneeds hpos (fun k N ω => ?_) (one.add ·)
    (fun _ => by simp) hch⟩
  simp only [dmom, hexT, hexec, List.map_cons, List.map_nil, List.headD_cons, Ops.reindex]
  have := sum_range_reindex (σ N) (hσ N) fun j => |t.vt N ω j - t.v0 N ω j| ^ k
  simp only [hbij N] at this ⊢
  rw [← this]
  refine congrArg (· / _) (Finset.sum_congr rfl fun i hi => ?_)
  have hi' : i < t.dim N := Finset.mem_range.mp hi
  simp only [hi', dite_true]

/-- `(c N^(2v))^(k/2) = c^(k/2) N^(k v)`. -/
theorem rpow_half_split {c N v : ℝ} (k : ℕ) (hc : 0 ≤ c) (hN : 0 < N) :
    (c * N ^ (2 * v)) ^ ((k : ℝ) / 2) = c ^ ((k : ℝ) / 2) * N ^ ((k : ℝ) * v) := by
  rw [Real.mul_rpow hc (Real.rpow_nonneg hN.le _), ← Real.rpow_mul hN.le]
  congr 2
  ring

/-- **`scale` at step t**, executed as `Ops.scaleBy` by a deterministic `kf N` at init and at step t
    (`Pre.scale`: `kf²` within `[cLo, cHi] N^(2 val k)` beyond `N0`): the change is scaled too, so its k-th moment is
    `|kf|^k` times the input's; each channel is shifted by the factor (`GAIN_FORWARD` of the change), with upper
    constant `cHi^(k/2) hi`, lower `cLo^(k/2) lo`, threshold `max N0' N0`. -/
theorem scale_stepKindSound (kf : ℝ → ℝ) (cHi cLo N0 : ℝ) :
    StepKindSound "scale" (Pre.scaleStep kf cHi cLo N0 (Ω := Ω)) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨j, t, rfl, hpre, hexT, hκΔ, hneeds, hpos⟩ - - cs c hcs hm hc
  obtain ⟨c0, f, ch, κ, rfl, h0, hd0, hord0, he, hfr, hkΔ, rfl⟩ := stepCertify_one hcs hm hc
  have hinit := step_init (scale_kindSound kf cHi cLo N0 A r hr asm S n.toNode μ _ od hkind hpre)
    h0 (StepNode.missing_init hm) hfr he
  obtain ⟨dd, v, kx, hd, hv, -, hf, hexec, -, -, hod, hcLo, hk⟩ := hpre
  cases hd
  subst hod
  have hch := step_chans _ he fun a b c e => ⟨_, scale_deltaChannels hkind hf _ a b c e⟩
  refine ⟨by simpa using hinit, ?_⟩
  rw [hκΔ] at hkΔ
  cases hkΔ
  have hst := stated_sub (st := n.stated) (List.subset_append_right c0.1.stated c0.2.stated)
  refine dconc_one hd0 (fun h => (hord0 h).trans hneeds) (changed_map _ hch) hpos hst
    (le_max_left _ _) (fun h l hl => ?_) (fun N ω h => ?_) fun hord => ?_
  · obtain ⟨l0, hl0, rfl⟩ := Option.map_eq_some_iff.mp (lo_of_ite hl)
    exact mul_pos (Real.rpow_pos_of_pos hcLo _) (h l0 hl0)
  · simp only [dmom, hexT, hexec, List.map_cons, List.map_nil, List.headD_cons, Ops.scaleBy, ← sub_mul, abs_mul,
      mul_pow, ← Finset.sum_mul] at h ⊢
    rw [mul_div_right_comm, h, zero_mul]
  set o := c0.2.order
  refine dconc_mul (fun N => |kf N| ^ o) (fun N => N ^ ((o : ℝ) * val A r kx)) (cHi ^ ((o : ℝ) / 2))
    (cLo ^ ((o : ℝ) / 2)) hd0 hord.symm hst (le_max_left _ _) rfl
    (fun l hl => lo_map l (lo_of_ite hl)) (fun _ => Real.rpow_pos_of_pos hcLo _) (fun N ω => ?_)
    (fun N hN => chanSum_shift _ _ (fun e => by simp) hord.symm hch (by linarith)) fun N hN hN' => ?_
  · simp only [dmom, hexT, hexec, List.map_cons, List.map_nil, List.headD_cons, Ops.scaleBy, ← sub_mul, abs_mul,
      mul_pow, ← Finset.sum_mul]
    ring
  · have hN0 : N0 ≤ N := (le_max_right _ _).trans hN'
    have hNp : 0 < N := by linarith
    obtain ⟨hku, hkl⟩ := hk N hN hN0
    have hp := Real.rpow_pos_of_pos hNp (2 * val A r kx)
    have hcHi : 0 ≤ cHi := by
      by_contra hneg
      nlinarith [sq_nonneg (kf N)]
    refine ⟨pow_nonneg (abs_nonneg _) _, ?_, fun _ => ?_⟩
    · rw [abs_pow_eq_sq_rpow, ← rpow_half_split o hcHi hNp]
      exact Real.rpow_le_rpow (sq_nonneg _) hku (by positivity)
    · rw [abs_pow_eq_sq_rpow, ← rpow_half_split o hcLo.le hNp]
      exact Real.rpow_le_rpow (mul_nonneg hcLo.le hp.le) hkl (by positivity)

end TensorEngine.AbsInt
