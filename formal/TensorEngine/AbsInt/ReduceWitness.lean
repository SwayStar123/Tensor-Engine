/- Non-vacuity of `position_reduce`'s obligation and of its stated assumption: on the width ray, the engine's mean over
   `⌈N⌉` iid standard Gaussian positions runs through `absint_of_kinds`; the output's certificate carries the kind's
   stated assumption (derived by `Node.stated` from the generated `statedTable`), and the orthogonality the
   precondition reads under it holds. -/
import TensorEngine.AbsInt.Kinds.Reduce
import TensorEngine.AbsInt.Witness

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory Pre

/-- The reduction's constants: `K = ⌈N⌉` within `[1, 2] N`, `kf² = ⌈N⌉⁻²` within `[1/4, 1] N^(-2)`, from `N = 1`. -/
noncomputable def reduceConsts : ReduceConsts := ⟨1, 2, 1 / 4, 1, 1⟩

/-- A mean (factor width^(-1)) over the `⌈N⌉` positions (size width) of tensor 0, into one output entry. -/
noncomputable def reduceNode : Node WΩ where
  op := ⟨{ kind := "position_reduce", size := some (Mlp2.width 1) }, [0], none, { factor := some (Mlp2.width (-1)) }⟩
  exec := reduceExec (fun N => ⌈N⌉₊) (fun _ => 1) (fun N => ⌈N⌉₊) (fun N => Equiv.prodUnique (Fin ⌈N⌉₊) (Fin 1))
    fun N => (⌈N⌉₊ : ℝ)⁻¹
  κ := reduceκ reduceConsts
  law _ := {}

/-- The input's certificate: iid standard Gaussian entries, E ms = 1 exactly; law and sources not tracked. -/
def reduceIn : Cert := ⟨Exp.one, 1, some 1, 1, [], {}, none⟩

/-- The output's: exponent −1/2 (E ms = 1/⌈N⌉), two-sided, resting on the kind's stated assumption. -/
noncomputable def reduceOut : Cert :=
  ⟨Mlp2.width (-1 / 2), 2, some (1 / 4), 1,
    ["position-reduction initialization independence and trained-change coherence"], {}, none⟩

/-- Tensor 0 the positions `ω (0, j)`, tensor 1 their executed mean. -/
noncomputable def reduceNet : Net WΩ where
  dim
    | 0 => fun N => ⌈N⌉₊
    | _ => fun _ => 1
  val
    | 0 => fun _ ω j => ω (0, j)
    | _ => fun N ω => reduceNode.exec N ω [fun j => ω (0, j)]

theorem reduce_certRun : certRun [reduceIn] [reduceNode] = some [.ok reduceIn, .ok reduceOut] := by
  have h : reduceNode.rule.rule [Exp.one] = some (Mlp2.width (-1 / 2)) := by decide +kernel
  have hs : reduceNode.stated = ["position-reduction initialization independence and trained-change coherence"] := by
    decide
  have t : reduceNode.transfer [.ok reduceIn] = .ok reduceOut :=
    Node.transfer_of_certify (cs := [_]) rfl (by
      simp only [Node.certify, List.map_cons, List.map_nil, reduceIn, h, hs, Option.map_some]
      norm_num [Cert.of, Node.fresh, Node.deps, FOp.deps, FOp.fresh, FOp.src, drawOf, drawTable, List.lookup,
        reduceNode, reduceκ, reduceConsts, reduceOut,
        List.eraseDups_cons,
        List.eraseDups_nil])
  have i : reduceNode.op.inputs = [0] := rfl
  simpa [certRun, propagateV, i] using t

/-- **The reduction's obligation holds non-vacuously, resting on a derived stated assumption**: the run gives the
    output a two-sided certificate of exponent −1/2 whose stated assumptions are the kind's (the engine's
    `INDEPENDENT_POSITIONS`), and every tensor lies within its certificate given them; the positions' orthogonality,
    read by the precondition only under that assumption, holds. -/
theorem absint_reduce_witness (asm : String → Prop) (S : String → ℝ → MeasurableSpace WΩ) :
    certRun [reduceIn] [reduceNode] = some [.ok reduceIn, .ok reduceOut] ∧
      reduceOut.stated = statedOf "position_reduce" ∧ reduceOut.stated ≠ [] ∧
      ∀ i (hi : i < 2), ConcE wA (fun _ => 1) asm S gaussianEntries (reduceNet.dim i) (reduceNet.val i)
        [.ok reduceIn, .ok reduceOut][i] := by
  have hrow := fun N : ℝ => gaussian_scaled_row (fun l : Fin ⌈N⌉₊ => ((0 : ℕ), (l : ℕ)))
    (fun l l' h => Fin.ext (by simpa using h)) 1
  have hceil : ∀ N : ℝ, 1 ≤ N → (⌈N⌉₊ : ℝ) ≠ 0 := fun N hN => by
    have : 0 < ⌈N⌉₊ := Nat.ceil_pos.mpr (by linarith)
    positivity
  have hin : ∀ N : ℝ, 1 ≤ N → ems gaussianEntries (reduceNet.dim 0) (reduceNet.val 0) N = 1 := fun N hN => by
    simp only [ems, ms, reduceNet, Finset.sum_range]
    rw [integral_div, integral_finsetSum _ fun l _ => by simpa using ((hrow N).1 l).integrable_sq]
    simp only [show ∀ l : Fin ⌈N⌉₊, ∫ ω, ω (0, (l : ℕ)) ^ 2 ∂gaussianEntries = 1 from fun l => by
      simpa using (hrow N).2.2 l, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
    exact div_self (hceil N hN)
  refine ⟨reduce_certRun, by decide, by simp [reduceOut], (absint_of_kinds (A := wA) (r := fun _ => 1) (asm := asm) (S := S)
    (fun _ => zero_le_one) gaussianEntries reduceNet [reduceNode] [reduceIn] _ reduce_certRun (fun i hi => ?_)
    (fun k hk => ?_) fun k hk => ?_).1⟩
  · obtain rfl : i = 0 := by simpa using hi
    refine ⟨fun _ => ⟨fun N hN _ => ?_, fun l hl => ?_, fun N hN _ => ?_⟩,
      fun _ => ⟨lawHolds_unknown _ _ _ _ _, trivial,
      fun N _ => measurable_pi_iff.mpr fun j => measurable_pi_apply _⟩⟩
    · simp only [reduceNet, ms, Finset.sum_range]
      exact (integrable_finsetSum _ fun l _ => by simpa using ((hrow N).1 l).integrable_sq).div_const _
    · simp only [reduceIn, List.getElem_singleton, Option.some.injEq] at hl
      simp [← hl]
    · simp only [List.getElem_singleton, reduceIn, val_one, mul_zero, Real.rpow_zero, mul_one]
      exact ⟨(hin N hN).le, fun l hl => by simp only [Option.some.injEq] at hl; rw [← hl, hin N hN]⟩
  · obtain rfl : k = 0 := by simpa using hk
    exact fun _ _ => rfl
  · obtain rfl : k = 0 := by simpa using hk
    refine ⟨_, positionReduce_kindSound reduceConsts, _, _, _, _, _, Mlp2.width 1, Mlp2.width (-1), rfl, rfl, rfl,
      rfl, rfl, rfl, rfl, rfl, rfl, one_pos, by norm_num [reduceConsts], fun _ N _ _ i p q hpq => by
        have h := (hrow N).2.1 p q hpq
        simp only [one_mul] at h
        exact h, fun N hN _ => ?_⟩
    have hN' : 0 < N := by linarith
    have hc1 : N ≤ ⌈N⌉₊ := Nat.le_ceil N
    have hc2 : (⌈N⌉₊ : ℝ) ≤ 2 * N := by linarith [Nat.ceil_lt_add_one hN'.le]
    have hNm : N ^ (2 * ((-1 : ℚ) : ℝ)) = (N ^ 2)⁻¹ := by
      rw [← Real.rpow_natCast, ← Real.rpow_neg (by linarith)]
      norm_num
    simp only [val_wwidth, reduceConsts, Rat.cast_one, Real.rpow_one, one_mul, hNm]
    refine ⟨hc1, hc2, ?_, ?_⟩
    · rw [inv_pow, show 1 / 4 * (N ^ 2)⁻¹ = (4 * N ^ 2)⁻¹ by ring]
      exact inv_anti₀ (by positivity) (by nlinarith)
    · rw [inv_pow]
      gcongr

end TensorEngine.AbsInt
