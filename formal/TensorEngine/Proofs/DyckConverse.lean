import TensorEngine.Generated.DyckConverse
import TensorEngine.Proofs.DyckConverse.Converse
import TensorEngine.Proofs.DyckConverse.Cut
import TensorEngine.Proofs.DyckConverse.Floors

open Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology

namespace TensorEngine

open BorelFeedback.VarDim Programs VardimReal VardimReal.Forward

theorem vardim_stein_inner_variance_identity_holds : vardim_stein_inner_variance_identity := by
  intro C _ _ _ M U k r T hr u hu n _
  show _ ≤ Var[chainPower U T.chain k 1 n; matsLaw M (Width n)]
  rw [show chainPower U T.chain k 1 n = Dyck.moment n (U.skeleton.outputClass k) (Dyck.output U n T.chain) 1
    from Dyck.power_eq U n T.derive.chain k 1 (refocusing_chain_order U T).2.2]
  simpa only [zero_add, pow_one] using Dyck.inner U n T hr u hu 0

theorem vardim_stein_downstream_converse_identity_holds : vardim_stein_downstream_converse_identity := by
  intro C _ _ _ M U k r T t a hc
  have h : ((T.chain ++ t) ++ [a]).IsChain fun i j => i ∈ U.reads j := by
    simpa only [Refocusing.chain, List.append_assoc] using
      List.IsChain.append_overlap (l₁ := T.derive.chain) (l₂ := [k]) (l₃ := t ++ [a])
        (refocusing_chain_order U T).2.2 hc (by simp)
  obtain ⟨hadm, hpt⟩ := Dyck.failure U _ a id (0 < ·)
    (fun p n => ((T.monomial U n)^2)^p / n.1 (U.skeleton.outputClass a)) h
    (fun p _ n => Dyck.floor_pos (n.2 _) (T.monomial_pos U n) p)
    (fun p hp n => Dyck.downstream U n T t a p hp hc)
  exact ⟨hadm, hpt, fun δ p hp => Dyck.tracking (by positivity) (hpt p (Dyck.power_pos hp))
    (fun n hn => Dyck.unit_gain (n.2 _) hp hn)⟩

theorem vardim_stein_moving_centre_converse_identity_holds :
    vardim_stein_moving_centre_converse_identity := by
  intro C _ _ _ M U k r T
  obtain ⟨hadm, hpt⟩ := Dyck.failure U T.derive.chain k (· + 1) (fun _ => True)
    (fun p n => ((T.monomial U n)^2)^p / n.1 (U.skeleton.outputClass k))
    (refocusing_chain_order U T).2.2
    (fun p _ n => Dyck.floor_pos (n.2 _) (T.monomial_pos U n) p)
    (fun p _ n => Dyck.closing U n T p)
  exact ⟨hadm, fun p => hpt p trivial, fun δ p hp => Dyck.tracking (by positivity) (hpt p trivial)
    (fun n hn => Dyck.unit_gain (n.2 _) hp hn)⟩

theorem vardim_stein_inner_converse_identity_holds : vardim_stein_inner_converse_identity := by
  intro C _ _ _ M U k r T hr u hu
  obtain ⟨hadm, hpt⟩ := Dyck.failure U T.derive.chain k id (0 < ·)
    (fun p n => 2 * ((T.monomial U n)^p)^2 / n.1 (U.skeleton.outputClass u))
    (refocusing_chain_order U T).2.2
    (fun p _ n => div_pos (mul_pos two_pos (pow_pos (pow_pos (T.monomial_pos U n) p) 2))
      (Nat.cast_pos.2 (n.2 _)))
    (fun p hp n => by
      obtain ⟨p, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hp.ne'
      exact Dyck.inner U n T hr u hu p)
  refine ⟨hadm, hpt, fun δ p hp => Dyck.tracking (by positivity) (hpt p (Dyck.power_pos hp)) fun n hn => ?_⟩
  refine (Dyck.unit_gain (n.2 _) hp hn).trans ?_
  rw [← pow_mul, mul_comm 2, pow_mul]
  exact div_le_div_of_nonneg_right (le_mul_of_one_le_left (sq_nonneg _) (by norm_num)) (by positivity)

/-- Instructions A: a→b, B: b→c, Bᵀ: c→b, Aᵀ: b→a on matrices A, B over classes a, b, c. -/
private def innerProgram : BorelFeedback.VarDim.Program (Fin 3) 2 0 where
  mat k := if k = 1 ∨ k = 2 then 1 else 0
  tr k := decide (k = 2 ∨ k = 3)
  source m := if m = 0 then 0 else 1
  target m := if m = 0 then 1 else 2
  time := Fin.elim0
  ordered := fun i => Fin.elim0 i
  scalar := fun i => Fin.elim0 i
  φ := fun _ _ => 0
  momentClass := Fin.elim0

private def innerUsage : Usage (Fin 3) 2 0 where
  skeleton := innerProgram
  reads j := if j ∈ Finset.Icc (1 : ℕ) 3 then {j-1} else ∅
  causal := by
    intro j i hi
    by_cases hj : j ∈ Finset.Icc (1 : ℕ) 3
    · have he : i = j - 1 := by simpa [hj] using hi
      subst i
      obtain ⟨hlo, hhi⟩ := Finset.mem_Icc.1 hj
      interval_cases j <;> exact ⟨by decide, rfl⟩
    · simp [hj] at hi

/-- The tree A, then B closed by Bᵀ, then Aᵀ: the root A is unused inside, and Bᵀ is a proper cut. -/
private def innerTree : Refocusing innerUsage 3 0 :=
  ⟨⟨by decide, rfl⟩,
    .node (s := 2) (t := 1) (Finset.mem_singleton_self _) ⟨by decide, rfl⟩
      (.leaf (Finset.mem_singleton_self _)) (.leaf (Finset.mem_singleton_self _))⟩

/-- Widths n_a = 2^j, n_b = j+1, n_c = 2^j (j+1)². -/
private def innerProfile (j : ℕ) : PosProfile (Fin 3) :=
  ⟨fun c => if c = 0 then 2^j else if c = 1 then j+1 else 2^j * (j+1)^2,
    fun c => by
      change 0 < (if c = 0 then 2^j else if c = 1 then j+1 else 2^j * (j+1)^2)
      split_ifs <;> positivity⟩

private lemma inner_monomial (j : ℕ) : innerTree.monomial innerUsage (innerProfile j) = (j : ℝ) + 1 := by
  have hx : (0 : ℝ) < (j : ℝ) + 1 := by positivity
  have h0 : ((innerProfile j).1 0 : ℝ) = 2^j := by simp [innerProfile]
  have h1 : ((innerProfile j).1 1 : ℝ) = j + 1 := by simp [innerProfile]
  have h2 : ((innerProfile j).1 2 : ℝ) = 2^j * (j+1)^2 := by simp [innerProfile]
  change √(((innerProfile j).1 2 : ℝ) / (innerProfile j).1 1) *
    (√(((innerProfile j).1 1 : ℝ) / (innerProfile j).1 0) * 1) = _
  rw [h0, h1, h2, mul_one, ← Real.sqrt_mul (by positivity),
    show (2:ℝ)^j * ((j:ℝ)+1)^2 / ((j:ℝ)+1) * (((j:ℝ)+1) / 2^j) = ((j:ℝ)+1)^2 by field_simp,
    Real.sqrt_sq hx.le]

private lemma inner_wide (δ : ℝ) (hδ : 0 < δ) :
    ∀ᶠ j : ℕ in atTop, (j : ℝ) + 1 < (((innerProfile j).1 0 : ℕ) : ℝ)^δ := by
  have hr : 1 < (2 : ℝ)^δ := Real.one_lt_rpow (by norm_num) hδ
  have hl := (tendsto_pow_const_div_const_pow_of_one_lt 1 hr).eventually
    (gt_mem_nhds (show (0 : ℝ) < 1/2 by norm_num))
  filter_upwards [hl, eventually_ge_atTop 1] with j hj hj1
  have he : (((innerProfile j).1 0 : ℕ) : ℝ)^δ = ((2:ℝ)^δ)^j := by
    rw [show (((innerProfile j).1 0 : ℕ) : ℝ) = (2:ℝ)^j by simp [innerProfile],
      ← Real.rpow_natCast_mul (by norm_num), mul_comm, Real.rpow_mul_natCast (by norm_num)]
  have hp : 0 < ((2:ℝ)^δ)^j := by positivity
  rw [he]
  rw [pow_one, div_lt_iff₀ hp] at hj
  have : (1 : ℝ) ≤ j := by exact_mod_cast hj1
  linarith

/-- A growing cut: the inner converse holds although Theorem 2's closing-width hypothesis fails for every δ > 0.
Here n_b = j+1 = M while n_a = 2^j, and A is unused inside the tree. -/
theorem vardim_stein_inner_witness :
    ∃ (U : Usage (Fin 3) 2 0) (T : Refocusing U 3 0) (u : ℕ) (n : ℕ → PosProfile (Fin 3)),
      (∀ j ∈ T.derive.chain.tail, U.skeleton.mat j ≠ U.skeleton.mat 0) ∧
      u ∈ T.derive.chain.tail ∧
      (∀ j, ((n j).1 (U.skeleton.outputClass u) : ℝ)^(1 : ℝ) ≤ T.monomial U (n j)) ∧
      (∀ δ : ℝ, 0 < δ → ∀ᶠ j in atTop,
        T.monomial U (n j) < ((n j).1 (U.skeleton.outputClass 3) : ℝ)^δ) ∧
      ChainAdmissible U T.chain 3 ∧
      ∀ L : ℕ → ℝ, ¬ Tendsto (fun j => matsLaw 2 (Width (n j))
        {W | 1/2 ≤ |chainPower U T.chain 3 1 (n j) W - L j|}) atTop (𝓝 0) := by
  have hr : ∀ j ∈ innerTree.derive.chain.tail, innerUsage.skeleton.mat j ≠ innerUsage.skeleton.mat 0 := by
    intro j hj
    have : j = 1 ∨ j = 2 := by simpa [innerTree, Derivation.chain] using hj
    rcases this with rfl | rfl <;> decide
  have hu : 2 ∈ innerTree.derive.chain.tail := by simp [innerTree, Derivation.chain]
  have hn (j : ℕ) : ((innerProfile j).1 (innerUsage.skeleton.outputClass 2) : ℝ)^(1 : ℝ) ≤
      innerTree.monomial innerUsage (innerProfile j) := by
    rw [inner_monomial, Real.rpow_one]
    exact le_of_eq (by simp [innerUsage, innerProgram, innerProfile, outputClass_eq])
  obtain ⟨hadm, -, hδ⟩ := vardim_stein_inner_converse_identity_holds innerUsage innerTree hr 2
    (List.mem_of_mem_tail hu)
  refine ⟨innerUsage, innerTree, 2, innerProfile, hr, hu, hn, fun δ hδ' => ?_, hadm, ?_⟩
  · simp only [inner_monomial]
    exact inner_wide δ hδ'
  · exact fun L => (hδ 1 1 (by norm_num)).2 _ (Frequently.of_forall hn) L

end TensorEngine
