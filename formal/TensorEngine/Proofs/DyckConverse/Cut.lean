import TensorEngine.Proofs.DyckConverse.Walk

open MeasureTheory ProbabilityTheory Finset
open scoped Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs VardimReal VardimReal.Forward DepthRay

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M : ℕ}
variable (U : Usage C M 0) (n : PosProfile C)

namespace Dyck

private lemma distribute {m : ℕ} (X : Fin m → Draw M n → ℝ) (B : Fin m → WalkRow M n)
    (t : List ℕ) (i) (W) :
    walk U n t (fun l V => ∑ j, X j V * B j l V) i W =
      ∑ j, X j W * walk U n t (B j) i W := by
  induction t using List.reverseRecOn generalizing i with
  | nil => rfl
  | append_singleton t a ih =>
    simp only [walk_append]
    change walkStep U n _ a i W = ∑ j, X j W * walkStep U n (walk U n t (B j)) a i W
    unfold walkStep
    simp only [ih, Finset.mul_sum]
    rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/-- After a cut, every terminal coordinate is linear in the cut window with polynomial coefficients. -/
private lemma split_output (s : List ℕ) (a : ℕ) (t : List ℕ) :
    ∃ B : Fin (n.1 (U.skeleton.inputClass a)) → WalkRow M n,
      (∀ j i, PosPoly (1+t.length) (B j i)) ∧
      ∀ i W, output U n (s ++ a :: t) i W =
        ∑ j, windowRows n (U.skeleton.inputClass a) (output U n s) j W * B j i W := by
  let c := U.skeleton.inputClass a
  let A (j : Fin (n.1 c)) (i : Fin (Width n)) (W : Draw M n) :=
    √((n.1 c : ℝ)⁻¹) * W (walkIndex U n a i (Fin.castLE (le_outerWidth n.1 c) j))
  have hA (j i) : PosPoly 1 (A j i) := by
    apply PosPoly.scale (Real.sqrt_nonneg _)
    simpa using PosPoly.step (walkIndex U n a i (Fin.castLE (le_outerWidth n.1 c) j)) .one
  let X := windowRows n c (output U n s)
  have he : walkStep U n (output U n s) a = fun i W => ∑ j, X j W * A j i W := by
    funext i W
    unfold walkStep
    rw [Finset.mul_sum]
    refine sum_congr rfl fun j _ => ?_
    dsimp only [A, X, windowRows, c]
    ring
  refine ⟨fun j => walk U n t (A j), fun j => walk_poly U n (hA j) t, ?_⟩
  rw [output_append]
  change ∀ i W, walk U n t (walkStep U n (output U n s) a) i W = _
  rw [he]
  exact distribute U n X A t

/-- The extra copies in a power readout can be absorbed in the suffix without any independence. -/
private lemma split_moment (s : List ℕ) (a : ℕ) (t : List ℕ) (o : C) (p : ℕ) :
    let l := s ++ a :: t
    let c := U.skeleton.inputClass a
    ∃ Y : Fin (n.1 c) → Draw M n → ℝ, (∀ j, PosPoly (1+t.length+l.length*p) (Y j)) ∧
      moment n o (output U n l) (p+1) =
        fun W => ∑ j, windowRows n c (output U n s) j W * Y j W := by
  intro l c
  obtain ⟨B,hB,he⟩ := split_output U n s a t
  let I := Fin.castLE (le_outerWidth n.1 o)
  let X := output U n l
  let Y (j : Fin (n.1 c)) (W : Draw M n) :=
    (n.1 o : ℝ)⁻¹ * ∑ i, B j (I i) W * X (I i) W ^ p
  refine ⟨Y,fun j => .scale (by positivity) (.sum _ fun i _ =>
    (hB j (I i)).mul ((output_poly U n l (I i)).power p)), ?_⟩
  funext W
  unfold moment
  simp only [Y, Finset.mul_sum]
  conv_rhs => rw [sum_comm]
  refine sum_congr rfl fun i _ => ?_
  change (n.1 o : ℝ)⁻¹ * X (I i) W ^ (p+1) = _
  rw [pow_succ', show X (I i) W = _ from he (I i) W, Finset.sum_mul, Finset.mul_sum]
  refine sum_congr rfl fun j _ => ?_
  rw [← he]
  ring

private lemma centred (r : ℕ) (s : List ℕ)
    (hs : ∀ a ∈ s, U.skeleton.mat a ≠ U.skeleton.mat r) (i) :
    (∫ W, output U n (r :: s) i W ∂matsLaw M (Width n)) = 0 := by
  let b := (U.skeleton.mat r).val
  have hi (a i j) : (walkIndex U n a i j).1 = U.skeleton.mat a := by
    unfold walkIndex
    split <;> rfl
  have ho (W : Draw M n) : output U n (r :: s) i (flipBlk b W) = -output U n (r :: s) i W := by
    induction s using List.reverseRecOn generalizing i with
    | nil =>
      simp [output, walk, walkStep, flipBlk, hi, b, sum_neg_distrib]
    | append_singleton s a ih =>
      have ha := hs a (by simp)
      have hne (i j) : ((walkIndex U n a i j).1 : ℕ) ≠ b := by
        rw [hi]
        exact fun h => ha (Fin.ext h)
      have h := ih (fun j hj => hs j (by simp [hj]))
      rw [← List.cons_append, output_append]
      change walkStep U n (output U n (r :: s)) a i _ = -walkStep U n (output U n (r :: s)) a i _
      simp only [walkStep, flipBlk_off W (hne _ _), h, mul_neg, sum_neg_distrib]
  have h := integral_map (μ := matsLaw M (Width n)) (flipBlk_mp b).measurable.aemeasurable
    (output_poly U n (r :: s) i).differentiable.continuous.aestronglyMeasurable
  rw [(flipBlk_mp b).map_eq] at h
  simp only [ho, integral_neg] at h
  exact eq_zero_of_neg_eq h.symm

variable {k r : ℕ}

private lemma prefix_centred (T : Refocusing U k r)
    (hr : ∀ j ∈ T.derive.chain.tail, U.skeleton.mat j ≠ U.skeleton.mat r)
    {s t : List ℕ} {u : ℕ} (he : T.derive.chain = s ++ u :: t) (i) :
    (∫ W, output U n (s ++ [u]) i W ∂matsLaw M (Width n)) = 0 := by
  have hh {k r} (D : Derivation U k r) : D.chain.head? = some r := by
    induction D with
    | leaf => rfl
    | node _ _ _ _ _ ih => simp [Derivation.chain, ih]
  have h := hh T.derive
  rw [he] at h hr
  cases s with
  | nil =>
    have : u = r := by simpa using h
    subst u
    exact centred U n r [] (by simp) i
  | cons j s =>
    have : j = r := by simpa using h
    subst j
    apply centred U n r (s ++ [u])
    intro a ha
    apply hr
    simp only [List.cons_append, List.tail_cons, List.mem_append, List.mem_cons]
    simp at ha
    exact ha.imp_right Or.inl

/-- The m-coordinate cut forces a 2/m relative variance floor, also for higher power tests. -/
lemma inner (T : Refocusing U k r)
    (hr : ∀ j ∈ T.derive.chain.tail, U.skeleton.mat j ≠ U.skeleton.mat r)
    (u : ℕ) (hu : u ∈ T.derive.chain) (p : ℕ) :
    2 * ((T.monomial U n)^(p+1))^2 / n.1 (U.skeleton.outputClass u) ≤
      Var[moment n (U.skeleton.outputClass k) (output U n T.chain) (p+1); matsLaw M (Width n)] := by
  obtain ⟨s,t,he⟩ := List.append_of_mem hu
  obtain ⟨a,b,hab⟩ : ∃ a b, t ++ [k] = a :: b := by
    cases t <;> simp
  have hl : T.chain = s ++ u :: a :: b := by simp [Refocusing.chain, he, hab]
  have hc := (refocusing_chain_order U T).2.2
  rw [hl] at hc
  have hclass := (U.causal _ _ (List.isChain_append_cons_cons.1 hc).2.1).2
  rw [show T.chain = (s ++ [u]) ++ a :: b by simp [hl]]
  obtain ⟨Y,hY,h⟩ := split_moment U n (s ++ [u]) a b (U.skeleton.outputClass k) p
  have hm := moment_lower U n T (p+1)
  rw [show T.chain = (s ++ [u]) ++ a :: b by simp [hl], h] at hm
  rw [hclass, h]
  refine le_trans (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (pow_nonneg (T.monomial_pos U n).le _) hm 2) (by norm_num)) (by positivity)) ?_
  exact PosPoly.variance_cut (X := windowRows n (U.skeleton.inputClass a) (output U n (s ++ [u])))
    (fun _ => output_poly U n _ _) hY (fun _ => prefix_centred U n T hr he _)

end Dyck

end TensorEngine.BorelFeedback.VarDim
