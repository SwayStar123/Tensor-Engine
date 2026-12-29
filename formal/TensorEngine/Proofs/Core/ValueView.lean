/- A feature view selects one source coordinate uniformly over positions.
   Concrete reshape volume equality is a layout hypothesis, not inferred
   from equality of exponents. The equalities use the real term evaluator. -/
import TensorEngine.Core.ValueRows
import TensorEngine.Proofs.Core.TermEval
import TensorEngine.Proofs.Core.Overlap
import TensorEngine.Proofs.Core.OverlapGram

namespace TensorEngine.Core.ValueRows

open Term Overlap

theorem covered_sound {t : Valued} (h : covered t = true) : t.evaluable = true := by
  simp only [covered, Valued.evaluable, Bool.and_eq_true, List.all_eq_true] at h ⊢
  refine ⟨h.1, fun n hn => ⟨(h.2 n hn).1, fun m hm => ?_⟩⟩
  have h1 := (h.2 n hn).2
  have h2 := (h.2 m hm).2
  cases h₁ : t.nd n <;> try rfl
  cases h₂ : t.nd m <;> try rfl
  simp only [h₁, h₂, beq_iff_eq] at h1 h2
  have := Option.some.inj (h1.symm.trans h2)
  simp [this]

/-- Executed reshapes have equal concrete volumes. -/
def Layout (t : Valued) (ext : Nat → Nat) : Prop :=
  ∀ n ls a axes outs, t.nd n = .move ls [(a, axes, .radix axes outs)] →
    (outs.map ext).prod = (axes.map ext).prod

def Inside (ext : Nat → Nat) (ls : List Nat) (c : Coord) : Prop := ∀ l ∈ ls, c l < ext l

private lemma flat_lt (ext : Nat → Nat) (c : Coord) (ls : List Nat) (hc : Inside ext ls c) :
    flat ext ls (ls.map c) < (ls.map ext).prod := by
  induction ls using List.reverseRecOn with
  | nil => exact Nat.zero_lt_one
  | append_singleton ls x ih =>
    have h := ih (fun l hl => hc l (by simp [hl]))
    have hx := hc x (by simp)
    unfold flat at *
    rw [List.map_append, List.zip_append (by simp : ls.length = (ls.map c).length),
      List.foldl_append, List.map_append, List.prod_append]
    simp only [List.map_cons, List.map_nil, List.zip_cons_cons, List.zip_nil_left, List.foldl_cons,
      List.foldl_nil, List.prod_cons, List.prod_nil, mul_one]
    exact (Nat.add_lt_add_left hx _).trans_le (by rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right _ h)

private lemma digits_lt (ext : Nat → Nat) (c : Coord) (ls : List Nat) (k : Nat)
    (hk : k < (ls.map ext).prod) : Inside ext ls (c.put ls (digits ext ls k)) := by
  induction ls generalizing c k with
  | nil => exact fun _ h => nomatch h
  | cons l ls ih =>
    intro x hx
    rw [List.map_cons, List.prod_cons] at hk
    cases ls with
    | nil =>
      simp only [List.map_nil, List.prod_nil, mul_one] at hk
      obtain rfl := List.mem_singleton.mp hx
      simpa [digits, Coord.put] using hk
    | cons m ms =>
      let vol := ((m :: ms).map ext).prod
      have hv : 0 < vol := Nat.pos_of_mul_pos_left (Nat.zero_le k |>.trans_lt hk)
      rw [digits, Coord.put]
      case x_2 => simp
      have hp : ((m :: ms).map ext).foldl (· * ·) 1 = vol := by
        simp [vol, List.prod_eq_foldl]
      rw [hp, List.headD_cons, List.tail_cons]
      by_cases h : x ∈ m :: ms
      · exact ih _ _ (Nat.mod_lt _ hv) x h
      rw [Coord.put_not_mem _ h, (List.mem_cons.mp hx).resolve_right h, Coord.set_same]
      exact (Nat.div_lt_iff_lt_mul hv).mpr hk

private lemma move_index {t : Valued} {ext : Nat → Nat} (ht : t.evaluable)
    (he : Layout t ext) {n a p : Nat} {ls axes : List Nat} {act : Action} {c : Coord}
    (hn : n < t.term.nodes.size) (hm : t.nd n = .move ls [(a, axes, act)])
    (hr : reindex t p axes act) (hc : Inside ext ls c) :
    ∃ ys, act.index ext (t.flipOf n) axes (act.reads.map c) = some ys ∧
      Inside ext (t.labelsOf a) (c.put axes ys) := by
  have ho := (t.evaluable_node ht hn).1
  simp only [Valued.nodeOk, hm, Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true,
    List.contains_iff_mem] at ho
  have base : ∀ ys, Inside ext axes (c.put axes ys) → Inside ext (t.labelsOf a) (c.put axes ys) := by
    intro ys hin l hl
    by_cases h : l ∈ axes
    · exact hin _ h
    rw [Coord.put_not_mem _ h]
    exact hc l ((ho.2 l hl).resolve_left h)
  cases act <;> simp [reindex] at hr
  · have := hr.1.1
    subst axes
    exact ⟨[], rfl, base [] (fun _ h => nomatch h)⟩
  · rename_i ins outs
    have ha : axes = ins := by grind
    subst ins
    refine ⟨_, rfl, base _ (digits_lt _ _ _ _ ?_)⟩
    rw [← he _ _ _ _ _ hm]
    exact flat_lt ext c outs fun l hl => hc l (ho.1.2 l hl)

private lemma move_row {t : Valued} {ext : Nat → Nat} (ht : t.evaluable)
    (he : Layout t ext) {n a p : Nat} {ls axes : List Nat} {act : Action} {c : Coord}
    (hn : n < t.term.nodes.size) (hm : t.nd n = .move ls [(a, axes, act)])
    (hr : reindex t p axes act) (hc : Inside ext ls c) :
    ∃ d, Inside ext (t.labelsOf a) d ∧ ∀ j < ext p,
      t.pull ext n a axes act (c.set p j) = some (d.set p j) := by
  obtain ⟨ys, hi, hd⟩ := move_index ht he hn hm hr hc
  have h : p ∉ axes ∧ p ∉ act.reads := by
    simpa using (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp hr).1).2
  refine ⟨_, hd, fun j hj => ?_⟩
  have hr' : act.reads.map (c.set p j) = act.reads.map c :=
    List.map_congr_left fun l hl => Coord.set_ne _ _ (by rintro rfl; exact h.2 hl)
  have heq : (c.set p j).put axes ys = (c.put axes ys).set p j := by
    funext l
    by_cases hl : l = p
    · subst l; rw [Coord.put_not_mem _ h.1, Coord.set_same, Coord.set_same]
    rw [Coord.set_ne _ _ hl]
    by_cases hm' : l ∈ axes
    · exact Coord.put_mem _ _ _ hm'
    rw [Coord.put_not_mem _ hm', Coord.put_not_mem _ hm', Coord.set_ne _ _ hl]
  have hv : Inside ext (t.labelsOf a) ((c.put axes ys).set p j) := by
    intro l hl
    by_cases h : l = p
    · subst l; simpa
    rw [Coord.set_ne _ _ h]
    exact hd l hl
  simp only [Valued.pull, hr', hi, Option.bind_some, heq, ite_eq_left_iff]
  simpa [List.all_eq_true] using (show ∀ x ∈ t.labelsOf a, _ from hv)

private theorem at_view {t : Valued} {ext : Nat → Nat} (ht : t.evaluable) (he : Layout t ext)
    {p i fuel n : Nat} (hn : n < t.term.nodes.size) (h : viewAt t p i fuel n)
    (c : Coord) (hc : Inside ext (t.labelsOf n) c) :
    ∃ a ls d, t.nd a = .input 0 ls ∧ position t.term ls .position = some (p,i) ∧
      Inside ext ls d ∧ ∀ env : Env ℝ, env.ext = ext → ∀ j < ext p,
        t.v env n (c.set p j) = env.input 0 (ls.map (d.set p j)) := by
  induction fuel generalizing n c with
  | zero => contradiction
  | succ fuel ih =>
    simp only [viewAt, Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨hp, h⟩ := h
    split at h <;> try contradiction
    · rename_i ls hm
      simp only [Valued.labelsOf, hm, Node.labels] at hp hc
      exact ⟨n, ls, c, hm, hp, hc, fun env _ j _ => by rw [t.v_fix ht env hn]; simp [Valued.step, hm]⟩
    · rename_i ls a axes act hm
      have ha := (t.evaluable_node ht hn).2.1 a (by simp [hm, Node.operands])
      simp only [Valued.labelsOf, hm, Node.labels] at hc
      obtain ⟨hr, hv⟩ := Bool.and_eq_true_iff.mp h
      obtain ⟨d, hd, heq⟩ := move_row ht he hn hm hr hc
      obtain ⟨u, us, v, hu, hs, hv', H⟩ := ih (ha.trans hn) hv d hd
      refine ⟨u, us, v, hu, hs, hv', fun env hext j hj => ?_⟩
      rw [t.v_fix ht env hn]
      simp only [Valued.step, hm, readAt, hext, heq j hj]
      exact H env hext j hj

/-- Fix *one* input feature tuple before varying either position or the values
    in the environment. In particular copies need not be distinct. -/
theorem view_sound {t : Valued} {ext : Nat → Nat} (he : Layout t ext)
    {i : Nat} (h : view t i) (c : Coord) (hc : Inside ext (t.labelsOf t.term.root) c) :
    ∃ p a ls d, position t.term (t.labelsOf t.term.root) .position = some (p,i) ∧
      t.nd a = .input 0 ls ∧ position t.term ls .position = some (p,i) ∧
      Inside ext ls d ∧ ∀ env : Env ℝ, env.ext = ext → ∀ j < ext p,
        t.eval env (c.set p j) = env.input 0 (ls.map (d.set p j)) := by
  unfold view at h
  cases hpos : position t.term (t.labelsOf t.term.root) .position with
  | none => simp [hpos] at h
  | some z =>
    obtain ⟨p,j⟩ := z
    simp only [hpos, Option.any_some] at h
    obtain ⟨h, ht⟩ := Bool.and_eq_true_iff.mp h
    have ht := covered_sound ht
    obtain ⟨a, ls, d, ha⟩ := at_view ht he (t.evaluable_root ht) h c hc
    refine ⟨p, a, ls, d, ?_, ha⟩
    cases hsize : t.term.nodes.size with
    | zero => have := t.evaluable_root ht; omega
    | succ m =>
      rw [hsize, viewAt, hpos] at h
      exact eq_of_beq (Bool.and_eq_true_iff.mp h).1

private theorem either_sound {f : Nat → Nat → Bool} {a b : Nat} (h : eitherOrder f a b) :
    ∃ x y, ([a,b] = [x,y] ∨ [a,b] = [y,x]) ∧ f x y = true := by
  rcases Bool.or_eq_true_iff.mp h with h | h
  · exact ⟨_, _, Or.inl rfl, h⟩
  · exact ⟨_, _, Or.inr rfl, h⟩

private theorem singleton {xs : List Nat} (hn : xs.Nodup) {k : Nat} (h : ∀ l, l ∈ xs ↔ l = k) :
    xs = [k] := by
  cases xs with
  | nil => simp at h
  | cons x xs =>
    obtain rfl := (h x).mp (List.mem_cons_self ..)
    cases xs with
    | nil => rfl
    | cons y ys =>
      have := (h y).mp (by simp)
      subst y; simp at hn

private theorem table_sound {t : Valued} {b p x w : Nat} {ys : List Nat} (h : table t b p ys x w) :
    ∃ k, feature t k = true ∧ k ∉ ys ∧ t.nd x = .input 0 [b,p,k] ∧
        t.nd w = .leaf (ys ++ [k]) ∧ t.val w = .param := by
  unfold table at h
  split at h <;> try contradiction
  simp at h
  grind

/-- A one-hot graph input contracts exactly one stored column, with the
    declared output features in order. Neither a permutation of the argument
    list nor moving the scalar factor to the other side changes it. -/
theorem column_sound {t : Valued} (h : column t) :
    ∃ b p ys k x w f, t.labelsOf t.term.root = b :: p :: ys ∧
      (labelOf t.term b).sort = .batch ∧ (labelOf t.term p).sort = .position ∧
      feature t k = true ∧ k ∉ ys ∧ ys ≠ [] ∧ (∀ l ∈ ys, feature t l = true) ∧
      t.nd x = .input 0 [b,p,k] ∧ t.nd w = .leaf (ys ++ [k]) ∧ t.val w = .param ∧
      t.nd f = .leaf [] ∧ t.val f = .factor ∧
      ∀ (env : Env ℝ) (c : Coord) (r : Nat), r < env.ext k →
        (∀ j < env.ext k, env.input 0 [c b, c p, j] = if j = r then 1 else 0) →
        t.eval env c = env.leaf w (ys.map c ++ [r]) * env.leaf f [] := by
  unfold column at h
  split at h <;> try contradiction
  rename_i b p ys a a' hroot
  simp only [Bool.and_eq_true, List.all_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff] at h
  obtain ⟨h, ht⟩ := h
  have ht := covered_sound ht
  obtain ⟨⟨⟨⟨hb, hp⟩, hys⟩, hs⟩, h⟩ := h
  have hb' : (labelOf t.term b).sort = .batch := by cases he : (labelOf t.term b).sort <;> rw [he] at hb <;> first | rfl | contradiction
  have hp' : (labelOf t.term p).sort = .position := by cases he : (labelOf t.term p).sort <;> rw [he] at hp <;> first | rfl | contradiction
  obtain ⟨e, f, he, hf⟩ := either_sound h
  unfold scaled at hf
  split at hf <;> try contradiction
  rename_i ls z z' hd hfac hval
  obtain ⟨rfl', ht'⟩ := Bool.and_eq_true_iff.mp hf
  have := eq_of_beq rfl'
  subst ls
  obtain ⟨x, w, hw, htable⟩ := either_sound ht'
  obtain ⟨k, hk, hy, hx, hw', hpar⟩ := table_sound htable
  have hb0 : b ≠ k := by rintro rfl; simp [feature, hb'] at hk; contradiction
  have hp0 : p ≠ k := by rintro rfl; simp [feature, hp'] at hk; contradiction
  refine ⟨b, p, ys, k, x, w, f, by simp [Valued.labelsOf, hroot, Node.labels], hb', hp', hk, hy,
    hys, hs, hx, hw', hpar, hfac, hval, ?_⟩
  have nr := t.evaluable_root ht
  have ne : e < t.term.nodes.size :=
    ((t.evaluable_node ht nr).2.1 e (by rw [hroot]; simp only [Node.operands]; grind)).trans nr
  have nf : f < t.term.nodes.size :=
    ((t.evaluable_node ht nr).2.1 f (by rw [hroot]; simp only [Node.operands]; grind)).trans nr
  have nx : x < t.term.nodes.size :=
    ((t.evaluable_node ht ne).2.1 x (by rw [hd]; simp only [Node.operands]; grind)).trans ne
  have nw : w < t.term.nodes.size :=
    ((t.evaluable_node ht ne).2.1 w (by rw [hd]; simp only [Node.operands]; grind)).trans ne
  have hk' : t.summed (b :: p :: ys) [z,z'] = [k] := by
    apply singleton (t.summed_nodup _ _)
    intro l
    rw [t.mem_summed]
    rcases hw with hw|hw <;> rw [hw] <;> simp [Valued.labelsOf, hx, hw', Node.labels] <;> grind
  intro env c r hr hv
  have hvx (j : Nat) (hj : j < env.ext k) :
      t.v env x (c.set k j) = if j = r then 1 else 0 := by
    rw [t.v_fix ht env nx]
    simpa [Valued.step, hx, Coord.set_ne _ _ hb0, Coord.set_ne _ _ hp0] using hv j hj
  have hd' : t.v env e c = env.leaf w (ys.map c ++ [r]) := by
    rw [t.v_fix ht env ne]
    simp only [Valued.step, hd, hk', boxSum_cons, boxSum_nil]
    rw [Finset.sum_eq_single_of_mem r (Finset.mem_range.mpr hr)]
    · have hys' : ys.map (c.set k r) = ys.map c :=
        List.map_congr_left fun l hl => Coord.set_ne _ _ (by rintro rfl; contradiction)
      rcases hw with hw|hw <;> rw [hw] <;>
        simp [prodList_eq, hvx r hr, t.v_fix ht env nw, Valued.step, hw', hpar, hys']
    · intro j hj hjr
      rcases hw with hw|hw <;> rw [hw] <;> simp [prodList_eq, hvx j (Finset.mem_range.mp hj), hjr]
  change t.v env t.term.root c = _
  rw [t.v_fix ht env nr]
  simp only [Valued.step, hroot]
  rcases he with he|he <;> rw [he] <;>
    simp [Fn.ofName, Fn.apply, hd', t.v_fix ht env nf, Valued.step, hfac, hval, mul_comm]

open MeasureTheory Finset

/-- Fix the conditioning data (in particular the probabilities and the input).
    The selected coordinate can be an arbitrary function of the output
    feature, with no injectivity assumption. Its source is fixed over keys.
    Hence the second moment is the Gram energy of the *same* convex row. -/
theorem value_energy {Ω ι κ : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {d m : ℕ} (source : κ → ι) (r : κ) (w : ι → Fin d → Ω → ℝ)
    (p : Fin m → ℝ) (H : Fin m → Fin d → ℝ) (σ : ℝ)
    (hL : ∀ i u, MemLp (w i u) 2 μ) (hv : ∀ i u, ∫ ω, w i u ω ^ 2 ∂μ = σ^2)
    (hc : ∀ i u v, v ≠ u → ∫ ω, w i u ω * w i v ω ∂μ = 0) :
    ∫ ω, (∑ j, p j * ∑ u, H j u * w (source r) u ω)^2 ∂μ =
      σ^2 * ∑ u, (∑ j, p j * H j u)^2 := by
  let row := fun u ω => (∑ j, p j * H j u) * w (source r) u ω
  have he (ω) : (∑ j, p j * ∑ u, H j u * w (source r) u ω) = ∑ u, row u ω := by
    simp_rw [mul_sum, row, sum_mul, mul_assoc]
    rw [sum_comm]
  simp_rw [he]
  have hw : ∀ u ∈ univ, MemLp (row u) 2 μ := fun u _ => (hL _ u).const_mul _
  have hx : ∀ u ∈ univ, ∀ v ∈ univ, v ≠ u → ∫ ω, row u ω * row v ω ∂μ = 0 := by
    intro u _ v _ h
    unfold row
    simp_rw [mul_mul_mul_comm (∑ j, p j * H j u) _ (∑ j, p j * H j v), integral_const_mul, hc _ _ _ h, mul_zero]
  rw [Orthogonal.sum_second_moment_of_cross hw hx, mul_sum]
  exact sum_congr rfl fun u _ => by
    simp only [row, mul_pow, integral_const_mul, hv]; rw [mul_comm]

/-- Combine with the finite lookup-led estimate. Charge errors before
    averaging; the weights may depend on the residual. This is not a
    concentration theorem supplying the two entrywise hypotheses. -/
theorem value_lower {Ω ι κ τ : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {d m : ℕ} (source : κ → ι) (r : κ) (w : ι → Fin d → Ω → ℝ)
    (p a : Fin m → ℝ) (T : Finset τ) (L : Fin m → Fin d → ℝ) (W : τ → Fin m → Fin d → ℝ)
    (σ v b ε δ : ℝ) (hL : ∀ i u, MemLp (w i u) 2 μ) (hw : ∀ i u, ∫ ω, w i u ω ^ 2 ∂μ = σ^2)
    (hcross : ∀ i u z, z ≠ u → ∫ ω, w i u ω * w i z ω ∂μ = 0)
    (hp : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1) (ha : ∀ i, b ≤ a i) (hb : 0 ≤ b) (hv : 0 ≤ v)
    (hl : ∀ i j, (if i = j then v else 0) ≤ (∑ k, L i k * L j k) + ε)
    (hc : ∀ i j, -δ ≤ ∑ k, L i k * ∑ t ∈ T, W t j k) :
    let H := fun j u => a j * (L j u + ∑ t ∈ T, W t j u)
    σ^2 * (b^2 * v / m) ≤ (∫ ω, (∑ j, p j * ∑ u, H j u * w (source r) u ω)^2 ∂μ) +
      σ^2 * ((ε + 2 * δ) * (∑ i, p i * a i)^2) := by
  intro H
  rw [value_energy source r w p H σ hL hw hcross, ← mul_add]
  apply mul_le_mul_of_nonneg_left _ (sq_nonneg _)
  simpa only [H, mul_assoc] using stream_gram_lower T p a L W v b ε δ hp hs ha hb hv hl hc

private theorem placement {order xs : List Nat} (c : Coord)
    (hn : order.Nodup) (hs : xs.length = order.length) :
    order.map (c.put order xs) = xs := by
  induction order generalizing xs c with
  | nil => simp_all
  | cons i ls ih =>
    cases xs with
    | nil => simp at hs
    | cons x xs =>
      rw [List.nodup_cons] at hn
      simp only [List.length_cons, Nat.succ.injEq] at hs
      rw [List.map_cons, Coord.put, List.headD_cons, List.tail_cons, Coord.put_not_mem _ hn.1,
        Coord.set_same, ih _ hn.2 hs]

/-- At every rank the executed output-to-storage axis order separates all
    distinct logical cells. In particular its composition with a column
    selection never identifies two different (feature, id) tuples. -/
theorem order_injective {rank : Nat} {order xs ys : List Nat} (h : orderOk rank order)
    (hx : xs.length = rank) (hy : ys.length = rank)
    (he : ∀ i < rank, Coord.put (fun _ => 0) order xs i = Coord.put (fun _ => 0) order ys i) :
    xs = ys := by
  simp only [orderOk, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, List.all_eq_true] at h
  obtain ⟨⟨rfl, hn⟩, hr⟩ := h
  exact (placement (fun _ => 0) hn hx).symm.trans
    ((List.map_congr_left (fun i hi => he i (hr i hi))).trans (placement _ hn hy))

end TensorEngine.Core.ValueRows
