/- A return followed by a window and then an arbitrary number of Gaussian tail gates.
   Each extra gate adds an exponential to the inverse pivot. -/
import TensorEngine.Proofs.DyckTower.Identify
import TensorEngine.Proofs.DyckTracking.Regression

open MeasureTheory ProbabilityTheory Finset Real
open scoped ENNReal

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward
open BorelFeedback.VarDim.Tower (Witness gateMeas gatePos windowBound tailBound)

/-- Upper bound on the window pivot and its successive tail pivots. -/
def rarePivot (R : ℝ) : ℕ → ℝ
  | 0 => exp (-(R-2)^2 / 2)
  | j + 1 => exp (-1 / (2 * rarePivot R j))

namespace Rare

variable (p : ℕ)

/-- A, its transpose, then p+1 fresh matrices acting on the original input class. -/
private def layout : Usage Bool (p + 2) 0 where
  skeleton := {
    mat := fun j => ⟨min (j-1) (p+1), by omega⟩
    tr := fun j => decide (j = 1)
    source := fun _ => false
    target := fun i => decide (i.val = 0)
    time := Fin.elim0
    ordered := fun i => Fin.elim0 i
    scalar := fun i => Fin.elim0 i
    φ := fun _ _ => 0
    momentClass := Fin.elim0 }
  reads j := if j = 0 then ∅ else {j-1}
  causal := by
    intro j i hi
    cases j with
    | zero => simp at hi
    | succ j =>
      have hij : i = j := by simpa using hi
      subst i
      refine ⟨by omega, ?_⟩
      change (if decide (j = 1) then false else decide (min (j-1) (p+1) = 0)) =
        (if decide (j+1 = 1) then decide (min (j+1-1) (p+1) = 0) else false)
      simp only [decide_eq_true_eq]
      split_ifs <;> simp <;> omega

private lemma finish : (2 :: List.range' 3 p).getLastD 0 + 1 = p + 3 := by
  change (List.range' 2 (p+1)).getLastD 0 + 1 = p + 3
  simp only [List.getLastD_eq_getLast?, List.getLast?_range', Nat.succ_ne_zero, ite_false, Option.getD_some]
  omega

private lemma mat_inj {i j : ℕ} (hi : i < j) (hj : j < p + 3)
    (he : (layout p).skeleton.mat i = (layout p).skeleton.mat j) : i = 0 ∧ j = 1 := by
  have : min (i-1) (p+1) = min (j-1) (p+1) := congrArg Fin.val he
  omega

private def chain : Witness (layout p) 1 0 where
  tree := ⟨⟨by decide, rfl⟩, .leaf (by simp [layout])⟩
  first := 2
  rest := List.range' 3 p
  reads := by
    have h : (List.range (p+3)).IsChain (fun i j => i ∈ (layout p).reads j) :=
      (List.isChain_range ..).mpr fun i _ => by simp [layout]
    rw [List.range_eq_range', List.range'_succ] at h
    exact h.tail
  simple := by
    rw [finish]
    intro j hj i hi he
    obtain ⟨hm, ht⟩ := (cls_eq_iff ..).mp he
    obtain ⟨rfl, rfl⟩ := mat_inj p hi hj hm
    exact absurd ht Bool.false_ne_true
  fresh := by
    change ((List.range' 2 (p+1)).map (layout p).skeleton.mat).Nodup
    refine (List.nodup_range' 1).map_on fun i hi j hj he => ?_
    have := congrArg Fin.val he
    change min (i-1) (p+1) = min (j-1) (p+1) at this
    simp only [List.mem_range'_1] at hi hj
    omega
  clean := by
    intro i hi j hj he
    change i ∈ List.range' 2 (p+1) at hi
    change j ∈ [0,1] at hj
    simp at hi hj
    have := mat_inj p (i := j) (j := i) (by omega) (by omega) he.symm
    omega

/-- All the listed reads are used: 1, the opening row, then the window and tail indicators. -/
def usage : Usage Bool (p + 2) 0 :=
  { layout p with skeleton := (chain p).program }

private lemma adjacent (i : ℕ) (hi : i+1 < p+3) : [i,i+1] <:+: (chain p).route := by
  change [i,i+1] <:+: List.range' 0 (p+3)
  refine ⟨List.range' 0 i, List.range' (i+2) (p+3-(i+2)), ?_⟩
  have he := List.range'_append_1 (s := 0) (m := i) (n := p+3-i)
  rw [Nat.zero_add, show i + (p+3-i) = p+3 by omega, show p+3-i = (p+3-(i+2))+2 by omega,
    List.range'_succ, List.range'_succ] at he
  simpa only [List.append_assoc, List.cons_append, List.nil_append] using he

theorem reusable : FreeReusable (usage p) (p+3) := by
  refine FreeReusable.of_moment_free ⟨fun j _ => (chain p).gateMeasurable j, fun j _ => ?_⟩ ?_
  · have hg := (chain p).growth (⟨fun _ => 1, fun _ => Nat.one_pos⟩ : PosProfile Bool) j
    rw [Witness.φ, moment_free_freeze] at hg
    exact hg
  intro j hj u v huv
  change (chain p).input j ((layout p).skeleton.mask _ u) = (chain p).input j ((layout p).skeleton.mask _ v)
  cases j with
  | zero => rfl
  | succ i =>
    have he := huv ⟨i, by omega⟩ (by simp [usage, layout])
    unfold Witness.input
    rw [(chain p).predecessor (adjacent p i hj)]
    simp [eg, Program.mask, he]

variable (n : PosProfile Bool)

private lemma roots : (chain p).Q n 0 = 1 ∧ (chain p).Q n 1 = 1 ∧
    ∀ u, (chain p).mean n 1 u = (layout p).edgeRatio 1 n := by
  have he : (chain p).stop = p+3 := finish p
  have hj : 0 < (chain p).stop := by omega
  have : IsProbabilityMeasure ((chain p).μ n) := (chain p).probability n le_rfl
  refine ⟨?_, ?_, ?_⟩
  · rw [(chain p).energy n hj]
    simp [(chain p).unit n hj.le]
  · rw [((chain p).rootPop n).1]
    rfl
  · intro u
    rw [((chain p).rootPop n).2, Refocusing.monomial_eq]
    change _ * (Derivation.leaf _).weight _ _ = _
    rw [Derivation.weight_leaf, mul_one]

private lemma next_q {i : ℕ} (hi : i+2 < p+3) {m : ℝ} (hm : ∀ u, (chain p).mean n (i+1) u = m) :
    (chain p).Q n (i+2) = (gaussianReal 0 1).real
      (Tower.gate (i+2 == 2) m (√((chain p).Q n (i+1)))) := by
  let W := chain p
  have he : W.stop = p+3 := finish p
  have h : Measurable (fun x => Witness.bit (i+2 == 2) x ^ 2) :=
    (measurable_const.indicator (gateMeas ..)).pow_const _
  rw [W.energy n (show i+2 < W.stop by omega)]
  simp only [W.readX n (adjacent p (i+1) hi), ite_eq_right (by omega : ¬ i+2 ≤ 1)]
  change (∫ u, Witness.bit (i+2 == 2) (eg u (i+1)) ^ 2 ∂W.μ n) = _
  rw [W.marginal n (by omega) hm h]
  have hi' (z : ℝ) : Witness.bit (i+2 == 2) (m+√(W.Q n (i+1))*z)^2 =
      (Tower.gate (i+2 == 2) m (√(W.Q n (i+1)))).indicator 1 z := by
    cases (i+2 == 2) <;> simp [Witness.bit, Tower.gate, Set.indicator]
  simp_rw [hi']
  rw [integral_indicator_one (gateMeas ..)]

private lemma fresh {i : ℕ} (hi : i+2 < p+3) : ∀ u, (chain p).mean n (i+2) u = 0 := by
  apply (chain p).freshMean n
  change i+2 ∈ List.range' 2 (p+1)
  simp only [List.mem_range'_1]
  omega

theorem positive : ∀ j < p+3, 0 < pivot (usage p) n j := by
  change ∀ j < p+3, 0 < (chain p).Q n j
  intro j
  induction j with
  | zero => exact fun _ => zero_lt_one.trans_eq (roots p n).1.symm
  | succ j ih =>
    intro hj
    have hq := ih (by omega)
    cases j with
    | zero => exact zero_lt_one.trans_eq (roots p n).2.1.symm
    | succ i =>
      obtain ⟨m, hm⟩ : ∃ m, ∀ u, (chain p).mean n (i+1) u = m := by
        cases i
        · exact ⟨_, (roots p n).2.2⟩
        · exact ⟨_, fresh p n (by omega)⟩
      rw [next_q p n hj hm]
      exact gatePos _ _ (sqrt_pos.mpr hq)

private lemma upper (hR : 2 < (layout p).edgeRatio 1 n) :
    ∀ i ≤ p, pivot (usage p) n (i+2) ≤ rarePivot ((layout p).edgeRatio 1 n) i := by
  change ∀ i ≤ p, (chain p).Q n (i+2) ≤ _
  intro i hi
  induction i with
  | zero =>
    rw [next_q p n (by omega) (roots p n).2.2, (roots p n).2.1, rarePivot]
    simpa using windowBound hR (d := (layout p).edgeRatio 1 n) (by simp)
      (s := √1) (Q := 1) (by simp) one_pos
  | succ i ih =>
    have hq : 0 < (chain p).Q n (i+2) := positive p n _ (by omega)
    have hle := ih (by omega)
    rw [next_q p n (by omega) (fresh p n (by omega)), rarePivot]
    refine tailBound ?_ (hq.trans_le hle)
    rw [abs_of_nonneg (sqrt_nonneg _)]
    exact sqrt_le_sqrt hle

private lemma region {R : ℝ} (hR : (layout p).edgeRatio 1 n ≤ R) :
    n ∈ DyckRegion (usage p) (p+3) (R : WithTop ℝ) := by
  intro j hj t T
  have ht := T.root.1
  obtain ⟨he, -⟩ := (cls_eq_opp_iff ..).mp T.root.2
  obtain ⟨rfl, rfl⟩ := mat_inj p ht hj he
  rw [Refocusing.monomial_eq]
  cases T.derive with
  | leaf =>
    rw [Derivation.weight_leaf, mul_one]
    exact WithTop.coe_le_coe.mpr hR
  | node hs ho _ _ =>
    have := ((usage p).causal _ _ hs).1
    have := ho.1
    omega

/-- At every integral radius above two and arbitrary minimum width, a program of length p+3
has positive pivots everywhere but last pivot at most the window bound iterated through p tails. -/
theorem sharp : FreeReusable (usage p) (p+3) ∧
    (∀ j < p+3, PolyJet Set.univ (gate (usage p) j)) ∧ (∀ n, ∀ j < p+3, 0 < pivot (usage p) n j) ∧
    ∀ R : ℕ, 2 < R → ∀ w : ℕ, 0 < w → ∃ n ∈ DyckRegion (usage p) (p+3) ((R : ℝ) : WithTop ℝ),
      (∀ b, w ≤ n.val b) ∧ pivot (usage p) n (p+2) ≤ rarePivot R p := by
  have h := reusable p
  refine ⟨h, fun j hj => .of_moment_free ⟨fun _ ht => h.gate_meas ht 0, h.poly⟩ hj,
    positive p, fun R hR w hw => ?_⟩
  have hR0 : 0 < R := by omega
  let m : PosProfile Bool := ⟨fun b => if b then R^2 * w else w, fun b => by
    change 0 < if b then R^2 * w else w
    split <;> positivity⟩
  have he : (layout p).edgeRatio 1 m = R := by
    change √(((R^2 * w : ℕ) : ℝ) / w) = R
    rw [Nat.cast_mul, Nat.cast_pow, mul_div_cancel_right₀ _ (by positivity), sqrt_sq (by positivity)]
  refine ⟨m, region p m he.le, fun b => ?_, ?_⟩
  · change w ≤ if b then R^2 * w else w
    split
    · exact Nat.le_mul_of_pos_left w (by positivity)
    · exact le_rfl
  · rw [← he]
    exact upper p m ((show (2 : ℝ) < R by exact_mod_cast hR).trans_eq he.symm) p le_rfl

end Rare

end TensorEngine.DyckTracking
