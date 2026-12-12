import TensorEngine.Proofs.Programs.Measurable.PLLimit
import TensorEngine.Proofs.Programs.Univ.Layered.Split
import TensorEngine.Proofs.RankFree.SpikeMoment
import TensorEngine.Proofs.RankFree.SpikeReadout

open Filter MeasureTheory ProbabilityTheory Topology
open scoped Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

private lemma spike_emp_same {n j : ℕ} (γ : ℝ) (G : Fin n → Row j) (l : ℕ) :
    (spikeProgram true γ).emp G l = (spikeProgram false γ).emp G l := by
  unfold Program.emp
  rw [Program.scalars, Program.scalars]
  change ((if l < count 1 (fun _ => 1) j then _ else 0) : ℝ) =
    (if l < count 1 (fun _ => 1) j then _ else 0)
  by_cases h : l < count 1 (fun _ => 1) j
  · rw [if_pos h, if_pos h]
    rfl
  · rw [if_neg h, if_neg h]

private lemma spike_prefix_compare (γ : ℝ) {n j : ℕ} (hj : j ≤ 3) (W W' : Draw 2 n)
    (hb : blk W (0 : Fin 2) = blk W' (0 : Fin 2)) :
    (spikeProgram true γ).rows j n W = (spikeProgram false γ).rows j n W' := by
  induction j with
  | zero => rfl
  | succ j ih =>
    have hj' : j < 3 := hj
    let P : Program 2 4 1 := spikeProgram true γ
    let Q : Program 2 3 1 := spikeProgram false γ
    have hrow : P.rows j n W = Q.rows j n W' := ih hj'.le
    have hmat : P.mat j = 0 := by simp [P, spikeProgram, hj'.ne]
    have hblock : blk W (P.mat j) = blk W' (Q.mat j) := by
      rw [hmat, show Q.mat j = 0 from hmat, hb]
    have hX : GenX.xin P.input (Q.rows j n W') j = GenX.xin Q.input (Q.rows j n W') j := by
      simp only [GenX.xin, dite_eq_left le_rfl]
      funext i
      change P.input j (Q.rows j n W') i = Q.input j (Q.rows j n W') i
      simp only [Program.input, ite_eq_left hj', ite_eq_left (show j < 4 by omega)]
      have he : (fun l : Fin (count 1 P.stage j) => P.emp (Q.rows j n W') l) =
          fun l : Fin (count 1 P.stage j) => Q.emp (Q.rows j n W') l := funext fun l => spike_emp_same γ _ l
      rw [he]
      rfl
    change GenX.gvarsT P.mat P.tr P.input n (j + 1) W =
      GenX.gvarsT Q.mat Q.tr Q.input n (j + 1) W'
    change GenX.gvarsT P.mat P.tr P.input n j W = GenX.gvarsT Q.mat Q.tr Q.input n j W' at hrow
    simp only [GenX.gvarsT, hrow, hblock]
    exact congrArg (fun x : Row n => fun i => Fin.snoc (α := fun _ => ℝ) (Q.rows j n W' i)
      ((if Q.tr j then Ops.linearT (1 / √(n : ℝ)) (blk W' (Q.mat j)) x
        else Ops.linear (1 / √(n : ℝ)) (blk W' (Q.mat j)) x) i)) hX

private lemma spike_prefix_join (γ : ℝ) {n j : ℕ} (hj : j ≤ 3)
    (a : Fin n → Row n) (b : Univ.Rest 2 n (1 : Fin 2) → ℝ) :
    (spikeProgram true γ).rows j n (Univ.join 1 a b) =
    (spikeProgram false γ).rows j n (Univ.join 1 0 b) := by
  apply spike_prefix_compare γ hj
  funext i l
  simp [blk, Univ.join]

private lemma spike_extra_join {n : ℕ} (a : Fin n → Row n)
    (b : Univ.Rest 2 n (1 : Fin 2) → ℝ) :
    (fun i => (spikeProgram true (1 / 4)).rows 4 n (Univ.join 1 a b) i 3) =
      Ops.linear (1 / √(n : ℝ)) a
        (fun i => ((spikeProgram false (1 / 4)).rows 3 n (Univ.join 1 0 b) i 2) ^ 2) := by
  let P : Program 2 4 1 := spikeProgram true (1 / 4)
  let Q : Program 2 3 1 := spikeProgram false (1 / 4)
  let W := Univ.join (1 : Fin 2) a b
  have hrow : P.rows 3 n W = Q.rows 3 n (Univ.join 1 0 b) := spike_prefix_join _ le_rfl a b
  change (fun i => GenX.gvarsT P.mat P.tr P.input n 4 W i (Fin.last 3)) = _
  rw [ClipMom.gvarsT_last (mat := P.mat) (tr := P.tr) P.input W]
  have hblock : blk W (1 : Fin 2) = a := by
    funext i j
    simp [W, Univ.join, blk]
  have hin : P.input 3 (P.rows 3 n W) =
      (fun i => ((spikeProgram false (1 / 4)).rows 3 n (Univ.join 1 0 b) i 2) ^ 2) := by
    rw [hrow]
    rfl
  change (ClipMom.act P.mat P.tr W 3 (P.input 3 (P.rows 3 n W))) = _
  rw [hin]
  change Ops.linear (1 / √(n : ℝ)) (blk W 1) _ = _
  rw [hblock]

private lemma spike_extra_expReadout :
    Conv Rate.ProbRate (fun n W => avg fun i =>
      Real.exp (-((spikeProgram true (1 / 4)).rows 4 n W i 3) ^ 2)) 0 := by
  let Q : Program 2 3 1 := spikeProgram false (1 / 4)
  let Ω (n : ℕ) := Univ.Rest 2 n (1 : Fin 2) → ℝ
  let μ (n : ℕ) := Univ.restLaw (gaussianReal 0 1) 2 n 1
  let x (n : ℕ) (b : Ω n) : Row n := fun i => (Q.rows 3 n (Univ.join 1 0 b) i 2) ^ 2
  let S (n : ℕ) := Univ.splitEquiv (n := n) (1 : Fin 2)
  have hsplit (n : ℕ) : MeasurePreserving (S n) (matsLaw 2 n) ((Limits.weightLaw n n).prod (μ n)) :=
    Univ.measurePreserving_split (n := n) (gaussianReal 0 1) (1 : Fin 2)
  have hX := input_measurable Q ∅ (degree_program_mixed Q
    (spike_linear_hypotheses (γ := 1 / 4) (by norm_num) (by norm_num)).1
    (spike_linear_hypotheses (γ := 1 / 4) (by norm_num) (by norm_num)).2)
  have hjoin (n : ℕ) : Measurable (fun b : Ω n => Univ.join 1 (0 : Fin n → Row n) b) := by
    have hp : Measurable (fun b : Ω n => ((0 : Fin n → Row n), b)) :=
      measurable_const.prodMk measurable_id
    have hm := (S n).symm.measurable.comp hp
    change Measurable (fun b => (S n).symm ((0 : Fin n → Row n), b)) at hm
    simpa only [S, Univ.splitEquiv_symm_apply] using hm
  have hx (n : ℕ) : Measurable (x n) := by
    apply measurable_pi_iff.2
    intro i
    exact (((measurable_pi_apply (2 : Fin 3)).comp ((measurable_pi_apply i).comp
      (ClipMom.measurable_gvarsT (mat := Q.mat) (tr := Q.tr) hX 3))).comp (hjoin n)).pow_const _
  have hdiv (B : ℝ) : Rate.ProbRate fun n => μ n {b | Stab.ms (x n b) ≤ B} := by
    have htail := spike_diverges (p := 4) (γ := 1 / 4) (by norm_num) (by norm_num) (by norm_num) B
    have hprob (n : ℕ) : μ n {b | Stab.ms (x n b) ≤ B} =
        matsLaw 2 n {W | (avg fun i => |Q.rows 3 n W i 2| ^ (4 : ℝ)) ≤ B} := by
      let A : Set (Ω n) := {b | Stab.ms (x n b) ≤ B}
      have hm : MeasurableSet A := by
        apply measurableSet_le _ measurable_const
        unfold Stab.ms
        fun_prop
      have hmp := (measurePreserving_snd (μ := Limits.weightLaw n n) (ν := μ n)).comp (hsplit n)
      rw [← hmp.map_eq, Measure.map_apply hmp.measurable hm]
      congr 1
      ext W
      have hjoinW : Univ.join 1 (S n W).1 (S n W).2 = W := by
        rw [← Univ.splitEquiv_symm_apply]
        exact (S n).symm_apply_apply W
      have hp := spike_prefix_join (1 / 4) (by decide : 3 ≤ 3) (S n W).1 (S n W).2
      have hqp : (spikeProgram false (1 / 4)).rows 3 n W = Q.rows 3 n (Univ.join 1 0 (S n W).2) := by
        rw [hjoinW] at hp
        exact (spike_prefix_compare (1 / 4) (by decide : 3 ≤ 3) W W rfl).symm.trans hp
      change Stab.ms (x n (S n W).2) ≤ B ↔ (avg fun i => |Q.rows 3 n W i 2| ^ (4 : ℝ)) ≤ B
      have hpow (z : ℝ) : |z| ^ (4 : ℝ) = (z ^ 2) ^ 2 := by
        rw [show (4 : ℝ) = ((2 * 2 : ℕ) : ℝ) by norm_num, Real.rpow_natCast,
          (even_two_mul 2).pow_abs, pow_mul]
      simp only [x, Stab.ms, avg, ← hqp, hpow, Q]
    simpa only [hprob] using htail
  have hc := fresh_expReadout_cv μ x hx hdiv
  have hp (n : ℕ) : MeasurePreserving (fun W => ((S n W).2, (S n W).1)) (matsLaw 2 n)
      ((μ n).prod (Limits.weightLaw n n)) := Measure.measurePreserving_swap.comp (hsplit n)
  apply Rate.CvI.congr _ (hc.transport Rate.rateIdeal_probRate (fun n => (hp n).measurable) (fun n => (hp n).map_eq))
  intro n W
  have he : Univ.join 1 (S n W).1 (S n W).2 = W := by
    rw [← Univ.splitEquiv_symm_apply]
    exact (S n).symm_apply_apply W
  have h := spike_extra_join (S n W).1 (S n W).2
  rw [he] at h
  exact (congrArg expReadout h).symm

set_option maxHeartbeats 800000 in
/-- The first three gates retain linear growth; a fresh quadratic use breaks a bounded test. -/
lemma extra_bounded_test_fails :
    let P := spikeProgram true (1 / 4)
    (∀ k < 3, HCont 1 (P.φ k) (P.law k) (fun l => P.star k l)) ∧ P.scalarCont (fun _ => 2) ∧
    Conv Rate.ProbRate (fun n W => avg fun i =>
      Real.exp (-(P.rows 4 n W i 3) ^ 2)) 0 ∧
    (∫ u, Real.exp (-(u 3) ^ 2) ∂P.law 4) = 1 := by
  obtain ⟨hg, hs⟩ := spike_prefix_hypotheses true (γ := 1/4) (by norm_num) (by norm_num)
  refine ⟨hg, hs, ?_, ?_⟩
  · exact spike_extra_expReadout
  · let P : Program 2 4 1 := spikeProgram true (1 / 4)
    have hs : P.star 1 0 = 0 := spike_star_one true (1 / 4)
    have hpoly (k : ℕ) : Measurable (P.frozen 4 k) ∧ Measurable.PolyBounded (P.frozen 4 k) := by
      by_cases hk : k < 4
      · rw [P.frozen_gate_eq 4 k hk]
        interval_cases k
        · change Measurable (fun _ : Row 0 => 1) ∧ Measurable.PolyBounded (fun _ : Row 0 => 1)
          exact ⟨measurable_const, Measurable.PolyBounded.const _⟩
        · have hz : (fun u => P.φ 1 (u, fun l => P.star 1 l)) = fun _ => 0 := by
            funext u
            change movingGate (eg u 0) (P.star 1 0) = 0
            simp [movingGate, hs]
          rw [hz]
          exact ⟨measurable_const, Measurable.PolyBounded.const _⟩
        · have h := signed_rpow_hcont 1 (by norm_num : (0 : ℝ) < 1 / 4) (by norm_num)
            (0 : Measure (Row 2)) (fun l : Fin (count 1 P.stage 2) => P.star 2 l)
          obtain ⟨hm, ⟨ρ, hρ, A, hA, h⟩, _⟩ := h
          let θ : Row (count 1 P.stage 2) := fun l => P.star 2 l
          have hθ : Measurable (fun u : Row 2 => (u, θ)) :=
            measurable_id.prodMk measurable_const
          exact ⟨hm.comp hθ, A, 1,
            fun u => h u (fun l : Fin (count 1 P.stage 2) => P.star 2 l) (by simpa using hρ.le)⟩
        · change Measurable (fun u : Row 3 => (eg u 2) ^ 2) ∧
            Measurable.PolyBounded (fun u : Row 3 => (eg u 2) ^ 2)
          refine ⟨(Measurable.measurable_eg _ _).pow_const _, 1, 2, fun u => ?_⟩
          change |eg u 2 ^ 2| ≤ 1 * (1 + ‖u‖) ^ 2
          rw [one_mul, abs_of_nonneg (sq_nonneg _), ← sq_abs]
          exact pow_le_pow_left₀ (abs_nonneg _) ((abs_eg_le_norm u 2).trans (le_add_of_nonneg_left zero_le_one)) _
      · rw [P.frozen_gate_outside 4 k (Nat.le_of_not_lt hk)]
        exact ⟨measurable_const, Measurable.PolyBounded.const _⟩
    let X : GenX.InMap := Measurable.rowX 1 (P.frozen 4)
    have hx (k n : ℕ) (W : Draw 2 n) (i : Fin n) :
        X k (P.frozenRows k n W) i = P.frozen 4 k (P.frozenRows k n W i) := by
      simp [X, Measurable.rowX]
    have hlast (k n : ℕ) (W : Draw 2 n) (h : X k (P.frozenRows k n W) = 0) :
        (fun i => P.frozenRows (k + 1) n W i (Fin.last k)) = 0 := by
      change (fun i => GenX.gvarsT P.mat P.tr X n (k+1) W i (Fin.last k)) = 0
      rw [ClipMom.gvarsT_last (mat := P.mat) (tr := P.tr) X, h]
      funext i
      cases ht : P.tr k <;> simp [ClipMom.act, ht, Ops.linear_apply, Ops.linearT_apply]
    have h₁ (n : ℕ) (W : Draw 2 n) : (fun i => P.frozenRows 2 n W i 1) = 0 := by
      apply hlast 1 n W
      funext i
      rw [hx, P.frozen_gate_eq 4 1 (by decide)]
      change movingGate (eg (P.frozenRows 1 n W i) 0) (P.star 1 0) = 0
      simp [movingGate, hs]
    have h₂ (n : ℕ) (W : Draw 2 n) : (fun i => P.frozenRows 3 n W i 2) = 0 := by
      apply hlast 2 n W
      funext i
      rw [hx, P.frozen_gate_eq 4 2 (by decide)]
      have hi := congrFun (h₁ n W) i
      change P.frozenRows 2 n W i 1 = 0 at hi
      change Real.sign (eg (P.frozenRows 2 n W i) 1) * |eg (P.frozenRows 2 n W i) 1| ^ (1 / 4 : ℝ) = 0
      rw [show eg (P.frozenRows 2 n W i) 1 = 0 from hi]
      simp
    have h₃ (n : ℕ) (W : Draw 2 n) : (fun i => P.frozenRows 4 n W i 3) = 0 := by
      apply hlast 3 n W
      funext i
      rw [hx, P.frozen_gate_eq 4 3 (by decide)]
      have hi := congrFun (h₂ n W) i
      change P.frozenRows 3 n W i 2 = 0 at hi
      change (eg (P.frozenRows 3 n W i) 2) ^ 2 = 0
      rw [show eg (P.frozenRows 3 n W i) 2 = 0 from hi]
      simp
    let f (u : Row 4) := Real.exp (-(u 3) ^ 2)
    have hf : Measurable f := by
      unfold f
      fun_prop
    have hfp : Measurable.PolyBounded f := by
      refine ⟨1, 0, fun u => ?_⟩
      simp only [f, pow_zero, mul_one, abs_of_pos (Real.exp_pos _)]
      exact Real.exp_le_one_iff.mpr (neg_nonpos.mpr (sq_nonneg _))
    have hAvg := (frozen_stats P le_rfl hpoly).average f hf hfp
    have hOne {n : ℕ} (hn : 1 ≤ n) (W : Draw 2 n) : avg (fun i => f (P.frozenRows 4 n W i)) = 1 := by
      have hz (i : Fin n) : P.frozenRows 4 n W i 3 = 0 := congrFun (h₃ n W) i
      have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast (show n ≠ 0 by omega)
      simp [f, hz, avg, nsmul_eq_mul, div_self hn']
    apply Measurable.eq_of_invSqRate (matsLaw 2) (fun n W => avg (fun i => f (P.frozenRows 4 n W i)))
    · exact fun ε hε => (hAvg ε hε).invSqRate
    · intro ε hε
      exact (Rate.FastRate.mono (fun n hn => by simp [hOne hn, not_le_of_gt hε]) Rate.FastRate.zero).invSqRate

end TensorEngine.Programs.RankFree
