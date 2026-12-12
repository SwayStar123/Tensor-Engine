import TensorEngine.Proofs.RankFree.OpNorm
import TensorEngine.Proofs.RankFree.OscTransfer
import TensorEngine.Proofs.Programs.Rate.Stab

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.RankFree

/-- For fast tails, run the arbitrary-law perturbation step at every polynomial weight. -/
private lemma gvar_step_fast {M k : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X Y : GenX.InMap)
    (hx : Conv Rate.FastRate (fun n W => Stab.ms
      (GenX.xin X (GenX.gvarsT mat tr X n k W) k - GenX.xin Y (GenX.gvarsT mat tr Y n k W) k)) 0) :
    Conv Rate.FastRate (fun n W => Stab.ms fun i =>
      GenX.gvarsT mat tr X n (k + 1) W i (Fin.last k) -
        GenX.gvarsT mat tr Y n (k + 1) W i (Fin.last k)) 0 := by
  intro ε hε
  apply Rate.fast_event_of_weighted_prob (matsLaw M)
  intro q
  let μ := Rate.widthWeighted (matsLaw M) q
  have hop : Stab.OpNormBoundC M 8 μ := by
    intro m
    apply Rate.rateIdeal_invSqRate.null
    refine (Rate.fast_event_iff_weighted (matsLaw M) _).mp ?_ q
    refine Rate.FastRate.mono ?_ (fast_op_norm_eight (M := M))
    exact fun n _ => measure_mono fun W hW => ⟨m, hW⟩
  have hin : Stab.MsApprox 0 (fun n W => GenX.xin X (GenX.gvarsT mat tr X n k W) k -
      GenX.xin Y (GenX.gvarsT mat tr Y n k W) k) μ := by
    intro δ hδ
    have hd := (Rate.cvIFast_iff_weighted (matsLaw M) _ _).mp hx q δ hδ
    simpa only [sub_zero, abs_of_nonneg (Stab.ms_nonneg _), zero_add] using
      Rate.rateIdeal_invSqRate.null hd
  have h := Stab.gvar_step_msApprox mat tr (fun _ _ => X) (fun _ _ => Y)
    (Nat.lt_succ_self k) hop hin ε hε
  simp only [Rate.ProbRate, sub_zero, abs_of_nonneg (Stab.ms_nonneg _), mul_zero, zero_add] at h ⊢
  exact h

variable {M K L : ℕ} (P : Program M K L)

/-- The input comparison also supplies the moment bootstrap's mean-square bound. -/
lemma prefix_input (mode : Mode) (S : Set ℕ) {k : ℕ} (hk : k < K)
    (h : P.Mixed S) (hp : P.prefix mode S k) :
    Conv mode.rate (fun n W => Stab.ms (GenX.xin P.input (P.rows k n W) k -
      GenX.xin (Measurable.rowX 1 (P.frozen K)) (P.frozenRows k n W) k)) 0 ∧
    mode.bdd (fun n W => Stab.ms (GenX.xin P.input (P.rows k n W) k)) := by
  have hpoly := frozen_poly P S h
  have hstats := frozen_stats P hk.le hpoly
  have hclose := mixed_transfer P mode S hk.le (Or.inr rfl) hstats hp.1 hp.2.2
    (fun n W l => P.emp (P.rows k n W) l) (fun l => P.star k l)
    (fun l => hp.2.1 l l.isLt) (P.φ k) (h.gate k hk)
  let X' : GenX.InMap := Measurable.rowX 1 (P.frozen K)
  let x (n : ℕ) (W : Draw M n) := GenX.xin P.input (P.rows k n W) k
  let y (n : ℕ) (W : Draw M n) := GenX.xin X' (P.frozenRows k n W) k
  have hx (n : ℕ) (W : Draw M n) : x n W = fun i =>
      P.φ k (P.rows k n W i, fun l => P.emp (P.rows k n W) l) := by
    funext i
    simp only [x, GenX.xin, dite_eq_left le_rfl]
    change P.input k (P.rows k n W) i = _
    simp only [Program.input, ite_eq_left hk]
  have hy (n : ℕ) (W : Draw M n) : y n W = fun i => P.frozen K k (P.frozenRows k n W i) := by
    funext i
    simp only [y, GenX.xin, dite_eq_left le_rfl]
    change X' k (P.frozenRows k n W) i = _
    simp only [X', Measurable.rowX, Pi.one_apply, one_mul]
  have hd : Conv mode.rate (fun n W => Stab.ms (x n W - y n W)) 0 := by
    simpa only [Stab.ms, hx, hy, avg, Pi.sub_apply, P.frozen_gate_eq K k hk, sq_abs] using hclose
  have hz := hstats.average
    (fun u => (P.frozen K k u) ^ 2) ((hpoly k).1.pow_const 2)
    (by simpa only [pow_two] using (hpoly k).2.mul (hpoly k).2)
  have hycv : Conv mode.rate (fun n W => Stab.ms (y n W)) (∫ u, (P.frozen K k u) ^ 2 ∂P.law k) := by
    simp only [Stab.ms, hy]
    exact hz.of_subset mode.of_fast
  refine ⟨hd, ?_⟩
  have h1 := bdd_of_mode_cv mode hd
  have h2 := bdd_of_mode_cv mode hycv
  have hscale {a : ∀ n, Draw M n → ℝ} (hA : mode.bdd a) :
      mode.bdd (fun n W => 2 * a n W) := by
    simpa only [mul_comm (2 : ℝ)] using
      Mode.bdd_mul mode hA (mode.bdd_const (M := M) 2) (fun _ _ => by norm_num)
  apply mode_bdd_mono mode _ (mode.bdd_add (hscale h1) (hscale h2))
  intro n W
  have he : x n W - y n W + y n W = x n W := sub_add_cancel _ _
  simpa only [he] using Stab.ms_add_le (x n W - y n W) (y n W)

lemma propagate_row (mode : Mode) (S : Set ℕ) {k : ℕ} (hk : k < K)
    (h : P.Mixed S) (hp : P.prefix mode S k) :
    Conv mode.rate (fun n W => Stab.ms fun i =>
      P.rows (k + 1) n W i (Fin.last k) - P.frozenRows (k + 1) n W i (Fin.last k)) 0 ∧
    mode.bdd (fun n W => Stab.ms (GenX.xin P.input (P.rows k n W) k)) := by
  obtain ⟨hd, hb⟩ := prefix_input P mode S hk h hp
  refine ⟨?_, hb⟩
  let Y : GenX.InMap := Measurable.rowX 1 (P.frozen K)
  cases mode with
  | probability =>
    exact Rate.gvar_step_I P.mat P.tr P.input Y Rate.rateIdeal_probRate (Nat.lt_succ_self k) hd
  | fast => exact gvar_step_fast P.mat P.tr P.input Y hd

end TensorEngine.Programs.RankFree
