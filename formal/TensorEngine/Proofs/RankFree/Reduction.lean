import TensorEngine.Proofs.RankFree.Answers
import TensorEngine.Proofs.RankFree.Transfer

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

lemma low_degree_admissible {k l q : ℕ} {f : Kernel k l} {ν : Measure (Row k)} {θ : Row l}
    (hq : q = 1 ∨ q = 2) (h : HCont (2 / q) f ν θ) : Admissible ∅ q f ν θ := by
  sorry

lemma all_degree_admissible {k l p q : ℕ} {f : Kernel k l} {ν : Measure (Row k)} {θ : Row l}
    (hq : 0 < q) (h : HCont p f ν θ) : Admissible Set.univ q f ν θ := by
  sorry

lemma admissible_polynomial {k l q : ℕ} (S : Set ℕ) (hq : 0 < q) {f : Kernel k l}
    {ν : Measure (Row k)} {θ : Row l} (h : Admissible S q f ν θ) :
    ∃ p, HCont p f ν θ := by
  sorry

lemma degree_program_mixed (hφ : P.gateCont (fun _ => 1)) (hψ : P.scalarCont (fun _ => 2))
    (hgate : ∀ k < K, Admissible ∅ 2 (P.φ k) (P.law k) (fun l => P.star k l))
    (hmoment : ∀ {k l : ℕ} {f : Kernel k l} {ν : Measure (Row k)} {θ : Row l},
      HCont 2 f ν θ → Admissible ∅ 1 f ν θ) : P.Mixed ∅ := by
  sorry

lemma all_degree_program_mixed (hφ : ∃ p, P.gateCont p) (hψ : ∃ p, P.scalarCont p)
    (hadm : ∀ {k l p q : ℕ} {f : Kernel k l} {ν : Measure (Row k)} {θ : Row l},
      0 < q → HCont p f ν θ → Admissible Set.univ q f ν θ) : P.Mixed Set.univ := by
  sorry

lemma empty_moments (k : ℕ) : P.momBdd .fast ∅ k := by
  intro t _ ht
  exact False.elim ht

/-- P446 Thm 4.2, with scalar convergence encoded coordinatewise and the coupling error included. -/
theorem linear_rank_free_rate (hφ : P.gateCont (fun _ => 1)) (hψ : P.scalarCont (fun _ => 2))
    (f : Kernel K (count L P.stage K)) (hf : HCont 2 f (P.law K) (fun l => P.star K l)) :
    P.transfer Rate.FastRate f := by
  have hm := degree_program_mixed P hφ hψ
    (fun k hk => low_degree_admissible (Or.inr rfl) (hφ k hk))
    (fun h => low_degree_admissible (Or.inl rfl) h)
  have hp := transfer_prefix P .fast ∅ hm (fun k _ _ _ _ => empty_moments P (k + 1))
  exact ⟨hp.1, hp.2.1, transfer_test P .fast ∅ le_rfl hm hp f (low_degree_admissible (Or.inl rfl) hf)⟩

lemma moments_restrict (mode : Mode) (S : Set ℕ) {a b : ℕ} (hab : a ≤ b)
    (h : P.momBdd mode S b) : P.momBdd mode S a := by
  sorry

lemma selected_column_bdd (mode : Mode) (S : Set ℕ) {k t r : ℕ} (ht : t < k) (hs : t ∈ S) (hr : 0 < r)
    (h : P.momBdd mode S k) :
    mode.bdd fun n W => mom (2 * r) (GenX.colOf (P.rows k n W) t) := by
  sorry

lemma moments_of_all_degree (mode : Mode) (hφ : ∃ p, P.gateCont p)
    (h : P.allDegree mode.rate) : P.momBdd mode Set.univ K := by
  sorry

lemma pivot_free_moments (mode : Mode) (hX : GenX.Meas P.input) {k : ℕ} (hk : k < K)
    (hx : mode.bdd fun n W => Stab.ms (GenX.xin P.input (P.rows k n W) k))
    (ha : ∀ s ≤ k, ∀ r > 0, mode.bdd fun n W =>
      mom (2 * r) (GenX.colOf (GenX.ansR P.mat P.tr P.input K W) s)) :
    ∀ r > 0, mode.bdd fun n W => mom (2 * r)
      (∑ s : Fin (k + 1), cholRec (cls P.mat P.tr) (GenX.empGram P.input (P.rows k n W)) k s •
        GenX.colOf (GenX.ansR P.mat P.tr P.input K W) s) := by
  sorry

lemma answers_bdd (mode : Mode) (hX : GenX.Meas P.input) {s : ℕ} (hs : s < K) {r : ℕ} (hr : 0 < r)
    (h : ∀ n > 0, ∀ p, matsLaw M n (answerEvent (K := K) P.mat P.tr P.input s r) ≤
      answerTail s r p / (n : ENNReal) ^ p) :
    mode.bdd (fun n W => mom (2 * r) (GenX.colOf (GenX.ansR P.mat P.tr P.input K W) s)) := by
  sorry

lemma bdd_ans (mode : Mode) (hX : GenX.Meas P.input) {s r : ℕ} (hs : s < K) (hr : 0 < r) :
    mode.bdd (fun _ W => mom (2 * r) (GenX.colOf (GenX.ansR P.mat P.tr P.input K W) s)) :=
  answers_bdd P mode hX hs hr fun _ hn p =>
    let h := answer_moment_bound P.mat P.tr P.input hX hs hr hn p
    h.1.trans h.2.1

lemma input_measurable (S : Set ℕ) (h : P.Mixed S) : GenX.Meas P.input := by
  sorry

lemma sum_moment_iff (mode : Mode) {k : ℕ} (hk : k < K)
    (hfree : ∀ r > 0, mode.bdd fun n W => mom (2 * r)
      (∑ s : Fin (k + 1), cholRec (cls P.mat P.tr) (GenX.empGram P.input (P.rows k n W)) k s •
        GenX.colOf (GenX.ansR P.mat P.tr P.input K W) s)) :
    (∀ r > 0, mode.bdd fun n W => mom (2 * r) (GenX.colOf (P.rows (k + 1) n W) k)) ↔
    (∀ r > 0, mode.bdd fun n W => mom (2 * r)
      (∑ t ∈ Finset.range k, if cls P.mat P.tr t = oppClass P.mat P.tr k then
        NoRank.zdot P.mat P.tr P.input n K W k t else 0)) := by
  sorry

lemma add_col_moments (mode : Mode) (S : Set ℕ) (k : ℕ) (h : P.momBdd mode S k)
    (hnew : k ∈ S → ∀ r > 0, mode.bdd fun n W => mom (2 * r) (GenX.colOf (P.rows (k + 1) n W) k)) :
    P.momBdd mode S (k + 1) := by
  sorry

lemma prefix_from_all_moments (mode : Mode) (hm : P.Mixed Set.univ)
    (hb : P.momBdd mode Set.univ K) : P.prefix mode Set.univ K :=
  transfer_prefix P mode Set.univ hm fun _ hk _ _ _ => moments_restrict P mode Set.univ hk hb

lemma sum_from_all_moments (mode : Mode) (hm : P.Mixed Set.univ) (hb : P.momBdd mode Set.univ K)
    (hp : ∀ k < K, P.prefix mode Set.univ k)
    (hinput : ∀ k < K, P.prefix mode Set.univ k →
      mode.bdd (fun n W => Stab.ms (GenX.xin P.input (P.rows k n W) k))) : P.zdotSumMom mode := by
  intro k hk
  exact (sum_moment_iff P mode hk (pivot_free_moments P mode (input_measurable P _ hm) hk
    (hinput k hk (hp k hk)) (fun s hs r hr => bdd_ans P mode (input_measurable P _ hm) (hs.trans_lt hk) hr))).mp
      (fun r hr => selected_column_bdd P mode Set.univ (Nat.lt_succ_self k) (Set.mem_univ _) hr
        (moments_restrict P mode Set.univ hk hb))

lemma prefix_at (mode : Mode) (S : Set ℕ) {k : ℕ} (hk : k ≤ K)
    (h : P.prefix mode S K) : P.prefix mode S k := by
  sorry

lemma prefix_input_bdd (mode : Mode) (S : Set ℕ) {k : ℕ} (hk : k < K)
    (hm : P.Mixed S) (hp : P.prefix mode S k) :
    mode.bdd (fun n W => Stab.ms (GenX.xin P.input (P.rows k n W) k)) :=
  (propagate_row P mode S hk fast_op_norm_three hm hp
    (mixed_transfer P mode S hk.le (Or.inr rfl) (frozen_stats P hk.le (frozen_poly P S hm)) hp.1 hp.2.2
      (fun n W l => P.emp (P.rows k n W) l) (fun l => P.star k l)
      (fun l => hp.2.1 l l.isLt) (P.φ k) (hm.gate k hk))).2

lemma all_moments_from_sum (mode : Mode) (hm : P.Mixed Set.univ) (hz : P.zdotSumMom mode) :
    P.momBdd mode Set.univ K :=
  (transfer_prefix P mode Set.univ hm fun k hk hp _ hx =>
    add_col_moments P mode Set.univ k hp.2.2 fun _ =>
      (sum_moment_iff P mode hk (pivot_free_moments P mode (input_measurable P _ hm) hk hx
        (fun _ hs _ hr => bdd_ans P mode (input_measurable P _ hm) (hs.trans_lt hk) hr))).mpr (hz k hk)).2.2

/-- P449 T2.2: the square equivalences in fast-tail and ordinary probability modes. -/
theorem all_degree_reduction (mode : Mode) (hφ : ∃ p, P.gateCont p) (hψ : ∃ p, P.scalarCont p) :
    (P.allDegree mode.rate ↔ P.momBdd mode Set.univ K) ∧
    (P.momBdd mode Set.univ K ↔ P.zdotSumMom mode) := by
  have hm := all_degree_program_mixed P hφ hψ (fun hq h => all_degree_admissible hq h)
  refine ⟨⟨moments_of_all_degree P mode hφ, ?_⟩, ⟨?_, all_moments_from_sum P mode hm⟩⟩
  · intro hb
    have hp := prefix_from_all_moments P mode hm hb
    exact ⟨hp.1, hp.2.1, fun _ f hf =>
      transfer_test P mode Set.univ le_rfl hm hp f (all_degree_admissible Nat.one_pos hf)⟩
  · intro hb
    exact sum_from_all_moments P mode hm hb
      (fun _ hk => prefix_at P mode Set.univ hk.le (prefix_from_all_moments P mode hm hb))
      (fun _ hk => prefix_input_bdd P mode Set.univ hk hm)

end TensorEngine.Programs.RankFree
