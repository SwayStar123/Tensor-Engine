-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.Transfer
import TensorEngine.Proofs.RankFree.Answers

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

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

lemma pivot_free_pointwise {k n r : ℕ} (hr : 0 < r) (W : Draw M n) :
    mom (2 * r) (∑ s : Fin (k + 1), cholRec (cls P.mat P.tr)
        (GenX.empGram P.input (P.rows k n W)) k s • GenX.colOf (GenX.ansR P.mat P.tr P.input K W) s)
      ≤ ((k : ℝ) + 1) ^ (2 * r) * ((Stab.ms (GenX.xin P.input (P.rows k n W) k)) ^ r *
          ∑ s : Fin (k + 1), mom (2 * r) (GenX.colOf (GenX.ansR P.mat P.tr P.input K W) s)) := by
  refine (StableDeg.mom_sum_le _ _ hr).trans ?_
  rw [Finset.card_univ, Fintype.card_fin, Nat.cast_add, Nat.cast_one]
  refine mul_le_mul_of_nonneg_left ?_ (show 0 ≤ ((k : ℝ) + 1) ^ (2 * r) by positivity)
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun s _ => ?_
  rw [StableDeg.mom_smul, pow_mul, sq_abs]
  refine mul_le_mul_of_nonneg_right ?_ (StableDeg.mom_nonneg (2 * r) (GenX.colOf (GenX.ansR P.mat P.tr P.input K W) s))
  have h := StableDeg.cholRec_sq_le (cls P.mat P.tr) (GenX.xin P.input (P.rows k n W))
    (k := k) (s := s.val) (Nat.le_of_lt_succ s.isLt)
  rw [GenX.empGram_eq_ip]
  apply pow_le_pow_left₀ (sq_nonneg _)
  simpa only [Stab.ms, GenX.empGram, ip, sq] using h

lemma pivot_free_rate_arithmetic (mode : Mode) {k : ℕ}
    (hx : mode.bdd fun n W => Stab.ms (GenX.xin P.input (P.rows k n W) k))
    (ha : ∀ s ≤ k, ∀ r > 0, mode.bdd fun n W =>
      mom (2 * r) (GenX.colOf (GenX.ansR P.mat P.tr P.input K W) s))
    {r : ℕ} (hr : 0 < r) :
    mode.bdd (fun n W => ((k : ℝ) + 1) ^ (2 * r) *
      ((Stab.ms (GenX.xin P.input (P.rows k n W) k)) ^ r *
          ∑ s : Fin (k + 1), mom (2 * r) (GenX.colOf (GenX.ansR P.mat P.tr P.input K W) s))) := by
  sorry

lemma mode_bdd_mono {M : ℕ} (mode : Mode) {a b : ∀ n, Draw M n → ℝ}
    (h : ∀ n W, a n W ≤ b n W) (hb : mode.bdd b) : mode.bdd a := by
  cases mode with
  | fast =>
    obtain ⟨B, hB⟩ := hb
    exact ⟨B, hB.mono fun n _ => measure_mono fun W hW => lt_of_lt_of_le hW (h n W)⟩
  | probability =>
    exact Tight.mono (Eventually.of_forall h) hb

lemma pivot_free_moments (mode : Mode) (_hX : GenX.Meas P.input) {k : ℕ} (_hk : k < K)
    (hx : mode.bdd fun n W => Stab.ms (GenX.xin P.input (P.rows k n W) k))
    (ha : ∀ s ≤ k, ∀ r > 0, mode.bdd fun n W =>
      mom (2 * r) (GenX.colOf (GenX.ansR P.mat P.tr P.input K W) s)) :
    ∀ r > 0, mode.bdd fun n W => mom (2 * r)
      (∑ s : Fin (k + 1), cholRec (cls P.mat P.tr) (GenX.empGram P.input (P.rows k n W)) k s •
        GenX.colOf (GenX.ansR P.mat P.tr P.input K W) s) := by
  intro r hr
  exact mode_bdd_mono mode (fun _ W => pivot_free_pointwise P hr W)
    (pivot_free_rate_arithmetic P mode hx ha hr)

lemma answers_bdd (mode : Mode) (hX : GenX.Meas P.input) {s : ℕ} (hs : s < K) {r : ℕ} (hr : 0 < r)
    (h : ∀ n > 0, ∀ p, matsLaw M n (answerEvent (K := K) P.mat P.tr P.input s r) ≤
      answerTail s r p / (n : ENNReal) ^ p) :
    mode.bdd (fun n W => mom (2 * r) (GenX.colOf (GenX.ansR P.mat P.tr P.input K W) s)) := by
  have ha : Rate.FastRate fun n => matsLaw M n (answerEvent (K := K) P.mat P.tr P.input s r) := by
    intro p
    refine ⟨answerTail s r p, ?_, fun n hn => h n hn p⟩
    unfold answerTail
    split_ifs <;> finiteness
  cases mode with
  | fast => exact ⟨answerBound s r, ha⟩
  | probability =>
    intro δ hδ
    refine ⟨answerBound s r, ?_⟩
    have ht := Rate.rateIdeal_invSqRate.null ha.invSqRate
    filter_upwards [ht.eventually (gt_mem_nhds hδ)] with n hn
    exact hn.le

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

end TensorEngine.Programs.RankFree
