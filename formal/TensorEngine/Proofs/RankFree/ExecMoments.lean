-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.ModeRate
import TensorEngine.Proofs.RankFree.Answers

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

private lemma row_castLE {a b n : ℕ} (hab : a ≤ b) (W : Draw M n) (i : Fin n) (j : Fin a) :
    P.rows b n W i (Fin.castLE hab j) = P.rows a n W i j :=
  congrFun (congrFun (GenX.gvarsT_restrictD P.mat P.tr P.input hab W) i) j

private lemma col_restrict {a b n t : ℕ} (hab : a ≤ b) (ht : t < a) (W : Draw M n) :
    GenX.colOf (P.rows b n W) t = GenX.colOf (P.rows a n W) t := by
  funext i
  simp only [GenX.colOf, dite_eq_left ht, dite_eq_left (ht.trans_le hab)]
  exact row_castLE P hab W i ⟨t, ht⟩

lemma moments_restrict (mode : Mode) (S : Set ℕ) {a b : ℕ} (hab : a ≤ b)
    (h : P.momBdd mode S b) : P.momBdd mode S a := by
  cases mode with
  | fast =>
    intro t ht hs r hr
    simpa only [col_restrict P hab ht] using h t (ht.trans_le hab) hs r hr
  | probability =>
    intro q
    exact (h q).mono (Eventually.of_forall fun n W => by
      apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
      apply Finset.sum_le_sum
      intro i _
      apply pow_le_pow_left₀ (norm_nonneg _)
      refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun j => ?_
      have he : mask S (P.rows a n W i) j = mask S (P.rows b n W i) (Fin.castLE hab j) := by
        simp only [mask, Fin.val_castLE, row_castLE P hab W i j]
      change ‖mask S (P.rows a n W i) j‖ ≤ ‖mask S (P.rows b n W i)‖
      rw [he]
      exact norm_le_pi_norm _ _)

lemma selected_column_bdd (mode : Mode) (S : Set ℕ) {k t r : ℕ} (ht : t < k) (hs : t ∈ S) (hr : 0 < r)
    (h : P.momBdd mode S k) :
    mode.bdd fun n W => mom (2 * r) (GenX.colOf (P.rows k n W) t) := by
  cases mode with
  | fast => exact h t ht hs r hr
  | probability =>
    exact (h (2 * r)).mono (Eventually.of_forall fun n W => by
      unfold mom
      apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
      apply Finset.sum_le_sum
      intro i _
      apply pow_le_pow_left₀ (abs_nonneg _)
      have he : GenX.colOf (P.rows k n W) t i = mask S (P.rows k n W i) ⟨t, ht⟩ := by
        simp [GenX.colOf, ht, mask, hs]
      rw [he, ← Real.norm_eq_abs]
      exact norm_le_pi_norm _ _)

private lemma probability_momBdd_of_columns (S : Set ℕ) (k : ℕ)
    (h : ∀ t < k, t ∈ S → ∀ r > 0, Mode.probability.bdd fun n W =>
      mom (2 * r) (GenX.colOf (P.rows k n W) t)) :
    P.momBdd .probability S k := by
  classical
  intro q
  have hc (j : Fin k) : Stab.BddInProb fun n W =>
      mom (2 * (q + 1)) (fun i => mask S (P.rows k n W i) j) := by
    by_cases hj : (j : ℕ) ∈ S
    · have hj' : ∀ n W, (fun i => mask S (P.rows k n W i) j) = GenX.colOf (P.rows k n W) j := by
        intro n W
        funext i
        simp [mask, hj, GenX.colOf, j.isLt]
      simpa only [hj', Mode.bdd] using h j j.isLt hj (q + 1) (Nat.succ_pos q)
    · have hj' : ∀ (n : ℕ) (W : Draw M n), (fun i => mask S (P.rows k n W i) j) = 0 := by
        intro n W
        funext i
        simp [mask, hj]
      simp only [hj', StableDeg.mom_zero_of_ne (by omega : 2 * (q + 1) ≠ 0)]
      exact tight_const 0
  exact ((tight_const 1).add (Tight.sum Finset.univ (fun j _ => hc j))).mono
    (Eventually.of_forall fun n W => NoRank.avg_norm_pow_le (fun i => mask S (P.rows k n W i)) q)

private lemma coordinate_power_hcont {k l : ℕ} (t : Fin k) (m : ℕ)
    (μ : Measure (Row k)) (θ : Row l) :
    HCont m (fun w => |w.1 t| ^ m) μ θ := by
  refine ⟨((measurable_pi_apply t).comp measurable_fst).abs.pow_const m, ?_, ?_⟩
  · refine ⟨1, zero_lt_one, 1, zero_le_one, fun u a _ => ?_⟩
    rw [abs_of_nonneg (pow_nonneg (abs_nonneg _) _), one_mul]
    apply pow_le_pow_left₀ (abs_nonneg _)
    have ht := norm_le_pi_norm u t
    rw [Real.norm_eq_abs] at ht
    linarith
  · let D (u : Row k) : ℝ := (m : ℝ) * (1 + ‖u‖) ^ (m - 1)
    refine ⟨1, zero_lt_one, (m : ℝ), Nat.cast_nonneg _, fun r u => r * D u, ?_, ?_, ?_⟩
    · intro r hr
      refine ⟨by unfold D; fun_prop, fun u => ⟨mul_nonneg hr.1.le (by dsimp [D]; positivity), ?_⟩⟩
      calc
        r * D u ≤ 1 * D u := mul_le_mul_of_nonneg_right hr.2 (by dsimp [D]; positivity)
        _ ≤ (m : ℝ) * (1 + ‖u‖) ^ m := by
          rw [one_mul]
          exact mul_le_mul_of_nonneg_left
            (pow_le_pow_right₀ (by linarith [norm_nonneg u]) (Nat.sub_le _ _)) (Nat.cast_nonneg _)
    · simp only [integral_const_mul]
      have ht : Tendsto (fun r : ℝ => r) (𝓝[>] (0 : ℝ)) (𝓝 0) :=
        tendsto_id.mono_left nhdsWithin_le_nhds
      simpa only [zero_mul] using ht.mul (tendsto_const_nhds (x := ∫ u, D u ∂μ))
    · apply ae_of_all
      intro u r hr v a hv _
      have hd : abs (|v t| - |u t|) ≤ r :=
        (abs_abs_sub_abs_le_abs_sub _ _).trans <| by
          have hh := norm_le_pi_norm (v - u) t
          simpa only [Real.norm_eq_abs, Pi.sub_apply] using hh.trans hv
      have hmax : max |v t| |u t| ≤ 1 + ‖u‖ := by
        have hv' : ‖v‖ ≤ 1 + ‖u‖ := by
          have hh := norm_add_le (v - u) u
          rw [sub_add_cancel] at hh
          linarith [hv.trans hr.2]
        refine max_le ?_ ?_
        · simpa only [Real.norm_eq_abs] using (norm_le_pi_norm v t).trans hv'
        · have h' := norm_le_pi_norm u t
          rw [Real.norm_eq_abs] at h'
          linarith
      have hpow := abs_pow_sub_pow_le |v t| |u t| m
      simp only [abs_abs] at hpow
      refine hpow.trans ?_
      dsimp only [D]
      rw [← mul_assoc]
      have hm : (0 : ℝ) ≤ m := Nat.cast_nonneg _
      have hmax₀ : 0 ≤ max |v t| |u t| := (abs_nonneg _).trans (le_max_left _ _)
      exact mul_le_mul (mul_le_mul_of_nonneg_right hd hm) (pow_le_pow_left₀ hmax₀ hmax _)
        (pow_nonneg hmax₀ _) (mul_nonneg hr.1.le hm)

lemma bdd_of_mode_cv {M : ℕ} (mode : Mode) {X : ∀ n, Draw M n → ℝ} {c : ℝ}
    (h : Conv mode.rate X c) : mode.bdd X := by
  have hsub (n : ℕ) : matsLaw M n {W | c + 1 < X n W} ≤
      matsLaw M n {W | 1 ≤ |X n W - c|} := by
    apply measure_mono
    intro W hW
    change c+1 < X n W at hW
    exact (show 1 ≤ X n W - c by linarith).trans (le_abs_self _)
  cases mode with
  | fast => exact ⟨c+1, (h 1 zero_lt_one).mono fun n _ => hsub n⟩
  | probability =>
    intro δ hδ
    refine ⟨c+1, ?_⟩
    have ht : Rate.ProbRate (fun n => matsLaw M n {W | 1 ≤ |X n W - c|}) := h 1 zero_lt_one
    filter_upwards [ht.eventually (gt_mem_nhds hδ)] with n hn
    exact (hsub n).trans hn.le

lemma moments_of_all_degree (mode : Mode) (_hφ : ∃ p, P.gateCont p)
    (h : P.allDegree mode.rate) : P.momBdd mode Set.univ K := by
  have hc : ∀ t < K, t ∈ (Set.univ : Set ℕ) → ∀ r > 0, mode.bdd fun n W =>
      mom (2 * r) (GenX.colOf (P.rows K n W) t) := by
    intro t ht _ r _
    let j : Fin K := ⟨t, ht⟩
    have htest := h.2.2 (2*r) _ (coordinate_power_hcont j (2*r) (P.law K) (fun l => P.star K l))
    exact bdd_of_mode_cv mode (Rate.CvI.congr (fun _ _ => by simp [Program.testCv, avg, mom, GenX.colOf, ht, j]) htest)
  cases mode with
  | fast => exact hc
  | probability => exact probability_momBdd_of_columns P Set.univ K hc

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
  classical
  have hc : mode.bdd (fun n W =>
      ∑ s : Fin (k + 1), mom (2 * r) (GenX.colOf (GenX.ansR P.mat P.tr P.input K W) s)) :=
    Mode.bdd_sum mode Finset.univ fun s _ => ha s (Nat.le_of_lt_succ s.isLt) r hr
  exact Mode.bdd_mul mode (Mode.bdd_const mode _) (Mode.bdd_mul mode
    (Mode.bdd_pow mode hx (fun _ _ => by unfold Stab.ms; positivity) r) hc
    (fun _ _ => Finset.sum_nonneg fun _ _ => StableDeg.mom_nonneg _ _))
    (fun _ _ => mul_nonneg (pow_nonneg (by unfold Stab.ms; positivity) _)
      (Finset.sum_nonneg fun _ _ => StableDeg.mom_nonneg _ _))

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

lemma Program.emp_measurable (S : Set ℕ) (h : P.Mixed S) (n k l : ℕ) :
    Measurable (fun G : Fin n → Row k => P.emp G l) := by
  induction l using Nat.strong_induction_on with
  | h l ih =>
    by_cases hl : l < count L P.stage k
    · have hlL : l < L := by
        refine hl.trans_le ?_
        unfold count
        exact (Finset.card_filter_le _ _).trans_eq (Finset.card_range L)
      have hs := h.scalar l hlL
      have hθ : Measurable (fun G : Fin n → Row k => fun a : Fin l => P.emp G a) :=
        measurable_pi_iff.2 fun a => ih a a.isLt
      cases he : P.scalar l with
      | inl f =>
        rw [he] at hs
        have hi (i : Fin n) : Measurable (fun G : Fin n → Row k => read (G i) (P.stage l)) := by
          apply measurable_pi_iff.2
          intro j
          by_cases hj : (j : ℕ) < k
          · simp only [read, eg, dite_eq_left hj]
            change Measurable ((fun u : Row k => u ⟨j, hj⟩) ∘ (fun G : Fin n → Row k => G i))
            exact (measurable_pi_apply (⟨j, hj⟩ : Fin k)).comp (measurable_pi_apply i)
          · simp only [read, eg, dite_eq_right hj]
            exact measurable_const
        have hf (G : Fin n → Row k) : P.emp G l =
            avg (fun i => f (read (G i) (P.stage l), fun a => P.emp G a)) := by
          rw [Program.emp, Program.scalars, ite_eq_left hl, he]
        simp only [hf, avg]
        exact (Finset.measurable_sum _ (fun i _ => hs.1.comp ((hi i).prodMk hθ))).div_const _
      | inr f =>
        rw [he] at hs
        have hf (G : Fin n → Row k) : P.emp G l = f (fun a => P.emp G a) := by
          rw [Program.emp, Program.scalars, ite_eq_left hl, he]
        simp only [hf]
        exact hs.1.comp hθ
    · have hz (G : Fin n → Row k) : P.emp G l = 0 := by
        rw [Program.emp, Program.scalars, ite_eq_right hl]
      simp only [hz]
      exact measurable_const

lemma input_measurable (S : Set ℕ) (h : P.Mixed S) : GenX.Meas P.input := by
  intro n k
  change Measurable (fun G : Fin n → Row k =>
    fun i : Fin n => if k < K then P.φ k (G i, fun l => P.emp G l) else 0)
  by_cases hk : k < K
  · simp only [ite_eq_left hk]
    apply measurable_pi_iff.2
    intro i
    exact (h.gate k hk).1.comp ((measurable_pi_apply i).prodMk
      (measurable_pi_iff.2 fun l => P.emp_measurable S h n k l))
  · simp only [ite_eq_right hk]
    exact measurable_const

lemma Mode.bdd_mom_sub {M : ℕ} (mode : Mode) {r : ℕ} (hr : 0 < r)
    {a b : ∀ n, Draw M n → Row n}
    (ha : mode.bdd fun n W => mom (2 * r) (a n W))
    (hb : mode.bdd fun n W => mom (2 * r) (b n W)) :
    mode.bdd fun n W => mom (2 * r) (a n W - b n W) :=
  mode_bdd_mono mode (fun n W => StableDeg.mom_sub_le (a n W) (b n W) hr)
    (Mode.bdd_mul mode (Mode.bdd_const mode _) (Mode.bdd_add mode ha hb)
      (fun _ _ => add_nonneg (StableDeg.mom_nonneg _ _) (StableDeg.mom_nonneg _ _)))

lemma Mode.bdd_mom_add {M : ℕ} (mode : Mode) {r : ℕ} (hr : 0 < r)
    {a b : ∀ n, Draw M n → Row n}
    (ha : mode.bdd fun n W => mom (2 * r) (a n W))
    (hb : mode.bdd fun n W => mom (2 * r) (b n W)) :
    mode.bdd fun n W => mom (2 * r) (a n W + b n W) := by
  simpa only [sub_neg_eq_add] using
    Mode.bdd_mom_sub mode (b := fun n W => -b n W) hr ha (by simpa only [StableDeg.mom_neg] using hb)

private lemma column_eq_free_add_zdot {n k : ℕ} (hk : k < K) (W : Draw M n) :
    GenX.colOf (P.rows (k + 1) n W) k =
      (∑ s : Fin (k + 1), cholRec (cls P.mat P.tr) (GenX.empGram P.input (P.rows k n W)) k s •
        GenX.colOf (GenX.ansR P.mat P.tr P.input K W) s) +
      ∑ t ∈ Finset.range k, if cls P.mat P.tr t = oppClass P.mat P.tr k then
        NoRank.zdot P.mat P.tr P.input n K W k t else 0 := by
  classical
  let G := P.rows k n W
  let a := GenX.colOf (GenX.ansR P.mat P.tr P.input (k + 1) W)
  have hcol : GenX.colOf (P.rows (k + 1) n W) k = GenX.newCoord P.mat P.tr P.input G a := by
    rw [← GenX.gvarsT_last_eq_newCoord]
    funext i
    simp only [GenX.colOf, dite_eq_left (Nat.lt_succ_self k)]
    rfl
  have ha (s : ℕ) (hs : s ≤ k) : GenX.colOf (GenX.ansR P.mat P.tr P.input K W) s = a s :=
    GenX.colOf_ansR_stage P.mat P.tr P.input W (Nat.lt_succ_of_le hs) hk
  have hx : GenX.xin P.input (P.rows K n W) k = GenX.xin P.input G k :=
    GenX.xin_gvarsT_stage P.mat P.tr P.input le_rfl hk.le W
  have hd (t : ℕ) (ht : t ≤ k) :
      gsDir (cls P.mat P.tr) (GenX.xin P.input (P.rows K n W)) t =
      gsDir (cls P.mat P.tr) (GenX.xin P.input G) t :=
    (gs_congr (cls P.mat P.tr) (x := GenX.xin P.input (P.rows K n W))
      (x' := GenX.xin P.input G) t fun j hj =>
        GenX.xin_gvarsT_stage P.mat P.tr P.input (hj.trans ht) hk.le W).1
  rw [hcol, GenX.newCoord_eq_zdot P.mat P.tr P.input G a fun t ht hc s hs hcs =>
    GenX.dot_ansR_qd P.mat P.tr P.input W hc ht hs hcs]
  congr 1
  · exact Finset.sum_congr rfl fun s _ => by rw [ha s (Nat.le_of_lt_succ s.isLt)]
  · exact Finset.sum_congr rfl fun t ht => by
      dsimp only [NoRank.zdot]
      rw [ha t (Finset.mem_range.mp ht).le, hx, hd t (Finset.mem_range.mp ht).le]

lemma sum_moment_iff (mode : Mode) {k : ℕ} (hk : k < K)
    (hfree : ∀ r > 0, mode.bdd fun n W => mom (2 * r)
      (∑ s : Fin (k + 1), cholRec (cls P.mat P.tr) (GenX.empGram P.input (P.rows k n W)) k s •
        GenX.colOf (GenX.ansR P.mat P.tr P.input K W) s)) :
    (∀ r > 0, mode.bdd fun n W => mom (2 * r) (GenX.colOf (P.rows (k + 1) n W) k)) ↔
    (∀ r > 0, mode.bdd fun n W => mom (2 * r)
      (∑ t ∈ Finset.range k, if cls P.mat P.tr t = oppClass P.mat P.tr k then
        NoRank.zdot P.mat P.tr P.input n K W k t else 0)) := by
  let a (n : ℕ) (W : Draw M n) : Row n :=
    ∑ s : Fin (k + 1), cholRec (cls P.mat P.tr) (GenX.empGram P.input (P.rows k n W)) k s •
      GenX.colOf (GenX.ansR P.mat P.tr P.input K W) s
  let b (n : ℕ) (W : Draw M n) : Row n :=
    ∑ t ∈ Finset.range k, if cls P.mat P.tr t = oppClass P.mat P.tr k then
      NoRank.zdot P.mat P.tr P.input n K W k t else 0
  have he (n : ℕ) (W : Draw M n) : GenX.colOf (P.rows (k + 1) n W) k = a n W + b n W :=
    column_eq_free_add_zdot P hk W
  constructor
  · intro h r hr
    have he' (n : ℕ) (W : Draw M n) :
        GenX.colOf (P.rows (k + 1) n W) k - a n W = b n W := by rw [he, add_sub_cancel_left]
    simpa only [he'] using Mode.bdd_mom_sub mode
      (a := fun n W => GenX.colOf (P.rows (k + 1) n W) k) (b := a) hr (h r hr) (hfree r hr)
  · intro h r hr
    simpa only [he] using Mode.bdd_mom_add mode (a := a) (b := b) hr (hfree r hr) (h r hr)

lemma add_col_moments (mode : Mode) (S : Set ℕ) (k : ℕ) (h : P.momBdd mode S k)
    (hnew : k ∈ S → ∀ r > 0, mode.bdd fun n W => mom (2 * r) (GenX.colOf (P.rows (k + 1) n W) k)) :
    P.momBdd mode S (k + 1) := by
  have hc : ∀ t < k + 1, t ∈ S → ∀ r > 0, mode.bdd fun n W =>
      mom (2 * r) (GenX.colOf (P.rows (k + 1) n W) t) := by
    intro t ht hs r hr
    by_cases he : t = k
    · subst t
      exact hnew hs r hr
    · have hlt : t < k := by omega
      simpa only [← col_restrict P (Nat.le_succ k) hlt] using selected_column_bdd P mode S hlt hs hr h
  cases mode with
  | fast => exact hc
  | probability => exact probability_momBdd_of_columns P S (k + 1) hc

end TensorEngine.Programs.RankFree
