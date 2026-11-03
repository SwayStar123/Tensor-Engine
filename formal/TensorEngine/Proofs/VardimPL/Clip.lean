/- p7c §5, (5.2)-(5.11): the `K`-clipped program is Lipschitz with constant `L (1 + 2K)^p`, and its normalised gap
   to the original execution has second moment `O(K^{2(k+1)p - 2β})` in the predecessors' empirical moments only. -/
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Proofs.VardimPL.Energy
import TensorEngine.Proofs.VardimReal.ComplementPart
import TensorEngine.Proofs.VardimReal.UniformMoments

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.VardimReal

/-! ### Clipping -/

/-- Clipping is 1-Lipschitz. -/
theorem clip_lipschitz (K x y : ℝ) : |clip K x - clip K y| ≤ |x - y| := by
  have h := abs_le.1 (le_refl |x - y|)
  rw [abs_le]
  simp only [clip, max_def, min_def]
  split_ifs <;> constructor <;> linarith

/-- Clipped values lie in `[-K, K]`. -/
theorem abs_clip_le {K : ℝ} (hK : 0 ≤ K) (x : ℝ) : |clip K x| ≤ K := by
  rw [abs_le]
  simp only [clip, max_def, min_def]
  split_ifs <;> constructor <;> linarith

/-- Clipping fixes `[-K, K]`. -/
theorem clip_of_abs_le {K x : ℝ} (h : |x| ≤ K) : clip K x = x := by
  rw [abs_le] at h
  simp [clip, min_eq_right h.2, max_eq_right h.1]

/-- Clipping fixes zero. -/
theorem clip_zero {K : ℝ} (hK : 0 ≤ K) : clip K 0 = 0 :=
  clip_of_abs_le (by simpa using hK)

/-- Clipping moves a point by at most its own size. -/
private theorem abs_sub_clip_le {K : ℝ} (hK : 0 ≤ K) (x : ℝ) : |x - clip K x| ≤ |x| := by
  have h := abs_le.1 (le_refl |x|)
  rw [abs_le]
  simp only [clip, max_def, min_def]
  split_ifs <;> constructor <;> linarith

private theorem abs_clip_le_abs {K : ℝ} (hK : 0 ≤ K) (x : ℝ) : |clip K x| ≤ |x| := by
  simpa [clip_zero hK] using clip_lipschitz K x 0

private theorem norm_clip_le {k : ℕ} {K : ℝ} (hK : 0 ≤ K) (u : Fin k → ℝ) :
    ‖fun j => clip K (u j)‖ ≤ K :=
  (pi_norm_le_iff_of_nonneg hK).2 fun j => by simpa [Real.norm_eq_abs] using abs_clip_le hK (u j)

/-- The sup norm is at most the `ℓ¹` norm. -/
private theorem norm_le_sum_abs {k : ℕ} (u : Fin k → ℝ) : ‖u‖ ≤ ∑ j, |u j| :=
  (pi_norm_le_iff_of_nonneg (sum_nonneg fun j _ => abs_nonneg _)).2 fun j => by
    rw [Real.norm_eq_abs]
    exact single_le_sum (f := fun j => |u j|) (fun j _ => abs_nonneg _) (mem_univ j)

/-! ### The clipped program (p7c (5.2)-(5.3)) -/

variable {C : Type} {S : Spec C} {T : ℕ} {L : ℝ} {p : ℕ}

/-- p7c (5.3): the clipped program is `ℓ¹`-Lipschitz with constant `L (1 + 2K)^p`. -/
theorem PLProgram.clipped (P : PLProgram S T L p) {K : ℝ} (hK : 0 ≤ K) :
    LipschitzProgram (S.clipped K) T (L * (1 + 2 * K) ^ p) where
  L_nonneg := mul_nonneg P.L_nonneg (by positivity)
  momentFree k hk μ μ' u := P.momentFree k hk μ μ' _
  lipschitz k hk u v := by
    have hn : (1 + ‖fun j => clip K (u j)‖ + ‖fun j => clip K (v j)‖) ^ p ≤ (1 + 2 * K) ^ p :=
      pow_le_pow_left₀ (by positivity) (by linarith [norm_clip_le hK u, norm_clip_le hK v]) p
    have hs : ‖(fun j => clip K (u j)) - fun j => clip K (v j)‖ ≤ ∑ j, |u j - v j| :=
      (norm_le_sum_abs _).trans (sum_le_sum fun j _ => clip_lipschitz K _ _)
    refine (P.pl k hk _ _).trans ?_
    have := P.L_nonneg
    gcongr

/-- p7c: `f^K(0) = f(0)`. -/
theorem clipped_bias {K : ℝ} (hK : 0 ≤ K) (k : ℕ) :
    (S.clipped K).σ k * (S.clipped K).φ k 0 0 = S.σ k * S.φ k 0 0 := by
  change S.σ k * S.φ k 0 (fun _ => clip K 0) = _
  rw [clip_zero hK]
  rfl

/-- A Lipschitz program is pseudo-Lipschitz of degree zero; the `ℓ¹` gap costs a factor `T` in the sup norm. -/
theorem LipschitzProgram.toPL (P : LipschitzProgram S T L) : PLProgram S T (L * T) 0 := by
  refine ⟨mul_nonneg P.L_nonneg T.cast_nonneg, P.momentFree, fun k hk u v => ?_⟩
  have hs : ∑ j, |u j - v j| ≤ T * ‖u - v‖ := by
    refine (sum_le_sum fun j _ => (norm_le_pi_norm (u - v) j : |u j - v j| ≤ ‖u - v‖)).trans ?_
    rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    gcongr
  have := P.L_nonneg
  calc _ ≤ L * ∑ j, |u j - v j| := P.lipschitz k hk u v
    _ ≤ L * (T * ‖u - v‖) := by gcongr
    _ = _ := by ring

/-- Degree-zero PL (sup-norm gap) is `ℓ¹`-Lipschitz with the same constant. -/
theorem PLProgram.toLipschitz (P : PLProgram S T L 0) : LipschitzProgram S T L :=
  ⟨P.L_nonneg, P.momentFree, fun k hk u v => by
    have := P.L_nonneg
    calc _ ≤ L * (1 + ‖u‖ + ‖v‖) ^ 0 * ‖u - v‖ := P.pl k hk u v
      _ ≤ L * ∑ j, |u j - v j| := by
        rw [pow_zero, mul_one]
        gcongr
        exact norm_le_sum_abs (u - v)⟩

/-- A PL program has continuous nonlinearities: near `u₀` it agrees with its Lipschitz clipping. -/
theorem PLProgram.continuous (P : PLProgram S T L p) :
    ∀ k < T, Continuous (fun u : Fin k → ℝ => S.σ k * S.φ k 0 u) := by
  intro k hk
  refine continuous_iff_continuousAt.2 fun u₀ => ?_
  have hK : 0 ≤ ‖u₀‖ + 1 := by positivity
  refine ((P.clipped hK).continuous k hk).continuousAt.congr ?_
  filter_upwards [continuous_norm.continuousAt.eventually (gt_mem_nhds (lt_add_one ‖u₀‖))] with u hu
  change S.σ k * S.φ k 0 (fun j => clip _ (u j)) = _
  congr 2
  funext j
  exact clip_of_abs_le (by simpa [Real.norm_eq_abs] using ((norm_le_pi_norm u j).trans hu.le))

/-- p7c (5.8): the clipping defect is `O(K^{-β})` in the argument's size, and zero when `‖u‖ ≤ K`. -/
theorem PLProgram.clip_defect_le (P : PLProgram S T L p) {k : ℕ} (hk : k < T) {K : ℝ} (hK : 1 ≤ K)
    (β : ℕ) (u : Fin k → ℝ) :
    |S.σ k * S.φ k 0 u - S.σ k * S.φ k 0 (fun j => clip K (u j))| ≤
      L * 3 ^ p * (1 + ∑ j, |u j|) ^ (p + 1 + β) / K ^ β := by
  set s := ∑ j, |u j|
  have hs : 0 ≤ s := sum_nonneg fun j _ => abs_nonneg _
  have hL := P.L_nonneg
  by_cases hu : ‖u‖ ≤ K
  · have he : (fun j => clip K (u j)) = u :=
      funext fun j => clip_of_abs_le (by simpa [Real.norm_eq_abs] using (norm_le_pi_norm u j).trans hu)
    rw [he, sub_self, abs_zero]
    positivity
  · rw [not_le] at hu
    have hus : ‖u‖ ≤ s := norm_le_sum_abs u
    have hcu : ‖fun j => clip K (u j)‖ ≤ ‖u‖ := (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun j => by
      rw [Real.norm_eq_abs]
      exact (abs_clip_le_abs (by linarith) (u j)).trans (by simpa using norm_le_pi_norm u j)
    have hd : ‖u - fun j => clip K (u j)‖ ≤ s :=
      (norm_le_sum_abs _).trans (sum_le_sum fun j _ => abs_sub_clip_le (by linarith) (u j))
    have hn : (1 + ‖u‖ + ‖fun j => clip K (u j)‖) ^ p ≤ (3 * (1 + s)) ^ p :=
      pow_le_pow_left₀ (by positivity) (by linarith) p
    have hKs : K ^ β ≤ (1 + s) ^ β := pow_le_pow_left₀ (by linarith) (by linarith) β
    calc
      _ ≤ L * (1 + ‖u‖ + ‖fun j => clip K (u j)‖) ^ p * ‖u - fun j => clip K (u j)‖ := P.pl k hk _ _
      _ ≤ L * (3 * (1 + s)) ^ p * (1 + s) := by gcongr; linarith
      _ = L * 3 ^ p * (1 + s) ^ (p + 1 + β) / (1 + s) ^ β := by
        rw [pow_add _ (p + 1), mul_div_assoc, mul_div_cancel_right₀ _ (by positivity), mul_pow, pow_succ]
        ring
      _ ≤ _ := div_le_div_of_nonneg_left (by positivity) (by positivity) hKs

/-! ### Measurability -/

variable [DecidableEq C] (N : C → ℕ)

/-- Coordinates of a PL program's executed vectors are continuous in the seed. -/
theorem PLProgram.continuous_outVec (P : PLProgram S T L p) {k : ℕ} (hk : k < T)
    (i : Fin (N (S.outputClass k))) : Continuous (fun W => outVec S N W k i) := by
  have he : (fun W => outVec S N W k i) = fun W => execute S N W T ⟨k, hk⟩ i := by
    funext W
    rw [execute_at]
    rfl
  rw [he]
  exact continuous_execute S N P.momentFree P.continuous T le_rfl _ i

/-- A PL program's empirical moments are measurable in the seed. -/
theorem PLProgram.measurable_empMoment (P : PLProgram S T L p) {k : ℕ} (hk : k < T) (q : ℕ) :
    Measurable (fun W => empMoment S N W k q) :=
  ((continuous_finsetSum _ fun i _ => ((P.continuous_outVec N hk i).abs.pow q)).div_const _).measurable

/-! ### The pathwise recursion (p7c (5.10)-(5.11)) -/

variable (S) in
/-- p7c's `r^j`: the clipping defect of instruction `j` evaluated on the original history. -/
def clipDefect (K : ℝ) (W : WIdx S N → ℝ) (j : ℕ) : Vec (N (S.inputClass j)) :=
  WithLp.toLp 2 fun i => S.σ j * S.φ j 0 (history S (S.inputClass j) (execute S N W j) i) -
    (S.clipped K).σ j * (S.clipped K).φ j 0 (history S (S.inputClass j) (execute S N W j) i)

/-- Original minus clipped output of instruction `j`, same seed. -/
private def gapVec (K : ℝ) (W : WIdx S N → ℝ) (j : ℕ) : Vec (N (S.outputClass j)) :=
  WithLp.toLp 2 fun i =>
    next S N W (execute S N W j) i - next (S.clipped K) N W (execute (S.clipped K) N W j) i

private theorem clipGap_eq (K : ℝ) (W : WIdx S N → ℝ) (k : ℕ) :
    clipGap S N K W k = ‖gapVec N K W k‖ / Real.sqrt (N (S.outputClass k)) := by
  unfold clipGap
  congr 2

omit [DecidableEq C] in
/-- Both executions apply the same matrix, so their gap is at most `V` times the input gap. -/
private theorem applyOp_gap_le (W : WIdx S N → ℝ) (k : ℕ) (x y : ℕ → ℝ) :
    ‖(WithLp.toLp 2 fun i : Fin (N (S.outputClass k)) => applyOp S N W k x i - applyOp S N W k y i : Vec _)‖ ≤
      opNormMax S N W * ‖(WithLp.toLp 2 fun i : Fin (N (S.inputClass k)) => x i - y i : Vec _)‖ := by
  have h0 : applyOp S N (W - W) k y = 0 := by
    funext i
    unfold applyOp extend
    split_ifs <;> simp [matrix, Ops.linear_apply, Ops.linearT_apply]
  have h := applyOp_norm_le S W k (opNormMax_nonneg S N W)
    (((mem_operatorEvent_iff S N (opNormMax_nonneg S N W)).2 le_rfl) (S.mat k)) (x - y)
  have hs := applyOp_sub S W W k x y
  rw [h0, add_zero] at hs
  calc _ = rowNorm N (S.outputClass k) (applyOp S N W k (x - y)) := by rw [← hs]; rfl
    _ ≤ _ := h

omit [DecidableEq C] in
/-- Same-class Euclidean vectors of one coordinate sequence agree in norm. -/
private theorem norm_toLp_congr {a b : C} (h : a = b) (F : ℕ → ℝ) :
    ‖(WithLp.toLp 2 fun i : Fin (N a) => F i : Vec _)‖ =
      ‖(WithLp.toLp 2 fun i : Fin (N b) => F i : Vec _)‖ := by
  subst h
  rfl

/-- A history column of the gap is the predecessor's gap in a matching class and zero otherwise. -/
private theorem history_gap_le (K : ℝ) (W : WIdx S N → ℝ) {j : ℕ} (l : Fin j) :
    ‖(WithLp.toLp 2 fun i : Fin (N (S.inputClass j)) =>
      history S (S.inputClass j) (execute S N W j) i l -
        history S (S.inputClass j) (execute (S.clipped K) N W j) i l : Vec _)‖ ≤
      ‖gapVec N K W l‖ := by
  by_cases hc : S.outputClass l = S.inputClass j
  · simp only [history, hc, ite_true]
    rw [execute_at S N W l, execute_at (S.clipped K) N W l, gapVec]
    exact (norm_toLp_congr N hc.symm fun n =>
      next S N W (execute S N W l) n - next (S.clipped K) N W (execute (S.clipped K) N W l) n).le
  · simp only [history, hc, ite_false, sub_self]
    exact (norm_eq_zero.2 (WithLp.toLp_zero 2)).le.trans (norm_nonneg _)

/-- p7c (5.10) before normalisation: the clipping gap at `j` is driven by the defect and earlier gaps. -/
private theorem PLProgram.gap_step (P : PLProgram S T L p) {K : ℝ} (hK : 0 ≤ K) {j : ℕ} (hj : j < T)
    (W : WIdx S N → ℝ) :
    ‖gapVec N K W j‖ ≤ opNormMax S N W *
      (‖clipDefect S N K W j‖ + L * (1 + 2 * K) ^ p * ∑ l : Fin j, ‖gapVec N K W l‖) := by
  set c := S.inputClass j
  let H := execute S N W j
  let H' := execute (S.clipped K) N W j
  let d : Vec (N c) := WithLp.toLp 2 fun i => input S N H i - input (S.clipped K) N H' i
  let g : Fin j → Vec (N c) := fun l => WithLp.toLp 2 fun i => history S c H i l - history S c H' i l
  have hf : ‖d - clipDefect S N K W j‖ ≤ L * (1 + 2 * K) ^ p * ∑ l, ‖g l‖ := by
    refine norm_le_sum _ g (P.clipped hK).L_nonneg fun i => ?_
    have e1 : input S N H i = S.σ j * S.φ j 0 (history S c H i) :=
      congrArg (fun x => S.σ j * x) (P.momentFree j hj _ 0 _)
    have e2 : input (S.clipped K) N H' i = (S.clipped K).σ j * (S.clipped K).φ j 0 (history S c H' i) :=
      congrArg (fun x => S.σ j * x) ((P.clipped hK).momentFree j hj _ 0 _)
    have h := (P.clipped hK).lipschitz j hj (history S c H i) (history S c H' i)
    simp only [d, clipDefect, PiLp.sub_apply, g, e1, e2]
    convert h using 2
    ring
  have hg : ∑ l, ‖g l‖ ≤ ∑ l : Fin j, ‖gapVec N K W l‖ := sum_le_sum fun l _ => history_gap_le N K W l
  have ht := norm_le_norm_add_norm_sub' d (clipDefect S N K W j)
  have := mul_le_mul_of_nonneg_left hg (P.clipped hK).L_nonneg
  exact (applyOp_gap_le N W j _ _).trans (mul_le_mul_of_nonneg_left (by linarith) (opNormMax_nonneg S N W))

/-- p7c (5.11): a finite induction over (5.10), normalised by the balance floor `ν`. -/
theorem PLProgram.clipGap_le (P : PLProgram S T L p) {R ν : ℝ} (hB : Balanced N R ν) {K : ℝ} (hK : 1 ≤ K)
    {k : ℕ} (hk : k < T) (W : WIdx S N → ℝ) :
    clipGap S N K W k ≤ (1 + opNormMax S N W) ^ (k + 2) * (1 + L * 3 ^ p) ^ (k + 1) * K ^ ((k + 1) * p) *
      ∑ j ∈ range (k + 1), ‖clipDefect S N K W j‖ / Real.sqrt ν := by
  set V := opNormMax S N W
  set lam := L * (1 + 2 * K) ^ p
  have hV : 0 ≤ V := opNormMax_nonneg S N W
  have hL := P.L_nonneg
  have hlam : 0 ≤ lam := (P.clipped (by linarith)).L_nonneg
  have hν : 0 < Real.sqrt ν := Real.sqrt_pos.2 (by linarith [hB.one_le])
  set a : ℕ → ℝ := fun j => ‖gapVec N K W j‖ / Real.sqrt ν
  set τ : ℕ → ℝ := fun j => ‖clipDefect S N K W j‖ / Real.sqrt ν
  have hτ : ∀ j, 0 ≤ τ j := fun j => by positivity
  have hr : ∀ j < k + 1, a j ≤ V * lam * ∑ l ∈ range j, a l + V * τ j := by
    intro j hj
    have h := P.gap_step N (K := K) (by linarith) (by omega : j < T) W
    rw [Fin.sum_univ_eq_sum_range (fun l => ‖gapVec N K W l‖)] at h
    have e : V * lam * ∑ l ∈ range j, a l + V * τ j =
        V * (‖clipDefect S N K W j‖ + lam * ∑ l ∈ range j, ‖gapVec N K W l‖) / Real.sqrt ν := by
      simp only [a, τ, ← sum_div]
      field_simp
      ring
    rw [e]
    exact div_le_div_of_nonneg_right h hν.le
  have hsum : ∑ j ∈ range (k + 1), a j ≤ (1 + V * lam) ^ (k + 1) * ∑ j ∈ range (k + 1), V * τ j :=
    sum_recursion_bound (mul_nonneg hV hlam) (fun j _ => mul_nonneg hV (hτ j)) hr (k + 1) le_rfl
  have hek : clipGap S N K W k ≤ a k := by
    rw [clipGap_eq]
    exact div_le_div_of_nonneg_left (norm_nonneg _) hν (Real.sqrt_le_sqrt (hB.lower _))
  have hak : a k ≤ ∑ j ∈ range (k + 1), a j :=
    single_le_sum (f := a) (fun j _ => by positivity) (mem_range.2 k.lt_succ_self)
  have hKp : 1 ≤ K ^ p := one_le_pow₀ hK
  have hlam3 : lam ≤ L * 3 ^ p * K ^ p := by
    have h3 : (1 + 2 * K) ^ p ≤ (3 * K) ^ p := pow_le_pow_left₀ (by linarith) (by linarith) p
    rw [mul_pow] at h3
    simpa only [lam, mul_assoc] using mul_le_mul_of_nonneg_left h3 hL
  have hgrow : 1 + V * lam ≤ (1 + V) * (1 + L * 3 ^ p) * K ^ p := by
    have := mul_le_mul_of_nonneg_left hlam3 hV
    have : 0 ≤ L * 3 ^ p := by positivity
    nlinarith
  have hpow : (1 + V * lam) ^ (k + 1) ≤ (1 + V) ^ (k + 1) * (1 + L * 3 ^ p) ^ (k + 1) * K ^ ((k + 1) * p) := by
    rw [mul_comm (k + 1) p, pow_mul, ← mul_pow, ← mul_pow]
    exact pow_le_pow_left₀ (by positivity) hgrow _
  have hτs : 0 ≤ ∑ j ∈ range (k + 1), τ j := sum_nonneg fun j _ => hτ j
  calc
    clipGap S N K W k ≤ (1 + V * lam) ^ (k + 1) * ∑ j ∈ range (k + 1), V * τ j := hek.trans (hak.trans hsum)
    _ = (1 + V * lam) ^ (k + 1) * V * ∑ j ∈ range (k + 1), τ j := by rw [← mul_sum, mul_assoc]
    _ ≤ (1 + V) ^ (k + 1) * (1 + L * 3 ^ p) ^ (k + 1) * K ^ ((k + 1) * p) * (1 + V) *
        ∑ j ∈ range (k + 1), τ j := by
      have hX : 0 ≤ (1 + V) ^ (k + 1) * (1 + L * 3 ^ p) ^ (k + 1) * K ^ ((k + 1) * p) :=
        mul_nonneg (mul_nonneg (pow_nonneg (by linarith) _) (pow_nonneg (by positivity) _))
          (pow_nonneg (by linarith) _)
      exact mul_le_mul_of_nonneg_right (mul_le_mul hpow (by linarith) hV hX) hτs
    _ = _ := by ring

/-- `(Σ f)^(q+1) ≤ |s|^q Σ f^(q+1)` for nonnegative `f`. -/
private theorem sum_pow_le {ι : Type*} (s : Finset ι) {f : ι → ℝ} (hf : ∀ i ∈ s, 0 ≤ f i) (q : ℕ) :
    (∑ i ∈ s, f i) ^ (q + 1) ≤ (s.card : ℝ) ^ q * ∑ i ∈ s, f i ^ (q + 1) := by
  rcases s.eq_empty_or_nonempty with rfl | hs
  · simp
  · have h := pow_sum_div_card_le_sum_pow hf q
    rwa [div_le_iff₀' (pow_pos (Nat.cast_pos.2 hs.card_pos) q)] at h

private theorem one_add_sum_pow_le {j : ℕ} {x : Fin j → ℝ} (hx : ∀ l, 0 ≤ x l) (q : ℕ) :
    (1 + ∑ l, x l) ^ (q + 1) ≤ ((j : ℝ) + 1) ^ q * (1 + ∑ l, x l ^ (q + 1)) := by
  have h := sum_pow_le univ (f := (Fin.cons 1 x : Fin (j + 1) → ℝ))
    (fun i _ => Fin.cases zero_le_one (fun l => hx l) i) q
  simpa [Fin.sum_univ_succ] using h

/-- Empirical absolute moments are nonnegative. -/
theorem empMoment_nonneg (W : WIdx S N → ℝ) (k q : ℕ) : 0 ≤ empMoment S N W k q := by
  unfold empMoment
  positivity

/-- A history column's empirical moment is its predecessor's `empMoment` in a matching class, else zero. -/
private theorem history_moment (W : WIdx S N → ℝ) {j : ℕ} (hn : 0 < N (S.inputClass j)) (l : Fin j)
    {m : ℕ} (hm : m ≠ 0) :
    ∑ i : Fin (N (S.inputClass j)), |history S (S.inputClass j) (execute S N W j) i l| ^ m =
      N (S.inputClass j) * if S.outputClass l = S.inputClass j then empMoment S N W l m else 0 := by
  by_cases hc : S.outputClass l = S.inputClass j
  · have key : ∀ a b : C, a = b → 0 < N b → ∀ F : ℕ → ℝ,
        ∑ i : Fin (N b), F i = (N b : ℝ) * ((∑ i : Fin (N a), F i) / N b) := by
      rintro a b rfl hb F
      field_simp
    simp only [history, hc, ite_true, empMoment, outVec, nextE, PiLp.toLp_apply]
    rw [execute_at S N W l]
    exact key _ _ hc hn fun n => |next S N W (execute S N W l) n| ^ m
  · simp [history, hc, hm]

/-- The exponent `4 d_j(β) = 4 (p + 1 + β)` of p7c (5.9). -/
abbrev clipExp (p β : ℕ) : ℕ := 4 * (p + 1 + β)

/-- p7c (5.9), pathwise: the fourth power of the normalised defect is bounded by predecessor moments. -/
theorem PLProgram.clipDefect_pow_four_le (P : PLProgram S T L p) {R ν : ℝ} (hB : Balanced N R ν) {K : ℝ}
    (hK : 1 ≤ K) (β : ℕ) {j : ℕ} (hj : j < T) (W : WIdx S N → ℝ) :
    (‖clipDefect S N K W j‖ / Real.sqrt ν) ^ 4 ≤
      R ^ 2 * (L * 3 ^ p) ^ 4 / K ^ (4 * β) * ((j : ℝ) + 1) ^ (clipExp p β - 1) *
        (1 + ∑ l : Fin j, if S.outputClass l = S.inputClass j then empMoment S N W l (clipExp p β) else 0) := by
  set m := clipExp p β
  have hm : 4 ≤ m := by simp only [m, clipExp]; omega
  set c := S.inputClass j
  set n := N c
  set E := ∑ l : Fin j, if S.outputClass l = c then empMoment S N W l m else 0
  set Z := (L * 3 ^ p) ^ 4 / K ^ (4 * β) * ((j : ℝ) + 1) ^ (m - 1) * (1 + E)
  have hL := P.L_nonneg
  have hν1 : 1 ≤ ν := hB.one_le
  have hn : (0 : ℝ) < n := by exact_mod_cast hB.pos c
  have hnR : (n : ℝ) ≤ R * ν := hB.upper c
  have hRν : 0 ≤ R * ν := mul_nonneg (by linarith [hB.R_one_le]) (by linarith)
  have hE : 0 ≤ E := sum_nonneg fun l _ => by split_ifs <;> simp [empMoment_nonneg]
  have hZ : 0 ≤ Z := by positivity
  let u : Fin n → Fin j → ℝ := fun i => history S c (execute S N W j) i
  have hr : ∀ i, (clipDefect S N K W j i) ^ 4 ≤
      (L * 3 ^ p) ^ 4 / K ^ (4 * β) * (((j : ℝ) + 1) ^ (m - 1) * (1 + ∑ l, |u i l| ^ m)) := by
    intro i
    have h := P.clip_defect_le hj hK β (u i)
    have h4 := pow_le_pow_left₀ (abs_nonneg _) h 4
    have hs := one_add_sum_pow_le (x := fun l => |u i l|) (fun l => abs_nonneg _) (m - 1)
    rw [Nat.sub_add_cancel (by omega : 1 ≤ m)] at hs
    have hd : (L * 3 ^ p * (1 + ∑ l, |u i l|) ^ (p + 1 + β) / K ^ β) ^ 4 =
        (L * 3 ^ p) ^ 4 / K ^ (4 * β) * (1 + ∑ l, |u i l|) ^ m := by
      rw [div_pow, mul_pow, ← pow_mul, ← pow_mul, mul_comm β 4, mul_comm (p + 1 + β) 4]
      ring
    rw [pow_abs, hd] at h4
    refine (le_abs_self _).trans (h4.trans ?_)
    exact mul_le_mul_of_nonneg_left hs (by positivity)
  have hsum : ∑ i, (clipDefect S N K W j i) ^ 4 ≤ n * Z := by
    refine (sum_le_sum fun i _ => hr i).trans (le_of_eq ?_)
    simp only [← mul_sum, mul_add, sum_add_distrib, sum_const, card_univ, Fintype.card_fin, mul_one]
    rw [sum_comm, sum_congr rfl fun l _ => history_moment N W (by exact_mod_cast hn) l (by omega : m ≠ 0)]
    simp only [Z, E, ← mul_sum, nsmul_eq_mul]
    ring
  have hsq : ‖clipDefect S N K W j‖ ^ 2 = ∑ i, (clipDefect S N K W j i) ^ 2 :=
    EuclideanSpace.real_norm_sq_eq _
  have hJ := sum_pow_le univ (f := fun i => (clipDefect S N K W j i) ^ 2) (fun i _ => sq_nonneg _) 1
  simp only [card_univ, Fintype.card_fin, pow_one, ← pow_mul] at hJ
  have h4 : (‖clipDefect S N K W j‖ / Real.sqrt ν) ^ 4 = (‖clipDefect S N K W j‖ ^ 2) ^ 2 / ν ^ 2 := by
    rw [div_pow, ← pow_mul, show (Real.sqrt ν) ^ 4 = ν ^ 2 by
      rw [show 4 = 2 * 2 by rfl, pow_mul, Real.sq_sqrt (by linarith)]]
  rw [h4, hsq, div_le_iff₀ (by positivity)]
  calc
    (∑ i, (clipDefect S N K W j i) ^ 2) ^ 2 ≤ n * ∑ i, (clipDefect S N K W j i) ^ 4 := hJ
    _ ≤ n * (n * Z) := mul_le_mul_of_nonneg_left hsum hn.le
    _ ≤ (R * ν) * ((R * ν) * Z) := by gcongr
    _ = R ^ 2 * Z * ν ^ 2 := by ring
    _ = _ := by simp only [Z, E, c, m]; ring

/-! ### Moments (p7c (5.7)) -/

section Integrals

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

private theorem lintegral_ofReal_mul_le {f : Ω → ℝ} {b c : ℝ} (hc : 0 ≤ c)
    (h : ∫⁻ ω, ENNReal.ofReal (f ω) ∂μ ≤ ENNReal.ofReal b) :
    ∫⁻ ω, ENNReal.ofReal (c * f ω) ∂μ ≤ ENNReal.ofReal (c * b) := by
  simp_rw [ENNReal.ofReal_mul hc]
  rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
  gcongr

private theorem lintegral_ofReal_add_le {f g : Ω → ℝ} {a b : ℝ} (hf : Measurable f) (hf0 : ∀ ω, 0 ≤ f ω)
    (hg0 : ∀ ω, 0 ≤ g ω) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (h1 : ∫⁻ ω, ENNReal.ofReal (f ω) ∂μ ≤ ENNReal.ofReal a)
    (h2 : ∫⁻ ω, ENNReal.ofReal (g ω) ∂μ ≤ ENNReal.ofReal b) :
    ∫⁻ ω, ENNReal.ofReal (f ω + g ω) ∂μ ≤ ENNReal.ofReal (a + b) := by
  simp_rw [ENNReal.ofReal_add (hf0 _) (hg0 _)]
  rw [lintegral_add_left hf.ennreal_ofReal, ENNReal.ofReal_add ha hb]
  exact add_le_add h1 h2

private theorem lintegral_ofReal_sum_le {ι : Type*} (s : Finset ι) {f : ι → Ω → ℝ} {b : ι → ℝ}
    (hf : ∀ i ∈ s, Measurable (f i)) (hf0 : ∀ i ∈ s, ∀ ω, 0 ≤ f i ω) (hb : ∀ i ∈ s, 0 ≤ b i)
    (h : ∀ i ∈ s, ∫⁻ ω, ENNReal.ofReal (f i ω) ∂μ ≤ ENNReal.ofReal (b i)) :
    ∫⁻ ω, ENNReal.ofReal (∑ i ∈ s, f i ω) ∂μ ≤ ENNReal.ofReal (∑ i ∈ s, b i) := by
  have e : ∀ ω, ENNReal.ofReal (∑ i ∈ s, f i ω) = ∑ i ∈ s, ENNReal.ofReal (f i ω) :=
    fun ω => ENNReal.ofReal_sum_of_nonneg fun i hi => hf0 i hi ω
  simp_rw [e]
  rw [lintegral_finsetSum s fun i hi => (hf i hi).ennreal_ofReal, ENNReal.ofReal_sum_of_nonneg hb]
  exact sum_le_sum h

end Integrals

omit [DecidableEq C] in
/-- p7c (2.4) as a moment: `E (1 + V)^{4(k+2)} ≤ (1 + K_* + 2√(4(k+2)))^{4(k+2)}`. -/
private theorem lintegral_opNormMax_pow_le {R ν J : ℝ} (hB : Balanced N R ν) (hJ : (S.M : ℝ) ≤ J)
    (hJ1 : 1 ≤ J) (k : ℕ) :
    ∫⁻ W, ENNReal.ofReal ((1 + opNormMax S N W) ^ (4 * (k + 2))) ∂law S N ≤
      ENNReal.ofReal ((1 + Kstar R J + 2 * Real.sqrt (2 * (2 * (k + 2) : ℕ))) ^ (4 * (k + 2))) := by
  have h := eLpNorm_add_opNormMax_le S N hB hJ hJ1 (a := 2 * (k + 2)) (by omega) zero_le_one
  have h2 := lintegral_enorm_pow_le (measurable_const.add (measurable_opNormMax S N))
    (by omega : 2 * (2 * (k + 2)) ≠ 0) h
  have := Kstar_nonneg R J
  rw [← ENNReal.ofReal_pow (by positivity)] at h2
  rw [show 4 * (k + 2) = 2 * (2 * (k + 2)) by ring]
  refine (lintegral_congr fun W => ?_).trans_le h2
  rw [Pi.add_apply, Real.enorm_eq_ofReal_abs, ← ENNReal.ofReal_pow (abs_nonneg _),
    abs_of_nonneg (by linarith [opNormMax_nonneg S N W])]

/-- p7c (5.6), with the propagation constants of (5.11); AM-GM in `K^β` replaces Hölder. -/
def clipErr (R J L : ℝ) (p : ℕ) (Mo : ℕ → ℕ → ℝ) (k β : ℕ) : ℝ :=
  (1 + L * 3 ^ p) ^ (2 * (k + 1)) / 2 *
    ((1 + Kstar R J + 2 * Real.sqrt (2 * (2 * (k + 2) : ℕ))) ^ (4 * (k + 2)) +
      ((k : ℝ) + 1) ^ 3 * R ^ 2 * (L * 3 ^ p) ^ 4 *
        ∑ j ∈ range (k + 1), ((j : ℝ) + 1) ^ (clipExp p β - 1) * (1 + ∑ l : Fin j, |Mo l (clipExp p β)|))

variable (S) in
/-- The pathwise majorant of `clipGap²` (up to the `K` factor) whose expectation `clipErr` bounds. -/
private def clipMajorant (R L : ℝ) (p : ℕ) (W : WIdx S N → ℝ) (k β : ℕ) : ℝ :=
  (1 + L * 3 ^ p) ^ (2 * (k + 1)) / 2 *
    ((1 + opNormMax S N W) ^ (4 * (k + 2)) +
      ((k : ℝ) + 1) ^ 3 * R ^ 2 * (L * 3 ^ p) ^ 4 *
        ∑ j ∈ range (k + 1), ((j : ℝ) + 1) ^ (clipExp p β - 1) *
          (1 + ∑ l : Fin j,
            if S.outputClass l = S.inputClass j then empMoment S N W l (clipExp p β) else 0))

/-- Pathwise: (5.11) squared, with AM-GM `2 t A²σ² ≤ A⁴ + t²σ⁴` at `t = K^{2β}` and (5.9). -/
private theorem PLProgram.clipGap_sq_le (P : PLProgram S T L p) {R ν : ℝ} (hB : Balanced N R ν) {K : ℝ}
    (hK : 1 ≤ K) (β : ℕ) {k : ℕ} (hk : k < T) (W : WIdx S N → ℝ) :
    clipGap S N K W k ^ 2 ≤ clipMajorant S N R L p W k β * (K ^ (2 * ((k + 1) * p)) / K ^ (2 * β)) := by
  have hL := P.L_nonneg
  have hV := opNormMax_nonneg S N W
  have hK0 : 0 < K := by linarith
  set A := (1 + opNormMax S N W) ^ (k + 2)
  set c := (1 + L * 3 ^ p) ^ (k + 1)
  set Kp := K ^ ((k + 1) * p)
  set τ : ℕ → ℝ := fun j => ‖clipDefect S N K W j‖ / Real.sqrt ν
  set s := ∑ j ∈ range (k + 1), τ j
  set t := K ^ (2 * β)
  set Q := ∑ j ∈ range (k + 1), ((j : ℝ) + 1) ^ (clipExp p β - 1) *
    (1 + ∑ l : Fin j, if S.outputClass l = S.inputClass j then empMoment S N W l (clipExp p β) else 0)
  set D := ((k : ℝ) + 1) ^ 3 * R ^ 2 * (L * 3 ^ p) ^ 4
  have he0 : 0 ≤ clipGap S N K W k := by
    unfold clipGap
    positivity
  have he : clipGap S N K W k ≤ A * c * Kp * s := P.clipGap_le N hB hK hk W
  have hs0 : 0 ≤ s := sum_nonneg fun j _ => by positivity
  have ht : 0 < t := by positivity
  have hτ4 : ∑ j ∈ range (k + 1), τ j ^ 4 ≤ R ^ 2 * (L * 3 ^ p) ^ 4 / K ^ (4 * β) * Q := by
    rw [mul_sum]
    refine sum_le_sum fun j hj => (P.clipDefect_pow_four_le N hB hK β ?_ W).trans_eq (by ring)
    have := mem_range.1 hj
    omega
  have hs4 : s ^ 4 ≤ ((k : ℝ) + 1) ^ 3 * ∑ j ∈ range (k + 1), τ j ^ 4 := by
    have h := sum_pow_le (range (k + 1)) (f := τ) (fun j _ => by positivity) 3
    simpa using h
  have h4 : t ^ 2 * s ^ 4 ≤ D * Q := by
    have ht2 : t ^ 2 = K ^ (4 * β) := by rw [← pow_mul]; ring_nf
    calc
      t ^ 2 * s ^ 4 ≤ t ^ 2 * (((k : ℝ) + 1) ^ 3 * (R ^ 2 * (L * 3 ^ p) ^ 4 / K ^ (4 * β) * Q)) := by
        gcongr
        exact hs4.trans (by gcongr)
      _ = D * Q := by
        rw [ht2]
        field_simp
        simp only [D]
        ring
  have hamgm : 2 * t * (A ^ 2 * s ^ 2) ≤ A ^ 4 + t ^ 2 * s ^ 4 := by
    nlinarith [sq_nonneg (A ^ 2 - t * s ^ 2)]
  have e1 : clipMajorant S N R L p W k β = c ^ 2 / 2 * (A ^ 4 + D * Q) := by
    simp only [clipMajorant, A, c, D, Q]
    ring
  have e2 : K ^ (2 * ((k + 1) * p)) = Kp ^ 2 := by
    rw [← pow_mul]
    ring_nf
  rw [e1, e2]
  calc
    clipGap S N K W k ^ 2 ≤ (A * c * Kp * s) ^ 2 := pow_le_pow_left₀ he0 he 2
    _ = c ^ 2 * Kp ^ 2 * (A ^ 2 * s ^ 2) := by ring
    _ ≤ c ^ 2 * Kp ^ 2 * ((A ^ 4 + D * Q) / (2 * t)) := by
      gcongr
      rw [le_div_iff₀ (by positivity)]
      linarith
    _ = c ^ 2 / 2 * (A ^ 4 + D * Q) * (Kp ^ 2 / t) := by
      field_simp

/-- The expectation of the majorant uses only the predecessor moment table. -/
private theorem PLProgram.lintegral_clipMajorant_le (P : PLProgram S T L p) {R ν J : ℝ}
    (hB : Balanced N R ν) (hJ : (S.M : ℝ) ≤ J) (hJ1 : 1 ≤ J) {k : ℕ} (hk : k < T) {Mo : ℕ → ℕ → ℝ}
    (hMo : ∀ j < k, ∀ r : ℕ,
      ∫⁻ W, ENNReal.ofReal (empMoment S N W j r) ∂law S N ≤ ENNReal.ofReal (Mo j r)) (β : ℕ) :
    ∫⁻ W, ENNReal.ofReal (clipMajorant S N R L p W k β) ∂law S N ≤
      ENNReal.ofReal (clipErr R J L p Mo k β) := by
  have hL := P.L_nonneg
  have hR := hB.R_one_le
  have := Kstar_nonneg R J
  set m := clipExp p β
  have hE : ∀ j ≤ k, ∀ l : Fin j, Measurable fun W =>
      if S.outputClass l = S.inputClass j then empMoment S N W l m else 0 := by
    intro j hj l
    split_ifs
    · exact P.measurable_empMoment N (by omega) m
    · exact measurable_const
  have hE0 : ∀ j W (l : Fin j),
      0 ≤ if S.outputClass l = S.inputClass j then empMoment S N W l m else 0 := by
    intro j W l
    split_ifs
    · exact empMoment_nonneg N W l m
    · exact le_rfl
  have hEs : ∀ (j : ℕ) W, 0 ≤ ((j : ℝ) + 1) ^ (m - 1) *
      (1 + ∑ l : Fin j, if S.outputClass l = S.inputClass j then empMoment S N W l m else 0) :=
    fun j W => mul_nonneg (by positivity) (add_nonneg zero_le_one (sum_nonneg fun l _ => hE0 j W l))
  unfold clipMajorant clipErr
  refine lintegral_ofReal_mul_le (by positivity) ?_
  refine lintegral_ofReal_add_le ((measurable_const.add (measurable_opNormMax S N)).pow_const _)
    (fun W => by have := opNormMax_nonneg S N W; positivity)
    (fun W => mul_nonneg (by positivity) (sum_nonneg fun j _ => hEs j W)) (by positivity) (by positivity)
    (lintegral_opNormMax_pow_le N hB hJ hJ1 k) ?_
  refine lintegral_ofReal_mul_le (by positivity) ?_
  refine lintegral_ofReal_sum_le _ (fun j hj => ?_) (fun j _ W => hEs j W) (fun j _ => by positivity)
    (fun j hj => ?_)
  · have := mem_range.1 hj
    exact measurable_const.mul (measurable_const.add (Finset.measurable_sum _ fun l _ => hE j (by omega) l))
  have hjk : j ≤ k := by
    have := mem_range.1 hj
    omega
  refine lintegral_ofReal_mul_le (by positivity) ?_
  refine lintegral_ofReal_add_le measurable_const (fun _ => zero_le_one)
    (fun W => sum_nonneg fun l _ => hE0 j W l) zero_le_one (by positivity) (by simp) ?_
  refine lintegral_ofReal_sum_le _ (fun l _ => hE j hjk l) (fun l _ W => hE0 j W l)
    (fun l _ => abs_nonneg _) (fun l _ => ?_)
  by_cases hc : S.outputClass l = S.inputClass j
  · simp only [hc, ite_true]
    exact (hMo l (by omega) m).trans (ENNReal.ofReal_le_ofReal (le_abs_self _))
  · simp [hc]

/-- p7c Lemma `prefix_clipping_error_from_predecessor_moments`, (5.7) squared: the `K`-clipping gap of
instruction `k` has second moment `clipErr · K^{2(k+1)p} / K^{2β}`, using moments of instructions before `k` only. -/
theorem prefix_clipping_error_from_predecessor_moments (P : PLProgram S T L p) {R ν J : ℝ}
    (hB : Balanced N R ν) (hJ : (S.M : ℝ) ≤ J) (hJ1 : 1 ≤ J) {k : ℕ} (hk : k < T) {Mo : ℕ → ℕ → ℝ}
    (hMo : ∀ j < k, ∀ r : ℕ,
      ∫⁻ W, ENNReal.ofReal (empMoment S N W j r) ∂law S N ≤ ENNReal.ofReal (Mo j r))
    (β : ℕ) {K : ℝ} (hK : 1 ≤ K) :
    ∫⁻ W, ENNReal.ofReal (clipGap S N K W k ^ 2) ∂law S N ≤
      ENNReal.ofReal (clipErr R J L p Mo k β * K ^ (2 * ((k + 1) * p)) / K ^ (2 * β)) := by
  have hq : 0 ≤ K ^ (2 * ((k + 1) * p)) / K ^ (2 * β) := by
    have : 0 < K := by linarith
    positivity
  calc
    ∫⁻ W, ENNReal.ofReal (clipGap S N K W k ^ 2) ∂law S N ≤
        ∫⁻ W, ENNReal.ofReal (clipMajorant S N R L p W k β * (K ^ (2 * ((k + 1) * p)) / K ^ (2 * β)))
          ∂law S N :=
      lintegral_mono fun W => ENNReal.ofReal_le_ofReal (P.clipGap_sq_le N hB hK β hk W)
    _ = (∫⁻ W, ENNReal.ofReal (clipMajorant S N R L p W k β) ∂law S N) *
        ENNReal.ofReal (K ^ (2 * ((k + 1) * p)) / K ^ (2 * β)) := by
      simp_rw [ENNReal.ofReal_mul' hq]
      exact lintegral_mul_const' _ _ ENNReal.ofReal_ne_top
    _ ≤ ENNReal.ofReal (clipErr R J L p Mo k β) *
        ENNReal.ofReal (K ^ (2 * ((k + 1) * p)) / K ^ (2 * β)) :=
      by gcongr; exact P.lintegral_clipMajorant_le N hB hJ hJ1 hk hMo β
    _ = _ := by rw [← ENNReal.ofReal_mul' hq, mul_div_assoc]

#print axioms clip_lipschitz
#print axioms PLProgram.clipped
#print axioms PLProgram.toLipschitz
#print axioms clipped_bias
#print axioms LipschitzProgram.toPL
#print axioms PLProgram.continuous
#print axioms PLProgram.clip_defect_le
#print axioms PLProgram.clipGap_le
#print axioms PLProgram.clipDefect_pow_four_le
#print axioms prefix_clipping_error_from_predecessor_moments

end TensorEngine.VardimReal
