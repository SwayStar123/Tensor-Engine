/- The limit of the master theorem is Yang's kernel: the second moments of Z = limStage k · ξ are
   E Z_a Z_b = [mat a = mat b] E x̃^a(Z) x̃^b(Z) (`limit_kernel`). Ingredients: the limit Gram matrix does not
   depend on the stage at which it is computed (`limGram_stage`), so `limStage` is the Cholesky factor of its own
   Gram matrix (`limStage_eq_cholRec`); the Cholesky identity Σ_t L_at L_bt = Γ_ab (`cholRec_inner_*`), whose
   diagonal case needs the radicand to be ≥ 0, which holds because it is the limit in probability of the
   squared norms of the finite-n Gram-Schmidt residuals (`limGram_radicand_nonneg`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.MasterThm

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)

/-! ### Gaussian facts on `stdPi` -/

lemma measurable_init (k : ℕ) : Measurable fun ξ : Fin (k + 1) → ℝ => Fin.init ξ :=
  measurable_pi_iff.2 fun _ => measurable_pi_apply _

lemma stdPi_map_init (k : ℕ) : (stdPi (k + 1)).map (fun ξ : Fin (k + 1) → ℝ => Fin.init ξ) = stdPi k := by
  rw [← (measurePreserving_snocRow k).map_eq,
    Measure.map_map (measurable_init k) (measurePreserving_snocRow k).measurable]
  have : (fun ξ : Fin (k + 1) → ℝ => Fin.init ξ) ∘ (fun q : (Fin k → ℝ) × ℝ =>
      (Fin.snoc (α := fun _ => ℝ) q.1 q.2 : Fin (k + 1) → ℝ)) = Prod.fst := by
    funext q
    simp [Fin.init_snoc]
  rw [this, Measure.map_fst_prod, measure_univ, one_smul]

lemma integral_coord (k : ℕ) (s : Fin k) : ∫ ξ, ξ s ∂(stdPi k) = 0 := by
  have := integral_map (μ := stdPi k) (φ := fun x : Fin k → ℝ => x s) (f := id)
    (measurable_pi_apply s).aemeasurable aestronglyMeasurable_id
  rw [← stdG_fin, map_coord] at this
  rw [← stdG_fin]
  simpa using this.symm

lemma integral_coord_mul (k : ℕ) (s t : Fin k) :
    ∫ ξ, ξ s * ξ t ∂(stdPi k) = if s = t then 1 else 0 := by
  have h := covariance_eq_sub (memLp_coord (A := Fin k) s) (memLp_coord t)
  rw [cov_coord] at h
  have h0s := integral_coord k s
  have h0t := integral_coord k t
  rw [stdG_fin] at h
  rw [h0s, h0t, mul_zero, sub_zero] at h
  exact h.symm

/-- Second moments of a linear image of a standard Gaussian vector: E (L ξ)_a (L ξ)_b = Σ_t L_at L_bt. -/
lemma integral_mv_mul {k : ℕ} (L : Fin k → Fin k → ℝ) (a b : Fin k) :
    ∫ ξ, mv L ξ a * mv L ξ b ∂(stdPi k) = ∑ t, L a t * L b t := by
  have hint : ∀ s t : Fin k, Integrable (fun ξ : Fin k → ℝ => ξ s * ξ t) (stdPi k) := by
    intro s t
    rw [← stdG_fin]
    exact (memLp_coord s).integrable_mul (memLp_coord t)
  have hexp : ∀ ξ : Fin k → ℝ, mv L ξ a * mv L ξ b = ∑ s, ∑ t, (L a s * L b t) * (ξ s * ξ t) := by
    intro ξ
    simp only [mv]
    rw [Finset.sum_mul_sum]
    exact sum_congr rfl fun s _ => sum_congr rfl fun t _ => by ring
  simp_rw [hexp]
  rw [integral_finsetSum _ fun s _ => integrable_finset_sum _ fun t _ => (hint s t).const_mul _]
  simp_rw [fun s => integral_finsetSum (μ := stdPi k) (s := univ)
    (f := fun t (ξ : Fin k → ℝ) => (L a s * L b t) * (ξ s * ξ t)) fun t _ => (hint s t).const_mul _]
  simp_rw [integral_const_mul, integral_coord_mul, mul_ite, mul_one, mul_zero, sum_ite_eq, mem_univ, ite_true]

/-! ### The limit Gram matrix does not depend on the stage -/

variable {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

lemma inp_init {k a : ℕ} (ha : a ≤ k) (u : Fin (k + 1) → ℝ) :
    inp σ φ (k + 1) a u = inp σ φ k a (Fin.init u) := by
  conv_lhs => rw [← Fin.snoc_init_self u]
  exact inp_snoc σ φ ha _ _

lemma continuous_inp (hφc : ∀ m, Continuous (φ m)) (k a : ℕ) : Continuous (inp σ φ k a) := by
  by_cases h : a ≤ k
  · have : inp σ φ k a = fun u => σ a * φ a (fun i => u (Fin.castLE h i)) := by
      funext u
      simp only [inp, dif_pos h]
    rw [this]
    exact continuous_const.mul ((hφc a).comp (continuous_pi fun i => continuous_apply _))
  · have : inp σ φ k a = fun _ => 0 := by
      funext u
      simp only [inp, dif_neg h]
    rw [this]
    exact continuous_const

lemma continuous_mv {k : ℕ} (L : Fin k → Fin k → ℝ) : Continuous (mv L) :=
  continuous_pi fun a => continuous_finset_sum _ fun b _ => continuous_const.mul (continuous_apply b)

lemma mv_limStage_castSucc (k : ℕ) (ξ : Fin (k + 1) → ℝ) (c : Fin k) :
    mv (limStage mat σ φ (k + 1)) ξ (Fin.castSucc c) = mv (limStage mat σ φ k) (Fin.init ξ) c := by
  simp only [mv, limStage, Fin.lastCases_castSucc]
  rw [Fin.sum_univ_castSucc]
  simp only [Fin.coe_castSucc, Fin.is_lt, dif_pos, Fin.val_last, lt_irrefl, dif_neg, not_false_eq_true,
    zero_mul, add_zero]
  rfl

lemma limGram_succ (hφc : ∀ m, Continuous (φ m)) {k a b : ℕ} (ha : a ≤ k) (hb : b ≤ k) :
    limGram σ φ (limStage mat σ φ (k + 1)) a b = limGram σ φ (limStage mat σ φ k) a b := by
  unfold limGram
  have hinit : ∀ ξ : Fin (k + 1) → ℝ, Fin.init (mv (limStage mat σ φ (k + 1)) ξ)
      = mv (limStage mat σ φ k) (Fin.init ξ) := fun ξ => funext fun c => mv_limStage_castSucc mat σ φ k ξ c
  have hfun : ∀ ξ : Fin (k + 1) → ℝ, inp σ φ (k + 1) a (mv (limStage mat σ φ (k + 1)) ξ)
      * inp σ φ (k + 1) b (mv (limStage mat σ φ (k + 1)) ξ)
      = (fun η => inp σ φ k a (mv (limStage mat σ φ k) η) * inp σ φ k b (mv (limStage mat σ φ k) η))
          (Fin.init ξ) := by
    intro ξ
    simp only [inp_init σ φ ha, inp_init σ φ hb, hinit]
  simp_rw [hfun]
  have hc : Continuous fun η => inp σ φ k a (mv (limStage mat σ φ k) η) * inp σ φ k b (mv (limStage mat σ φ k) η) :=
    ((continuous_inp σ φ hφc k a).comp (continuous_mv _)).mul ((continuous_inp σ φ hφc k b).comp (continuous_mv _))
  rw [← integral_map (measurable_init k).aemeasurable hc.aestronglyMeasurable, stdPi_map_init]

lemma limGram_stage (hφc : ∀ m, Continuous (φ m)) {j k : ℕ} (hjk : j ≤ k) {a b : ℕ} (ha : a ≤ j) (hb : b ≤ j) :
    limGram σ φ (limStage mat σ φ k) a b = limGram σ φ (limStage mat σ φ j) a b := by
  induction k, hjk using Nat.le_induction with
  | base => rfl
  | succ k hjk ih => rw [limGram_succ mat σ φ hφc (ha.trans hjk) (hb.trans hjk), ih]

/-- `cholRec` row a only reads the Gram entries with both indices ≤ a. -/
lemma cholRec_congr {Γ Γ' : ℕ → ℕ → ℝ} :
    ∀ a, (∀ c d, c ≤ a → d ≤ a → Γ c d = Γ' c d) → ∀ s, cholRec mat Γ a s = cholRec mat Γ' a s := by
  intro a
  induction a using Nat.strong_induction_on with
  | _ a iha =>
  intro hΓ s
  induction s using Nat.strong_induction_on with
  | _ s ihs =>
  rcases lt_trichotomy s a with h | rfl | h
  · by_cases hm : mat s = mat a
    · have hΓs : ∀ c d, c ≤ s → d ≤ s → Γ c d = Γ' c d := fun c d hc hd => hΓ c d (hc.trans h.le) (hd.trans h.le)
      rw [cholRec_lt_same mat Γ h hm, cholRec_lt_same mat Γ' h hm, hΓ a s le_rfl h.le, iha s h hΓs s]
      congr 2
      refine sum_congr rfl fun t _ => ?_
      rw [iha s h hΓs t, ihs t t.isLt]
    · rw [cholRec_lt_ne mat Γ h hm, cholRec_lt_ne mat Γ' h hm]
  · rw [cholRec_diag, cholRec_diag, hΓ s s le_rfl le_rfl]
    congr 2
    refine sum_congr rfl fun t _ => ?_
    rw [ihs t t.isLt]
  · rw [cholRec_gt mat Γ h, cholRec_gt mat Γ' h]

/-- The limit coefficient matrix is the Cholesky factor of its own Gram matrix. -/
theorem limStage_eq_cholRec (hφc : ∀ m, Continuous (φ m)) :
    ∀ (k : ℕ) (a t : Fin k), limStage mat σ φ k a t = cholRec mat (limGram σ φ (limStage mat σ φ k)) a t
  | 0, a, _ => a.elim0
  | k + 1, a, t => by
      have hagree : ∀ c d, c ≤ k → d ≤ k →
          limGram σ φ (limStage mat σ φ k) c d = limGram σ φ (limStage mat σ φ (k + 1)) c d :=
        fun c d hc hd => (limGram_succ mat σ φ hφc hc hd).symm
      refine Fin.lastCases ?_ (fun a' => ?_) a
      · simp only [limStage, Fin.lastCases_last, Fin.val_last]
        exact cholRec_congr mat k hagree t
      · simp only [limStage, Fin.lastCases_castSucc, Fin.coe_castSucc]
        by_cases ht : (t : ℕ) < k
        · rw [dif_pos ht, limStage_eq_cholRec hφc k a' ⟨t, ht⟩]
          exact cholRec_congr mat a' (fun c d hc hd => hagree c d (hc.trans a'.isLt.le) (hd.trans a'.isLt.le)) t
        · rw [dif_neg ht, cholRec_gt mat _ (by omega)]

/-! ### The Cholesky identity -/

lemma sum_fin_eq_range {K : ℕ} (f : ℕ → ℝ) : ∑ t : Fin K, f t = ∑ t ∈ range K, f t := (sum_range f).symm

/-- Σ_t L_at L_bt = Γ_ab for b < a of the same matrix with L_bb ≠ 0. -/
lemma cholRec_inner_offdiag (Γ : ℕ → ℕ → ℝ) {a b K : ℕ} (hba : b < a) (haK : a < K) (hm : mat b = mat a)
    (hpiv : cholRec mat Γ b b ≠ 0) :
    ∑ t : Fin K, cholRec mat Γ a t * cholRec mat Γ b t = Γ a b := by
  rw [sum_fin_eq_range (fun t => cholRec mat Γ a t * cholRec mat Γ b t),
    ← sum_range_add_sum_Ico _ (show b + 1 ≤ K by omega), sum_range_succ]
  have hIco : ∑ t ∈ Ico (b + 1) K, cholRec mat Γ a t * cholRec mat Γ b t = 0 :=
    sum_eq_zero fun t ht => by rw [cholRec_gt mat Γ (show b < t by simp at ht; omega), mul_zero]
  have hlow : ∑ t ∈ range b, cholRec mat Γ a t * cholRec mat Γ b t
      = ∑ t : Fin b, if mat t = mat a then cholRec mat Γ b t * cholRec mat Γ a t else 0 := by
    rw [← sum_range (fun t => if mat t = mat a then cholRec mat Γ b t * cholRec mat Γ a t else 0)]
    refine sum_congr rfl fun t _ => ?_
    by_cases ht : mat t = mat a
    · rw [if_pos ht, mul_comm]
    · rw [if_neg ht, cholRec_eq_zero_of_ne mat Γ ht, zero_mul]
  have hdef := cholRec_lt_same mat Γ hba hm
  rw [hIco, add_zero, hlow, hdef, div_mul_cancel₀ _ hpiv]
  ring

/-- Σ_t L_at² = Γ_aa when the radicand is ≥ 0. -/
lemma cholRec_inner_diag (Γ : ℕ → ℕ → ℝ) {a K : ℕ} (haK : a < K)
    (hr : 0 ≤ Γ a a - ∑ t : Fin a, if mat t = mat a then cholRec mat Γ a t ^ 2 else 0) :
    ∑ t : Fin K, cholRec mat Γ a t * cholRec mat Γ a t = Γ a a := by
  rw [sum_fin_eq_range (fun t => cholRec mat Γ a t * cholRec mat Γ a t),
    ← sum_range_add_sum_Ico _ (show a + 1 ≤ K by omega), sum_range_succ]
  have hIco : ∑ t ∈ Ico (a + 1) K, cholRec mat Γ a t * cholRec mat Γ a t = 0 :=
    sum_eq_zero fun t ht => by rw [cholRec_gt mat Γ (show a < t by simp at ht; omega), mul_zero]
  have hlow : ∑ t ∈ range a, cholRec mat Γ a t * cholRec mat Γ a t
      = ∑ t : Fin a, if mat t = mat a then cholRec mat Γ a t ^ 2 else 0 := by
    rw [← sum_range (fun t => if mat t = mat a then cholRec mat Γ a t ^ 2 else 0)]
    refine sum_congr rfl fun t _ => ?_
    by_cases ht : mat t = mat a
    · rw [if_pos ht, sq]
    · rw [if_neg ht, cholRec_eq_zero_of_ne mat Γ ht, zero_mul]
  have hd : cholRec mat Γ a a * cholRec mat Γ a a
      = Γ a a - ∑ t : Fin a, if mat t = mat a then cholRec mat Γ a t ^ 2 else 0 := by
    rw [← sq, cholRec_diag, Real.sq_sqrt hr]
  rw [hIco, add_zero, hlow, hd]
  ring

lemma cholRec_inner_ne (Γ : ℕ → ℕ → ℝ) {a b K : ℕ} (hm : mat a ≠ mat b) :
    ∑ t : Fin K, cholRec mat Γ a t * cholRec mat Γ b t = 0 := by
  refine sum_eq_zero fun t _ => ?_
  by_cases ht : mat (t : ℕ) = mat a
  · rw [cholRec_eq_zero_of_ne mat Γ (fun h => hm (ht.symm.trans h)), mul_zero]
  · rw [cholRec_eq_zero_of_ne mat Γ ht, zero_mul]

/-! ### The radicand of the limit is ≥ 0 -/

/-- ‖res t‖² = Γ_tt − Σ_s L_ts² (Gram-Schmidt of vectors). -/
lemma gs_radicand {n : ℕ} (x : ℕ → Fin n → ℝ) (t : ℕ) :
    ip (gsRes mat x t) (gsRes mat x t)
      = ip (x t) (x t) - ∑ s : Fin t, if mat (s : ℕ) = mat t
          then cholRec mat (fun a b => ip (x a) (x b)) t s ^ 2 else 0 := by
  have hcoef := (gs_chol mat x t).1
  have h1 : ip (gsRes mat x t) (gsRes mat x t) = ip (x t) (gsRes mat x t) := by
    rw [show ip (gsRes mat x t) (gsRes mat x t)
        = ip (x t - ∑ s ∈ range t, gsCoef mat x t s • gsDir mat x s) (gsRes mat x t) from rfl,
      ip_sub_left, ip_sum_left]
    have : ∑ s ∈ range t, ip (gsCoef mat x t s • gsDir mat x s) (gsRes mat x t) = 0 := by
      refine sum_eq_zero fun s hs => ?_
      rw [ip_smul_left]
      by_cases hm : mat s = mat t
      · rw [ip_comm, (gs_orth mat x t s (mem_range.1 hs) hm).1, mul_zero]
      · rw [gsCoef_of_ne mat x hm, zero_mul]
    rw [this, sub_zero]
  rw [h1, gsRes, ip_comm, ip_sub_left, ip_sum_left,
    sum_range (fun s => ip (gsCoef mat x t s • gsDir mat x s) (x t))]
  congr 1
  refine sum_congr rfl fun s _ => ?_
  rw [ip_smul_left]
  by_cases hm : mat (s : ℕ) = mat t
  · rw [if_pos hm, ← hcoef s s.isLt, gsCoef_of_lt mat x s.isLt hm, ip_comm, sq]
  · rw [if_neg hm, gsCoef_of_ne mat x hm, zero_mul]

lemma nonneg_of_cvp {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (μ n)] {X : ∀ n, Ω n → ℝ} {c : ℝ} (h : CvP μ X c)
    (hX : ∀ n ω, 0 ≤ X n ω) : 0 ≤ c := by
  by_contra hc
  push_neg at hc
  have ht := h (-c) (by linarith)
  have hone : ∀ n, μ n {ω | -c ≤ |X n ω - c|} = 1 := by
    intro n
    have : {ω | -c ≤ |X n ω - c|} = Set.univ := by
      ext ω
      simp only [Set.mem_setOf_eq, Set.mem_univ, iff_true]
      rw [abs_of_nonneg (by linarith [hX n ω])]
      linarith [hX n ω]
    rw [this, measure_univ]
  simp_rw [hone] at ht
  exact one_ne_zero (tendsto_nhds_unique tendsto_const_nhds ht)

/-- The pivot radicand of every instruction is ≥ 0 in the limit (it is the limit in probability of squared
    Gram-Schmidt residual norms at finite n). -/
theorem limGram_radicand_nonneg (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p)
    {K a : ℕ} (hND : NonDegenerate mat σ φ K) (haK : a < K) :
    0 ≤ limGram σ φ (limStage mat σ φ K) a a - ∑ t : Fin a, if mat (t : ℕ) = mat a
      then cholRec mat (limGram σ φ (limStage mat σ φ K)) a t ^ 2 else 0 := by
  have hφc : ∀ m, Continuous (φ m) := fun m => by
    obtain ⟨L', p', h'⟩ := hφ m
    exact h'.continuous
  set Γs := limGram σ φ (limStage mat σ φ K)
  have hgram := gram_cvp mat σ φ hφ K (Lmat_cvp mat σ φ hφ hND K le_rfl)
  have hpiv : ∀ u < a, mat u = mat a → cholRec mat Γs u u ≠ 0 := by
    intro u hu hm
    have h := hND a u hu haK hm
    rwa [cholRec_congr mat u (Γ' := Γs) (fun c d hc hd =>
      (limGram_stage mat σ φ hφc haK.le (hc.trans hu.le) (hd.trans hu.le)).symm)] at h
  have hrow := cholRec_cvp mat (μ := fun n => Limits.weightLaw n K)
    (fun n E => empGram σ φ (resG mat σ φ n K E)) Γs hgram a hpiv
  have hX : CvP (fun n => Limits.weightLaw n K)
      (fun n E => empGram σ φ (resG mat σ φ n K E) a a - ∑ t : Fin a, if mat (t : ℕ) = mat a
        then cholRec mat (empGram σ φ (resG mat σ φ n K E)) a t ^ 2 else 0)
      (Γs a a - ∑ t : Fin a, if mat (t : ℕ) = mat a then cholRec mat Γs a t ^ 2 else 0) := by
    refine (hgram a a).sub (CvP.finset_sum (X := fun (t : Fin a) n E => if mat (t : ℕ) = mat a
        then cholRec mat (empGram σ φ (resG mat σ φ n K E)) a t ^ 2 else 0)
      (a := fun (t : Fin a) => if mat (t : ℕ) = mat a then cholRec mat Γs a t ^ 2 else 0) _ fun t _ => ?_)
    by_cases ht : mat (t : ℕ) = mat a
    · simp only [ht, ite_true]
      exact (hrow t).comp (fun x => x ^ 2) (continuous_pow 2).continuousAt
    · simp only [ht, ite_false]
      exact CvP.const 0
  refine nonneg_of_cvp hX fun n E => ?_
  have h := gs_radicand mat (xin σ φ (resG mat σ φ n K E)) a
  rw [← empGram_eq_ip] at h
  have : empGram σ φ (resG mat σ φ n K E) a a = ip (xin σ φ (resG mat σ φ n K E) a)
      (xin σ φ (resG mat σ φ n K E) a) := rfl
  rw [this, ← h]
  exact ip_self_nonneg _

/-! ### The limit kernel -/

/-- **The limit is Yang's kernel.** Under the hypotheses of the master theorem, the limit Z = limStage k · ξ
    (ξ ~ N(0, I_k)) has second moments E Z_a Z_b = [mat a = mat b] E x̃^a(Z) x̃^b(Z): G-vars of different
    matrices are uncorrelated, and those of one matrix have the inputs' limit Gram matrix as covariance. -/
theorem limit_kernel (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p)
    (k : ℕ) (hND : NonDegenerate mat σ φ k) (a b : Fin k) :
    ∫ ξ, mv (limStage mat σ φ k) ξ a * mv (limStage mat σ φ k) ξ b ∂(stdPi k)
      = if mat a = mat b then limGram σ φ (limStage mat σ φ k) a b else 0 := by
  have hφc : ∀ m, Continuous (φ m) := fun m => by
    obtain ⟨L', p', h'⟩ := hφ m
    exact h'.continuous
  set Γs := limGram σ φ (limStage mat σ φ k)
  rw [integral_mv_mul]
  simp_rw [limStage_eq_cholRec mat σ φ hφc k]
  -- pivots of the stage-k Gram matrix
  have hpiv : ∀ c d : ℕ, d < c → c < k → mat d = mat c → cholRec mat Γs d d ≠ 0 := by
    intro c d hdc hck hm
    have h := hND c d hdc hck hm
    rwa [cholRec_congr mat d (Γ' := Γs) (fun x y hx hy =>
      (limGram_stage mat σ φ hφc hck.le (hx.trans hdc.le) (hy.trans hdc.le)).symm)] at h
  by_cases hm : mat (a : ℕ) = mat b
  · rw [if_pos hm]
    rcases lt_trichotomy (b : ℕ) a with h | h | h
    · exact cholRec_inner_offdiag mat Γs h a.isLt hm.symm (hpiv a b h a.isLt hm.symm)
    · have hab : a = b := Fin.ext h.symm
      subst hab
      exact cholRec_inner_diag mat Γs a.isLt (limGram_radicand_nonneg mat σ φ hφ hND a.isLt)
    · have hsym : Γs a b = Γs b a := by simp only [Γs, limGram, mul_comm]
      rw [hsym, ← cholRec_inner_offdiag mat Γs h b.isLt hm (hpiv b a h b.isLt hm)]
      exact sum_congr rfl fun t _ => mul_comm _ _
  · rw [if_neg hm]
    exact cholRec_inner_ne mat Γs hm

lemma pseudoLipschitz_coord {k : ℕ} (a : Fin k) : PseudoLipschitz (fun u : Fin k → ℝ => u a) 1 0 := by
  intro u u'
  simp only [pow_zero, one_mul]
  have := norm_le_pi_norm (u - u') a
  rwa [Pi.sub_apply, Real.norm_eq_abs] at this

/-- **Second moments of the G-vars.** (1/n) Σ_i g^a_i g^b_i → [mat a = mat b] E x̃^a(Z) x̃^b(Z) in probability:
    the master theorem with the test function u_a u_b, and `limit_kernel`. -/
theorem netsor_reuse_second_moments (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p)
    (k : ℕ) (hND : NonDegenerate mat σ φ k) (a b : Fin k) {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, gvarsR mat σ φ n k Ws i a * gvarsR mat σ φ n k Ws i b) / n
        - (if mat a = mat b then limGram σ φ (limStage mat σ φ k) a b else 0)|}) atTop (𝓝 0) := by
  have h := netsor_master_reuse mat σ φ hφ k hND (fun u => u a * u b) _ _
    (PseudoLipschitz.mul' (pseudoLipschitz_coord a) (pseudoLipschitz_coord b)) ε hε
  simpa only [limit_kernel mat σ φ hφ k hND a b] using h

end TensorEngine.Programs
