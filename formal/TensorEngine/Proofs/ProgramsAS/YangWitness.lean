/- A program outside `DegMomentFree` and `NonDegenerateG` satisfying Yang's rank stability (`ywPhi`): one matrix used
   forward on 1, 1, (1 + m²) 1, 1 with m = (1/n) Σ (g⁰)². Use 2 reads a random moment, has a zero limit pivot and is
   used again; every input is a multiple ≥ 1 of the ones vector at every width and in the limit, so both of Yang's
   forms hold exactly under every coupling, and `netsor_asrankstab_bridge` gives the rank hypotheses. -/
import TensorEngine.Proofs.ProgramsAS.Yang

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.ProgramsAS

open Programs (Idx cls cholRec matsLaw stdPi)
open Programs.GenX

/-- An n × T matrix of constant nonzero columns has the rank of a T × T matrix d dᵀ, d without zeros. -/
lemma rank_const_cols {T : Type*} [Fintype T] [DecidableEq T] {n : ℕ} (hn : 1 ≤ n) (x : T → Fin n → ℝ)
    (hx : ∀ t j j', x t j = x t j') (hx0 : ∀ t j, x t j ≠ 0) (Γ : T → T → ℝ) (d : T → ℝ) (hd : ∀ t, d t ≠ 0)
    (hΓ : ∀ a b, Γ a b = d a * d b) :
    (Matrix.of fun (j : Fin n) (t : T) => x t j).rank = (Matrix.of fun a b : T => Γ a b).rank := by
  set j0 : Fin n := ⟨0, hn⟩
  set H := Matrix.of fun (j : Fin n) (t : T) => x t j
  set D : Matrix T T ℝ := Matrix.diagonal fun t => Real.sqrt n * x t j0 / d t
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 (by exact_mod_cast hn)
  have hD : IsUnit D.det := by
    rw [Matrix.det_diagonal]
    exact (Finset.prod_ne_zero_iff.2 fun t _ => div_ne_zero (mul_ne_zero hs.ne' (hx0 t j0)) (hd t)).isUnit
  have e : H.transpose * H = D * (Matrix.of fun a b : T => Γ a b) * D := by
    ext a b
    rw [Matrix.mul_diagonal, Matrix.diagonal_mul, Matrix.mul_apply]
    simp only [H, Matrix.transpose_apply, Matrix.of_apply, hx a _ j0, hx b _ j0, hΓ, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hd a, hd b]
    rw [Real.sq_sqrt (Nat.cast_nonneg _)]
    ring
  rw [← Matrix.rank_transpose_mul_self, e, Matrix.rank_mul_eq_left_of_isUnit_det _ _ hD,
    Matrix.rank_mul_eq_right_of_isUnit_det _ _ hD]

lemma one_le_ywCoef (k : ℕ) (m : Fin k → ℝ) : 1 ≤ ywCoef k m := by
  unfold ywCoef
  split_ifs
  · exact le_add_of_nonneg_right (mul_self_nonneg _)
  · exact le_rfl

/-- The executed inputs are constant vectors. -/
lemma xin_yw_eq {n k : ℕ} (G : Fin n → Fin k → ℝ) (a : ℕ) (j j' : Fin n) :
    xin (xM ywSig ywPhi ywPsi) G a j = xin (xM ywSig ywPhi ywPsi) G a j' := by
  unfold xin
  split_ifs <;> rfl

lemma one_le_xin_yw {n k : ℕ} (G : Fin n → Fin k → ℝ) {a : ℕ} (ha : a ≤ k) (j : Fin n) :
    1 ≤ xin (xM ywSig ywPhi ywPsi) G a j := by
  simp only [xin, dif_pos ha, xM, ywSig, ywPhi, one_mul]
  exact one_le_ywCoef _ _

/-- The limit Gram matrix is d dᵀ with d_a = ywCoef a (m*). -/
lemma gramG_yw {u : ℕ} (θ : ParG u) {a b : ℕ} (ha : a ≤ u) (hb : b ≤ u) :
    gramG ywMat ywTr ywSig ywPhi u θ a b
      = ywCoef a (fun c => pg θ 4 c c) * ywCoef b (fun c => pg θ 4 c c) := by
  have : IsProbabilityMeasure (stdPi u) := by unfold stdPi; infer_instance
  simp [gramG, inpM, dif_pos ha, dif_pos hb, ywSig, ywPhi]

/-- The empirical Gram matrix factors through the (constant) input values. -/
lemma empGram_yw {n k : ℕ} (hn : 1 ≤ n) (G : Fin n → Fin k → ℝ) {a b : ℕ} (ha : a ≤ k) (hb : b ≤ k) :
    empGram (xM ywSig ywPhi ywPsi) G a b
        = Real.sqrt (empGram (xM ywSig ywPhi ywPsi) G a a) * Real.sqrt (empGram (xM ywSig ywPhi ywPsi) G b b) ∧
      1 ≤ empGram (xM ywSig ywPhi ywPsi) G a a := by
  have hn' : (n : ℝ) ≠ 0 := by positivity
  have key : ∀ a' b', empGram (xM ywSig ywPhi ywPsi) G a' b'
      = xin (xM ywSig ywPhi ywPsi) G a' ⟨0, hn⟩ * xin (xM ywSig ywPhi ywPsi) G b' ⟨0, hn⟩ := fun a' b' => by
    simp only [empGram, Programs.ip, xin_yw_eq G a' _ ⟨0, hn⟩, xin_yw_eq G b' _ ⟨0, hn⟩, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  have pa := one_le_xin_yw G ha ⟨0, hn⟩
  have pb := one_le_xin_yw G hb ⟨0, hn⟩
  rw [key, key, key, Real.sqrt_mul_self (by linarith), Real.sqrt_mul_self (by linarith)]
  exact ⟨rfl, by nlinarith⟩

/-- **TP3's form holds** under every coupling, every horizon. -/
theorem yangRankStable_yw {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Idx 1 n → ℝ) (K : ℕ) :
    YangRankStable ywMat ywTr ywSig ywPhi ywPsi P W K := by
  intro u _ T hT
  refine ae_of_all P fun ω => (eventually_ge_atTop 1).mono fun n hn => ?_
  refine rank_const_cols hn
    (fun (t : T) j => xin (xM ywSig ywPhi ywPsi) (gvarsT ywMat ywTr (xM ywSig ywPhi ywPsi) n u (W n ω)) t j)
    (fun t => xin_yw_eq _ t) (fun t j => ?_)
    (fun (a b : T) => gramG ywMat ywTr ywSig ywPhi u (thetaStarG ywMat ywTr ywSig ywPhi ywPsi K u) a b)
    (fun (t : T) => ywCoef t (fun c => pg (thetaStarG ywMat ywTr ywSig ywPhi ywPsi K u) 4 c c))
    (fun t => ?_) (fun a b => ?_)
  · exact (zero_lt_one.trans_le (one_le_xin_yw _ (hT t t.2).1 j)).ne'
  · exact (zero_lt_one.trans_le (one_le_ywCoef t
      fun c => pg (thetaStarG ywMat ywTr ywSig ywPhi ywPsi K u) 4 c c)).ne'
  · exact gramG_yw (thetaStarG ywMat ywTr ywSig ywPhi ywPsi K u) (hT a a.2).1 (hT b b.2).1

/-- **TP1/TP2's conditional form holds** under every coupling, every horizon: a limit C of the empirical Gram
    matrices is again √C_aa √C_bb with C_aa ≥ 1. -/
theorem yangRankStableCond_yw {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Idx 1 n → ℝ)
    (K : ℕ) : YangRankStableCond ywMat ywTr ywSig ywPhi ywPsi P W K := by
  intro u _ T hT C hC
  filter_upwards [hC] with ω hω
  have hfac : ∀ a ∈ T, ∀ b ∈ T, C a b = Real.sqrt (C a a) * Real.sqrt (C b b) := by
    intro a ha b hb
    have hlim := ((Real.continuous_sqrt.tendsto _).comp (hω a ha a ha)).mul
      ((Real.continuous_sqrt.tendsto _).comp (hω b hb b hb))
    refine tendsto_nhds_unique (hω a ha b hb) (hlim.congr' ?_)
    filter_upwards [eventually_ge_atTop 1] with n hn
    exact (empGram_yw hn _ (hT a ha).1 (hT b hb).1).1.symm
  have hpos : ∀ a ∈ T, 1 ≤ C a a := by
    intro a ha
    refine ge_of_tendsto (hω a ha a ha) ?_
    filter_upwards [eventually_ge_atTop 1] with n hn
    exact (empGram_yw hn _ (hT a ha).1 (hT a ha).1).2
  filter_upwards [eventually_ge_atTop 1] with n hn
  refine rank_const_cols hn
    (fun (t : T) j => xin (xM ywSig ywPhi ywPsi) (gvarsT ywMat ywTr (xM ywSig ywPhi ywPsi) n u (W n ω)) t j)
    (fun t => xin_yw_eq _ t) (fun t j => ?_) (fun (a b : T) => C a b) (fun (t : T) => Real.sqrt (C t t))
    (fun t => ?_) (fun a b => hfac a a.2 b b.2)
  · exact (zero_lt_one.trans_le (one_le_xin_yw _ (hT t t.2).1 j)).ne'
  · exact (Real.sqrt_pos.2 (zero_lt_one.trans_le (hpos t t.2))).ne'

lemma cls_yw (s : ℕ) : cls ywMat ywTr s = 0 := Fin.ext (by simp [cls, ywMat, ywTr])

/-- **Use 2 has a zero limit pivot** (its limit input is (1 + m*²) times that of use 0). -/
lemma pivot_yw (θ : ParG 2) : cholRec (cls ywMat ywTr) (gramG ywMat ywTr ywSig ywPhi 2 θ) 2 2 = 0 := by
  set Γ := gramG ywMat ywTr ywSig ywPhi 2 θ with hΓ
  set δ := ywCoef 2 (fun c => pg θ 4 c c)
  have g : ∀ a b, a ≤ 2 → b ≤ 2 → Γ a b = (if a = 2 then δ else 1) * (if b = 2 then δ else 1) := by
    intro a b ha hb
    rw [hΓ, gramG_yw θ ha hb]
    interval_cases a <;> interval_cases b <;> simp [δ, ywCoef]
  have h00 : cholRec (cls ywMat ywTr) Γ 0 0 = 1 := by
    rw [Programs.cholRec_diag, g 0 0 (by norm_num) (by norm_num)]
    simp
  have h10 : cholRec (cls ywMat ywTr) Γ 1 0 = 1 := by
    rw [Programs.cholRec_lt_same _ _ (by norm_num) (by rw [cls_yw, cls_yw]), g 1 0 (by norm_num) (by norm_num),
      h00]
    simp
  have h11 : cholRec (cls ywMat ywTr) Γ 1 1 = 0 := by
    rw [Programs.cholRec_diag, g 1 1 (by norm_num) (by norm_num)]
    simp [cls_yw, h10]
  have h20 : cholRec (cls ywMat ywTr) Γ 2 0 = δ := by
    rw [Programs.cholRec_lt_same _ _ (by norm_num) (by rw [cls_yw, cls_yw]), g 2 0 (by norm_num) (by norm_num),
      h00]
    simp
  have h21 : cholRec (cls ywMat ywTr) Γ 2 1 = 0 := by
    rw [Programs.cholRec_lt_same _ _ (by norm_num) (by rw [cls_yw, cls_yw]), h11, div_zero]
  rw [Programs.cholRec_diag, g 2 2 le_rfl le_rfl]
  simp [Fin.sum_univ_two, cls_yw, h20, h21]
  rw [show δ * δ - δ ^ 2 = 0 by ring, Real.sqrt_zero]

/-- **Outside `DegMomentFree` and `NonDegenerateG`**: use 2 has a zero limit pivot, reads a moment, is used again. -/
theorem not_degMomentFree_yw : ¬ DegMomentFree ywMat ywTr ywSig ywPhi ywPsi 4 ∧
    ¬ NonDegenerateG ywMat ywTr ywSig ywPhi ywPsi 4 := by
  refine ⟨fun h => ?_, fun h => h 2 3 (by norm_num) (by norm_num) rfl (pivot_yw _)⟩
  have := (h 2 (by norm_num) (pivot_yw _)).1 0 1 0
  norm_num [ywPhi, ywCoef] at this

lemma jointPL_ywPhi : JointPL ywPhi := fun a => by
  refine Plx.pl ?_
  by_cases h : a = 2
  · subst h
    simp only [ywPhi, ywCoef, ↓reduceDIte]
    exact (plx_const 1).add ((plx_coord _).mul (plx_coord _))
  · simp only [ywPhi, ywCoef, dif_neg h]
    exact plx_const 1

lemma jointPL_ywPsi : JointPL ywPsi := fun a => by
  refine Plx.pl ?_
  by_cases h : a = 1
  · subst h
    simp only [ywPsi, ↓reduceDIte]
    exact (plx_coord _).mul (plx_coord _)
  · simp only [ywPsi, dif_neg h]
    exact plx_const 0

/-- **The bridge's conclusion for the witness**: `RankStableG` and `RankStableI SummableRate`. -/
theorem rankStable_yw : RankStableG ywMat ywTr ywSig ywPhi ywPsi 4 ∧
    Rate.RankStableI Rate.SummableRate ywMat ywTr ywSig ywPhi ywPsi 4 :=
  ⟨rankStableG_of_yang jointPL_ywPhi jointPL_ywPsi (Measure.infinitePi fun n => matsLaw 1 n) (fun n ω => ω n)
      (fun n => measurable_pi_apply n) (fun n => Measure.infinitePi_map_eval _ n) (yangRankStable_yw _ _ 4),
    rankStableI_summable_of_yang jointPL_ywPhi jointPL_ywPsi (yangRankStable_yw _ _ 4)⟩

end TensorEngine.ProgramsAS
