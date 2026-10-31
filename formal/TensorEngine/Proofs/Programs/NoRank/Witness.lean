/- A rank-unstable program without transposes: the master theorem still holds at every degree.

   One matrix W, no transposes, σ = 1, K = 4: x̃^0 = x̃^1 = x̃^3 = 1, x̃^2 = 1 + m_1 g^0 with the moment
   m_1 = (1/n) Σ_i g^0_i. The limit moment is E Z^0 = 0, so the limit inputs of uses 0, 1, 2 are all 1 and the limit
   pivot of use 2 is zero; but the executed input is 1 + m_1 g^0 with m_1 ≠ 0 almost surely, which is not constant
   (g^0 is not), so the empirical pivot |m_1| · std(g^0) is nonzero almost surely: `RankStableG` fails (use 2 is
   read again by use 3). The program has no transposes, so `master_rankStableOpp` (via `rankStableOpp_of_noTr`) gives every degree and every moment. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.General.X.MlpStep
import TensorEngine.Proofs.Programs.General.X.MlpNet
import TensorEngine.Proofs.Programs.NoRank.Opp
import TensorEngine.Proofs.Programs.NonSmooth.NoAtom

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.GenX.NoRankWitness

/-- The matrix of every instruction. -/
def wMat : ℕ → Fin 1 := fun _ => 0

/-- No transposed uses. -/
def wTr : ℕ → Bool := fun _ => false

/-- No scalings. -/
def wSig : ℕ → ℝ := fun _ => 1

/-- The inputs: x̃^2 = 1 + m_1 g^0, constant 1 otherwise. -/
def wPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u => if k = 2 then 1 + eg m 1 * eg u 0 else 1

/-- The moments: m_1 = (1/n) Σ_i g^0_i, 0 otherwise. -/
def wPsi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k _ u => if k = 1 then eg u 0 else 0

lemma jointPL_wPhi : JointPL wPhi := by
  intro a
  apply Plx.pl
  by_cases h : a = 2
  · subst h
    simp only [wPhi, ↓reduceIte]
    exact (plx_const 1).add ((plx_eg_left 1).mul (plx_eg_right 0))
  · simp [wPhi, h]
    exact plx_const 1

lemma jointPL_wPsi : JointPL wPsi := by
  intro a
  apply Plx.pl
  by_cases h : a = 1
  · subst h
    simp only [wPsi, ↓reduceIte]
    exact plx_eg_right 0
  · simp [wPsi, h]
    exact plx_const 0

/-- The limit moment m*_1 = E Z^0 vanishes: Z^0 is a multiple of ξ_0. -/
lemma momStar_one (K : ℕ) : pg (thetaStarG wMat wTr wSig wPhi wPsi K 2) 4 1 1 = 0 := by
  rw [momStar_eq wMat wTr wSig wPhi wPsi (by norm_num : 1 < 2)]
  have hz : ∀ ξ : Fin 1 → ℝ, zG wMat wTr wSig wPhi 1 (thetaStarG wMat wTr wSig wPhi wPsi K 1) ξ ⟨0, one_pos⟩
      = pg (thetaStarG wMat wTr wSig wPhi wPsi K 1) 0 0 0 * ξ ⟨0, one_pos⟩ := fun ξ =>
    zG_first_use wMat wTr wSig wPhi (k := 0) (fun s hs => absurd hs (Nat.not_lt_zero s)) 1 le_rfl _ ξ
  simp only [wPsi, ↓reduceIte, eg, dite_true, one_pos, hz, stdPi]
  rw [integral_const_mul, integral_eval (μ := fun _ : Fin 1 => gaussianReal 0 1) (i := ⟨0, one_pos⟩),
    integral_id_gaussianReal, mul_zero]

lemma cls_wMat (s t : ℕ) : cls wMat wTr s = cls wMat wTr t := by
  rw [cls_eq_iff]
  simp [wMat, wTr]

/-- Gram-Schmidt in a single class when inputs 0 and 1 are both the constant 1: the pivot of input 2 is the
    root of its variance (use 1 is dependent on use 0, so its pivot is 0 and is divided by safely). -/
lemma chol_two {N : ℕ} (c : ℕ → Fin N) (hc : ∀ s t, c s = c t) (Γ : ℕ → ℕ → ℝ) (h00 : Γ 0 0 = 1)
    (h10 : Γ 1 0 = 1) (h11 : Γ 1 1 = 1) : cholRec c Γ 2 2 = Real.sqrt (Γ 2 2 - Γ 2 0 ^ 2) := by
  have l00 : cholRec c Γ 0 0 = 1 := by
    rw [cholRec_diag]
    simp [h00]
  have l10 : cholRec c Γ 1 0 = 1 := by
    rw [cholRec_lt_same c Γ zero_lt_one (hc _ _)]
    simp [h10, l00]
  have l11 : cholRec c Γ 1 1 = 0 := by
    rw [cholRec_diag]
    simp [hc 0 1, l10, h11]
  have l20 : cholRec c Γ 2 0 = Γ 2 0 := by
    rw [cholRec_lt_same c Γ (by norm_num) (hc _ _)]
    simp [l00]
  have l21 : cholRec c Γ 2 1 = 0 := by
    rw [cholRec_lt_same c Γ (by norm_num) (hc _ _)]
    simp [l11]
  rw [cholRec_diag]
  simp [Fin.sum_univ_two, hc 0 2, hc 1 2, l20, l21]

/-- **The limit pivot of use 2 is zero**: every limit input of uses 0, 1, 2 is 1. -/
lemma limit_pivot :
    cholRec (cls wMat wTr) (gramG wMat wTr wSig wPhi 2 (thetaStarG wMat wTr wSig wPhi wPsi 4 2)) 2 2 = 0 := by
  have hin : ∀ a ≤ 2, ∀ ξ, inpM wSig wPhi (thetaStarG wMat wTr wSig wPhi wPsi 4 2) 2 a
      (zG wMat wTr wSig wPhi 2 (thetaStarG wMat wTr wSig wPhi wPsi 4 2) ξ) = 1 := by
    intro a ha ξ
    simp only [inpM, ha, ↓reduceDIte, wSig, wPhi, one_mul]
    split_ifs with h
    · subst h
      simp [eg, momStar_one]
    · rfl
  have hΓ : ∀ a ≤ 2, ∀ b ≤ 2, gramG wMat wTr wSig wPhi 2 (thetaStarG wMat wTr wSig wPhi wPsi 4 2) a b = 1 := by
    intro a ha b hb
    simp [gramG, hin a ha, hin b hb, stdPi]
  rw [chol_two _ cls_wMat _ (hΓ 0 (by norm_num) 0 (by norm_num)) (hΓ 1 (by norm_num) 0 (by norm_num))
    (hΓ 1 (by norm_num) 1 (by norm_num)), hΓ 2 le_rfl 2 le_rfl, hΓ 2 le_rfl 0 (by norm_num)]
  simp

/-! ### Null sets of the Gaussian product law -/

/-- Updating one entry inside an injectively indexed linear form. -/
lemma sum_update_inj {ι κ : Type*} [Fintype κ] [DecidableEq ι] (g : κ → ι) (hg : Function.Injective g)
    (ξ : ι → ℝ) (k0 : κ) (v : ℝ) (c : κ → ℝ) :
    ∑ k, Function.update ξ (g k0) v (g k) * c k = ∑ k, ξ (g k) * c k + (v - ξ (g k0)) * c k0 := by
  classical
  have e : ∀ k, Function.update ξ (g k0) v (g k) * c k
      = ξ (g k) * c k + if k = k0 then (v - ξ (g k0)) * c k0 else 0 := by
    intro k
    by_cases hk : k = k0
    · subst hk
      simp only [Function.update_self, ite_true]
      ring
    · simp [Function.update_of_ne (fun h => hk (hg h)), hk]
  simp only [e, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true]

/-- **A nontrivial linear form of a product Gaussian vanishes with probability 0.** -/
lemma pi_null_of_lin {ι κ : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] (g : κ → ι) (hg : Function.Injective g)
    (c : κ → ℝ) (k0 : κ) (hk0 : c k0 ≠ 0) :
    Measure.pi (fun _ : ι => gaussianReal 0 1) {ξ | ∑ k, ξ (g k) * c k = 0} = 0 := by
  set e := Fintype.equivFin ι
  have hmp := measurePreserving_piCongrLeft (fun _ : ι => gaussianReal 0 1) e.symm
  have hS : MeasurableSet {ξ : ι → ℝ | ∑ k, ξ (g k) * c k = 0} :=
    measurableSet_eq_fun (Finset.measurable_sum _ fun k _ => (measurable_pi_apply _).mul_const _) measurable_const
  rw [← hmp.measure_preimage hS.nullMeasurableSet]
  have hΦ : ∀ ξ : Fin (Fintype.card ι) → ℝ, MeasurableEquiv.piCongrLeft (fun _ : ι => ℝ) e.symm ξ = fun i => ξ (e i) := by
    intro ξ
    funext i
    rw [MeasurableEquiv.coe_piCongrLeft]
    simp [Equiv.piCongrLeft_apply_eq_cast]
  have hset : MeasurableEquiv.piCongrLeft (fun _ : ι => ℝ) e.symm ⁻¹' {ξ : ι → ℝ | ∑ k, ξ (g k) * c k = 0}
      = {ξ | ∑ k, ξ (e (g k)) * c k = 0} := by
    ext ξ
    simp [hΦ]
  rw [hset]
  refine NonSmooth.stdPi_zero_null_of_affine (e (g k0)) (κ := fun ξ => ∑ k, ξ (e (g k)) * c k)
    (Finset.measurable_sum _ fun k _ => (measurable_pi_apply _).mul_const _) fun ξ =>
    ⟨c k0, ∑ k, ξ (e (g k)) * c k - ξ (e (g k0)) * c k0, hk0, fun x => ?_⟩
  have h := sum_update_inj (fun k => e (g k)) (e.injective.comp hg) ξ k0 x c
  rw [h]
  ring

/-! ### The executed program -/

section Exec

variable {n : ℕ} (Ws : Idx 1 n → ℝ)

local notation "G2" => gvarsT wMat wTr (xM wSig wPhi wPsi) n 2 Ws

lemma xin_zero (j : Fin n) : xin (xM wSig wPhi wPsi) (gvarsT wMat wTr (xM wSig wPhi wPsi) n 0 Ws) 0 j = 1 := by
  rw [xin_xM_gvarsT wMat wTr Ws wSig wPhi wPsi (show 0 ≤ 2 by norm_num) j]
  simp [wSig, wPhi]

/-- g^0_i = (1/√n) Σ_j W_ij. -/
lemma col_zero (i : Fin n) : G2 i ⟨0, two_pos⟩ = (∑ j, Ws (0, i, j)) * (1 / √n) := by
  rw [gvarsT_col wMat wTr (xM wSig wPhi wPsi) Ws (show 0 < 2 by norm_num) i]
  simp [wTr, wMat, blk, xin_zero]

lemma mom_one : momF wPsi G2 1 = (∑ i, G2 i ⟨0, two_pos⟩) / n := by
  rw [momF_eq]
  simp [wPsi, eg]

lemma xin_lt {a : ℕ} (ha : a < 2) (j : Fin n) : xin (xM wSig wPhi wPsi) G2 a j = 1 := by
  rw [xin_xM wSig wPhi wPsi G2 ha.le j]
  simp [wSig, wPhi, ha.ne]

lemma xin_two (j : Fin n) : xin (xM wSig wPhi wPsi) G2 2 j = 1 + momF wPsi G2 1 * G2 j ⟨0, two_pos⟩ := by
  rw [xin_xM wSig wPhi wPsi G2 le_rfl j]
  simp [wSig, wPhi, eg]

/-- **The empirical pivot of use 2 is the standard deviation of its input 1 + m_1 g^0.** -/
lemma empPivot_eq (hn : 0 < n) : empPivot wMat wTr wSig wPhi wPsi n 2 Ws
    = √((∑ j, (1 + momF wPsi G2 1 * G2 j ⟨0, two_pos⟩) ^ 2) / n
      - ((∑ j, (1 + momF wPsi G2 1 * G2 j ⟨0, two_pos⟩)) / n) ^ 2) := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn.ne'
  have h1 : ∀ a b : ℕ, a < 2 → b < 2 → empGram (xM wSig wPhi wPsi) G2 a b = 1 := by
    intro a b ha hb
    simp [empGram, ip, xin_lt Ws ha, xin_lt Ws hb, hn']
  unfold empPivot
  rw [chol_two _ cls_wMat _ (h1 0 0 (by norm_num) (by norm_num)) (h1 1 0 (by norm_num) (by norm_num))
    (h1 1 1 (by norm_num) (by norm_num))]
  simp [empGram, ip, xin_two Ws, xin_lt Ws, sq]

end Exec

/-- A vector of zero empirical variance is constant. -/
lemma const_of_var_le {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) (i j : Fin n)
    (h : (∑ k, x k ^ 2) / n - ((∑ k, x k) / n) ^ 2 ≤ 0) : x i = x j := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn.ne'
  set μ := (∑ k, x k) / n
  have hμ : ∑ k, x k = n * μ := by
    rw [show μ = (∑ k, x k) / n from rfl]
    field_simp
  have hs : ∑ k, (x k - μ) ^ 2 = n * ((∑ k, x k ^ 2) / n - μ ^ 2) := by
    simp only [sub_sq, Finset.sum_add_distrib, Finset.sum_sub_distrib]
    have : ∑ k, 2 * x k * μ = 2 * μ * ∑ k, x k := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun k _ => by ring
    rw [this, hμ]
    simp
    field_simp
    ring
  have h0 : ∑ k, (x k - μ) ^ 2 = 0 :=
    le_antisymm (hs ▸ mul_nonpos_of_nonneg_of_nonpos (Nat.cast_nonneg n) h) (Finset.sum_nonneg fun k _ => sq_nonneg _)
  have hz := (Finset.sum_eq_zero_iff_of_nonneg fun k _ => sq_nonneg (x k - μ)).1 h0
  have hi := hz i (Finset.mem_univ i)
  have hj := hz j (Finset.mem_univ j)
  simp only [sq_eq_zero_iff, sub_eq_zero] at hi hj
  rw [hi, hj]

/-- **The empirical pivot of use 2 is nonzero almost surely** (n ≥ 2): it vanishes only if Σ_ij W_ij = 0 (m_1 = 0)
    or g^0 is constant, and both are zero sets of nontrivial linear forms of the Gaussian entries. -/
lemma empPivot_null {n : ℕ} (hn : 2 ≤ n) :
    matsLaw 1 n {Ws | empPivot wMat wTr wSig wPhi wPsi n 2 Ws = 0} = 0 := by
  have hn0 : 0 < n := by omega
  have hs : (1 / √(n : ℝ)) ≠ 0 := by positivity
  set i0 : Fin n := ⟨0, hn0⟩
  set i1 : Fin n := ⟨1, hn⟩
  have h01 : i0 ≠ i1 := by simp [i0, i1, Fin.ext_iff]
  have hA : matsLaw 1 n {Ws | ∑ k : Fin n × Fin n, Ws (0, k.1, k.2) * 1 = 0} = 0 :=
    pi_null_of_lin (fun k : Fin n × Fin n => ((0 : Fin 1), k.1, k.2)) (fun a b h => by simpa [Prod.ext_iff] using h)
      (fun _ => 1) (i0, i0) one_ne_zero
  have hB : matsLaw 1 n {Ws | ∑ k : Fin 2 × Fin n, Ws (0, ![i0, i1] k.1, k.2) * ![(1 : ℝ), -1] k.1 = 0} = 0 :=
    pi_null_of_lin (fun k : Fin 2 × Fin n => ((0 : Fin 1), ![i0, i1] k.1, k.2))
      (fun ⟨a1, a2⟩ ⟨b1, b2⟩ h => by
        simp only [Prod.mk.injEq, true_and] at h
        refine Prod.ext ?_ h.2
        fin_cases a1 <;> fin_cases b1 <;> simp_all [h01.symm])
      (fun k => ![(1 : ℝ), -1] k.1) (0, i0) (by simp)
  refine measure_mono_null (fun Ws hWs => ?_) (measure_union_null hA hB)
  replace hWs : empPivot wMat wTr wSig wPhi wPsi n 2 Ws = 0 := hWs
  rw [empPivot_eq Ws hn0, Real.sqrt_eq_zero'] at hWs
  have hx := const_of_var_le hn0 (fun j => 1 + momF wPsi (gvarsT wMat wTr (xM wSig wPhi wPsi) n 2 Ws) 1 *
    gvarsT wMat wTr (xM wSig wPhi wPsi) n 2 Ws j ⟨0, two_pos⟩) i0 i1 hWs
  simp only [add_right_inj, mul_eq_mul_left_iff] at hx
  rcases hx with h | h
  · refine Or.inr ?_
    rw [col_zero Ws i0, col_zero Ws i1] at h
    have h' := mul_right_cancel₀ hs h
    show ∑ k : Fin 2 × Fin n, Ws (0, ![i0, i1] k.1, k.2) * ![(1 : ℝ), -1] k.1 = 0
    simp [Fintype.sum_prod_type, Fin.sum_univ_two, mul_neg, Finset.sum_neg_distrib, h']
  · refine Or.inl ?_
    rw [mom_one Ws, div_eq_zero_iff] at h
    show ∑ k : Fin n × Fin n, Ws (0, k.1, k.2) * 1 = 0
    simp only [col_zero Ws, ← Finset.sum_mul, mul_eq_zero, hs, or_false, Nat.cast_eq_zero, hn0.ne', or_false] at h
    simpa [Fintype.sum_prod_type] using h

/-- **`RankStableG` fails**: the limit pivot of use 2 is zero (`limit_pivot`) and it is read again by use 3, but the
    empirical pivot is nonzero with probability 1 at every n ≥ 2. -/
theorem not_rankStableG : ¬ RankStableG wMat wTr wSig wPhi wPsi 4 := by
  intro h
  have ht := h 2 3 (by norm_num) (by norm_num) rfl limit_pivot
  have h1 : ∀ n : ℕ, 2 ≤ n → matsLaw 1 n {Ws | empPivot wMat wTr wSig wPhi wPsi n 2 Ws ≠ 0} = 1 := by
    intro n hn
    have h0 := empPivot_null hn
    rw [show {Ws | empPivot wMat wTr wSig wPhi wPsi n 2 Ws ≠ 0}
      = {Ws | empPivot wMat wTr wSig wPhi wPsi n 2 Ws = 0}ᶜ from rfl,
      prob_compl_eq_one_sub₀ (NullMeasurableSet.of_null h0), h0, tsub_zero]
  have h2 : Tendsto (fun n : ℕ => matsLaw 1 n {Ws | empPivot wMat wTr wSig wPhi wPsi n 2 Ws ≠ 0}) atTop (𝓝 1) :=
    tendsto_const_nhds.congr' ((eventually_ge_atTop 2).mono fun n hn => (h1 n hn).symm)
  exact one_ne_zero (tendsto_nhds_unique h2 ht)

/-- **A rank-unstable program without transposes obeys the master theorem at every degree and every moment.** -/
theorem rank_unstable_witness :
    JointPL wPhi ∧ JointPL wPsi ∧ ¬ RankStableG wMat wTr wSig wPhi wPsi 4 ∧
    ((∀ p : ℕ, StableDeg.ConvDeg p (fun n Ws => gvarsT wMat wTr (xM wSig wPhi wPsi) n 4 Ws)
        (zG wMat wTr wSig wPhi 4 (thetaStarG wMat wTr wSig wPhi wPsi 4 4))) ∧
      ∀ b ≤ 4, CvP (fun n => matsLaw 1 n) (fun n Ws => momF wPsi (gvarsT wMat wTr (xM wSig wPhi wPsi) n 4 Ws) b)
        (momStar wMat wTr wSig wPhi wPsi 4 b)) :=
  ⟨jointPL_wPhi, jointPL_wPsi, not_rankStableG,
    NoRank.master_rankStableOpp wMat wTr wSig wPhi wPsi jointPL_wPhi jointPL_wPsi 4
      (NoRank.rankStableOpp_of_noTr wMat wTr wSig wPhi wPsi fun _ _ => rfl)⟩

end TensorEngine.Programs.GenX.NoRankWitness
