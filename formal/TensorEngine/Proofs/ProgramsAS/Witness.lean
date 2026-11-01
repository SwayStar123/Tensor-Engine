/- Strictness witness: `RankStableI SummableRate` (`netsor_moment_master_rate`) is strictly stronger than
   `RankStableG`, on a program covered by the rank-free `netsor_moment_master_stable_as`.

   g0 = W0 1/√n, g1 = W1 1/√n, g2 = W2 1/√n (a filler: a moment of stage b is readable from stage b + 1), moments
   m1 = ⟨g0⟩_n, m2 = ⟨g1⟩_n, then x3 = relu(relu(m1)² − |m2|)·1 and g3 = W3 x3/√n, g4 = W3 1/√n. The limit moments
   vanish, so the limit pivot of instruction 3 is 0; the empirical one is nonzero iff relu(Z0)² > √n |Z1|, Z0 and
   Z1 the independent N(0, 1) standardised sums of the entries of W0 and W1, an event of probability between
   c/√n and (a quantity → 0): not summable, yet → 0.

   A second witness (`Fail`, below) has a nonzero limit of the degenerate use itself (Z_3 = ξ_2) and `RankStableG`
   fails outright. -/
import TensorEngine.Proofs.Programs.Degenerate.Exact
import TensorEngine.Proofs.Programs.Degenerate.FrozenDefs
import TensorEngine.Proofs.Programs.General.X.MCalc
import TensorEngine.Proofs.Programs.NonSmooth.TrainEval
import TensorEngine.Proofs.Programs.Rate.Master
import TensorEngine.Proofs.Programs.Stability.Tail
import TensorEngine.Proofs.ProgramsAS.StableCalc
import TensorEngine.Proofs.ProgramsAS.WitnessDefs

open MeasureTheory ProbabilityTheory Finset Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsAS.Witness

open Programs (cls matsLaw stdPi cholRec Idx eg blk cholRec_lt_same cholRec_diag usedLater oppClass)
open Programs.Stab (map_sum_gaussian)
open Rate (RankStableI SummableRate)
open Ops (relu)
open Programs.GenX.NonSmooth (lip_relu)
open Programs.GenX (Lip RankStableG pg thetaStarG zG momStar momF gvarsT xM xin empPivot gramG inpM cls_eq_iff zG_first_use
  cholRec_first pivotStar_first integral_coord_mul_eq_zero plx_const Plx.pl momStar_eq gvarsT_colD newRowStar
  pg_thetaStarGM_stage pg_growP_new growP zG_rec aRow gamRow stG)

lemma cls_ne_of_mat {mat : ℕ → Fin 4} {s k : ℕ} (h : mat s ≠ mat k) : cls mat wTr s ≠ cls mat wTr k :=
  fun hc => h ((cls_eq_iff mat wTr).1 hc).1

lemma wMat_ne_of_lt {s k : ℕ} (hs : s < k) (hk : k ≤ 3) : wMat s ≠ wMat k := by
  intro h
  have h2 := congrArg Fin.val h
  simp only [wMat] at h2
  omega

lemma cls_ne {s k : ℕ} (hs : s < k) (hk : k ≤ 3) : cls wMat wTr s ≠ cls wMat wTr k :=
  cls_ne_of_mat (wMat_ne_of_lt hs hk)

section Limit

variable {mat : ℕ → Fin 4} {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}

lemma gramG_one {K k : ℕ} (hφ : ∀ m v, φ k m v = 1) :
    gramG mat wTr wSig φ k (thetaStarG mat wTr wSig φ wPsi K k) k k = 1 := by
  unfold gramG inpM
  simp [wSig, hφ]

/-- The G-var of the first use of a matrix (constant input 1) is its own Gaussian coordinate. -/
lemma zG_first {K m u : ℕ} (hm : u + 1 ≤ m) (hmat : ∀ s < u, mat s ≠ mat u) (hφ : ∀ m' v, φ u m' v = 1)
    (ξ : Fin m → ℝ) :
    zG mat wTr wSig φ m (thetaStarG mat wTr wSig φ wPsi K m) ξ ⟨u, hm⟩ = ξ ⟨u, hm⟩ := by
  rw [zG_first_use _ _ _ _ (k := u) hmat m hm,
    pivotStar_first _ _ _ _ _ hm (fun t ht => cls_ne_of_mat (hmat t ht)), gramG_one hφ, Real.sqrt_one, one_mul]

/-- The limit moments m*_1 and m*_2 vanish when the G-vars of instructions 0 and 1 are first uses of their
    matrices with input 1: independent centred Gaussians. -/
lemma momStar_zero {K u : ℕ} (hu : u < 2) (hmat : ∀ s < u, mat s ≠ mat u) (hφ : ∀ m v, φ u m v = 1) :
    momStar mat wTr wSig φ wPsi K (u + 1) = 0 := by
  unfold momStar
  have hz : ∀ ξ : Fin (u + 1) → ℝ, wPsi (u + 1) (fun c : Fin (u + 1) =>
      pg (thetaStarG mat wTr wSig φ wPsi K (u + 1)) 4 c c)
      (zG mat wTr wSig φ (u + 1) (thetaStarG mat wTr wSig φ wPsi K (u + 1)) ξ) = ξ ⟨u, Nat.lt_succ_self u⟩ * 1 := by
    intro ξ
    have h := zG_first (K := K) (m := u + 1) le_rfl hmat hφ ξ
    interval_cases u <;> simp only [wPsi, eg, h] <;> simp
  simp_rw [hz]
  obtain ⟨L, p, hpl⟩ := (plx_const (m := u + 1) 1).pl
  exact integral_coord_mul_eq_zero (⟨u, Nat.lt_succ_self u⟩ : Fin (u + 1)) hpl fun _ _ => rfl

/-- A limit parameter of instruction k read from any later stage m: the row `newRowStar` created at stage k. -/
lemma pg_star_new {K k m t : ℕ} (hkm : k < m) (ht : t < k + 1) (q : Fin 5) :
    pg (thetaStarG mat wTr wSig φ wPsi K m) q k t
      = newRowStar mat wTr wSig φ wPsi K k (thetaStarG mat wTr wSig φ wPsi K k) ⟨t, ht⟩ q := by
  rw [pg_thetaStarGM_stage mat wTr wSig φ wPsi (Nat.succ_le_of_lt hkm) q (Nat.lt_succ_self k) ht]
  show pg (growP (thetaStarG mat wTr wSig φ wPsi K k) _) q k t = _
  rw [pg_growP_new _ _ q ht]

/-- The Cholesky coefficients of the limit Gram matrix of stage k are the limit parameters `pg θ 0`. -/
lemma pg_chol {K k m t : ℕ} (hkm : k < m) (ht : t ≤ k) :
    pg (thetaStarG mat wTr wSig φ wPsi K m) 0 k t
      = cholRec (cls mat wTr) (gramG mat wTr wSig φ k (thetaStarG mat wTr wSig φ wPsi K k)) k t := by
  rw [pg_star_new hkm (Nat.lt_succ_of_le ht)]
  rfl

/-- A pivot of a use whose matrix is used again is inverted in the limit parameters `pg θ 3`. -/
lemma pg_inv {K k m : ℕ} (hkm : k < m) (hl : usedLater mat K k) :
    pg (thetaStarG mat wTr wSig φ wPsi K m) 3 k k
      = (cholRec (cls mat wTr) (gramG mat wTr wSig φ k (thetaStarG mat wTr wSig φ wPsi K k)) k k)⁻¹ := by
  rw [pg_star_new hkm (Nat.lt_succ_self k)]
  simp [newRowStar, hl]

end Limit

lemma wPhi_one {a : ℕ} (ha : a ≠ 3) (m : Fin a → ℝ) (v : Fin a → ℝ) : wPhi a m v = 1 := by
  simp [wPhi, ha]

lemma momStar_zero_w {K u : ℕ} (hu : u < 2) : momStar wMat wTr wSig wPhi wPsi K (u + 1) = 0 :=
  momStar_zero hu (fun s hs => wMat_ne_of_lt hs (by omega)) (wPhi_one (by omega))

/-- The limit pivot of instruction 3 is zero: its limit input is relu(relu(0)² − |0|)·1 = 0. -/
lemma pivot_three_zero {K : ℕ} :
    cholRec (cls wMat wTr) (gramG wMat wTr wSig wPhi 3 (thetaStarG wMat wTr wSig wPhi wPsi K 3)) 3 3 = 0 := by
  rw [cholRec_first _ _ (fun t ht => cls_ne ht le_rfl)]
  have h1 : pg (thetaStarG wMat wTr wSig wPhi wPsi K 3) 4 1 1 = 0 := by
    rw [momStar_eq _ _ _ _ _ (show 1 < 3 by norm_num)]
    exact momStar_zero_w (K := K) (u := 0) (by norm_num)
  have h2 : pg (thetaStarG wMat wTr wSig wPhi wPsi K 3) 4 2 2 = 0 := by
    rw [momStar_eq _ _ _ _ _ (show 2 < 3 by norm_num)]
    exact momStar_zero_w (K := K) (u := 1) (by norm_num)
  have hg : gramG wMat wTr wSig wPhi 3 (thetaStarG wMat wTr wSig wPhi wPsi K 3) 3 3 = 0 := by
    unfold gramG inpM
    simp [wPhi, wSig, eg, h1, h2, relu]
  rw [hg, Real.sqrt_zero]

section Stable

open ProgramsAS (StableLipAt stableLipAt_const stableLipAt_momLip stableLipAt_egn stableLipAt_add stableLipAt_coef_mul
  momLipAt_lip_eg)
open Programs (eg_lip)

lemma momStar_one_two {K : ℕ} {c : ℕ} (hc : c = 1 ∨ c = 2) :
    momStar wMat wTr wSig wPhi wPsi K c = 0 := by
  rcases hc with rfl | rfl
  · exact momStar_zero_w (K := K) (u := 0) (by norm_num)
  · exact momStar_zero_w (K := K) (u := 1) (by norm_num)

/-- The input x^3 is Lipschitz at the limit moments (which vanish at coordinates 1, 2), though not elsewhere
    in the class of pseudo-Lipschitz functions of the moments. -/
lemma stableLip_phi {K : ℕ} (k : ℕ) :
    StableLipAt 0 (wPhi k) (fun c : Fin k => momStar wMat wTr wSig wPhi wPsi K c) := by
  by_cases hk : k = 3
  · subst hk
    set m0 : Fin 3 → ℝ := fun c => momStar wMat wTr wSig wPhi wPsi K c with hm0
    have e1 : eg m0 1 = 0 := by simp [eg, hm0, momStar_one_two (K := K) (Or.inl rfl)]
    have e2 : eg m0 2 = 0 := by simp [eg, hm0, momStar_one_two (K := K) (Or.inr rfl)]
    have hs : ∀ m : Fin 3 → ℝ, ‖m - m0‖ ≤ 1 →
        |relu (relu (eg m 1) ^ 2 - |eg m 2|) - relu (relu (eg m0 1) ^ 2 - |eg m0 2|)| ≤ 1 * ‖m - m0‖ := by
      intro m hm
      have a1 := eg_lip 1 m m0
      rw [e1] at a1
      have h0 : relu (relu (eg m0 1) ^ 2 - |eg m0 2|) = 0 := by simp [e1, e2, relu]
      rw [h0, sub_zero, abs_of_nonneg (le_max_right _ _)]
      have hd := norm_nonneg (m - m0)
      have hr0 : 0 ≤ relu (eg m 1) := le_max_right _ _
      have hr1 : relu (eg m 1) ≤ ‖m - m0‖ := max_le (by
        have := (abs_le.1 (by simpa using a1)).2
        linarith) hd
      calc relu (relu (eg m 1) ^ 2 - |eg m 2|) ≤ ‖m - m0‖ :=
            max_le (by nlinarith [abs_nonneg (eg m 2)]) hd
        _ = 1 * ‖m - m0‖ := (one_mul _).symm
    exact stableLipAt_momLip (q := 0) (k := 3) (fun m => relu (relu (eg m 1) ^ 2 - |eg m 2|))
      ⟨1, 1, one_pos, hs⟩
  · exact (by
      have : wPhi k = fun (_ : Fin k → ℝ) (_ : Fin k → ℝ) => (1 : ℝ) := by
        funext m u
        simp [wPhi, hk]
      rw [this]
      exact stableLipAt_const 1)

lemma stableLip_psi {mat : ℕ → Fin 4} {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {K : ℕ} (b : ℕ) :
    StableLipAt 1 (wPsi b) (fun c : Fin b => momStar mat wTr wSig φ wPsi K c) := by
  by_cases h1 : b = 1
  · subst h1
    have : wPsi 1 = fun (_ : Fin 1 → ℝ) (u : Fin 1 → ℝ) => eg u 0 := by
      funext m u
      simp [wPsi]
    rw [this]
    exact stableLipAt_egn 0
  by_cases h2 : b = 2
  · subst h2
    have : wPsi 2 = fun (_ : Fin 2 → ℝ) (u : Fin 2 → ℝ) => eg u 1 := by
      funext m u
      simp [wPsi]
    rw [this]
    exact stableLipAt_egn 1
  · have : wPsi b = fun (_ : Fin b → ℝ) (_ : Fin b → ℝ) => (0 : ℝ) := by
      funext m u
      simp [wPsi, h1, h2]
    rw [this]
    exact stableLipAt_const 0

/-- **The witness is covered by the rank-free theorem**: its inputs and moments are Lipschitz-stable at the limit
    moments, so `netsor_moment_master_stable_as` applies with no rank hypothesis. -/
theorem witness_stableLip :
    (∀ k < 5, StableLipAt 0 (wPhi k) (fun c : Fin k => momStar wMat wTr wSig wPhi wPsi 5 c)) ∧
    (∀ b ≤ 5, StableLipAt 1 (wPsi b) (fun c : Fin b => momStar wMat wTr wSig wPhi wPsi 5 c)) :=
  ⟨fun k _ => stableLip_phi k, fun b _ => stableLip_psi b⟩

end Stable

section Executed

variable {n : ℕ}

/-- The standardised sum of block a of the matrices: Σ_(j,i) W_a(j, i) / n ~ N(0, 1). -/
def Zv (n : ℕ) (a : Fin 4) (Ws : Idx 4 n → ℝ) : ℝ := ∑ k, Ws k * if k.1 = a then 1 / (n : ℝ) else 0

lemma Zv_eq (a : Fin 4) (Ws : Idx 4 n → ℝ) : Zv n a Ws = (∑ j, ∑ i, Ws (a, j, i)) / n := by
  simp only [Zv, Fintype.sum_prod_type]
  rw [Finset.sum_eq_single a (fun b _ hb => by simp [hb]) (by simp)]
  simp [← Finset.sum_mul, div_eq_mul_inv]

lemma xin_one {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {k a : ℕ}
    (G : Fin n → Fin k → ℝ) (ha : a ≤ k) (hφ : ∀ m v, φ a m v = 1) :
    xin (xM wSig φ wPsi) G a = fun _ => 1 := by
  funext j
  simp [xin, ha, xM, wSig, hφ]

/-- The executed G-var of instruction a < 3 is its block's row sum over √n (the input is constant 1). -/
lemma g_col {mat : ℕ → Fin 4} {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {a : ℕ} (ha : a < 3)
    (hφ : ∀ m v, φ a m v = 1) (Ws : Idx 4 n → ℝ) (j : Fin n) :
    gvarsT mat wTr (xM wSig φ wPsi) n 3 Ws j ⟨a, ha⟩ = (∑ i, Ws (mat a, j, i)) * (1 / Real.sqrt n) := by
  rw [gvarsT_colD mat wTr _ ha]
  simp only [wTr, Bool.false_eq_true, ↓reduceIte, Ops.linear_apply, xin_one _ le_rfl hφ, blk, mul_one]

/-- The empirical moments m̂_(a+1) = ⟨g^a⟩_n (a = 0, 1) are the standardised block sums over √n. -/
lemma momHat {mat : ℕ → Fin 4} {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {a : ℕ} (ha : a < 2)
    (hφ : ∀ m v, φ a m v = 1) (Ws : Idx 4 n → ℝ) :
    momF wPsi (gvarsT mat wTr (xM wSig φ wPsi) n 3 Ws) (a + 1) = Zv n (mat a) Ws / Real.sqrt n := by
  rw [momF]
  simp only [show a + 1 ≤ 3 by omega, ↓reduceDIte]
  rw [Zv_eq]
  have hψ : ∀ i : Fin n, wPsi (a + 1) (fun c : Fin (a + 1) => momF wPsi (gvarsT mat wTr (xM wSig φ wPsi) n 3 Ws) c)
      (fun c => gvarsT mat wTr (xM wSig φ wPsi) n 3 Ws i (Fin.castLE (by omega) c))
      = (∑ l, Ws (mat a, i, l)) * (1 / Real.sqrt n) := by
    intro i
    rw [← g_col (by omega : a < 3) hφ]
    interval_cases a <;> simp [wPsi, eg]
  simp_rw [hψ, ← Finset.sum_mul]
  ring

/-- The empirical pivot of instruction 3 (first use of its class): the constant empirical input
    relu(relu(m̂1)² − |m̂2|). -/
lemma empPivot_eq (hn : 1 ≤ n) (Ws : Idx 4 n → ℝ) :
    empPivot wMat wTr wSig wPhi wPsi n 3 Ws
      = relu (relu (momF wPsi (gvarsT wMat wTr (xM wSig wPhi wPsi) n 3 Ws) 1) ^ 2
          - |momF wPsi (gvarsT wMat wTr (xM wSig wPhi wPsi) n 3 Ws) 2|) := by
  set G := gvarsT wMat wTr (xM wSig wPhi wPsi) n 3 Ws with hG
  set c := relu (relu (momF wPsi G 1) ^ 2 - |momF wPsi G 2|) with hc
  have hx : xin (xM wSig wPhi wPsi) G 3 = fun _ => c := by
    funext j
    simp [xin, xM, wSig, wPhi, hc, eg]
  unfold empPivot
  rw [cholRec_first _ _ (fun t ht => cls_ne ht le_rfl)]
  have hn' : (n : ℝ) ≠ 0 := by positivity
  have : Programs.GenX.empGram (xM wSig wPhi wPsi) G 3 3 = c * c := by
    simp only [Programs.GenX.empGram, Programs.ip, hx, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul]
    field_simp
  rw [this, Real.sqrt_mul_self (show 0 ≤ c from le_max_right _ _)]

lemma relu_ne_zero_iff {x : ℝ} : relu x ≠ 0 ↔ 0 < x := by
  unfold relu
  rcases le_total x 0 with h | h
  · simp [h]
  · rcases h.eq_or_lt with h' | h'
    · simp [← h']
    · simp [max_eq_left h'.le, h'.ne', h']

lemma relu_div {x s : ℝ} (hs : 0 < s) : relu (x / s) = relu x / s := by
  unfold relu
  rcases le_total x 0 with h | h
  · rw [max_eq_right h, max_eq_right (div_nonpos_of_nonpos_of_nonneg h hs.le), zero_div]
  · rw [max_eq_left h, max_eq_left (div_nonneg h hs.le)]

/-- The empirical pivot of instruction 3 is nonzero iff √n |Z1| < relu(Z0)², Z0, Z1 the standardised block sums
    of matrices 0 and 1. -/
lemma pivot_ne_iff (hn : 1 ≤ n) (Ws : Idx 4 n → ℝ) :
    empPivot wMat wTr wSig wPhi wPsi n 3 Ws ≠ 0 ↔
      Real.sqrt n * |Zv n (wMat 1) Ws| < relu (Zv n (wMat 0) Ws) ^ 2 := by
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 (by exact_mod_cast hn)
  have hss : Real.sqrt n * Real.sqrt n = n := Real.mul_self_sqrt (Nat.cast_nonneg n)
  have h1 := momHat (n := n) (mat := wMat) (φ := wPhi) (a := 0) (by norm_num) (wPhi_one (by norm_num)) Ws
  have h2 := momHat (n := n) (mat := wMat) (φ := wPhi) (a := 1) (by norm_num) (wPhi_one (by norm_num)) Ws
  rw [empPivot_eq hn, relu_ne_zero_iff]
  simp only [zero_add] at h1 h2
  rw [h1, h2, relu_div hs, abs_div, abs_of_pos hs, div_pow, sub_pos]
  have : |Zv n (wMat 1) Ws| / Real.sqrt n = Real.sqrt n * |Zv n (wMat 1) Ws| / Real.sqrt n ^ 2 := by
    field_simp
  rw [this]
  exact div_lt_div_iff_of_pos_right (by positivity)

end Executed

section Law

variable {n : ℕ}

lemma measurable_Zv (a : Fin 4) : Measurable (Zv n a) := by
  unfold Zv
  fun_prop

/-- Zv_a ~ N(0, 1) under the matrices' law. -/
lemma map_Zv (hn : 1 ≤ n) (a : Fin 4) : (matsLaw 4 n).map (Zv n a) = gaussianReal 0 1 := by
  have h := map_sum_gaussian (ι := Idx 4 n) fun k => if k.1 = a then 1 / (n : ℝ) else 0
  have hv : ∑ k : Idx 4 n, (if k.1 = a then 1 / (n : ℝ) else 0) ^ 2 = 1 := by
    simp only [Fintype.sum_prod_type]
    rw [Finset.sum_eq_single a (fun b _ hb => by simp [hb]) (by simp)]
    have hn' : (n : ℝ) ≠ 0 := by positivity
    simp
    field_simp
  rw [hv, Real.toNNReal_one] at h
  exact h

lemma Zv_eq_sum (a : Fin 4) (w : Idx 4 n → ℝ) :
    Zv n a w = ∑ k : {k : Idx 4 n // k ∈ Finset.univ.filter fun k : Idx 4 n => k.1 = a}, w k * (1 / (n : ℝ)) := by
  rw [Finset.sum_coe_sort (Finset.univ.filter fun k : Idx 4 n => k.1 = a) (fun k => w k * (1 / (n : ℝ))),
    Finset.sum_filter]
  simp [Zv]

/-- Distinct blocks' standardised sums are independent. -/
lemma indep_Zv {a b : Fin 4} (hab : a ≠ b) : IndepFun (Zv n a) (Zv n b) (matsLaw 4 n) := by
  have hI : iIndepFun (fun (k : Idx 4 n) (w : Idx 4 n → ℝ) => (id : ℝ → ℝ) (w k)) (matsLaw 4 n) :=
    iIndepFun_pi (μ := fun _ => gaussianReal 0 1) (X := fun _ => id) fun _ => aemeasurable_id
  have hST : Disjoint (Finset.univ.filter fun k : Idx 4 n => k.1 = a)
      (Finset.univ.filter fun k : Idx 4 n => k.1 = b) := by
    rw [Finset.disjoint_filter]
    intro k _ h1 h2
    exact hab (h1.symm.trans h2)
  have h := (hI.indepFun_finset _ _ hST fun _ => measurable_pi_apply _).comp
    (φ := fun v => ∑ k, v k * (1 / (n : ℝ))) (ψ := fun v => ∑ k, v k * (1 / (n : ℝ))) (by fun_prop) (by fun_prop)
  convert h using 1
  · funext w
    exact Zv_eq_sum a w
  · funext w
    exact Zv_eq_sum b w

end Law

section Gauss

lemma pdf_le_one (x : ℝ) : gaussianPDFReal 0 1 x ≤ 1 := by
  rw [gaussianPDFReal_def]
  have h1 : (1 : ℝ) ≤ √(2 * Real.pi * ((1 : NNReal) : ℝ)) := by
    rw [Real.one_le_sqrt]
    push_cast
    linarith [Real.two_le_pi]
  have h2 : Real.exp (-(x - 0) ^ 2 / (2 * ((1 : NNReal) : ℝ))) ≤ 1 := by
    rw [Real.exp_le_one_iff]
    have : 0 ≤ (x - 0) ^ 2 := sq_nonneg _
    push_cast
    linarith
  calc (√(2 * Real.pi * ((1 : NNReal) : ℝ)))⁻¹ * Real.exp (-(x - 0) ^ 2 / (2 * ((1 : NNReal) : ℝ)))
      ≤ 1 * 1 := mul_le_mul (inv_le_one_of_one_le₀ h1) h2 (Real.exp_pos _).le zero_le_one
    _ = 1 := one_mul 1

/-- Upper bound on the mass of a small interval around 0. -/
lemma gauss_Ioo_le {δ : ℝ} : gaussianReal 0 1 (Set.Ioo (-δ) δ) ≤ ENNReal.ofReal (2 * δ) := by
  rw [gaussianReal_apply 0 one_ne_zero]
  calc ∫⁻ x in Set.Ioo (-δ) δ, gaussianPDF 0 1 x ≤ ∫⁻ _ in Set.Ioo (-δ) δ, 1 :=
        lintegral_mono fun x => by
          rw [gaussianPDF_def]
          exact ENNReal.ofReal_le_one.2 (pdf_le_one x)
    _ = ENNReal.ofReal (2 * δ) := by
        rw [setLIntegral_const, one_mul, Real.volume_Ioo]
        ring_nf

/-- Lower bound on the mass of a small interval around 0: at least c δ for δ ≤ 1. -/
lemma gauss_Ioo_ge : ∃ c : ℝ, 0 < c ∧ ∀ δ : ℝ, 0 < δ → δ ≤ 1 →
    ENNReal.ofReal (c * δ) ≤ gaussianReal 0 1 (Set.Ioo (-δ) δ) := by
  set c0 : ℝ := (√(2 * Real.pi * ((1 : NNReal) : ℝ)))⁻¹ * Real.exp (-1 / 2) with hc0
  have hc0p : 0 < c0 := by positivity
  refine ⟨2 * c0, by positivity, fun δ hδ hδ1 => ?_⟩
  rw [gaussianReal_apply 0 one_ne_zero]
  calc ENNReal.ofReal (2 * c0 * δ) = ∫⁻ _ in Set.Ioo (-δ) δ, ENNReal.ofReal c0 := by
        rw [setLIntegral_const, Real.volume_Ioo, ← ENNReal.ofReal_mul hc0p.le]
        ring_nf
    _ ≤ ∫⁻ x in Set.Ioo (-δ) δ, gaussianPDF 0 1 x := by
        refine setLIntegral_mono' measurableSet_Ioo fun x hx => ?_
        rw [gaussianPDF_def]
        refine ENNReal.ofReal_le_ofReal ?_
        rw [gaussianPDFReal_def]
        refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) (by positivity)
        have h1 : x ^ 2 ≤ 1 := by nlinarith [hx.1, hx.2]
        push_cast
        linarith [sq_nonneg x, show (x - 0) ^ 2 = x ^ 2 by ring]

/-- The unit-variance Gaussian charges (1, 2). -/
lemma gauss_Ioo_pos : 0 < gaussianReal 0 1 (Set.Ioo 1 2) := by
  have : (gaussianReal 0 1).IsOpenPosMeasure :=
    ⟨fun U hU hne h0 => (hU.measure_ne_zero volume hne) (gaussianReal_absolutelyContinuous' 0 one_ne_zero h0)⟩
  exact isOpen_Ioo.measure_pos _ ⟨3 / 2, by norm_num, by norm_num⟩

end Gauss

section Event

variable {n : ℕ}

/-- The event that the empirical pivot of instruction 3 is nonzero, for n ≥ 1. -/
def pivEvent (n : ℕ) : Set (Idx 4 n → ℝ) :=
  {Ws | Real.sqrt n * |Zv n (wMat 1) Ws| < relu (Zv n (wMat 0) Ws) ^ 2}

lemma wMat_ne : wMat 0 ≠ wMat 1 := by
  simp [wMat]

/-- P(Z ∈ s) = N(0, 1)(s). -/
lemma prob_Zv (hn : 1 ≤ n) (a : Fin 4) {s : Set ℝ} (hs : MeasurableSet s) :
    matsLaw 4 n (Zv n a ⁻¹' s) = gaussianReal 0 1 s := by
  rw [← Measure.map_apply (measurable_Zv a) hs, map_Zv hn a]

/-- P(pivot ≠ 0) ≥ P(Z0 ∈ (1, 2)) P(|Z1| < 1/√n). -/
lemma pivEvent_ge (hn : 1 ≤ n) :
    gaussianReal 0 1 (Set.Ioo 1 2) * gaussianReal 0 1 (Set.Ioo (-(1 / Real.sqrt n)) (1 / Real.sqrt n))
      ≤ matsLaw 4 n (pivEvent n) := by
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 (by exact_mod_cast hn)
  calc _ = matsLaw 4 n (Zv n (wMat 0) ⁻¹' Set.Ioo 1 2 ∩ Zv n (wMat 1) ⁻¹' Set.Ioo (-(1 / Real.sqrt n)) (1 / Real.sqrt n)) := by
        rw [(indep_Zv wMat_ne).measure_inter_preimage_eq_mul _ _ measurableSet_Ioo measurableSet_Ioo,
          prob_Zv hn _ measurableSet_Ioo, prob_Zv hn _ measurableSet_Ioo]
    _ ≤ matsLaw 4 n (pivEvent n) := by
        refine measure_mono fun Ws ⟨h0, h1⟩ => ?_
        have h0' : 1 < Zv n (wMat 0) Ws := h0.1
        have h1' : |Zv n (wMat 1) Ws| < 1 / Real.sqrt n := abs_lt.2 ⟨h1.1, h1.2⟩
        show Real.sqrt n * |Zv n (wMat 1) Ws| < relu (Zv n (wMat 0) Ws) ^ 2
        have hr : relu (Zv n (wMat 0) Ws) = Zv n (wMat 0) Ws := max_eq_left (by linarith)
        rw [hr]
        calc Real.sqrt n * |Zv n (wMat 1) Ws| < Real.sqrt n * (1 / Real.sqrt n) :=
              mul_lt_mul_of_pos_left h1' hs
          _ = 1 := by field_simp
          _ < _ := by nlinarith

/-- P(pivot ≠ 0) ≤ P(Z0 ≥ A) + P(|Z1| < A²/√n). -/
lemma pivEvent_le (hn : 1 ≤ n) {A : ℝ} (hA : 0 < A) :
    matsLaw 4 n (pivEvent n) ≤ ENNReal.ofReal (Real.exp (-(A ^ 2) / 2))
      + ENNReal.ofReal (2 * (A ^ 2 / Real.sqrt n)) := by
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 (by exact_mod_cast hn)
  calc matsLaw 4 n (pivEvent n)
      ≤ matsLaw 4 n (Zv n (wMat 0) ⁻¹' {x | A ≤ x} ∪
          Zv n (wMat 1) ⁻¹' Set.Ioo (-(A ^ 2 / Real.sqrt n)) (A ^ 2 / Real.sqrt n)) := by
        refine measure_mono fun Ws hW => ?_
        by_cases h0 : A ≤ Zv n (wMat 0) Ws
        · exact Or.inl h0
        · refine Or.inr ?_
          rw [not_le] at h0
          have hr : relu (Zv n (wMat 0) Ws) < A := max_lt h0 hA
          have hr0 : 0 ≤ relu (Zv n (wMat 0) Ws) := le_max_right _ _
          have h2 : Real.sqrt n * |Zv n (wMat 1) Ws| < A ^ 2 := by
            have : (Real.sqrt n * |Zv n (wMat 1) Ws|) < relu (Zv n (wMat 0) Ws) ^ 2 := hW
            nlinarith
          have h3 : |Zv n (wMat 1) Ws| < A ^ 2 / Real.sqrt n := by
            rw [lt_div_iff₀ hs]
            linarith
          exact abs_lt.1 h3
    _ ≤ _ := (measure_union_le _ _).trans (add_le_add ?_ ?_)
  · rw [prob_Zv hn _ (s := {x | A ≤ x}) measurableSet_Ici]
    exact Programs.Stab.gaussian_tail (v := 1) (by simp) (by positivity)
  · rw [prob_Zv hn _ measurableSet_Ioo]
    exact gauss_Ioo_le

/-- P(pivot ≠ 0) → 0 (with A = (n^(1/4))^(1/2) in `pivEvent_le`). -/
lemma tendsto_pivEvent : Tendsto (fun n : ℕ => matsLaw 4 n (pivEvent n)) atTop (𝓝 0) := by
  set t : ℕ → ℝ := fun n => Real.sqrt (Real.sqrt (n : ℝ)) with ht
  have htt : Tendsto t atTop atTop :=
    Real.tendsto_sqrt_atTop.comp (Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop)
  have h1 : Tendsto (fun n => Real.exp (-(t n / 2))) atTop (𝓝 0) :=
    Real.tendsto_exp_neg_atTop_nhds_zero.comp (htt.atTop_div_const (by norm_num))
  have h2 : Tendsto (fun n => 2 * (t n)⁻¹) atTop (𝓝 0) := by
    simpa using (tendsto_inv_atTop_zero.comp htt).const_mul 2
  have hb : Tendsto (fun n => ENNReal.ofReal (Real.exp (-(t n / 2))) + ENNReal.ofReal (2 * (t n)⁻¹))
      atTop (𝓝 0) := by
    simpa using (ENNReal.tendsto_ofReal h1).add (ENNReal.tendsto_ofReal h2)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hb
    (Eventually.of_forall fun _ => zero_le) ?_
  filter_upwards [eventually_ge_atTop 1] with n hn
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have htp : 0 < t n := Real.sqrt_pos.2 (Real.sqrt_pos.2 hn')
  have hsn : Real.sqrt (n : ℝ) = t n ^ 2 := (Real.sq_sqrt (Real.sqrt_nonneg _)).symm
  have hA := pivEvent_le hn (A := Real.sqrt (t n)) (Real.sqrt_pos.2 htp)
  rw [Real.sq_sqrt htp.le, hsn] at hA
  have e1 : -(t n) / 2 = -(t n / 2) := by ring
  have e2 : t n / t n ^ 2 = (t n)⁻¹ := by field_simp
  rw [e1, e2] at hA
  exact hA

/-- P(pivot ≠ 0) ≥ c / √n is not summable. -/
lemma not_summable_pivEvent {a : ℕ → ℝ≥0∞} (ha : ∀ n, 1 ≤ n → a n = matsLaw 4 n (pivEvent n)) :
    ¬ SummableRate a := by
  intro h
  obtain ⟨c, hc, hcδ⟩ := gauss_Ioo_ge
  set p0 := gaussianReal 0 1 (Set.Ioo 1 2) with hp0
  have hp0t : p0 ≠ ⊤ := measure_ne_top _ _
  have hp0p : 0 < p0.toReal := ENNReal.toReal_pos gauss_Ioo_pos.ne' hp0t
  have hsum := ENNReal.summable_toReal h
  have hb : ∀ n : ℕ, p0.toReal * c * (1 / (n : ℝ)) ≤ (a n).toReal := by
    intro n
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp
    have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
    have hs : 1 ≤ Real.sqrt n := by rwa [Real.one_le_sqrt]
    have hsn : Real.sqrt n ≤ n := by
      calc Real.sqrt n ≤ Real.sqrt n * Real.sqrt n := le_mul_of_one_le_left (Real.sqrt_nonneg _) hs
        _ = n := Real.mul_self_sqrt (Nat.cast_nonneg n)
    have hδ : 0 < 1 / Real.sqrt n := by positivity
    have hδ1 : 1 / Real.sqrt n ≤ 1 := by rw [div_le_one (by positivity)]; exact hs
    have h1 := (ha n hn ▸ pivEvent_ge hn : p0 * _ ≤ a n).trans' (mul_le_mul' (le_refl p0) (hcδ _ hδ hδ1))
    rw [← ENNReal.ofReal_toReal hp0t, ← ENNReal.ofReal_mul hp0p.le] at h1
    have h2 := (ENNReal.ofReal_le_iff_le_toReal (ENNReal.ne_top_of_tsum_ne_top h n)).1 h1
    calc p0.toReal * c * (1 / (n : ℝ)) ≤ p0.toReal * (c * (1 / Real.sqrt n)) := by
          rw [mul_assoc]
          refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left ?_ hc.le) hp0p.le
          exact one_div_le_one_div_of_le (by positivity) hsn
      _ ≤ _ := h2
  have hs : Summable fun n : ℕ => p0.toReal * c * (1 / (n : ℝ)) :=
    Summable.of_nonneg_of_le (fun n => by positivity) hb hsum
  exact Real.not_summable_one_div_natCast (by simpa [mul_assoc, hp0p.ne', hc.ne'] using hs.mul_left (1 / (p0.toReal * c)))

end Event

section Main

lemma pair_eq {u j : ℕ} (huj : u < j) (hjK : j < 5) (hm : wMat u = wMat j) : u = 3 ∧ j = 4 := by
  have := congrArg Fin.val hm
  simp only [wMat] at this
  omega

lemma pivEvent_eq {n : ℕ} (hn : 1 ≤ n) :
    {Ws | empPivot wMat wTr wSig wPhi wPsi n 3 Ws ≠ 0} = pivEvent n :=
  Set.ext fun Ws => pivot_ne_iff hn Ws

/-- **The witness is rank stable in probability**: the only repeated matrix is used at instructions 3 and 4, and
    the empirical pivot of instruction 3 is nonzero with probability → 0. -/
theorem witness_rankStableG : RankStableG wMat wTr wSig wPhi wPsi 5 := by
  intro u j huj hjK hm _
  obtain ⟨rfl, rfl⟩ := pair_eq huj hjK hm
  refine (tendsto_pivEvent).congr' ?_
  filter_upwards [eventually_ge_atTop 1] with n hn
  rw [pivEvent_eq hn]

/-- **The witness is not rank stable with a summable rate**: the limit pivot of instruction 3 is zero, but the
    empirical pivot is nonzero with probability ≥ c / √n. -/
theorem witness_not_rankStableI : ¬ RankStableI SummableRate wMat wTr wSig wPhi wPsi 5 := by
  intro h
  have h34 := h 3 4 (by norm_num) (by norm_num) (by simp [wMat]) pivot_three_zero
  exact not_summable_pivEvent (fun n hn => by rw [pivEvent_eq hn]) h34

/-- **Strictness**: on one program, the in-probability rank stability `RankStableG` holds, the summable one
    `RankStableI SummableRate` fails, and the Lipschitz-stability hypotheses of the rank-free theorem
    `netsor_moment_master_stable_as` hold at the limit moments. -/
theorem witness_strict :
    RankStableG wMat wTr wSig wPhi wPsi 5 ∧ ¬ RankStableI SummableRate wMat wTr wSig wPhi wPsi 5 ∧
    (∀ k < 5, StableLipAt 0 (wPhi k) (fun c : Fin k => momStar wMat wTr wSig wPhi wPsi 5 c)) ∧
    (∀ b ≤ 5, StableLipAt 1 (wPsi b) (fun c : Fin b => momStar wMat wTr wSig wPhi wPsi 5 c)) :=
  ⟨witness_rankStableG, witness_not_rankStableI, witness_stableLip.1, witness_stableLip.2⟩

end Main

/-! ### A nonzero-limit witness where `RankStableG` fails

g0 = W0 1/√n, g1 = W1 1/√n, m1 = ⟨g0⟩_n, then three uses of matrix 2: x2 = 1, x3 = 1 + relu(m1) g0, x4 = 1. The limit
m*_1 = 0, so the limit input of instruction 3 is x2's and its limit pivot is 0 (the Cholesky residual of x3 against x2),
while the empirical pivot is r·sd(g0) with r = relu(m̂1), nonzero with probability bounded below. The limit G-var of
instruction 3 is Z_3 = ξ_2 (pivot 0, coefficient 1 on instruction 2), a standard Gaussian. -/

section Fail

lemma vPhi_one {a : ℕ} (ha : a ≠ 3) (m v : Fin a → ℝ) : vPhi a m v = 1 := by
  simp [vPhi, ha]

lemma vMat_ne_of_lt {s k : ℕ} (hs : s < k) (hk : k ≤ 2) : vMat s ≠ vMat k := by
  intro h
  have h2 := congrArg Fin.val h
  simp only [vMat] at h2
  omega

lemma cls_v_ne {s k : ℕ} (hs : s < k) (hk : k ≤ 2) : cls vMat wTr s ≠ cls vMat wTr k :=
  cls_ne_of_mat (vMat_ne_of_lt hs hk)

lemma cls_v_ne_three {s : ℕ} (hs : s < 2) : cls vMat wTr s ≠ cls vMat wTr 3 :=
  cls_ne_of_mat fun h => by
    have h2 := congrArg Fin.val h
    simp only [vMat] at h2
    omega

lemma cls_v_eq : cls vMat wTr 2 = cls vMat wTr 3 :=
  (cls_eq_iff vMat wTr).2 ⟨Fin.ext (by simp [vMat]), rfl⟩

/-- The Cholesky coefficient of instruction 3 on instruction 2 (the only earlier use of its class). -/
lemma cholRec_v_32 (Γ : ℕ → ℕ → ℝ) : cholRec (cls vMat wTr) Γ 3 2 = Γ 3 2 / Real.sqrt (Γ 2 2) := by
  have h22 : cholRec (cls vMat wTr) Γ 2 2 = Real.sqrt (Γ 2 2) :=
    cholRec_first _ _ fun t ht => cls_v_ne ht le_rfl
  rw [cholRec_lt_same _ _ (by norm_num) cls_v_eq, h22, Fin.sum_univ_two]
  simp [cls_v_ne_three (show 0 < 2 by norm_num), cls_v_ne_three (show 1 < 2 by norm_num)]

/-- The Cholesky pivot of instruction 3: its residual against instruction 2. -/
lemma cholRec_v (Γ : ℕ → ℕ → ℝ) :
    cholRec (cls vMat wTr) Γ 3 3 = Real.sqrt (Γ 3 3 - (Γ 3 2 / Real.sqrt (Γ 2 2)) ^ 2) := by
  rw [cholRec_diag, Fin.sum_univ_three]
  simp [cls_v_ne_three (show 0 < 2 by norm_num), cls_v_ne_three (show 1 < 2 by norm_num), cls_v_eq, cholRec_v_32]

lemma momStar_v_one {K : ℕ} : momStar vMat wTr wSig vPhi wPsi K 1 = 0 :=
  momStar_zero (u := 0) (by norm_num) (fun s hs => absurd hs (Nat.not_lt_zero s)) (vPhi_one (by norm_num))

/-- The limit inputs of instructions 2 and 3 (1 and 1 + relu(0) g0) have all second moments 1. -/
lemma gram_v_one {K : ℕ} (a b : ℕ) (ha : a ≤ 3) (hb : b ≤ 3) (ha2 : 2 ≤ a) (hb2 : 2 ≤ b) :
    gramG vMat wTr wSig vPhi 3 (thetaStarG vMat wTr wSig vPhi wPsi K 3) a b = 1 := by
  have h1 : pg (thetaStarG vMat wTr wSig vPhi wPsi K 3) 4 1 1 = 0 := by
    rw [momStar_eq _ _ _ _ _ (show 1 < 3 by norm_num)]
    exact momStar_v_one
  unfold gramG inpM
  have : ∀ c : ℕ, c ≤ 3 → 2 ≤ c → ∀ (u : Fin 3 → ℝ), (if h : c ≤ 3 then wSig c *
      vPhi c (fun b : Fin c => pg (thetaStarG vMat wTr wSig vPhi wPsi K 3) 4 b b) (fun d => u (Fin.castLE h d))
      else 0) = 1 := by
    intro c hc hc2 u
    simp only [hc, ↓reduceDIte]
    by_cases h3 : c = 3
    · subst h3
      simp [wSig, vPhi, eg, h1, relu]
    · simp [wSig, vPhi_one h3]
  simp only [this a ha ha2, this b hb hb2]
  simp

/-- The limit pivot of instruction 3 is zero: its limit input 1 + relu(0) g0 is the input of instruction 2. -/
lemma pivot_v_zero {K : ℕ} :
    cholRec (cls vMat wTr) (gramG vMat wTr wSig vPhi 3 (thetaStarG vMat wTr wSig vPhi wPsi K 3)) 3 3 = 0 := by
  rw [cholRec_v, gram_v_one 3 3 le_rfl le_rfl (by norm_num) (by norm_num),
    gram_v_one 3 2 le_rfl (by norm_num) (by norm_num) le_rfl, gram_v_one 2 2 (by norm_num) (by norm_num) le_rfl le_rfl]
  simp

lemma cls_v_ne_opp (t s : ℕ) : ¬ cls vMat wTr t = oppClass vMat wTr s :=
  fun h => ((Programs.cls_eq_opp_iff vMat wTr).1 h).2 rfl

/-- The limit G-var of the degenerate use, instruction 3, is the coordinate ξ_2: its limit pivot is 0 and its
    coefficient on instruction 2 is 1, so it carries no new randomness in the limit. -/
lemma zG_v_three (ξ : Fin 5 → ℝ) :
    zG vMat wTr wSig vPhi 5 (thetaStarG vMat wTr wSig vPhi wPsi 5 5) ξ ⟨3, by norm_num⟩ = ξ ⟨2, by norm_num⟩ := by
  set θ := thetaStarG vMat wTr wSig vPhi wPsi 5 5 with hθ
  have hsum : ∀ f : Fin 3 → ℝ,
      (∑ s : Fin 3, if cls vMat wTr s = cls vMat wTr 3 then f s else 0) = f ⟨2, by norm_num⟩ := fun f => by
    rw [Finset.sum_eq_single ⟨2, by norm_num⟩]
    · simp [cls_v_eq]
    · intro s _ hs
      have h2 : (s : ℕ) ≠ 2 := fun h => hs (Fin.ext h)
      exact if_neg (cls_v_ne_three (by have := s.isLt; omega))
    · exact fun h => absurd (Finset.mem_univ _) h
  have hl : usedLater vMat 5 2 :=
    ⟨3, Finset.mem_Ioo.2 ⟨by norm_num, by norm_num⟩, ((cls_eq_iff vMat wTr).1 cls_v_eq).1.symm⟩
  have g2 : gramG vMat wTr wSig vPhi 2 (thetaStarG vMat wTr wSig vPhi wPsi 5 2) 2 2 = 1 :=
    gramG_one (vPhi_one (by norm_num))
  have p22 : pg θ 0 2 2 = 1 := by
    rw [hθ, pg_chol (by norm_num) le_rfl, cholRec_first _ _ fun t ht => cls_v_ne ht le_rfl, g2, Real.sqrt_one]
  have p32 : pg θ 0 3 2 = 1 := by
    rw [hθ, pg_chol (by norm_num) (by norm_num), cholRec_v_32, gram_v_one 3 2 le_rfl (by norm_num) (by norm_num) le_rfl,
      gram_v_one 2 2 (by norm_num) (by norm_num) le_rfl le_rfl]
    simp
  have p33 : pg θ 0 3 3 = 0 := by
    rw [hθ, pg_chol (by norm_num) le_rfl]
    exact pivot_v_zero
  have l22 : pg θ 3 2 2 = 1 := by
    rw [hθ, pg_inv (by norm_num) hl, cholRec_first _ _ fun t ht => cls_v_ne ht le_rfl, g2]
    simp
  rw [zG_rec vMat wTr wSig vPhi (show 3 < 5 by norm_num)]
  simp only [cls_v_ne_opp, if_false, Finset.sum_const_zero, add_zero]
  rw [hsum fun s => pg θ 0 3 s * gamRow vMat wTr θ (stG vMat wTr wSig vPhi 5 θ ξ) (eg ξ) s]
  simp only [gamRow, aRow, p22, p32, p33, l22, cls_v_ne_opp, if_false, Finset.sum_const_zero, add_zero, sub_zero]
  simp [eg]

lemma stableLip_vPhi {K : ℕ} (k : ℕ) :
    StableLipAt 0 (vPhi k) (fun c : Fin k => momStar vMat wTr wSig vPhi wPsi K c) := by
  by_cases hk : k = 3
  · subst hk
    have : vPhi 3 = fun (m u : Fin 3 → ℝ) => 1 + relu (eg m 1) * eg u 0 := by
      funext m u
      simp [vPhi]
    rw [this]
    exact stableLipAt_add (stableLipAt_const 1)
      (stableLipAt_coef_mul (c := fun m : Fin 3 → ℝ => relu (eg m 1)) (momLipAt_lip_eg lip_relu 1) (stableLipAt_egn 0))
  · have : vPhi k = fun (_ : Fin k → ℝ) (_ : Fin k → ℝ) => (1 : ℝ) := by
      funext m u
      exact vPhi_one hk m u
    rw [this]
    exact stableLipAt_const 1

/-- The inputs and moments of the witness are Lipschitz-stable at the limit moments. -/
theorem witness_v_stableLip :
    (∀ k < 5, StableLipAt 0 (vPhi k) (fun c : Fin k => momStar vMat wTr wSig vPhi wPsi 5 c)) ∧
    (∀ b ≤ 5, StableLipAt 1 (wPsi b) (fun c : Fin b => momStar vMat wTr wSig vPhi wPsi 5 c)) :=
  ⟨fun k _ => stableLip_vPhi k, fun b _ => stableLip_psi b⟩

/-- The limit G-var of the degenerate use itself, instruction 3, is a standard Gaussian: E Z_3² = 1, the limit of
    ⟨g3²⟩_n by the rank-free theorem (`zG_v_three`: Z_3 = ξ_2, the pivot being 0 and the coefficient on instruction 2
    being 1). -/
theorem witness_v_limit :
    ∫ ξ, (zG vMat wTr wSig vPhi 5 (thetaStarG vMat wTr wSig vPhi wPsi 5 5) ξ ⟨3, by norm_num⟩) ^ 2 ∂(stdPi 5) = 1 := by
  simp_rw [zG_v_three, sq]
  simp [Programs.integral_coord_mul]

/-- The empirical variance of a vector with two distinct entries is positive. -/
lemma var_pos {n : ℕ} (hn : 1 ≤ n) (x : Fin n → ℝ) {i j : Fin n} (hij : x i ≠ x j) :
    0 < (∑ k, x k * x k) / n - ((∑ k, x k * 1) / n) ^ 2 := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  simp only [mul_one]
  set m := (∑ k, x k) / n with hm
  have hsum : ∑ k, x k = n * m := by
    rw [hm]
    field_simp
  have h1 : ∑ k, (x k - m) ^ 2 = ∑ k, x k * x k - n * m ^ 2 := by
    have : ∑ k, (x k - m) ^ 2 = ∑ k, x k * x k - 2 * m * ∑ k, x k + n * m ^ 2 := by
      have e : ∀ k, (x k - m) ^ 2 = x k * x k - 2 * m * x k + m ^ 2 := fun k => by ring
      simp_rw [e, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
      simp
    rw [this, hsum]
    ring
  have h2 : 0 < ∑ k, (x k - m) ^ 2 := by
    by_cases h : x i = m
    · have hj : x j - m ≠ 0 := sub_ne_zero.2 fun h' => hij (h.trans h'.symm)
      exact Finset.sum_pos' (fun k _ => sq_nonneg _) ⟨j, Finset.mem_univ _, by positivity⟩
    · have hi : x i - m ≠ 0 := sub_ne_zero.2 h
      exact Finset.sum_pos' (fun k _ => sq_nonneg _) ⟨i, Finset.mem_univ _, by positivity⟩
  have h3 : (∑ k, x k * x k) / n - m ^ 2 = (∑ k, (x k - m) ^ 2) / n := by
    rw [h1]
    field_simp
  rw [h3]
  positivity

lemma xin_v {n : ℕ} (G : Fin n → Fin 3 → ℝ) :
    xin (xM wSig vPhi wPsi) G 3 = fun j => 1 + relu (momF wPsi G 1) * G j 0 := by
  funext j
  simp [xin, xM, wSig, vPhi, eg]

/-- The empirical pivot of instruction 3 is nonzero when relu(m̂1) > 0 and g0 is not constant. -/
lemma empPivot_v_ne {n : ℕ} (hn : 1 ≤ n) (Ws : Idx 4 n → ℝ) {i j : Fin n}
    (hr : 0 < relu (momF wPsi (gvarsT vMat wTr (xM wSig vPhi wPsi) n 3 Ws) 1))
    (hg : gvarsT vMat wTr (xM wSig vPhi wPsi) n 3 Ws i 0 ≠ gvarsT vMat wTr (xM wSig vPhi wPsi) n 3 Ws j 0) :
    empPivot vMat wTr wSig vPhi wPsi n 3 Ws ≠ 0 := by
  set G := gvarsT vMat wTr (xM wSig vPhi wPsi) n 3 Ws with hG
  set r := relu (momF wPsi G 1) with hr'
  have hn' : (n : ℝ) ≠ 0 := by positivity
  have hx2 : xin (xM wSig vPhi wPsi) G 2 = fun _ => 1 := xin_one G (by norm_num) (vPhi_one (by norm_num))
  unfold empPivot
  rw [cholRec_v]
  refine (Real.sqrt_pos.2 ?_).ne'
  have e22 : Programs.GenX.empGram (xM wSig vPhi wPsi) G 2 2 = 1 := by
    simp [Programs.GenX.empGram, Programs.ip, hx2, hn']
  have e32 : Programs.GenX.empGram (xM wSig vPhi wPsi) G 3 2 = (∑ k, (1 + r * G k 0) * 1) / n := by
    simp [Programs.GenX.empGram, Programs.ip, hx2, xin_v, hr']
  have e33 : Programs.GenX.empGram (xM wSig vPhi wPsi) G 3 3 = (∑ k, (1 + r * G k 0) * (1 + r * G k 0)) / n := by
    simp [Programs.GenX.empGram, Programs.ip, xin_v, hr']
  rw [e22, e32, e33, Real.sqrt_one, div_one]
  exact var_pos hn (fun k => 1 + r * G k 0) (i := i) (j := j) fun h => hg (mul_left_cancel₀ hr.ne' (add_left_cancel h))

section Rows

variable {n : ℕ}

/-- The indicator of row r of block a. -/
def ind (a : Fin 4) (r : Fin n) (k : Idx 4 n) : ℝ := if k.1 = a ∧ k.2.1 = r then 1 else 0

lemma sum_ind (a : Fin 4) (r : Fin n) (w : Idx 4 n → ℝ) : ∑ k, w k * ind a r k = ∑ i, w (a, r, i) := by
  simp only [ind, Fintype.sum_prod_type]
  rw [Finset.sum_eq_single a (fun b _ hb => by simp [hb]) (by simp),
    Finset.sum_eq_single r (fun b _ hb => by simp [hb]) (by simp)]
  simp

/-- Two distinct rows of a block have different sums almost surely: their difference is a nondegenerate Gaussian. -/
lemma null_rows {r s : Fin n} (hrs : r ≠ s) (a : Fin 4) :
    matsLaw 4 n {w | ∑ i, w (a, r, i) = ∑ i, w (a, s, i)} = 0 := by
  set c : Idx 4 n → ℝ := fun k => ind a r k - ind a s k with hc
  have hmap := map_sum_gaussian (ι := Idx 4 n) c
  have hD : ∀ w : Idx 4 n → ℝ, ∑ k, w k * c k = ∑ i, w (a, r, i) - ∑ i, w (a, s, i) := by
    intro w
    simp only [hc, mul_sub, Finset.sum_sub_distrib, sum_ind]
  have hc0 : c (a, r, r) = 1 := by
    simp [hc, ind, hrs]
  have hv : 0 < ∑ k, c k ^ 2 :=
    lt_of_lt_of_le (by simp [hc0]) (Finset.single_le_sum (f := fun k => c k ^ 2) (fun k _ => sq_nonneg _)
      (Finset.mem_univ (a, r, r)))
  have hν : (∑ k, c k ^ 2).toNNReal ≠ 0 := by
    rw [Ne, Real.toNNReal_eq_zero, not_le]
    exact hv
  have := nullSingletonClass_gaussianReal (μ := 0) hν
  have hmeas : Measurable fun w : Idx 4 n → ℝ => ∑ k, w k * c k := by fun_prop
  have hset : {w : Idx 4 n → ℝ | ∑ i, w (a, r, i) = ∑ i, w (a, s, i)} = (fun w => ∑ k, w k * c k) ⁻¹' {0} := by
    ext w
    simp [hD, sub_eq_zero]
  rw [hset, ← Measure.map_apply hmeas (measurableSet_singleton 0)]
  have hmap' : (matsLaw 4 n).map (fun w => ∑ k, w k * c k) = gaussianReal 0 (∑ k, c k ^ 2).toNNReal := hmap
  rw [hmap']
  exact measure_singleton 0

end Rows

/-- P(empirical pivot of instruction 3 ≠ 0) ≥ P(Z0 ∈ (1, 2)) > 0 for every n ≥ 2: relu(m̂1) > 0 on that event and g0
    is not constant almost surely. -/
lemma pivot_v_ge {n : ℕ} (hn : 2 ≤ n) :
    gaussianReal 0 1 (Set.Ioo 1 2) ≤ matsLaw 4 n {Ws | empPivot vMat wTr wSig vPhi wPsi n 3 Ws ≠ 0} := by
  have hn1 : 1 ≤ n := by omega
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 (by exact_mod_cast hn1)
  rw [← prob_Zv hn1 (vMat 0) measurableSet_Ioo]
  refine measure_mono_ae ?_
  have hnull := null_rows (n := n) (a := vMat 0) (r := ⟨0, hn1⟩) (s := ⟨1, hn⟩) (by simp [Fin.ext_iff])
  filter_upwards [measure_eq_zero_iff_ae_notMem.1 hnull] with Ws hW hZ
  have hZ1 : 1 < Zv n (vMat 0) Ws := hZ.1
  have hm := momHat (n := n) (mat := vMat) (φ := vPhi) (a := 0) (by norm_num) (vPhi_one (by norm_num)) Ws
  have hr : 0 < relu (momF wPsi (gvarsT vMat wTr (xM wSig vPhi wPsi) n 3 Ws) 1) := by
    rw [zero_add] at hm
    rw [hm]
    exact lt_max_of_lt_left (div_pos (by linarith) hs)
  have hg0 := g_col (n := n) (mat := vMat) (φ := vPhi) (a := 0) (by norm_num) (vPhi_one (by norm_num)) Ws ⟨0, hn1⟩
  have hg1 := g_col (n := n) (mat := vMat) (φ := vPhi) (a := 0) (by norm_num) (vPhi_one (by norm_num)) Ws ⟨1, hn⟩
  refine empPivot_v_ne hn1 Ws (i := ⟨0, hn1⟩) (j := ⟨1, hn⟩) hr ?_
  show gvarsT vMat wTr (xM wSig vPhi wPsi) n 3 Ws ⟨0, hn1⟩ ⟨0, by norm_num⟩
    ≠ gvarsT vMat wTr (xM wSig vPhi wPsi) n 3 Ws ⟨1, hn⟩ ⟨0, by norm_num⟩
  rw [hg0, hg1]
  intro h
  exact hW (mul_right_cancel₀ (by positivity) h)

/-- **`RankStableG` fails** at a program covered by the rank-free theorem, with a nonzero limit: the pivot
    event has probability ≥ P(Z ∈ (1, 2)) at every width. -/
theorem witness_v_not_rankStableG : ¬ RankStableG vMat wTr wSig vPhi wPsi 5 := by
  intro h
  have h34 := h 3 4 (by norm_num) (by norm_num) (Fin.ext (by simp [vMat])) pivot_v_zero
  obtain ⟨n, hn1, hn2⟩ := ((h34.eventually (gt_mem_nhds gauss_Ioo_pos)).and (eventually_ge_atTop 2)).exists
  exact absurd (pivot_v_ge hn2) (not_le.2 hn1)

/-- **A nonzero-limit witness against `RankStableG`**, covered by `netsor_moment_master_stable_as`. -/
theorem witness_rank_fails :
    ¬ RankStableG vMat wTr wSig vPhi wPsi 5 ∧
    ((∀ k < 5, StableLipAt 0 (vPhi k) (fun c : Fin k => momStar vMat wTr wSig vPhi wPsi 5 c)) ∧
      (∀ b ≤ 5, StableLipAt 1 (wPsi b) (fun c : Fin b => momStar vMat wTr wSig vPhi wPsi 5 c))) ∧
    ∫ ξ, (zG vMat wTr wSig vPhi 5 (thetaStarG vMat wTr wSig vPhi wPsi 5 5) ξ ⟨3, by norm_num⟩) ^ 2 ∂(stdPi 5) = 1 :=
  ⟨witness_v_not_rankStableG, witness_v_stableLip, witness_v_limit⟩

end Fail

end TensorEngine.ProgramsAS.Witness
