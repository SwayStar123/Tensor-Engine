/- General NETSOR⊤, part (II), finite-n algebra: lookups in parameter arrays and row states, the Gram-Schmidt
   expansions dir_k = (1/L_kk) (x̃^k − Σ L_ku dir_u), and the coordinates of the new G-var `newCoord`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.General.Algebra
import TensorEngine.Proofs.Programs.OddGauss

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) {n : ℕ}

/-! ### Lookups -/

section Lookup

variable {k : ℕ}

lemma pg_growP_old (θ : ParG k) (r : Fin (k + 1) → Fin 4 → ℝ) (q : Fin 4) {s t : ℕ} (hs : s < k) (ht : t < k) :
    pg (growP θ r) q s t = pg θ q s t := by
  unfold pg growP
  rw [dif_pos (hs.trans (Nat.lt_succ_self k)), dif_pos (ht.trans (Nat.lt_succ_self k)), dif_pos hs, dif_pos ht]
  have e1 : (⟨s, hs.trans (Nat.lt_succ_self k)⟩ : Fin (k + 1)) = Fin.castSucc ⟨s, hs⟩ := rfl
  have e2 : (⟨t, ht.trans (Nat.lt_succ_self k)⟩ : Fin (k + 1)) = Fin.castSucc ⟨t, ht⟩ := rfl
  rw [e1, e2, Fin.snoc_castSucc, Fin.snoc_castSucc]

lemma pg_growP_pad (θ : ParG k) (r : Fin (k + 1) → Fin 4 → ℝ) (q : Fin 4) {s : ℕ} (hs : s < k) :
    pg (growP θ r) q s k = 0 := by
  unfold pg growP
  rw [dif_pos (hs.trans (Nat.lt_succ_self k)), dif_pos (Nat.lt_succ_self k)]
  have e1 : (⟨s, hs.trans (Nat.lt_succ_self k)⟩ : Fin (k + 1)) = Fin.castSucc ⟨s, hs⟩ := rfl
  have e2 : (⟨k, Nat.lt_succ_self k⟩ : Fin (k + 1)) = Fin.last k := rfl
  rw [e1, e2, Fin.snoc_castSucc, Fin.snoc_last]
  rfl

lemma pg_growP_new (θ : ParG k) (r : Fin (k + 1) → Fin 4 → ℝ) (q : Fin 4) {t : ℕ} (ht : t < k + 1) :
    pg (growP θ r) q k t = r ⟨t, ht⟩ q := by
  unfold pg growP
  rw [dif_pos (Nat.lt_succ_self k), dif_pos ht]
  have e1 : (⟨k, Nat.lt_succ_self k⟩ : Fin (k + 1)) = Fin.last k := rfl
  rw [e1, Fin.snoc_last]

lemma restP_growP (θ : ParG k) (r : Fin (k + 1) → Fin 4 → ℝ) : restP (growP θ r) = θ := by
  funext s t
  simp only [restP, growP, Fin.snoc_castSucc]

lemma pg_restP (θ : ParG (k + 1)) (q : Fin 4) {s t : ℕ} (hs : s < k) (ht : t < k) :
    pg (restP θ) q s t = pg θ q s t := by
  unfold pg restP
  rw [dif_pos hs, dif_pos ht, dif_pos (hs.trans (Nat.lt_succ_self k)), dif_pos (ht.trans (Nat.lt_succ_self k))]
  rfl

lemma sg_snoc_lt (S : Fin k → Fin 2 → ℝ) (v : Fin 2 → ℝ) (q : Fin 2) {s : ℕ} (hs : s < k) :
    sg (Fin.snoc (α := fun _ => Fin 2 → ℝ) S v) q s = sg S q s := by
  unfold sg
  rw [dif_pos (hs.trans (Nat.lt_succ_self k)), dif_pos hs]
  have e1 : (⟨s, hs.trans (Nat.lt_succ_self k)⟩ : Fin (k + 1)) = Fin.castSucc ⟨s, hs⟩ := rfl
  rw [e1, Fin.snoc_castSucc]

lemma sg_snoc_last (S : Fin k → Fin 2 → ℝ) (v : Fin 2 → ℝ) (q : Fin 2) :
    sg (Fin.snoc (α := fun _ => Fin 2 → ℝ) S v) q k = v q := by
  unfold sg
  rw [dif_pos (Nat.lt_succ_self k)]
  have e1 : (⟨k, Nat.lt_succ_self k⟩ : Fin (k + 1)) = Fin.last k := rfl
  rw [e1, Fin.snoc_last]

lemma sg_of_lt (S : Fin k → Fin 2 → ℝ) (q : Fin 2) (s : Fin k) : sg S q s = S s q := by
  unfold sg
  rw [dif_pos s.isLt]

lemma eg_init (e : Fin (k + 1) → ℝ) {s : ℕ} (hs : s < k) : eg (Fin.init e) s = eg e s := by
  unfold eg
  rw [dif_pos hs, dif_pos (hs.trans (Nat.lt_succ_self k))]
  rfl

lemma eg_last (e : Fin (k + 1) → ℝ) : eg e k = e (Fin.last k) := by
  unfold eg
  rw [dif_pos (Nat.lt_succ_self k)]
  rfl

lemma eg_of_lt (e : Fin k → ℝ) (s : Fin k) : eg e s = e s := by
  unfold eg
  rw [dif_pos s.isLt]

lemma eg_lip (j : ℕ) (u v : Fin k → ℝ) : |eg u j - eg v j| ≤ 1 * ‖u - v‖ := by
  unfold eg
  split_ifs with h
  · rw [one_mul, ← Pi.sub_apply, ← Real.norm_eq_abs]
    exact norm_le_pi_norm (u - v) ⟨j, h⟩
  · simp

lemma continuous_eg (j : ℕ) : Continuous fun u : Fin k → ℝ => eg u j :=
  (LipschitzWith.of_dist_le_mul (K := 1) fun u v => by
    rw [Real.dist_eq, dist_eq_norm, NNReal.coe_one]
    exact eg_lip j u v).continuous

/-- Flipping one coordinate r of the row leaves every other coordinate. -/
lemma eg_flipA_ne (r : Fin k) (ξ : Fin k → ℝ) {s : ℕ} (hs : s ≠ r) : eg (flipA {r} ξ) s = eg ξ s := by
  unfold eg
  split_ifs with h
  · simp only [flipA, Finset.mem_singleton, Fin.ext_iff, hs, ↓reduceIte]
  · rfl

end Lookup

/-! ### Congruence of the row formulas -/

lemma aRow_congr {k m k' m' : ℕ} {θ : ParG m} {θ' : ParG m'} {S : Fin k → Fin 2 → ℝ} {S' : Fin k' → Fin 2 → ℝ}
    {e e' : ℕ → ℝ} {s : ℕ} (hθ : ∀ t < s, pg θ 1 s t = pg θ' 1 s t) (hS : ∀ t < s, sg S 1 t = sg S' 1 t)
    (he : e s = e' s) : aRow mat tr θ S e s = aRow mat tr θ' S' e' s := by
  unfold aRow
  rw [he]
  congr 1
  refine sum_congr rfl fun t _ => ?_
  rw [hθ t t.isLt, hS t t.isLt]

lemma gamRow_congr {k m k' m' : ℕ} {θ : ParG m} {θ' : ParG m'} {S : Fin k → Fin 2 → ℝ} {S' : Fin k' → Fin 2 → ℝ}
    {e e' : ℕ → ℝ} {s : ℕ} (hθ : ∀ t ≤ s, ∀ q, pg θ q s t = pg θ' q s t) (hS : ∀ t < s, sg S 1 t = sg S' 1 t)
    (he : e s = e' s) : gamRow mat tr θ S e s = gamRow mat tr θ' S' e' s := by
  unfold gamRow
  rw [aRow_congr mat tr (fun t ht => hθ t ht.le 1) hS he, hθ s le_rfl 3, hθ s le_rfl 0]
  congr 2
  refine sum_congr rfl fun t _ => ?_
  rw [hθ t t.isLt.le 2, hS t t.isLt]

/-! ### Gram-Schmidt expansions (any class map) -/

section GSExp

variable {N : ℕ} (c : ℕ → Fin N) (x : ℕ → Fin n → ℝ)

lemma gsRes_apply_eq (k : ℕ) (i : Fin n) :
    gsRes c x k i = x k i - ∑ u : Fin k, if c u = c k then
      cholRec c (fun a b => ip (x a) (x b)) k u * gsDir c x u i else 0 := by
  unfold gsRes
  rw [Pi.sub_apply, Finset.sum_apply, sum_range (fun u => (gsCoef c x k u • gsDir c x u) i)]
  congr 1
  refine sum_congr rfl fun u _ => ?_
  rw [Pi.smul_apply, smul_eq_mul]
  by_cases hm : c u = c k
  · rw [if_pos hm, (gs_chol c x k).1 u u.isLt]
  · rw [if_neg hm, gsCoef_of_ne c x hm, zero_mul]

lemma gsDir_apply_eq (k : ℕ) (i : Fin n) :
    gsDir c x k i = (cholRec c (fun a b => ip (x a) (x b)) k k)⁻¹ * gsRes c x k i := by
  rw [gsDir_eq, Pi.smul_apply, smul_eq_mul, (gs_chol c x k).2]

lemma gsRes_eq_mul (k : ℕ) (i : Fin n) :
    gsRes c x k i = cholRec c (fun a b => ip (x a) (x b)) k k * gsDir c x k i := by
  rw [gsRes_eq c x k, Pi.smul_apply, smul_eq_mul, (gs_chol c x k).2]

/-- (1/n) Σ_j w_j res_s,j = (1/n) Σ_j w_j x_s,j − Σ_(u<s, same class) L_su (1/n) Σ_j w_j dir_u,j. -/
lemma avg_res (s : ℕ) (w : Fin n → ℝ) :
    (∑ j, w j * gsRes c x s j) / n = (∑ j, w j * x s j) / n
      - ∑ u : Fin s, if c u = c s then
          cholRec c (fun a b => ip (x a) (x b)) s u * ((∑ j, w j * gsDir c x u j) / n) else 0 := by
  simp_rw [gsRes_apply_eq c x s, mul_sub, sum_sub_distrib, sub_div, mul_sum]
  congr 1
  rw [sum_comm, sum_div]
  refine sum_congr rfl fun u _ => ?_
  by_cases hm : c u = c s
  · simp only [if_pos hm, mul_sum, sum_div]
    exact sum_congr rfl fun j _ => by ring
  · simp [if_neg hm]

lemma gsDir_zero_of_nrm {k : ℕ} (h : gsNrm c x k = 0) (i : Fin n) : gsDir c x k i = 0 := by
  rw [gsDir_of_nrm_zero c x h, Pi.zero_apply]

end GSExp

/-! ### The new G-var in terms of the answers -/

lemma dot_qd_mul_qd {k : ℕ} (G : Fin n → Fin k → ℝ) (v : Fin n → ℝ) (s t : ℕ) (i : Fin n) :
    dot v (qd (cls mat tr) σ φ G s) * qd (cls mat tr) σ φ G t i
      = (∑ j, v j * gsDir (cls mat tr) (xin σ φ G) s j) / n * gsDir (cls mat tr) (xin σ φ G) t i := by
  simp only [dot, qd, Pi.smul_apply, smul_eq_mul]
  rw [div_eq_mul_inv, ← inv_sqrt_mul_self, sum_mul, sum_mul, sum_mul]
  exact sum_congr rfl fun j _ => by ring

lemma newCoord_apply {k : ℕ} (G : Fin n → Fin k → ℝ) (a : ℕ → Fin n → ℝ) (i : Fin n) :
    newCoord mat tr σ φ G a i = ∑ s : Fin (k + 1), cholRec (cls mat tr) (empGram σ φ G) k s *
      (a s i + ∑ t : Fin s, if cls mat tr t = oppClass mat tr s then
        (∑ j, a t j * gsDir (cls mat tr) (xin σ φ G) s j) / n * gsDir (cls mat tr) (xin σ φ G) t i else 0) := by
  unfold newCoord gam
  rw [Finset.sum_apply]
  refine sum_congr rfl fun s _ => ?_
  simp only [Pi.smul_apply, smul_eq_mul, Pi.add_apply, Finset.sum_apply]
  congr 2
  refine sum_congr rfl fun t _ => ?_
  split_ifs
  · rw [Pi.smul_apply, smul_eq_mul, dot_qd_mul_qd]
  · rfl

/-- The projected column Π_c e in coordinates. -/
lemma projOut_apply {k : ℕ} (G : Fin n → Fin k → ℝ) (c : Fin (2 * M)) (e : Fin n → ℝ) (i : Fin n) :
    projOut mat tr σ φ G c k e i = e i - ∑ t : Fin k, if cls mat tr t = c then
      (∑ j, gsDir (cls mat tr) (xin σ φ G) t j * e j) / n * gsDir (cls mat tr) (xin σ φ G) t i else 0 := by
  unfold projOut
  rw [Pi.sub_apply, Finset.sum_apply]
  congr 1
  refine sum_congr rfl fun t _ => ?_
  split_ifs
  · rw [Pi.smul_apply, smul_eq_mul, dot_comm, dot_qd_mul_qd]
    simp_rw [mul_comm (e _)]
  · rfl

end TensorEngine.Programs
