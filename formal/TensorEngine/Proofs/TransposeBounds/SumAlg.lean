/- The algebra of P51 §4.5 on the resampled program: the joint directions of a site's consumers, the fresh columns,
   the decomposition of z = √N Σ_{k∈S} g^k, and the identities for its parts against the joint forward span H. -/
import TensorEngine.Proofs.TransposeBounds.Joint

open Finset
open TensorEngine.Programs (dot cls)
open TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.TransposeBounds

variable {M N K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : InMap)

/-- D = Σ_{k∈S} ‖x_k‖², the site's input energy. -/
def siteD (S : Finset (Fin K)) (G : Fin N → Fin K → ℝ) : ℝ := ∑ k ∈ S, ∑ i, xin X G k i ^ 2

/-- ‖crop_d z‖², z = √N Σ_{k∈S} g^k. -/
def siteZ (d : ℕ) (S : Finset (Fin K)) (G : Fin N → Fin K → ℝ) : ℝ :=
  ∑ j : Fin N, if (j : ℕ) < d then (√N * ∑ k ∈ S, colOf G k j) ^ 2 else 0

/-- The site's bands on the G-vars G: (1 − ε) D ≤ ‖z‖²/d ≤ (1 + R + ε) D, and for every vector y = x_a that every
    consumer reads forward, ⟨y, crop_d z⟩² ≤ (1 − (1 − ε)/(1 + R)) ‖y‖² ‖crop_d z‖². -/
def SiteOK (ε R : ℝ) (d : ℕ) (S : Finset (Fin K)) (G : Fin N → Fin K → ℝ) : Prop :=
  (1 - ε) * siteD X S G ≤ siteZ d S G / d ∧ siteZ d S G / d ≤ (1 + R + ε) * siteD X S G ∧
    ∀ a : ℕ, (∀ k ∈ S, ∃ f < K, mat f = mat k ∧ tr f = false ∧ xin X G f = xin X G a) →
      (∑ j : Fin N, if (j : ℕ) < d then xin X G a j * (√N * ∑ k ∈ S, colOf G k j) else 0) ^ 2
        ≤ (1 - (1 - ε) / (1 + R)) * (∑ j, xin X G a j ^ 2) * siteZ d S G

/-! ### Euclidean norm inequalities -/

/-- Minkowski for the Euclidean norm on a finite index set. -/
lemma sqrt_sum_sq_add_le {ι : Type*} (s : Finset ι) (a b : ι → ℝ) :
    √(∑ i ∈ s, (a i + b i) ^ 2) ≤ √(∑ i ∈ s, a i ^ 2) + √(∑ i ∈ s, b i ^ 2) := by
  have hA : 0 ≤ ∑ i ∈ s, a i ^ 2 := sum_nonneg fun i _ => sq_nonneg _
  have hB : 0 ≤ ∑ i ∈ s, b i ^ 2 := sum_nonneg fun i _ => sq_nonneg _
  have hab := Real.sum_mul_le_sqrt_mul_sqrt s a b
  refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
  have h : ∑ i ∈ s, (a i + b i) ^ 2 = ∑ i ∈ s, a i ^ 2 + 2 * ∑ i ∈ s, a i * b i + ∑ i ∈ s, b i ^ 2 := by
    rw [mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  rw [h, add_sq, Real.sq_sqrt hA, Real.sq_sqrt hB]
  nlinarith

/-- Minkowski for a finite sum of vectors. -/
lemma sqrt_sum_sq_sum_le {ι : Type*} (s : Finset ι) (v : ι → Fin N → ℝ) :
    √(∑ j, (∑ k ∈ s, v k j) ^ 2) ≤ ∑ k ∈ s, √(∑ j, v k j ^ 2) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih =>
    simp only [sum_insert ha]
    exact (sqrt_sum_sq_add_le univ (v a) fun j => ∑ k ∈ s, v k j).trans (add_le_add_right ih _)

/-- √x ≤ b √y from x ≤ b² y. -/
lemma sqrt_le_mul_sqrt {x y b : ℝ} (hb : 0 ≤ b) (h : x ≤ b ^ 2 * y) : √x ≤ b * √y :=
  calc √x ≤ √(b ^ 2 * y) := Real.sqrt_le_sqrt h
    _ = b * √y := by rw [Real.sqrt_mul (sq_nonneg b), Real.sqrt_sq hb]

/-- m + 4√(mu) + 4u = (√m + 2√u)². -/
lemma band_sq {m u : ℝ} (hm : 0 ≤ m) (hu : 0 ≤ u) :
    m + 4 * √(m * u) + 4 * u = (√m + 2 * √u) ^ 2 := by
  rw [Real.sqrt_mul hm, add_sq, mul_pow, Real.sq_sqrt hm, Real.sq_sqrt hu]
  ring

/-- The aggregate of the per-consumer bounds (√m_k + c√u) ‖x_k‖ against the energy Σ ‖x_k‖². -/
lemma agg_le {ι : Type*} (S : Finset ι) (m ξ : ι → ℝ) {u c : ℝ} {J : ℕ} (hm : ∀ k, 0 ≤ m k) (hu : 0 ≤ u)
    (hc : 0 ≤ c) (hJ : S.card ≤ J) :
    ∑ k ∈ S, (√(m k) + c * √u) * ξ k ≤ (√(∑ k ∈ S, m k) + c * √(J * u)) * √(∑ k ∈ S, ξ k ^ 2) := by
  have h1 := Real.sum_mul_le_sqrt_mul_sqrt S (fun k => √(m k) + c * √u) ξ
  have h2 := sqrt_sum_sq_add_le S (fun k => √(m k)) (fun _ => c * √u)
  have h3 : ∑ k ∈ S, √(m k) ^ 2 = ∑ k ∈ S, m k := sum_congr rfl fun k _ => Real.sq_sqrt (hm k)
  have h4 : √(∑ _k ∈ S, (c * √u) ^ 2) ≤ c * √(J * u) :=
    calc √(∑ _k ∈ S, (c * √u) ^ 2) = √(S.card * (c ^ 2 * u)) := by
          rw [sum_const, nsmul_eq_mul, mul_pow, Real.sq_sqrt hu]
      _ ≤ √(c ^ 2 * (J * u)) := by
          refine Real.sqrt_le_sqrt ?_
          have hJ' : (S.card : ℝ) ≤ J := by exact_mod_cast hJ
          nlinarith [mul_nonneg (sub_nonneg.2 hJ') (mul_nonneg (sq_nonneg c) hu)]
      _ = c * √(J * u) := by rw [Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc]
  beta_reduce at h1 h2
  rw [h3] at h2
  exact h1.trans (mul_le_mul_of_nonneg_right (h2.trans (add_le_add le_rfl h4)) (Real.sqrt_nonneg _))

/-! ### Projections -/

/-- A Gram-event-free projection onto orthonormal-or-zero vectors: ‖Q Ξ c‖² ≤ 9 u ‖c‖². -/
lemma projQ_gram_le {F : Finset (Fin K)} {q : Fin K → Fin N → ℝ}
    (hon : ∀ t ∈ F, ∀ t' ∈ F, ∑ i, q t i * q t' i = if t = t' ∧ q t ≠ 0 then 1 else 0) {u : ℝ}
    (hcap : (F.card : ℝ) ≤ u) {r : ℕ} (Ξ : Fin N → Fin r → ℝ)
    (h : ¬ GramBad (4 * √(F.card * u) + 4 * u) (projQ F q) Ξ) (c : Fin r → ℝ) :
    ∑ i, (∑ j, projQ F q i j * ∑ l, Ξ j l * c l) ^ 2 ≤ 9 * u * ∑ l, c l ^ 2 := by
  obtain ⟨-, -, D', hD', htr⟩ := isProjLe_projQ hon
  have hu : 0 ≤ u := (Nat.cast_nonneg _).trans hcap
  have h' := (abs_le.1 (not_lt.1 (not_exists.1 h c))).2
  rw [htr] at h'
  have hD : (D' : ℝ) ≤ u := (Nat.cast_le.2 hD').trans hcap
  have hs : √(F.card * u) ≤ u :=
    Real.sqrt_le_iff.2 ⟨hu, by nlinarith [mul_le_mul_of_nonneg_right hcap hu]⟩
  have hS : 0 ≤ ∑ l, c l ^ 2 := sum_nonneg fun l _ => sq_nonneg _
  nlinarith [mul_le_mul_of_nonneg_right hD hS, mul_le_mul_of_nonneg_right hs hS]

/-- The Gram event of the complement projection, read through its trace. -/
lemma projC_gram {F : Finset (Fin K)} {q : Fin K → Fin N → ℝ} {d : ℕ}
    (hon : ∀ t ∈ F, ∀ t' ∈ F, ∑ i, q t i * q t' i = if t = t' ∧ q t ≠ 0 then 1 else 0) (hdN : d ≤ N)
    {β : ℝ} {r : ℕ} (Ξ : Fin N → Fin r → ℝ) (h : ¬ GramBad β (projC F q d) Ξ) (c : Fin r → ℝ) :
    |∑ i, (∑ j, projC F q d i j * ∑ l, Ξ j l * c l) ^ 2
        - ((d : ℝ) - ((F.filter fun t => q t ≠ 0).card : ℝ)) * ∑ l, c l ^ 2| ≤ β * ∑ l, c l ^ 2 := by
  have h' := not_lt.1 (not_exists.1 h c)
  rwa [projC_trace hon, Fin.card_filter_val_lt, min_eq_right hdN] at h'

/-- P + Q is the crop to the first d coordinates. -/
lemma crop_split (F : Finset (Fin K)) (q : Fin K → Fin N → ℝ) (d : ℕ) (v : Fin N → ℝ) (i : Fin N) :
    ∑ j, projC F q d i j * v j + ∑ j, projQ F q i j * v j = if (i : ℕ) < d then v i else 0 := by
  rw [← sum_add_distrib]
  simp_rw [← add_mul, projC_add_projQ]
  by_cases hi : (i : ℕ) < d
  · simp [hi]
  · simp [hi]

/-- A vector supported below d and killed by P is fixed by Q. -/
lemma projQ_fix {F : Finset (Fin K)} {q : Fin K → Fin N → ℝ} {d : ℕ} {v : Fin N → ℝ}
    (hv : ∀ i : Fin N, d ≤ (i : ℕ) → v i = 0) (hP : ∀ i, ∑ j, projC F q d i j * v j = 0) (i : Fin N) :
    ∑ j, projQ F q i j * v j = v i := by
  have h := crop_split F q d v i
  rw [hP i, zero_add] at h
  rw [h]
  split_ifs with hi
  · rfl
  · exact (hv i (not_lt.1 hi)).symm

/-- Q applied to a vector, as a combination of the q_t. -/
lemma projQ_apply (F : Finset (Fin K)) (q : Fin K → Fin N → ℝ) (y : Fin N → ℝ) (j : Fin N) :
    ∑ i, projQ F q j i * y i = ∑ t ∈ F, (∑ i, q t i * y i) * q t j := by
  simp only [projQ, sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun t _ => sum_congr rfl fun i _ => by ring

/-- P kills every combination of vectors it kills. -/
lemma sum_comb_zero {F : Finset (Fin K)} {q : Fin K → Fin N → ℝ} (P : Fin N → Fin N → ℝ) (β : Fin K → ℝ)
    (i : Fin N) (h : ∀ t ∈ F, ∑ j, P i j * q t j = 0) : ∑ j, P i j * ∑ t ∈ F, β t * q t j = 0 := by
  simp only [mul_sum]
  rw [sum_comm]
  refine sum_eq_zero fun t ht => ?_
  calc ∑ j, P i j * (β t * q t j) = β t * ∑ j, P i j * q t j := by
        rw [mul_sum]
        exact sum_congr rfl fun j _ => by ring
    _ = 0 := by rw [h t ht, mul_zero]

/-- A matrix applied to a difference and sum of sums of vectors. -/
lemma lin_comb {ι : Type*} (s : Finset ι) (Mx : Fin N → Fin N → ℝ) (i : Fin N) (a : Fin N → ℝ)
    (r p : ι → Fin N → ℝ) :
    ∑ j, Mx i j * (a j - ∑ k ∈ s, r k j + ∑ k ∈ s, p k j)
      = ∑ j, Mx i j * a j - ∑ k ∈ s, ∑ j, Mx i j * r k j + ∑ k ∈ s, ∑ j, Mx i j * p k j := by
  have h1 : ∑ j, Mx i j * ∑ k ∈ s, r k j = ∑ k ∈ s, ∑ j, Mx i j * r k j := by
    simp only [mul_sum]
    exact sum_comm
  have h2 : ∑ j, Mx i j * ∑ k ∈ s, p k j = ∑ k ∈ s, ∑ j, Mx i j * p k j := by
    simp only [mul_sum]
    exact sum_comm
  rw [← h1, ← h2, ← sum_sub_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun j _ => by ring

/-- A symmetric matrix moves across the dot product. -/
lemma sum_mul_symm (Mx : Fin N → Fin N → ℝ) (hs : ∀ i j, Mx i j = Mx j i) (y z : Fin N → ℝ) :
    ∑ i, y i * ∑ j, Mx i j * z j = ∑ j, z j * ∑ i, Mx j i * y i := by
  simp only [mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun j _ => sum_congr rfl fun i _ => ?_
  rw [hs i j]
  ring

/-- Independent sums: at most one nonzero term. -/
lemma sq_sum_ite {ι : Type*} (s : Finset ι) (P : ι → Prop) [DecidablePred P] (h : ι → ℝ)
    (hu : ∀ k ∈ s, ∀ k' ∈ s, P k → P k' → k = k') :
    (∑ k ∈ s, if P k then h k else 0) ^ 2 = ∑ k ∈ s, if P k then h k ^ 2 else 0 := by
  by_cases hex : ∃ k ∈ s, P k
  · obtain ⟨k0, hk0, hP⟩ := hex
    have hne : ∀ k ∈ s, k ≠ k0 → ¬ P k := fun k hk hne hPk => hne (hu k hk k0 hk0 hPk hP)
    rw [sum_eq_single_of_mem k0 hk0 fun k hk hk' => ite_eq_right (hne k hk hk'),
      sum_eq_single_of_mem k0 hk0 fun k hk hk' => ite_eq_right (hne k hk hk'), ite_eq_left hP, ite_eq_left hP]
  · have hex' : ∀ k ∈ s, ¬ P k := fun k hk hp => hex ⟨k, hk, hp⟩
    rw [sum_eq_zero fun k hk => ite_eq_right (hex' k hk), sum_eq_zero fun k hk => ite_eq_right (hex' k hk)]
    ring

/-- A vector orthogonal to every direction of a class up to a is orthogonal to the input a. -/
lemma dot_xin_of_dot_qd {C : ℕ} (c : ℕ → Fin C) (G : Fin N → Fin K → ℝ) (r : Fin N → ℝ) (a : ℕ)
    (h : ∀ s ≤ a, c s = c a → ∑ j, r j * qd c X G s j = 0) : ∑ j, r j * xin X G a j = 0 := by
  have hxj : ∀ j, xin X G a j = ∑ s : Fin (a + 1),
      if c s = c a then dot (qd c X G s) (xin X G a) * qd c X G s j else 0 := by
    intro j
    conv_lhs => rw [xin_span_of c X G a]
    simp only [Finset.sum_apply, apply_ite (fun v : Fin N → ℝ => v j), Pi.smul_apply, smul_eq_mul,
      Pi.zero_apply]
  calc ∑ j, r j * xin X G a j
      = ∑ j, ∑ s : Fin (a + 1), r j * (if c s = c a then dot (qd c X G s) (xin X G a) * qd c X G s j else 0) := by
        simp_rw [hxj, mul_sum]
    _ = ∑ s : Fin (a + 1), ∑ j, r j * (if c s = c a then dot (qd c X G s) (xin X G a) * qd c X G s j else 0) :=
        sum_comm
    _ = 0 := sum_eq_zero fun s _ => by
        by_cases hs : c s = c a
        · simp only [ite_eq_left hs]
          calc ∑ j, r j * (dot (qd c X G s) (xin X G a) * qd c X G s j)
              = dot (qd c X G s) (xin X G a) * ∑ j, r j * qd c X G s j := by
                rw [mul_sum]
                exact sum_congr rfl fun j _ => by ring
            _ = 0 := by rw [h s (Nat.lt_succ_iff.1 s.isLt) hs, mul_zero]
        · simp [hs]

/-! ### The joint directions of a site's consumers -/

/-- The matrix of a use in S is a consumer. -/
lemma mat_mem_consumers {S : Finset (Fin K)} {k : Fin K} (hk : k ∈ S) : mat k ∈ consumers mat S :=
  mem_image_of_mem _ hk

/-- Membership in the uses of a set of matrices. -/
lemma mem_usesC {C : Finset (Fin M)} {b : Bool} {t : Fin K} :
    t ∈ usesC mat tr C b K ↔ mat t ∈ C ∧ tr t = b := by
  simp [usesC]

/-- The joint class 0 holds exactly the forward uses of the consumers. -/
lemma jcls_eq_zero_iff (C : Finset (Fin M)) (t : ℕ) : jcls mat tr C t = 0 ↔ mat t ∈ C ∧ tr t = false := by
  unfold jcls
  split_ifs with h
  · simp [h]
  · exact ⟨fun h0 => absurd h0 (by decide), fun h' => absurd h' h⟩

variable (G : Fin N → Fin K → ℝ)

/-- The joint directions of the forward uses are orthonormal or zero. -/
lemma joint_orthon (C : Finset (Fin M)) :
    ∀ t ∈ usesC mat tr C false K, ∀ t' ∈ usesC mat tr C false K,
      ∑ i, qd (jcls mat tr C) X G t i * qd (jcls mat tr C) X G t' i
        = if t = t' ∧ qd (jcls mat tr C) X G t ≠ 0 then 1 else 0 := by
  intro t ht t' ht'
  have hc : jcls mat tr C t = jcls mat tr C t' :=
    ((jcls_eq_zero_iff mat tr C t).2 ((mem_usesC mat tr).1 ht)).trans
      ((jcls_eq_zero_iff mat tr C t').2 ((mem_usesC mat tr).1 ht')).symm
  simpa only [Fin.val_inj] using qd_orthon_of (jcls mat tr C) X G hc

/-- The joint directions of the forward uses are supported below d. -/
lemma joint_support {C : Finset (Fin M)} {d : ℕ}
    (hpF : ∀ w ∈ C, ∀ t < K, mat t = w → tr t = false → ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0) :
    ∀ t ∈ usesC mat tr C false K, ∀ i : Fin N, d ≤ (i : ℕ) → qd (jcls mat tr C) X G t i = 0 := by
  intro t ht i hi
  refine qd_support_of (jcls mat tr C) X G (fun i : Fin N => d ≤ (i : ℕ)) t ?_ i hi
  intro a hat hc i hi
  have hcl := (jcls_eq_zero_iff mat tr C a).1
    (hc.trans ((jcls_eq_zero_iff mat tr C t).2 ((mem_usesC mat tr).1 ht)))
  exact hpF _ hcl.1 a (lt_of_le_of_lt hat t.isLt) rfl hcl.2 i hi

/-- P_H kills the input of every forward use of a consumer. -/
lemma joint_kill_xin {C : Finset (Fin M)} {d : ℕ}
    (hpF : ∀ w ∈ C, ∀ t < K, mat t = w → tr t = false → ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0)
    {a : Fin K} (ha : a ∈ usesC mat tr C false K) (i : Fin N) :
    ∑ j, projC (usesC mat tr C false K) (fun t => qd (jcls mat tr C) X G t) d i j * xin X G a j = 0 := by
  refine dot_xin_of_dot_qd X (jcls mat tr C) G _ a fun s hs hc => ?_
  have hsK : s < K := lt_of_le_of_lt hs a.isLt
  have hmem : (⟨s, hsK⟩ : Fin K) ∈ usesC mat tr C false K :=
    (mem_usesC mat tr).2 ((jcls_eq_zero_iff mat tr C s).1
      (hc.trans ((jcls_eq_zero_iff mat tr C a).2 ((mem_usesC mat tr).1 ha))))
  exact projC_q (joint_orthon mat tr X G C) (joint_support mat tr X G hpF) hmem i

/-- P_H kills the per-class directions of every forward use of a consumer. -/
lemma joint_kill_q {C : Finset (Fin M)} {d : ℕ}
    (hpF : ∀ w ∈ C, ∀ t < K, mat t = w → tr t = false → ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0)
    {w : Fin M} (hw : w ∈ C) {t : Fin K} (ht : t ∈ uses mat tr w false K) (i : Fin N) :
    ∑ j, projC (usesC mat tr C false K) (fun t => qd (jcls mat tr C) X G t) d i j
      * qd (cls mat tr) X G t j = 0 := by
  obtain ⟨hmt, htt⟩ := (mem_filter.1 ht).2
  refine dot_qd_of_dot_xin (cls mat tr) X G (fun j => projC (usesC mat tr C false K)
    (fun t => qd (jcls mat tr C) X G t) d i j) t fun a hat hc => ?_
  obtain ⟨hma, hta⟩ := (cls_eq_iff mat tr).1 hc
  have hmw : mat a = w := hma.trans hmt
  exact joint_kill_xin mat tr X G hpF (a := ⟨a, lt_of_le_of_lt hat t.isLt⟩)
    ((mem_usesC mat tr).2 ⟨hmw ▸ hw, hta.trans htt⟩) i

/-- P_H kills every combination of per-class directions of a consumer's forward uses. -/
lemma comb_kill {C : Finset (Fin M)} {d : ℕ}
    (hpF : ∀ w ∈ C, ∀ t < K, mat t = w → tr t = false → ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0)
    {w : Fin M} (hw : w ∈ C) (β : Fin K → ℝ) (i : Fin N) :
    ∑ j, projC (usesC mat tr C false K) (fun t => qd (jcls mat tr C) X G t) d i j
      * ∑ t ∈ uses mat tr w false K, β t * qd (cls mat tr) X G t j = 0 :=
  sum_comb_zero _ β i fun _ ht => joint_kill_q mat tr X G hpF hw ht i

/-- Such combinations are supported below d. -/
lemma comb_supp {C : Finset (Fin M)} {d : ℕ}
    (hpF : ∀ w ∈ C, ∀ t < K, mat t = w → tr t = false → ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0)
    {w : Fin M} (hw : w ∈ C) (β : Fin K → ℝ) (j : Fin N) (hj : d ≤ (j : ℕ)) :
    ∑ t ∈ uses mat tr w false K, β t * qd (cls mat tr) X G t j = 0 :=
  sum_eq_zero fun t ht => by
    rw [qd_support mat tr X G (hpF w hw) t t.isLt (mem_filter.1 ht).2.1 (mem_filter.1 ht).2.2 j hj, mul_zero]

/-! ### The fresh columns -/

/-- The fresh column of a transposed use is orthogonal to the per-class directions of its matrix's forward uses. -/
lemma dot_q_freshCol {w : Fin M} {t : Fin K} (ht : t ∈ uses mat tr w false K) (E : Fin N → Fin K → ℝ) (s : Fin K) :
    ∑ j, freshCol mat tr X w G E s j * qd (cls mat tr) X G t j = 0 := by
  have hon := qd_orthon mat tr X G (w := w) (b := false)
  have h1 : ∑ j, (∑ t' ∈ uses mat tr w false K, qd (cls mat tr) X G t' j * ∑ i, qd (cls mat tr) X G t' i * E i s)
        * qd (cls mat tr) X G t j
      = ∑ t' ∈ uses mat tr w false K, (∑ i, qd (cls mat tr) X G t' i * E i s)
        * ∑ j, qd (cls mat tr) X G t' j * qd (cls mat tr) X G t j :=
    calc _ = ∑ j, ∑ t' ∈ uses mat tr w false K,
          (qd (cls mat tr) X G t' j * ∑ i, qd (cls mat tr) X G t' i * E i s) * qd (cls mat tr) X G t j :=
          sum_congr rfl fun j _ => sum_mul _ _ _
      _ = ∑ t' ∈ uses mat tr w false K, ∑ j,
          (qd (cls mat tr) X G t' j * ∑ i, qd (cls mat tr) X G t' i * E i s) * qd (cls mat tr) X G t j :=
          sum_comm
      _ = _ := sum_congr rfl fun t' _ => by
          rw [mul_sum]
          exact sum_congr rfl fun j _ => by ring
  have h2 : ∑ t' ∈ uses mat tr w false K, (∑ i, qd (cls mat tr) X G t' i * E i s)
        * ∑ j, qd (cls mat tr) X G t' j * qd (cls mat tr) X G t j
      = if qd (cls mat tr) X G t = 0 then 0 else ∑ i, qd (cls mat tr) X G t i * E i s := by
    rw [sum_congr rfl fun t' ht' => by rw [hon t' ht' t ht]]
    by_cases h0 : qd (cls mat tr) X G t = 0
    · simp [h0, ite_and, ht]
    · simp [h0, ite_and, ht]
  have hsplit : ∑ j, freshCol mat tr X w G E s j * qd (cls mat tr) X G t j
      = ∑ j, E j s * qd (cls mat tr) X G t j
        - ∑ j, (∑ t' ∈ uses mat tr w false K, qd (cls mat tr) X G t' j
          * ∑ i, qd (cls mat tr) X G t' i * E i s) * qd (cls mat tr) X G t j := by
    simp only [freshCol, sub_mul, sum_sub_distrib]
  rw [hsplit, h1, h2]
  by_cases h0 : qd (cls mat tr) X G t = 0
  · simp [h0]
  · rw [ite_eq_right h0, sub_eq_zero]
    exact sum_congr rfl fun j _ => mul_comm _ _

/-- The input of a forward use is orthogonal to every fresh column of its matrix. -/
lemma freshCol_orth {w : Fin M} {f : Fin K} (hf : f ∈ uses mat tr w false K) (E : Fin N → Fin K → ℝ)
    (s : Fin K) : ∑ j, xin X G f j * freshCol mat tr X w G E s j = 0 := by
  obtain ⟨hmf, htf⟩ := (mem_filter.1 hf).2
  have h := dot_xin_of_dot_qd X (cls mat tr) G (fun j => freshCol mat tr X w G E s j) f fun a hat hc => by
    obtain ⟨hma, hta⟩ := (cls_eq_iff mat tr).1 hc
    have := dot_q_freshCol mat tr X G (t := ⟨a, lt_of_le_of_lt hat f.isLt⟩)
      ((mem_filter.2 ⟨mem_univ _, hma.trans hmf, hta.trans htf⟩)) E s
    simpa only [mul_comm] using this
  simpa only [mul_comm] using h

/-! ### The sum of a site's transposed vectors -/

/-- The transposed uses of consumer k's matrix at or before k. -/
def tUses (k : Fin K) : Finset (Fin K) := (uses mat tr (mat k) true K).filter fun s : Fin K => (s : ℕ) ≤ k

/-- c^k_s = ⟨q_s, x_k⟩. -/
def coefK (k s : Fin K) : ℝ := ∑ i, qd (cls mat tr) X G s i * xin X G k i

/-- y_k = Σ_{s∈T_k} c^k_s e_s. -/
def yvec (E : Fin N → Fin K → ℝ) (k : Fin K) (i : Fin N) : ℝ :=
  ∑ s ∈ tUses mat tr k, coefK mat tr X G k s * E i s

/-- Q_k y_k: the part of y_k in the per-class directions of consumer k's forward uses. -/
def fwdProj (E : Fin N → Fin K → ℝ) (k : Fin K) (i : Fin N) : ℝ :=
  ∑ t ∈ uses mat tr (mat k) false K,
    (∑ i', qd (cls mat tr) X G t i' * yvec mat tr X G E k i') * qd (cls mat tr) X G t i

/-- The coefficient of transposed use s in the site's concatenated table. -/
def siteCoef (S : Finset (Fin K)) (s : Fin K) : ℝ :=
  ∑ k ∈ S, if mat s = mat k ∧ (s : ℕ) ≤ k then coefK mat tr X G k s else 0

/-- The transposed uses at or before k are those of the concatenated table whose matrix is k's. -/
lemma tUses_eq {S : Finset (Fin K)} {k : Fin K} (hk : k ∈ S) :
    tUses mat tr k = (usesC mat tr (consumers mat S) true K).filter
      fun s : Fin K => mat s = mat k ∧ (s : ℕ) ≤ k := by
  ext s
  simp only [tUses, uses, usesC, mem_filter, mem_univ, true_and, consumers, mem_image]
  constructor
  · rintro ⟨⟨hm, ht⟩, hle⟩
    exact ⟨⟨⟨k, hk, hm.symm⟩, ht⟩, hm, hle⟩
  · rintro ⟨⟨_, ht⟩, hm, hle⟩
    exact ⟨⟨hm, ht⟩, hle⟩

/-- A combination of fresh columns, collected. -/
lemma fresh_sum (w : Fin M) (E : Fin N → Fin K → ℝ) (c : Fin K → ℝ) (T : Finset (Fin K)) (j : Fin N) :
    ∑ s ∈ T, c s * freshCol mat tr X w G E s j
      = ∑ s ∈ T, c s * E j s - ∑ t ∈ uses mat tr w false K,
        (∑ i, qd (cls mat tr) X G t i * ∑ s ∈ T, c s * E i s) * qd (cls mat tr) X G t j := by
  simp only [freshCol, mul_sub, sum_sub_distrib]
  congr 1
  simp only [mul_sum, sum_mul]
  rw [sum_comm]
  refine sum_congr rfl fun t _ => ?_
  rw [sum_comm]
  exact sum_congr rfl fun i _ => sum_congr rfl fun s _ => by ring

/-- The per-consumer combinations concatenate into the site's table. -/
lemma sum_yvec {S : Finset (Fin K)} (E : Fin N → Fin K → ℝ) (j : Fin N) :
    ∑ k ∈ S, yvec mat tr X G E k j
      = ∑ s ∈ usesC mat tr (consumers mat S) true K, E j s * siteCoef mat tr X G S s := by
  simp only [yvec, siteCoef, mul_sum]
  rw [sum_comm (s := usesC mat tr (consumers mat S) true K)]
  refine sum_congr rfl fun k hk => ?_
  rw [tUses_eq mat tr hk, sum_filter]
  exact sum_congr rfl fun s _ => by
    split_ifs
    all_goals simp [mul_comm]

/-- Σ_{s∈T_k} (c^k_s)² = ‖x_k‖². -/
lemma sum_coefK_sq {k : Fin K} (hk : tr k = true) :
    ∑ s ∈ tUses mat tr k, coefK mat tr X G k s ^ 2 = ∑ i, xin X G k i ^ 2 := by
  have h := sum_coef_sq mat tr X G (w := mat k) (b := true) (k := (k : ℕ)) rfl hk
  rw [sum_fin_succ_filter k.isLt (fun s => mat s = mat k ∧ tr s = true)
    (fun s => dot (qd (cls mat tr) X G s) (xin X G k) ^ 2)] at h
  exact h

/-- The concatenated coefficients carry the energy D. -/
lemma sum_siteCoef_sq {S : Finset (Fin K)} (hSt : ∀ k ∈ S, tr k = true)
    (hinj : Set.InjOn (fun k : Fin K => mat k) (S : Set (Fin K))) :
    ∑ s ∈ usesC mat tr (consumers mat S) true K, siteCoef mat tr X G S s ^ 2 = siteD X S G := by
  have hsq : ∀ s : Fin K, siteCoef mat tr X G S s ^ 2
      = ∑ k ∈ S, if mat s = mat k ∧ (s : ℕ) ≤ k then coefK mat tr X G k s ^ 2 else 0 := fun s =>
    sq_sum_ite S _ _ fun k hk k' hk' hP hP' => hinj hk hk' (hP.1.symm.trans hP'.1)
  simp only [hsq]
  rw [sum_comm, siteD]
  refine sum_congr rfl fun k hk => ?_
  rw [← sum_coefK_sq mat tr X G (hSt k hk), tUses_eq mat tr hk, sum_filter]

/-- The pointwise decomposition of the sum of a site's transposed vectors, before collecting the fresh columns. -/
lemma site_dec0 {S : Finset (Fin K)} (hSt : ∀ k ∈ S, tr k = true) (hO : ∀ k ∈ S, Ordered mat tr (mat k) K)
    (E : Fin N → Fin K → ℝ) (hG : G = Fprog mat tr X K (ansS mat tr X K E)) (j : Fin N) :
    √N * ∑ k ∈ S, colOf G k j
      = ∑ k ∈ S, (∑ s ∈ tUses mat tr k, coefK mat tr X G k s * freshCol mat tr X (mat k) G E s j
        + fwdPart mat tr X (mat k) (ansS mat tr X K E) G (xin X G k) j) := by
  subst hG
  rw [mul_sum]
  exact sum_congr rfl fun k hk => bwd_decomp mat tr X (hO k hk) k.isLt rfl (hSt k hk) E j

/-- z = Ξ_U cU − Σ_k Q_k y_k + Σ_k p_k. -/
lemma site_split {S : Finset (Fin K)} (hSt : ∀ k ∈ S, tr k = true) (hO : ∀ k ∈ S, Ordered mat tr (mat k) K)
    (E : Fin N → Fin K → ℝ) (hG : G = Fprog mat tr X K (ansS mat tr X K E)) (j : Fin N) :
    √N * ∑ k ∈ S, colOf G k j
      = ∑ l, E j (enum (usesC mat tr (consumers mat S) true K) l)
          * siteCoef mat tr X G S (enum (usesC mat tr (consumers mat S) true K) l)
        - ∑ k ∈ S, fwdProj mat tr X G E k j
        + ∑ k ∈ S, fwdPart mat tr X (mat k) (ansS mat tr X K E) G (xin X G k) j := by
  have hE : ∑ l, E j (enum (usesC mat tr (consumers mat S) true K) l)
        * siteCoef mat tr X G S (enum (usesC mat tr (consumers mat S) true K) l)
      = ∑ s ∈ usesC mat tr (consumers mat S) true K, E j s * siteCoef mat tr X G S s :=
    sum_enum _ fun s => E j s * siteCoef mat tr X G S s
  rw [site_dec0 mat tr X G hSt hO E hG j, hE, ← sum_yvec, ← sum_sub_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun k _ => ?_
  rw [fresh_sum mat tr X G (mat k) E (fun s => coefK mat tr X G k s) (tUses mat tr k) j]
  rfl

/-- P_H: the complement of the consumers' joint forward span, cropped to the first d coordinates. -/
abbrev projH (S : Finset (Fin K)) (d : ℕ) : Fin N → Fin N → ℝ :=
  projC (usesC mat tr (consumers mat S) false K) (fun t => qd (jcls mat tr (consumers mat S)) X G t) d

/-- Q_H: the projection onto the consumers' joint forward span. -/
abbrev projHQ (S : Finset (Fin K)) : Fin N → Fin N → ℝ :=
  projQ (usesC mat tr (consumers mat S) false K) fun t => qd (jcls mat tr (consumers mat S)) X G t

/-- P_H z = P_H Ξ_U cU. -/
lemma site_P {S : Finset (Fin K)} {d : ℕ} (hSt : ∀ k ∈ S, tr k = true) (hO : ∀ k ∈ S, Ordered mat tr (mat k) K)
    (E : Fin N → Fin K → ℝ) (hG : G = Fprog mat tr X K (ansS mat tr X K E))
    (hpF : ∀ w ∈ consumers mat S, ∀ t < K, mat t = w → tr t = false → ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0)
    (i : Fin N) :
    ∑ j, projH mat tr X G S d i j * (√N * ∑ k ∈ S, colOf G k j)
      = ∑ j, projH mat tr X G S d i j * ∑ l, E j (enum (usesC mat tr (consumers mat S) true K) l)
          * siteCoef mat tr X G S (enum (usesC mat tr (consumers mat S) true K) l) := by
  have hR : ∀ k ∈ S, ∑ j, projH mat tr X G S d i j * fwdProj mat tr X G E k j = 0 := fun k hk =>
    comb_kill mat tr X G hpF (mat_mem_consumers mat hk)
      (fun t => ∑ i', qd (cls mat tr) X G t i' * yvec mat tr X G E k i') i
  have hp : ∀ k ∈ S, ∑ j, projH mat tr X G S d i j
      * fwdPart mat tr X (mat k) (ansS mat tr X K E) G (xin X G k) j = 0 := fun k hk =>
    comb_kill mat tr X G hpF (mat_mem_consumers mat hk)
      (fun t => ∑ i', colOf (ansS mat tr X K E) t i' * xin X G k i') i
  simp only [site_split mat tr X G hSt hO E hG]
  rw [lin_comb, sum_eq_zero hR, sum_eq_zero hp, sub_zero, add_zero]

/-- Q_H z = Q_H Ξ_U cU + Σ_k (p_k − Q_k y_k). -/
lemma site_Q {S : Finset (Fin K)} {d : ℕ} (hSt : ∀ k ∈ S, tr k = true) (hO : ∀ k ∈ S, Ordered mat tr (mat k) K)
    (E : Fin N → Fin K → ℝ) (hG : G = Fprog mat tr X K (ansS mat tr X K E))
    (hpF : ∀ w ∈ consumers mat S, ∀ t < K, mat t = w → tr t = false → ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0)
    (i : Fin N) :
    ∑ j, projHQ mat tr X G S i j * (√N * ∑ k ∈ S, colOf G k j)
      = ∑ j, projHQ mat tr X G S i j * ∑ l, E j (enum (usesC mat tr (consumers mat S) true K) l)
          * siteCoef mat tr X G S (enum (usesC mat tr (consumers mat S) true K) l)
        + ∑ k ∈ S, (fwdPart mat tr X (mat k) (ansS mat tr X K E) G (xin X G k) i - fwdProj mat tr X G E k i) := by
  have hR : ∀ k ∈ S, ∑ j, projHQ mat tr X G S i j * fwdProj mat tr X G E k j = fwdProj mat tr X G E k i :=
    fun k hk => projQ_fix (F := usesC mat tr (consumers mat S) false K)
      (q := fun t => qd (jcls mat tr (consumers mat S)) X G t) (d := d)
      (fun j hj => comb_supp mat tr X G hpF (mat_mem_consumers mat hk)
        (fun t => ∑ i', qd (cls mat tr) X G t i' * yvec mat tr X G E k i') j hj)
      (fun i' => comb_kill mat tr X G hpF (mat_mem_consumers mat hk)
        (fun t => ∑ i', qd (cls mat tr) X G t i' * yvec mat tr X G E k i') i') i
  have hp : ∀ k ∈ S, ∑ j, projHQ mat tr X G S i j
      * fwdPart mat tr X (mat k) (ansS mat tr X K E) G (xin X G k) j
      = fwdPart mat tr X (mat k) (ansS mat tr X K E) G (xin X G k) i := fun k hk =>
    projQ_fix (F := usesC mat tr (consumers mat S) false K)
      (q := fun t => qd (jcls mat tr (consumers mat S)) X G t) (d := d)
      (fun j hj => comb_supp mat tr X G hpF (mat_mem_consumers mat hk)
        (fun t => ∑ i', colOf (ansS mat tr X K E) t i' * xin X G k i') j hj)
      (fun i' => comb_kill mat tr X G hpF (mat_mem_consumers mat hk)
        (fun t => ∑ i', colOf (ansS mat tr X K E) t i' * xin X G k i') i') i
  simp only [site_split mat tr X G hSt hO E hG]
  rw [lin_comb, sum_congr rfl hR, sum_congr rfl hp, sum_sub_distrib]
  ring

end TensorEngine.TransposeBounds
