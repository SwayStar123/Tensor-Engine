import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Blocks.TrainAllExec.Alg

/-! The rows of `allSpec` are the executed quantities. -/

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs

section Rows

variable {S dh : ℕ} {τ : ℝ} {k : ℕ} (u : Fin k → Fin dh → ℝ) (b : Fin dh)

lemma aPhi_emb (hk : k ≤ S) : aPhi S dh τ u b = if (b : ℕ) = 0 then Real.sqrt dh else 0 := by
  unfold aPhi
  rw [if_pos hk]

lemma aPhi_qkv (h1 : S < k) (h2 : k < 4 * S + 1) : aPhi S dh τ u b = rdc u ((k - (S + 1)) % S) b := by
  unfold aPhi
  rw [if_neg (by omega), if_pos h2]

lemma aPhi_u (h : k = 4 * S + 1) : aPhi S dh τ u b = rdc u S b := by
  unfold aPhi
  rw [if_neg (by omega), if_neg (by omega), if_pos h]

lemma aPhi_y (h1 : 4 * S + 1 < k) (h2 : k < 5 * S + 2) : aPhi S dh τ u b = aOutIn S dh τ u (k - (4 * S + 2)) b := by
  unfold aPhi
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos h2]

lemma aPhi_oty (h1 : 5 * S + 2 ≤ k) (h2 : k < 6 * S + 2) : aPhi S dh τ u b = rdc u (k - S) b := by
  unfold aPhi
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos h2]

lemma aPhi_A (h1 : 6 * S + 2 ≤ k) (h2 : k < 7 * S + 2) : aPhi S dh τ u b = aHq S dh τ u (k - (6 * S + 2)) b := by
  unfold aPhi
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos h2]

lemma aPhi_B (h1 : 7 * S + 2 ≤ k) (h2 : k < 7 * S + 2 + S * S) :
    aPhi S dh τ u b = aHk S dh τ u ((k - (7 * S + 2)) / S) ((k - (7 * S + 2)) % S) b := by
  unfold aPhi
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_pos h2]

lemma aPhi_C (h1 : 7 * S + 2 + S * S ≤ k) (h2 : k < 6 * S + 2 + aNZ S) :
    aPhi S dh τ u b = aHv S dh τ u ((k - (7 * S + 2 + S * S)) / S) ((k - (7 * S + 2 + S * S)) % S) b := by
  have hN : aNZ S = S + 2 * (S * S) := rfl
  unfold aPhi
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_neg (by omega), if_pos h2]

lemma aPhi_Z (h1 : 6 * S + 2 + aNZ S ≤ k) (h2 : k < aK S) :
    aPhi S dh τ u b = rdc u (6 * S + 2 + (k - aZB S) % aNZ S) b := by
  have hN : aNZ S = S + 2 * (S * S) := rfl
  unfold aPhi
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos h2]

variable (S dh) (τ) (hdh : 0 < dh) {m : ℕ} (Wd : DIdx (allSpec S dh τ hdh) m → ℝ)

/-- The initial executed weights: the dense matrices of `allSpec`. -/
def aW0 : TWA S (m * dh) where
  E := fun p => wblk Wd (⟨p, by omega⟩ : Fin (S + 5))
  R := wblk Wd (⟨S, by omega⟩ : Fin (S + 5))
  Q := wblk Wd (⟨S + 1, by omega⟩ : Fin (S + 5))
  K := wblk Wd (⟨S + 2, by omega⟩ : Fin (S + 5))
  V := wblk Wd (⟨S + 3, by omega⟩ : Fin (S + 5))
  O := wblk Wd (⟨S + 4, by omega⟩ : Fin (S + 5))

/-- A row of the program: the executed op of its matrix on the flattened input. -/
lemma as_row {t : ℕ} (ht : t < aK S) (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨t, ht⟩ c
      = (if aTr S t then Ops.linearT (cn dh m) (wblk Wd (aMat S t))
            (mg fun j' b => aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd t j') b)
          else Ops.linear (cn dh m) (wblk Wd (aMat S t))
            (mg fun j' b => aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd t j') b)) (finProdFinEquiv (j, c)) := by
  rw [bvars_col _ m Wd ht j]
  have hfl : flatIn (D := dh) m dh (binp (allSpec S dh τ hdh) m (bvars (allSpec S dh τ hdh) m Wd t))
      = mg fun j' b => aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd t j') b := by
    funext i
    unfold flatIn mg
    rw [dif_pos (finProdFinEquiv.symm i).2.isLt]
    show 1 * _ = _
    rw [one_mul]
    rfl
  unfold bnext
  by_cases htr : aTr S t = true
  · have : (allSpec S dh τ hdh).tr t = true := htr
    rw [if_pos this, if_pos htr]
    unfold readOut
    split_ifs with h
    swap
    · exact absurd c.isLt h
    change Ops.linearT (cn dh m) (wblk Wd (aMat S t)) (flatIn (D := dh) m dh
      (binp (allSpec S dh τ hdh) m (bvars (allSpec S dh τ hdh) m Wd t))) _ = _
    rw [hfl]
    rfl
  · have : ¬ (allSpec S dh τ hdh).tr t = true := htr
    rw [if_neg this, if_neg htr]
    unfold readOut
    split_ifs with h
    swap
    · exact absurd c.isLt h
    change Ops.linear (cn dh m) (wblk Wd (aMat S t)) (flatIn (D := dh) m dh
      (binp (allSpec S dh τ hdh) m (bvars (allSpec S dh τ hdh) m Wd t))) _ = _
    rw [hfl]
    rfl

lemma rdc_bv {t r : ℕ} (hr : r < t) (ht : t ≤ aK S) (j' : Fin m) (c : Fin dh) :
    rdc (bvars (allSpec S dh τ hdh) m Wd t j') r c = bvars (allSpec S dh τ hdh) m Wd (aK S) j' ⟨r, by omega⟩ c := by
  unfold rdc
  rw [dif_pos hr, dif_pos c.isLt]
  exact congrFun (congrFun (congrFun (bvars_restrict (allSpec S dh τ hdh) m Wd ht) j') ⟨r, hr⟩).symm c

@[simp] lemma mg_hv {m dh : ℕ} (v : Fin (m * dh) → ℝ) : (mg fun j c => v (finProdFinEquiv (j, c))) = v := by
  funext i
  simp only [mg, Prod.mk.eta, Equiv.apply_symm_apply]

section MatTr

variable {S : ℕ}

lemma aTr_false {t : ℕ} (h1 : t ≠ 4 * S + 1) (h2 : t < 5 * S + 2 ∨ 6 * S + 2 + aNZ S ≤ t) : aTr S t = false := by
  unfold aTr
  simp only [decide_eq_false_iff_not, not_or, not_and, not_lt]
  exact ⟨h1, fun h => by omega⟩

lemma aTr_true {t : ℕ} (h : t = 4 * S + 1 ∨ (5 * S + 2 ≤ t ∧ t < 6 * S + 2 + aNZ S)) : aTr S t = true := by
  unfold aTr
  simpa using h

lemma aMatN_x {t : ℕ} (h : t < S) : aMatN S t = t := by
  unfold aMatN
  rw [if_pos h]

lemma aMatN_r : aMatN S S = S := by
  unfold aMatN
  rw [if_neg (lt_irrefl _), if_pos rfl]

lemma aMatN_q {t : ℕ} (h1 : S < t) (h2 : t < 2 * S + 1) : aMatN S t = S + 1 := by
  unfold aMatN
  rw [if_neg (by omega), if_neg (by omega), if_pos h2]

lemma aMatN_k {t : ℕ} (h1 : 2 * S + 1 ≤ t) (h2 : t < 3 * S + 1) : aMatN S t = S + 2 := by
  unfold aMatN
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos h2]

lemma aMatN_v {t : ℕ} (h1 : 3 * S + 1 ≤ t) (h2 : t < 4 * S + 1) : aMatN S t = S + 3 := by
  unfold aMatN
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos h2]

lemma aMatN_o {t : ℕ} (h1 : 4 * S + 1 ≤ t) (h2 : t < 6 * S + 2) : aMatN S t = S + 4 := by
  unfold aMatN
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos h2]

lemma aMatN_A {t : ℕ} (h1 : 6 * S + 2 ≤ t) (h2 : t < 7 * S + 2) : aMatN S t = S + 1 := by
  unfold aMatN
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_pos h2]

lemma aMatN_B {t : ℕ} (h1 : 7 * S + 2 ≤ t) (h2 : t < 7 * S + 2 + S * S) : aMatN S t = S + 2 := by
  unfold aMatN
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_neg (by omega), if_pos h2]

lemma aMatN_C {t : ℕ} (h1 : 7 * S + 2 + S * S ≤ t) (h2 : t < 7 * S + 2 + 2 * (S * S)) : aMatN S t = S + 3 := by
  unfold aMatN
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos h2]

lemma aMatN_QZ {t : ℕ} (h1 : 7 * S + 2 + 2 * (S * S) ≤ t) (h2 : t < 8 * S + 2 + 4 * (S * S)) :
    aMatN S t = S + 1 := by
  unfold aMatN
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos h2]

lemma aMatN_KZ {t : ℕ} (h1 : 8 * S + 2 + 4 * (S * S) ≤ t) (h2 : t < 9 * S + 2 + 6 * (S * S)) :
    aMatN S t = S + 2 := by
  unfold aMatN
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos h2]

lemma aMatN_VZ {t : ℕ} (h1 : 9 * S + 2 + 6 * (S * S) ≤ t) : aMatN S t = S + 3 := by
  unfold aMatN
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega)]

end MatTr

variable {m : ℕ} (Wd : DIdx (allSpec S dh τ hdh) m → ℝ)

lemma ar_x (p : Fin S) (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨p, by simp only [aK, aZB, aNZ]; omega⟩ c
      = aX S dh m (aW0 S dh τ hdh Wd) p (finProdFinEquiv (j, c)) := by
  rw [as_row, if_neg (by rw [aTr_false (by omega) (Or.inl (by omega))]; exact Bool.false_ne_true)]
  have hm : aMat S p = ⟨p, by omega⟩ := Fin.ext (aMatN_x p.isLt)
  rw [hm]
  congr 1
  funext i
  simp only [mg]
  exact aPhi_emb _ _ (by omega)

lemma ar_r (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨S, by simp only [aK, aZB, aNZ]; omega⟩ c
      = aRo S dh m (aW0 S dh τ hdh Wd) (finProdFinEquiv (j, c)) := by
  rw [as_row, if_neg (by rw [aTr_false (by omega) (Or.inl (by omega))]; exact Bool.false_ne_true)]
  have hm : aMat S S = ⟨S, by omega⟩ := Fin.ext aMatN_r
  rw [hm]
  congr 1
  funext i
  simp only [mg]
  exact aPhi_emb _ _ le_rfl

/-- Rows (a + 1) S + 1 + p (a = 0, 1, 2): the executed projections of the stream. -/
lemma ar_proj (a : ℕ) (ha : a < 3) (p : Fin S) (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨(a + 1) * S + 1 + p, by
        simp only [aK, aZB, aNZ]; have := p.isLt; interval_cases a <;> omega⟩ c
      = Ops.linear (cn dh m) (wblk Wd (⟨S + 1 + a, by omega⟩ : Fin (S + 5))) (aX S dh m (aW0 S dh τ hdh Wd) p)
          (finProdFinEquiv (j, c)) := by
  have hp := p.isLt
  have htr : aTr S ((a + 1) * S + 1 + p) = false :=
    aTr_false (by interval_cases a <;> omega) (Or.inl (by interval_cases a <;> omega))
  rw [as_row, if_neg (by rw [htr]; exact Bool.false_ne_true)]
  have hm : aMat S ((a + 1) * S + 1 + p) = ⟨S + 1 + a, by omega⟩ := Fin.ext (by
    show aMatN S ((a + 1) * S + 1 + p) = S + 1 + a
    interval_cases a
    · rw [aMatN_q (by omega) (by omega)]
    · rw [aMatN_k (by omega) (by omega)]
    · rw [aMatN_v (by omega) (by omega)])
  rw [hm]
  congr 1
  have hmod : ((a + 1) * S + 1 + (p : ℕ) - (S + 1)) % S = p := by
    have : (a + 1) * S + 1 + (p : ℕ) - (S + 1) = p + a * S := by
      rw [Nat.add_mul, one_mul]
      omega
    rw [this, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hp]
  have hin : ∀ (j' : Fin m) (b : Fin dh), aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd ((a + 1) * S + 1 + p) j') b
      = aX S dh m (aW0 S dh τ hdh Wd) p (finProdFinEquiv (j', b)) := by
    intro j' b
    rw [aPhi_qkv _ _ (by nlinarith) (by interval_cases a <;> omega), hmod,
      rdc_bv S dh τ hdh Wd (by nlinarith) (by simp only [aK, aZB, aNZ]; interval_cases a <;> omega)]
    exact ar_x S dh τ hdh Wd p j' b
  have hfun : (mg fun j' b => aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd ((a + 1) * S + 1 + p) j') b)
      = aX S dh m (aW0 S dh τ hdh Wd) p := by
    simp_rw [hin]
    exact mg_hv _
  exact hfun

lemma ar_q (p : Fin S) (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨S + 1 + p, by simp only [aK, aZB, aNZ]; omega⟩ c
      = aQ S dh m (aW0 S dh τ hdh Wd) p (finProdFinEquiv (j, c)) := by
  have h := ar_proj S dh τ hdh Wd 0 (by norm_num) p j c
  have e : (⟨S + 1 + p, by simp only [aK, aZB, aNZ]; omega⟩ : Fin (aK S))
      = ⟨(0 + 1) * S + 1 + p, by simp only [aK, aZB, aNZ]; omega⟩ := Fin.ext (by simp)
  rw [e, h]
  rfl

lemma ar_k (p : Fin S) (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨2 * S + 1 + p, by simp only [aK, aZB, aNZ]; omega⟩ c
      = aKk S dh m (aW0 S dh τ hdh Wd) p (finProdFinEquiv (j, c)) := by
  have h := ar_proj S dh τ hdh Wd 1 (by norm_num) p j c
  have e : (⟨2 * S + 1 + p, by simp only [aK, aZB, aNZ]; omega⟩ : Fin (aK S))
      = ⟨(1 + 1) * S + 1 + p, by simp only [aK, aZB, aNZ]; omega⟩ := Fin.ext (by simp)
  rw [e, h]
  rfl

lemma ar_v (p : Fin S) (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨3 * S + 1 + p, by simp only [aK, aZB, aNZ]; omega⟩ c
      = aVv S dh m (aW0 S dh τ hdh Wd) p (finProdFinEquiv (j, c)) := by
  have h := ar_proj S dh τ hdh Wd 2 (by norm_num) p j c
  have e : (⟨3 * S + 1 + p, by simp only [aK, aZB, aNZ]; omega⟩ : Fin (aK S))
      = ⟨(2 + 1) * S + 1 + p, by simp only [aK, aZB, aNZ]; omega⟩ := Fin.ext (by simp)
  rw [e, h]
  rfl

lemma ar_u (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨4 * S + 1, by simp only [aK, aZB, aNZ]; omega⟩ c
      = aU S dh m (aW0 S dh τ hdh Wd) (finProdFinEquiv (j, c)) := by
  rw [as_row, if_pos (aTr_true (Or.inl rfl))]
  have hm : aMat S (4 * S + 1) = ⟨S + 4, by omega⟩ := Fin.ext (aMatN_o (by omega) (by omega))
  rw [hm]
  congr 1
  have hin : ∀ (j' : Fin m) (b : Fin dh), aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd (4 * S + 1) j') b
      = aRo S dh m (aW0 S dh τ hdh Wd) (finProdFinEquiv (j', b)) := by
    intro j' b
    rw [aPhi_u _ _ rfl, rdc_bv S dh τ hdh Wd (by omega) (by simp only [aK, aZB, aNZ]; omega)]
    exact ar_r S dh τ hdh Wd j' b
  have hfun : (mg fun j' b => aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd (4 * S + 1) j') b)
      = aRo S dh m (aW0 S dh τ hdh Wd) := by
    simp_rw [hin]
    exact mg_hv _
  exact hfun

/-- The per-head arrays read from the rows are the executed ones. -/
lemma aq_bv {t : ℕ} (ht1 : 4 * S + 1 < t) (ht2 : t ≤ aK S) (j' : Fin m) :
    aq S dh (bvars (allSpec S dh τ hdh) m Wd t j') = aqj S dh m (aW0 S dh τ hdh Wd) j' := by
  funext p c
  unfold aq
  rw [rdc_bv S dh τ hdh Wd (by omega) ht2]
  exact ar_q S dh τ hdh Wd p j' c

lemma ak_bv {t : ℕ} (ht1 : 4 * S + 1 < t) (ht2 : t ≤ aK S) (j' : Fin m) :
    ak S dh (bvars (allSpec S dh τ hdh) m Wd t j') = akj S dh m (aW0 S dh τ hdh Wd) j' := by
  funext p c
  unfold ak
  rw [rdc_bv S dh τ hdh Wd (by omega) ht2]
  exact ar_k S dh τ hdh Wd p j' c

lemma av_bv {t : ℕ} (ht1 : 4 * S + 1 < t) (ht2 : t ≤ aK S) (j' : Fin m) :
    av S dh (bvars (allSpec S dh τ hdh) m Wd t j') = avj S dh m (aW0 S dh τ hdh Wd) j' := by
  funext p c
  unfold av
  rw [rdc_bv S dh τ hdh Wd (by omega) ht2]
  exact ar_v S dh τ hdh Wd p j' c

lemma au_bv {t : ℕ} (ht1 : 4 * S + 1 < t) (ht2 : t ≤ aK S) (j' : Fin m) :
    au S dh (bvars (allSpec S dh τ hdh) m Wd t j') = hv (aU S dh m (aW0 S dh τ hdh Wd)) j' := by
  funext c
  unfold au
  rw [rdc_bv S dh τ hdh Wd (by omega) ht2]
  exact ar_u S dh τ hdh Wd j' c

lemma ar_y (p : Fin S) (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨4 * S + 2 + p, by simp only [aK, aZB, aNZ]; omega⟩ c
      = aY S dh m τ (aW0 S dh τ hdh Wd) p (finProdFinEquiv (j, c)) := by
  have hp := p.isLt
  have htr : aTr S (4 * S + 2 + p) = false := aTr_false (by omega) (Or.inl (by omega))
  rw [as_row, if_neg (by rw [htr]; exact Bool.false_ne_true)]
  have hm : aMat S (4 * S + 2 + p) = ⟨S + 4, by omega⟩ := Fin.ext (aMatN_o (by omega) (by omega))
  rw [hm]
  congr 1
  have hfun : (mg fun j' b => aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd (4 * S + 2 + p) j') b)
      = aOut S dh m τ (aW0 S dh τ hdh Wd) p := by
    unfold aOut
    congr 1
    funext j' b
    have ht2 : 4 * S + 2 + (p : ℕ) ≤ aK S := by simp only [aK, aZB, aNZ]; omega
    rw [aPhi_y _ _ (by omega) (by omega), show 4 * S + 2 + (p : ℕ) - (4 * S + 2) = p by omega]
    unfold aOutIn
    rw [dif_pos hp, aq_bv S dh τ hdh Wd (by omega) ht2, ak_bv S dh τ hdh Wd (by omega) ht2,
      av_bv S dh τ hdh Wd (by omega) ht2]
  exact hfun

lemma ar_oty (p : Fin S) (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨5 * S + 2 + p, by simp only [aK, aZB, aNZ]; omega⟩ c
      = Ops.linearT (cn dh m) (aW0 S dh τ hdh Wd).O (aY S dh m τ (aW0 S dh τ hdh Wd) p) (finProdFinEquiv (j, c)) := by
  have hp := p.isLt
  rw [as_row, if_pos (aTr_true (Or.inr ⟨by omega, by simp only [aNZ]; omega⟩))]
  have hm : aMat S (5 * S + 2 + p) = ⟨S + 4, by omega⟩ := Fin.ext (aMatN_o (by omega) (by omega))
  rw [hm]
  congr 1
  have hfun : (mg fun j' b => aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd (5 * S + 2 + p) j') b)
      = aY S dh m τ (aW0 S dh τ hdh Wd) p := by
    have hin : ∀ (j' : Fin m) (b : Fin dh), aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd (5 * S + 2 + p) j') b
        = aY S dh m τ (aW0 S dh τ hdh Wd) p (finProdFinEquiv (j', b)) := by
      intro j' b
      rw [aPhi_oty _ _ (by omega) (by omega), show 5 * S + 2 + (p : ℕ) - S = 4 * S + 2 + p by omega,
        rdc_bv S dh τ hdh Wd (by omega) (by simp only [aK, aZB, aNZ]; omega)]
      exact ar_y S dh τ hdh Wd p j' b
    simp_rw [hin]
    exact mg_hv _
  exact hfun

lemma ar_A (p : Fin S) (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨6 * S + 2 + p, by simp only [aK, aZB, aNZ]; omega⟩ c
      = aSrcA (τ := τ) (aW0 S dh τ hdh Wd) p (finProdFinEquiv (j, c)) := by
  have hp := p.isLt
  rw [as_row, if_pos (aTr_true (Or.inr ⟨by omega, by simp only [aNZ]; omega⟩))]
  have hm : aMat S (6 * S + 2 + p) = ⟨S + 1, by omega⟩ := Fin.ext (aMatN_A (by omega) (by omega))
  rw [hm]
  unfold aSrcA
  congr 1
  have hfun : (mg fun j' b => aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd (6 * S + 2 + p) j') b)
      = aHQ (τ := τ) (aW0 S dh τ hdh Wd) p := by
    unfold aHQ
    congr 1
    funext j' b
    have ht2 : 6 * S + 2 + (p : ℕ) ≤ aK S := by simp only [aK, aZB, aNZ]; omega
    rw [aPhi_A _ _ (by omega) (by omega), show 6 * S + 2 + (p : ℕ) - (6 * S + 2) = p by omega]
    unfold aHq
    rw [dif_pos hp, aq_bv S dh τ hdh Wd (by omega) ht2, ak_bv S dh τ hdh Wd (by omega) ht2,
      av_bv S dh τ hdh Wd (by omega) ht2, au_bv S dh τ hdh Wd (by omega) ht2]
  exact hfun

lemma go_sel_eq {S dh : ℕ} (g : Fin dh → ℝ) (p'' : Fin S) :
    (fun (p' : Fin S) (c : Fin dh) => if (p' : ℕ) = (p'' : ℕ) then g c else 0)
      = fun p' c => if p' = p'' then g c else 0 := by
  funext p' c
  by_cases h : p' = p''
  · rw [if_pos (congrArg Fin.val h), if_pos h]
  · rw [if_neg (fun h' => h (Fin.ext h')), if_neg h]

lemma zB_div {S p'' p : ℕ} (hp : p < S) : (S * p'' + p) / S = p'' ∧ (S * p'' + p) % S = p := by
  have hS : 0 < S := by omega
  constructor
  · rw [Nat.add_comm, Nat.add_mul_div_left _ _ hS, Nat.div_eq_of_lt hp, zero_add]
  · rw [Nat.add_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hp]

lemma ar_B (p'' p : Fin S) (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨6 * S + 2 + zB S p'' p, by
        simp only [aK, aZB, aNZ, zB]; have := p.isLt; have := p''.isLt; nlinarith⟩ c
      = aSrcB (τ := τ) (aW0 S dh τ hdh Wd) p'' p (finProdFinEquiv (j, c)) := by
  have hp := p.isLt
  have hp'' := p''.isLt
  have hb : S * (p'' : ℕ) + p < S * S := by nlinarith
  rw [as_row, if_pos (aTr_true (Or.inr ⟨by simp only [zB]; omega, by simp only [aNZ, zB]; omega⟩))]
  have hm : aMat S (6 * S + 2 + zB S p'' p) = ⟨S + 2, by omega⟩ :=
    Fin.ext (aMatN_B (by simp only [zB]; omega) (by simp only [zB]; omega))
  rw [hm]
  unfold aSrcB
  congr 1
  have hfun : (mg fun j' b => aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd (6 * S + 2 + zB S p'' p) j') b)
      = aHK (τ := τ) (aW0 S dh τ hdh Wd) p'' p := by
    unfold aHK
    congr 1
    funext j' b
    have ht2 : 6 * S + 2 + zB S p'' p ≤ aK S := by simp only [aK, aZB, aNZ, zB]; omega
    have e1 : 6 * S + 2 + zB S p'' p - (7 * S + 2) = S * p'' + p := by simp only [zB]; omega
    rw [aPhi_B _ _ (by simp only [zB]; omega) (by simp only [zB]; omega), e1, (zB_div hp).1, (zB_div hp).2]
    unfold aHk
    rw [dif_pos hp, aq_bv S dh τ hdh Wd (by simp only [zB]; omega) ht2,
      ak_bv S dh τ hdh Wd (by simp only [zB]; omega) ht2, av_bv S dh τ hdh Wd (by simp only [zB]; omega) ht2,
      au_bv S dh τ hdh Wd (by simp only [zB]; omega) ht2, go_sel_eq]
  exact hfun

lemma ar_C (p'' p : Fin S) (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨6 * S + 2 + zC S p'' p, by
        simp only [aK, aZB, aNZ, zC]; have := p.isLt; have := p''.isLt; nlinarith⟩ c
      = aSrcC (τ := τ) (aW0 S dh τ hdh Wd) p'' p (finProdFinEquiv (j, c)) := by
  have hp := p.isLt
  have hp'' := p''.isLt
  have hb : S * (p'' : ℕ) + p < S * S := by nlinarith
  rw [as_row, if_pos (aTr_true (Or.inr ⟨by simp only [zC]; omega, by simp only [aNZ, zC]; omega⟩))]
  have hm : aMat S (6 * S + 2 + zC S p'' p) = ⟨S + 3, by omega⟩ :=
    Fin.ext (aMatN_C (by simp only [zC]; omega) (by simp only [zC]; omega))
  rw [hm]
  unfold aSrcC
  congr 1
  have hfun : (mg fun j' b => aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd (6 * S + 2 + zC S p'' p) j') b)
      = aHV (τ := τ) (aW0 S dh τ hdh Wd) p'' p := by
    unfold aHV
    congr 1
    funext j' b
    have ht2 : 6 * S + 2 + zC S p'' p ≤ aK S := by simp only [aK, aZB, aNZ, zC]; omega
    have e1 : 6 * S + 2 + zC S p'' p - (7 * S + 2 + S * S) = S * p'' + p := by simp only [zC]; omega
    rw [aPhi_C _ _ (by simp only [zC]; omega) (by simp only [zC, aNZ]; omega), e1, (zB_div hp).1, (zB_div hp).2]
    unfold aHv
    rw [dif_pos hp, aq_bv S dh τ hdh Wd (by simp only [zC]; omega) ht2,
      ak_bv S dh τ hdh Wd (by simp only [zC]; omega) ht2, av_bv S dh τ hdh Wd (by simp only [zC]; omega) ht2,
      au_bv S dh τ hdh Wd (by simp only [zC]; omega) ht2, go_sel_eq]
  exact hfun

/-- The forward uses of W_Q (a = 0), W_K (a = 1), W_V (a = 2) on the stream-step source z. -/
lemma ar_Z (a : ℕ) (ha : a < 3) (z : ℕ) (hz : z < aNZ S) (X : Fin (m * dh) → ℝ)
    (hX : ∀ (j' : Fin m) (b : Fin dh), bvars (allSpec S dh τ hdh) m Wd (aK S) j' ⟨6 * S + 2 + z, by
        simp only [aK, aZB]; omega⟩ b = X (finProdFinEquiv (j', b))) (j : Fin m) (c : Fin dh) :
    bvars (allSpec S dh τ hdh) m Wd (aK S) j ⟨aZB S + a * aNZ S + z, by
        simp only [aK]; interval_cases a <;> omega⟩ c
      = Ops.linear (cn dh m) (wblk Wd (⟨S + 1 + a, by omega⟩ : Fin (S + 5))) X (finProdFinEquiv (j, c)) := by
  have hN : aNZ S = S + 2 * (S * S) := rfl
  have hZB : aZB S = 6 * S + 2 + aNZ S := rfl
  have htr : aTr S (aZB S + a * aNZ S + z) = false := aTr_false (by omega) (Or.inr (by
    interval_cases a <;> omega))
  rw [as_row, if_neg (by rw [htr]; exact Bool.false_ne_true)]
  have hm : aMat S (aZB S + a * aNZ S + z) = ⟨S + 1 + a, by omega⟩ := Fin.ext (by
    show aMatN S (aZB S + a * aNZ S + z) = S + 1 + a
    interval_cases a
    · rw [aMatN_QZ (by omega) (by omega)]
    · rw [aMatN_KZ (by omega) (by omega)]
    · rw [aMatN_VZ (by omega)])
  rw [hm]
  congr 1
  have hfun : (mg fun j' b => aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd (aZB S + a * aNZ S + z) j') b) = X := by
    have hin : ∀ (j' : Fin m) (b : Fin dh), aPhi S dh τ (bvars (allSpec S dh τ hdh) m Wd (aZB S + a * aNZ S + z) j') b
        = X (finProdFinEquiv (j', b)) := by
      intro j' b
      have hmod : (aZB S + a * aNZ S + z - aZB S) % aNZ S = z := by
        rw [show aZB S + a * aNZ S + z - aZB S = z + a * aNZ S by omega, Nat.add_mul_mod_self_right,
          Nat.mod_eq_of_lt hz]
      rw [aPhi_Z _ _ (by omega) (by simp only [aK]; interval_cases a <;> omega), hmod,
        rdc_bv S dh τ hdh Wd (by omega) (by simp only [aK]; interval_cases a <;> omega)]
      exact hX j' b
    simp_rw [hin]
    exact mg_hv _
  exact hfun

end Rows

end TensorEngine.Blocks
