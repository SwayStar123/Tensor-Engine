/- P51 §2.1 Lemma 2 (adaptive Gaussian conditioning) on the executed general NETSOR⊤ program `GenX`: for a matrix
   whose forward uses precede its transposed uses, √N g^k = Σ_{s∈T} c_s a_s + Σ_{t∈F} ⟨a_t, x⟩ q_t for any answers
   (`gvar_bwd_eq`), the resampled answers are e_t or Π_F e_s (`ansS_col_fwd`, `ansS_col_bwd`), with the class facts
   (orthonormal q, Σ c_s² = ‖x‖², support) and the plumbing (prefixes, `ansR_law`). -/
import TensorEngine.Proofs.Programs.NoRank.ZdotSplit

open MeasureTheory Finset
open TensorEngine.Programs (cls cls_eq_iff cls_eq_opp_iff oppClass ip gsDir gsNrm gsRes gsCoef cholRec Idx matsLaw)
open TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.TransposeBounds

/-! ### Gram–Schmidt reconstruction -/

section GS

variable {C n : ℕ} (cl : ℕ → Fin C) (x : ℕ → Fin n → ℝ)

/-- ⟨x_t, dir_t⟩_n is the pivot ‖res_t‖_n. -/
lemma ip_x_gsDir_self (t : ℕ) : ip (x t) (gsDir cl x t) = gsNrm cl x t := by
  have h0 : ip (∑ s ∈ range t, gsCoef cl x t s • gsDir cl x s) (gsDir cl x t) = 0 := by
    rw [Programs.ip_sum_left]
    refine sum_eq_zero fun s hs => ?_
    rw [Programs.ip_smul_left]
    by_cases hm : cl s = cl t
    · rw [Programs.ip_comm, (Programs.gs_orth cl x t s (mem_range.1 hs) hm).2, mul_zero]
    · rw [Programs.gsCoef_of_ne cl x hm, zero_mul]
  have h1 : ip (gsRes cl x t) (gsDir cl x t) = ip (x t) (gsDir cl x t) := by
    rw [gsRes, Programs.ip_sub_left, h0, sub_zero]
  rw [← h1, Programs.gsRes_eq, Programs.ip_smul_left, Programs.ip_dir_self]
  split_ifs with h
  · rw [h, zero_mul]
  · rw [mul_one]

/-- x_t = Σ_{s ≤ t, same class} ⟨x_t, dir_s⟩_n dir_s. -/
lemma gs_span (t : ℕ) :
    x t = ∑ s ∈ range (t + 1), (if cl s = cl t then ip (x t) (gsDir cl x s) else 0) • gsDir cl x s := by
  have h : ∑ s ∈ range t, (if cl s = cl t then ip (x t) (gsDir cl x s) else 0) • gsDir cl x s
      = ∑ s ∈ range t, gsCoef cl x t s • gsDir cl x s :=
    sum_congr rfl fun s hs => by simp [gsCoef, mem_range.1 hs]
  rw [sum_range_succ, ite_eq_left rfl, ip_x_gsDir_self, ← Programs.gsRes_eq, h, gsRes, add_sub_cancel]

/-- The Cholesky coefficients of the Gram matrix are ⟨x_k, dir_s⟩_n within the class, 0 across. -/
lemma chol_eq_ip {k s : ℕ} (hs : s ≤ k) :
    cholRec cl (fun a b => ip (x a) (x b)) k s = if cl s = cl k then ip (x k) (gsDir cl x s) else 0 := by
  rcases hs.lt_or_eq with h | rfl
  · rw [← (Programs.gs_chol cl x k).1 s h, gsCoef]
    by_cases hm : cl s = cl k <;> simp [h, hm]
  · rw [ite_eq_left rfl, ← (Programs.gs_chol cl x s).2, ip_x_gsDir_self]

/-- Directions inherit a common coordinate support of their class's inputs. -/
lemma gsDir_support (P : Fin n → Prop) :
    ∀ t, (∀ a ≤ t, cl a = cl t → ∀ i, P i → x a i = 0) → ∀ i, P i → gsDir cl x t i = 0 := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro hx i hi
  have hsum : (∑ s ∈ range t, gsCoef cl x t s • gsDir cl x s) i = 0 := by
    rw [Finset.sum_apply]
    refine sum_eq_zero fun s hs => ?_
    have hst := mem_range.1 hs
    by_cases hm : cl s = cl t
    · rw [Pi.smul_apply, ih s hst (fun a ha hc => hx a (ha.trans hst.le) (hc.trans hm)) i hi, smul_zero]
    · rw [Programs.gsCoef_of_ne cl x hm, zero_smul, Pi.zero_apply]
  rw [Programs.gsDir_eq, Pi.smul_apply, gsRes, Pi.sub_apply, hsum, hx t le_rfl rfl i hi, sub_zero, smul_zero]

end GS

variable {M N : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : InMap)

/-- Within the first K instructions every forward use of w precedes every transposed use. -/
def Ordered (w : Fin M) (K : ℕ) : Prop :=
  ∀ s t, s < K → t < K → mat s = w → mat t = w → tr s = false → tr t = true → s < t

/-! ### The directions of one class -/

section Dirs

variable {K : ℕ} (G : Fin N → Fin K → ℝ)

/-- q_s = 0 exactly when the Gram–Schmidt residual of input s is 0. -/
lemma qd_eq_zero_iff (s : ℕ) : qd (cls mat tr) X G s = 0 ↔ gsNrm (cls mat tr) (xin X G) s = 0 := by
  constructor
  · intro h
    have hd : gsDir (cls mat tr) (xin X G) s = 0 := by
      rcases smul_eq_zero.1 h with h0 | h0
      · funext i
        have hN : (N : ℝ) = 0 := by
          rw [inv_eq_zero, Real.sqrt_eq_zero (Nat.cast_nonneg N)] at h0
          exact h0
        have := i.pos
        simp at hN
        omega
      · exact h0
    have hr := Programs.gsRes_eq (cls mat tr) (xin X G) s
    rw [hd, smul_zero] at hr
    rw [gsNrm, hr, Programs.ip_zero_left, Real.sqrt_zero]
  · intro h
    rw [qd, Programs.gsDir_of_nrm_zero _ _ h, smul_zero]

/-- q_s is a Euclidean unit vector or 0. -/
theorem dot_qd_self (s : ℕ) :
    dotProduct (qd (cls mat tr) X G s) (qd (cls mat tr) X G s) = if qd (cls mat tr) X G s = 0 then 0 else 1 := by
  rw [dot_qd, Programs.ip_dir_self]
  exact if_congr (qd_eq_zero_iff mat tr X G s).symm rfl rfl

/-- Distinct directions of one class are orthogonal. -/
theorem dot_qd_ne {s t : ℕ} (hst : s ≠ t) (hc : cls mat tr s = cls mat tr t) :
    dotProduct (qd (cls mat tr) X G s) (qd (cls mat tr) X G t) = 0 := by
  rcases lt_or_gt_of_ne hst with h | h
  · exact dot_qd_orth mat tr X G h hc
  · rw [dotProduct_comm]
    exact dot_qd_orth mat tr X G h hc.symm

/-- c_s = √N ⟨x, dir_s⟩_n. -/
lemma sqrt_mul_ip (s : ℕ) (v : Fin N → ℝ) :
    Real.sqrt N * ip v (gsDir (cls mat tr) (xin X G) s) = dotProduct (qd (cls mat tr) X G s) v := by
  rw [qd, smul_dotProduct, smul_eq_mul, ip, dotProduct_comm, dotProduct, ← Real.sqrt_div_self]
  ring

/-- √N ⟨u, v⟩_n dir_s = ⟨u, v⟩ q_s. -/
lemma sqrt_smul_ip (s : ℕ) (u v : Fin N → ℝ) :
    Real.sqrt N • ip u v • gsDir (cls mat tr) (xin X G) s = dotProduct u v • qd (cls mat tr) X G s := by
  rw [qd, smul_smul, smul_smul, ip, dotProduct, ← Real.sqrt_div_self]
  congr 1
  ring

/-- ⟨q_s, v⟩ q_s = ⟨v, dir_s⟩_n dir_s. -/
lemma dot_qd_smul (s : ℕ) (v : Fin N → ℝ) :
    dotProduct (qd (cls mat tr) X G s) v • qd (cls mat tr) X G s
      = ip v (gsDir (cls mat tr) (xin X G) s) • gsDir (cls mat tr) (xin X G) s := by
  rw [qd, smul_dotProduct, smul_eq_mul, smul_smul]
  congr 1
  rw [mul_comm, ← mul_assoc, Programs.inv_sqrt_mul_self, dotProduct_comm, ip, dotProduct, div_eq_inv_mul]

/-- The input of k lies in the span of its class's directions: x = Σ_{s ≤ k, class of k} ⟨q_s, x⟩ q_s. -/
theorem xin_span {w : Fin M} {b : Bool} {k : ℕ} (hmk : mat k = w) (htk : tr k = b) :
    xin X G k = ∑ s : Fin (k + 1), if mat s = w ∧ tr s = b then
      dotProduct (qd (cls mat tr) X G s) (xin X G k) • qd (cls mat tr) X G s else 0 := by
  conv_lhs => rw [gs_span (cls mat tr) (xin X G) k]
  rw [← Fin.sum_univ_eq_sum_range (fun s => (if cls mat tr s = cls mat tr k then
    ip (xin X G k) (gsDir (cls mat tr) (xin X G) s) else 0) • gsDir (cls mat tr) (xin X G) s)]
  refine sum_congr rfl fun s _ => ?_
  have hc : cls mat tr s = cls mat tr k ↔ mat s = w ∧ tr s = b := by rw [cls_eq_iff, hmk, htk]
  by_cases h : mat s = w ∧ tr s = b
  · rw [ite_eq_left (hc.2 h), ite_eq_left h, dot_qd_smul]
  · rw [ite_eq_right (mt hc.1 h), ite_eq_right h, zero_smul]

/-- Σ_{s ≤ k, class of k} c_s² = ‖x‖² for c_s = ⟨q_s, x⟩. -/
theorem sum_coef_sq {w : Fin M} {b : Bool} {k : ℕ} (hmk : mat k = w) (htk : tr k = b) :
    ∑ s : Fin (k + 1), (if mat s = w ∧ tr s = b then dotProduct (qd (cls mat tr) X G s) (xin X G k) ^ 2 else 0)
      = ∑ i, xin X G k i ^ 2 := by
  calc _ = dotProduct (∑ s : Fin (k + 1), if mat s = w ∧ tr s = b then
        dotProduct (qd (cls mat tr) X G s) (xin X G k) • qd (cls mat tr) X G s else 0) (xin X G k) := by
        rw [sum_dotProduct]
        refine sum_congr rfl fun s _ => ?_
        split_ifs
        · rw [smul_dotProduct, smul_eq_mul, sq]
        · simp [dotProduct]
    _ = ∑ i, xin X G k i ^ 2 := by
        rw [← xin_span mat tr X G hmk htk]
        simp [dotProduct, sq]

/-- If every input of a class (w, b) is supported on coordinates < d, so is every direction of that class. -/
theorem qd_support {d : ℕ} {w : Fin M} {b : Bool}
    (hx : ∀ t < K, mat t = w → tr t = b → ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0) :
    ∀ t < K, mat t = w → tr t = b → ∀ i : Fin N, d ≤ (i : ℕ) → qd (cls mat tr) X G t i = 0 := by
  intro t ht hm hb i hi
  have hcl : ∀ a, cls mat tr a = cls mat tr t → mat a = w ∧ tr a = b := fun a hc => by
    rw [cls_eq_iff] at hc
    exact ⟨hc.1.trans hm, hc.2.trans hb⟩
  rw [qd, Pi.smul_apply, gsDir_support (cls mat tr) (xin X G) (fun i : Fin N => d ≤ (i : ℕ)) t
    (fun a ha hc => hx a (ha.trans_lt ht) (hcl a hc).1 (hcl a hc).2) i hi, smul_zero]

end Dirs

/-! ### Prefixes -/

section Prefix

/-- Inputs read only the earlier G-vars, so they agree on a prefix. -/
lemma xin_restr {j K : ℕ} (h : j ≤ K) (G : Fin N → Fin K → ℝ) {a : ℕ} (ha : a ≤ j) :
    xin X (fun i (b : Fin j) => G i (Fin.castLE h b)) a = xin X G a := by
  unfold xin
  rw [dite_eq_left ha, dite_eq_left (ha.trans h)]
  rfl

/-- Directions agree on a prefix. -/
lemma gsDir_restr {j K : ℕ} (h : j ≤ K) (G : Fin N → Fin K → ℝ) {s : ℕ} (hs : s ≤ j) :
    gsDir (cls mat tr) (xin X (fun i (b : Fin j) => G i (Fin.castLE h b))) s = gsDir (cls mat tr) (xin X G) s :=
  (Programs.gs_congr (cls mat tr) (xin X _) s fun _ ha => xin_restr X h G (ha.trans hs)).1

/-- Pivots agree on a prefix. -/
lemma gsNrm_restr {j K : ℕ} (h : j ≤ K) (G : Fin N → Fin K → ℝ) {s : ℕ} (hs : s ≤ j) :
    gsNrm (cls mat tr) (xin X (fun i (b : Fin j) => G i (Fin.castLE h b))) s = gsNrm (cls mat tr) (xin X G) s :=
  (Programs.gs_congr (cls mat tr) (xin X _) s fun _ ha => xin_restr X h G (ha.trans hs)).2.2.1

/-- Unit directions agree on a prefix. -/
lemma qd_restr {j K : ℕ} (h : j ≤ K) (G : Fin N → Fin K → ℝ) {s : ℕ} (hs : s ≤ j) :
    qd (cls mat tr) X (fun i (b : Fin j) => G i (Fin.castLE h b)) s = qd (cls mat tr) X G s := by
  rw [qd, qd, gsDir_restr mat tr X h G hs]

/-- The first j G-vars computed from the answers depend only on the first j answers. -/
theorem Fprog_restr {j : ℕ} : ∀ K (h : j ≤ K) (A : Fin N → Fin K → ℝ),
    (fun i (b : Fin j) => Fprog mat tr X K A i (Fin.castLE h b))
      = Fprog mat tr X j (fun i b => A i (Fin.castLE h b)) := by
  intro K h
  induction K, h using Nat.le_induction with
  | base => exact fun A => rfl
  | succ K hK ih =>
      intro A
      funext i b
      show Fin.snoc (α := fun _ => ℝ) (Fprog mat tr X K (fun i' => Fin.init (A i')) i) _
        (Fin.castSucc (Fin.castLE hK b)) = _
      rw [Fin.snoc_castSucc]
      exact congrFun (congrFun (ih fun i' => Fin.init (A i')) i) b

/-- The first j resampled answers depend only on the first j columns of the driving array. -/
theorem ansS_restr {j : ℕ} : ∀ K (h : j ≤ K) (E : Fin N → Fin K → ℝ),
    (fun i (b : Fin j) => ansS mat tr X K E i (Fin.castLE h b))
      = ansS mat tr X j (fun i b => E i (Fin.castLE h b)) := by
  intro K h
  induction K, h using Nat.le_induction with
  | base => exact fun E => rfl
  | succ K hK ih =>
      intro E
      funext i b
      show Fin.snoc (α := fun _ => ℝ) (ansS mat tr X K (fun i' => Fin.init (E i')) i) _
        (Fin.castSucc (Fin.castLE hK b)) = _
      rw [Fin.snoc_castSucc]
      exact congrFun (congrFun (ih fun i' => Fin.init (E i')) i) b

/-- The first j executed answers are the answers of the program run to j instructions. -/
theorem ansR_restr (W : Idx M N → ℝ) {j : ℕ} : ∀ K (h : j ≤ K),
    (fun i (b : Fin j) => ansR mat tr X K W i (Fin.castLE h b)) = ansR mat tr X j W := by
  intro K h
  induction K, h using Nat.le_induction with
  | base => rfl
  | succ K hK ih =>
      funext i b
      show Fin.snoc (α := fun _ => ℝ) (ansR mat tr X K W i) _ (Fin.castSucc (Fin.castLE hK b)) = _
      rw [Fin.snoc_castSucc]
      exact congrFun (congrFun ih i) b

/-- Exact resampling of the answers: the executed answers have the law of the resampled answers. -/
theorem ansR_law (hX : Meas X) (K : ℕ) :
    (matsLaw M N).map (ansR mat tr X K) = (Limits.weightLaw N K).map (ansS mat tr X K) := by
  have h := congrArg (Measure.map Prod.fst) (resampleGen_joint mat tr X hX (M := M) (n := N) K)
  rw [Measure.map_map measurable_fst (measurable_jointR mat tr X hX K),
    Measure.map_map measurable_fst (measurable_jointS mat tr X hX K)] at h
  have e : Prod.fst ∘ jointS mat tr X (M := M) (n := N) K = ansS mat tr X K ∘ Prod.fst := rfl
  rwa [e, ← Measure.map_map (measurable_ansS mat tr X hX K) measurable_fst, Measure.map_fst_prod,
    measure_univ, one_smul] at h

/-- Columns agree on a prefix. -/
lemma colOf_restr {j K : ℕ} (h : j ≤ K) (A : Fin N → Fin K → ℝ) {s : ℕ} (hs : s < j) :
    colOf (fun i (b : Fin j) => A i (Fin.castLE h b)) s = colOf A s := by
  funext i
  simp only [colOf, dite_eq_left hs, dite_eq_left (hs.trans_le h)]
  rfl

/-- G-var k from the answers: `newCoord` of the stage-k prefix. -/
lemma colOf_Fprog {k K : ℕ} (hk : k < K) (A : Fin N → Fin K → ℝ) :
    colOf (Fprog mat tr X K A) k
      = newCoord mat tr X (Fprog mat tr X k (fun i b => A i (Fin.castLE hk.le b)))
          (colOf (fun i (b : Fin (k + 1)) => A i (Fin.castLE (Nat.succ_le_of_lt hk) b))) := by
  funext i
  have h1 : Fprog mat tr X K A i (Fin.castLE (Nat.succ_le_of_lt hk) (Fin.last k))
      = Fprog mat tr X (k + 1) (fun i b => A i (Fin.castLE (Nat.succ_le_of_lt hk) b)) i (Fin.last k) :=
    congrFun (congrFun (Fprog_restr mat tr X K (Nat.succ_le_of_lt hk) A) i) (Fin.last k)
  simp only [colOf, dite_eq_left hk]
  refine h1.trans ?_
  show Fin.snoc (α := fun _ => ℝ) _ (newCoord mat tr X (Fprog mat tr X k _) _ i) (Fin.last k) = _
  rw [Fin.snoc_last]
  rfl

end Prefix

/-! ### Lemma 2: the transposed use of an ordered matrix -/

section Chron

variable {w : Fin M} {K : ℕ}

/-- **E1.** For an ordered matrix w and a transposed use k of it, for ANY answers A with G = Fprog A,
    x = x̃^k, q the directions and c_s = ⟨q_s, x⟩:
    √N g^k = Σ_{s ≤ k, transposed use of w} c_s a_s + Σ_{t < K, forward use of w} ⟨a_t, x⟩ q_t. -/
theorem gvar_bwd_eq (hO : Ordered mat tr w K) {k : ℕ} (hk : k < K) (hmk : mat k = w) (htk : tr k = true)
    (A : Fin N → Fin K → ℝ) :
    Real.sqrt N • colOf (Fprog mat tr X K A) k
      = (∑ s : Fin (k + 1), if mat s = w ∧ tr s = true then
          dotProduct (qd (cls mat tr) X (Fprog mat tr X K A) s) (xin X (Fprog mat tr X K A) k) • colOf A s else 0)
        + ∑ t : Fin K, if mat t = w ∧ tr t = false then
          dotProduct (colOf A t) (xin X (Fprog mat tr X K A) k) • qd (cls mat tr) X (Fprog mat tr X K A) t else 0 := by
  set G := Fprog mat tr X K A with hG
  have hG' : Fprog mat tr X k (fun i b => A i (Fin.castLE hk.le b))
      = fun i (b : Fin k) => G i (Fin.castLE hk.le b) := (Fprog_restr mat tr X K hk.le A).symm
  have hT : ∀ s, cls mat tr s = cls mat tr k ↔ mat s = w ∧ tr s = true := fun s => by
    rw [cls_eq_iff, hmk, htk]
  have hF : ∀ t, cls mat tr t = oppClass mat tr k ↔ mat t = w ∧ tr t = false := fun t => by
    rw [cls_eq_opp_iff, hmk, htk]
    cases tr t <;> simp
  rw [colOf_Fprog mat tr X hk A, newCoord_eq_zdot]
  swap
  · intro t htk' hct s hst hcs
    obtain ⟨hmt, htt⟩ := (hF t).1 hct
    obtain ⟨hms, hts⟩ := (hT s).1 hcs
    exact absurd (hO t s (htk'.trans hk) ((hst.trans htk').trans hk) hmt hms htt hts) (not_lt.2 hst.le)
  rw [smul_add, hG', Finset.smul_sum, Finset.smul_sum]
  congr 1
  · refine sum_congr rfl fun s _ => ?_
    have hs : (s : ℕ) ≤ k := Nat.lt_succ_iff.1 s.isLt
    rw [empGram_eq_ip, chol_eq_ip _ _ hs, xin_restr X hk.le G le_rfl, gsDir_restr mat tr X hk.le G hs,
      colOf_restr (Nat.succ_le_of_lt hk) A s.isLt]
    by_cases h : mat s = w ∧ tr s = true
    · rw [ite_eq_left ((hT s).2 h), ite_eq_left h, smul_smul, sqrt_mul_ip]
    · rw [ite_eq_right (mt (hT s).1 h), ite_eq_right h, zero_smul, smul_zero]
  · rw [Fin.sum_univ_eq_sum_range (fun t => if mat t = w ∧ tr t = false then
      dotProduct (colOf A t) (xin X G k) • qd (cls mat tr) X G t else 0)]
    rw [← sum_subset (range_subset_range.2 hk.le)]
    · refine sum_congr rfl fun t ht => ?_
      have htk' := mem_range.1 ht
      by_cases h : mat t = w ∧ tr t = false
      · rw [ite_eq_left ((hF t).2 h), ite_eq_left h, xin_restr X hk.le G le_rfl, colOf_restr (Nat.succ_le_of_lt hk) A
          (htk'.trans (Nat.lt_succ_self k)), gsDir_restr mat tr X hk.le G htk'.le, sqrt_smul_ip]
      · rw [ite_eq_right (mt (hF t).1 h), ite_eq_right h, smul_zero]
    · intro t htK htk'
      rw [ite_eq_right]
      rintro ⟨hmt, htt⟩
      exact htk' (mem_range.2 (hO t k (mem_range.1 htK) hk hmt hmk htt htk))

/-- **E1, executed world.** The same identity for the executed G-vars and answers. -/
theorem gvar_bwd_eq_exec (hO : Ordered mat tr w K) {k : ℕ} (hk : k < K) (hmk : mat k = w) (htk : tr k = true)
    (W : Idx M N → ℝ) :
    Real.sqrt N • colOf (gvarsT mat tr X N K W) k
      = (∑ s : Fin (k + 1), if mat s = w ∧ tr s = true then
          dotProduct (qd (cls mat tr) X (gvarsT mat tr X N K W) s) (xin X (gvarsT mat tr X N K W) k)
            • colOf (ansR mat tr X K W) s else 0)
        + ∑ t : Fin K, if mat t = w ∧ tr t = false then
          dotProduct (colOf (ansR mat tr X K W) t) (xin X (gvarsT mat tr X N K W) k)
            • qd (cls mat tr) X (gvarsT mat tr X N K W) t else 0 := by
  rw [(gvarsT_eq_Fprog mat tr X W K).1]
  exact gvar_bwd_eq mat tr X hO hk hmk htk _

/-- Column s of the resampled answers: Π_opp e_s, or 0 when q_s = 0 (q read from the stage-K G-vars). -/
theorem ansS_col {s : ℕ} (hs : s < K) (E : Fin N → Fin K → ℝ) :
    colOf (ansS mat tr X K E) s
      = if qd (cls mat tr) X (Fprog mat tr X K (ansS mat tr X K E)) s = 0 then 0
        else projOut mat tr X (Fprog mat tr X K (ansS mat tr X K E)) (oppClass mat tr s) s (colOf E s) := by
  set G := Fprog mat tr X K (ansS mat tr X K E) with hG
  have hs1 : s + 1 ≤ K := Nat.succ_le_of_lt hs
  have hpre : Fprog mat tr X s (ansS mat tr X s (fun i b => E i (Fin.castLE hs.le b)))
      = fun i (b : Fin s) => G i (Fin.castLE hs.le b) := by
    rw [← ansS_restr mat tr X K hs.le E, ← Fprog_restr mat tr X K hs.le]
  have hcol : colOf (ansS mat tr X K E) s
      = ansStepS mat tr X (Fprog mat tr X s (ansS mat tr X s (fun i b => E i (Fin.castLE hs.le b))))
          (colOf E s) := by
    funext i
    have h1 := congrFun (congrFun (ansS_restr mat tr X K hs1 E) i) (Fin.last s)
    simp only [colOf, dite_eq_left hs]
    refine h1.trans ?_
    have he : (fun i' => E i' (Fin.castLE hs1 (Fin.last s))) = colOf E s := by
      funext i'
      simp only [colOf, dite_eq_left hs]
      rfl
    show Fin.snoc (α := fun _ => ℝ) _ (ansStepS mat tr X (Fprog mat tr X s _) _ i) (Fin.last s) = _
    rw [Fin.snoc_last]
    beta_reduce
    rw [he]
    rfl
  rw [hcol, hpre, ansStepS]
  refine if_congr ?_ rfl ?_
  · rw [gsNrm_restr mat tr X hs.le G le_rfl, qd_eq_zero_iff]
  unfold projOut
  congr 1
  refine sum_congr rfl fun t _ => ?_
  rw [qd_restr mat tr X hs.le G t.isLt.le]

/-- **E2, forward use.** A resampled forward answer of an ordered matrix is e_t, or 0 when q_t = 0. -/
theorem ansS_col_fwd (hO : Ordered mat tr w K) {t : ℕ} (ht : t < K) (hm : mat t = w) (htr : tr t = false)
    (E : Fin N → Fin K → ℝ) :
    colOf (ansS mat tr X K E) t
      = if qd (cls mat tr) X (Fprog mat tr X K (ansS mat tr X K E)) t = 0 then 0 else colOf E t := by
  rw [ansS_col mat tr X ht]
  congr 1
  rw [projOut, sub_eq_self]
  refine sum_eq_zero fun u _ => ite_eq_right fun hc => ?_
  obtain ⟨hmu, htu⟩ := (cls_eq_opp_iff mat tr).1 hc
  rw [htr, ne_eq, Bool.not_eq_false] at htu
  exact absurd (hO t u ht (u.isLt.trans ht) hm (hmu.trans hm) htr htu) (not_lt.2 u.isLt.le)

/-- **E2, transposed use.** A resampled transposed answer of an ordered matrix is
    (I − Σ_{t < K, forward use of w} q_t q_tᵀ) e_s, or 0 when q_s = 0. -/
theorem ansS_col_bwd (hO : Ordered mat tr w K) {s : ℕ} (hs : s < K) (hm : mat s = w) (htr : tr s = true)
    (E : Fin N → Fin K → ℝ) :
    colOf (ansS mat tr X K E) s
      = if qd (cls mat tr) X (Fprog mat tr X K (ansS mat tr X K E)) s = 0 then 0
        else colOf E s - ∑ t : Fin K, if mat t = w ∧ tr t = false then
          dotProduct (qd (cls mat tr) X (Fprog mat tr X K (ansS mat tr X K E)) t) (colOf E s)
            • qd (cls mat tr) X (Fprog mat tr X K (ansS mat tr X K E)) t else 0 := by
  set q := qd (cls mat tr) X (Fprog mat tr X K (ansS mat tr X K E))
  have hF : ∀ t, cls mat tr t = oppClass mat tr s ↔ mat t = w ∧ tr t = false := fun t => by
    rw [cls_eq_opp_iff, hm, htr]
    cases tr t <;> simp
  rw [ansS_col mat tr X hs]
  congr 1
  rw [projOut, Fin.sum_univ_eq_sum_range (fun t => if cls mat tr t = oppClass mat tr s then
      dotProduct (q t) (colOf E s) • q t else 0),
    Fin.sum_univ_eq_sum_range (fun t => if mat t = w ∧ tr t = false then dotProduct (q t) (colOf E s) • q t else 0)]
  congr 1
  rw [← sum_subset (range_subset_range.2 hs.le)]
  · exact sum_congr rfl fun t _ => if_congr (hF t) rfl rfl
  · intro t htK hts
    rw [ite_eq_right]
    rintro ⟨hmt, htt⟩
    exact hts (mem_range.2 (hO t s (mem_range.1 htK) hs hmt hm htt htr))

/-- Resampled answers are orthogonal to the earlier directions of the opposite class: ⟪q_t, a_s⟫ = 0. -/
theorem dot_qd_ansS {s t : ℕ} (hs : s < K) (hts : t < s) (hm : mat t = mat s) (htr : tr t ≠ tr s)
    (E : Fin N → Fin K → ℝ) :
    dotProduct (qd (cls mat tr) X (Fprog mat tr X K (ansS mat tr X K E)) t) (colOf (ansS mat tr X K E) s) = 0 := by
  rw [ansS_col mat tr X hs]
  split_ifs
  · simp [dotProduct]
  · rw [dotProduct_comm]
    exact dot_projOut_qd mat tr X _ _ hts ((cls_eq_opp_iff mat tr).2 ⟨hm, htr⟩) _

/-- Executed answers are orthogonal to the earlier directions of the opposite class: ⟪q_t, a_s⟫ = 0. -/
theorem dot_qd_ansR {s t : ℕ} (hs : s < K) (hts : t < s) (hm : mat t = mat s) (htr : tr t ≠ tr s)
    (W : Idx M N → ℝ) :
    dotProduct (qd (cls mat tr) X (Fprog mat tr X K (ansR mat tr X K W)) t) (colOf (ansR mat tr X K W) s) = 0 := by
  have h := gvarsT_eq_Fprog mat tr X W K
  rw [h.2 s hs, h.1, dotProduct_comm]
  exact dot_projOut_qd mat tr X _ _ hts ((cls_eq_opp_iff mat tr).2 ⟨hm, htr⟩) _

end Chron

end TensorEngine.TransposeBounds
