/- The hypotheses of the regression form on the basis event (P76 (2.9)–(2.10), note N1; gap G5a).

   Retained finsets S_X (earlier inputs of the current class) and S_U (earlier inputs of the opposite class) with
   invertible restricted Grams C_n, D_n, every earlier same-class input a combination of S_X and every earlier
   opposite-class input a combination of the retained ones before it: then c_n = C_n⁻¹b_n and
   d_n = D_n⁻¹(w_n − J_nc_n) (extended by 0) satisfy the projection and normal equations of `newCoord_regression`
   (`regression_hyps_of_basis_event`), so the new resampled G-var is Y c_n + U d_n + s_n (I − P_U) e
   (`resGen_basis_event`), with s_n² = t_n − b_nᵀc_n (`gsNrm_sq_eq`) and Π_opp e = e − U D_n⁻¹(Uᵀe/n)
   (`projOut_eq`). Here (w_n − J_nc_n)_t = ⟨G_t, x_k − X c_n⟩_n by bilinearity. -/
import TensorEngine.Proofs.Programs.Measurable.RegressionForm

open Finset Matrix

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

variable {n : ℕ}

/-- A Gram function Γ restricted to a finset. -/
def gramMat (Γ : ℕ → ℕ → ℝ) (S : Finset ℕ) : Matrix S S ℝ := Matrix.of fun i j => Γ i j

/-- The solution (Γ|_S)⁻¹ b of the restricted normal equations, extended by 0 off S. -/
def solveMat (Γ : ℕ → ℕ → ℝ) (S : Finset ℕ) (b : ℕ → ℝ) (j : ℕ) : ℝ :=
  if h : j ∈ S then ((gramMat Γ S)⁻¹ *ᵥ fun i => b i) ⟨j, h⟩ else 0

lemma solveMat_of_not_mem {Γ : ℕ → ℕ → ℝ} {S : Finset ℕ} {b : ℕ → ℝ} {j : ℕ} (h : j ∉ S) :
    solveMat Γ S b j = 0 := dite_eq_right h

/-- The normal equations: Σ_(j∈S) Γ_ij ((Γ|_S)⁻¹b)_j = b_i on S. -/
lemma sum_mul_solveMat {Γ : ℕ → ℕ → ℝ} {S : Finset ℕ} (hS : IsUnit (gramMat Γ S).det) (b : ℕ → ℝ) {i : ℕ}
    (hi : i ∈ S) : ∑ j ∈ S, Γ i j * solveMat Γ S b j = b i := by
  have h : (gramMat Γ S * (gramMat Γ S)⁻¹) *ᵥ (fun i : S => b i) = fun i : S => b i := by
    rw [mul_nonsing_inv _ hS, one_mulVec]
  rw [← mulVec_mulVec] at h
  rw [← sum_coe_sort S, ← congrFun h ⟨i, hi⟩]
  refine sum_congr rfl fun j _ => ?_
  rw [solveMat, dite_eq_left j.2]
  rfl

/-- The Gram matrix ⟨u_i, u_j⟩_n of the vectors indexed by a finset. -/
abbrev gramOn (u : ℕ → Fin n → ℝ) (S : Finset ℕ) : Matrix S S ℝ := gramMat (fun i j => ip (u i) (u j)) S

/-- The empirical normal-equation solution (gram u S)⁻¹ b, extended by 0 off S. -/
abbrev solveOn (u : ℕ → Fin n → ℝ) (S : Finset ℕ) (b : ℕ → ℝ) : ℕ → ℝ := solveMat (fun i j => ip (u i) (u j)) S b

/-- A sum over a range containing S of a family weighted by `solveMat` is a sum over S. -/
lemma sum_range_solveMat {E : Type*} [AddCommMonoid E] [Module ℝ E] {Γ : ℕ → ℕ → ℝ} {S : Finset ℕ}
    {b : ℕ → ℝ} {k : ℕ} (hS : S ⊆ range k) (y : ℕ → E) :
    ∑ j ∈ range k, solveMat Γ S b j • y j = ∑ j ∈ S, solveMat Γ S b j • y j :=
  (sum_subset hS fun j _ hj => by rw [solveMat_of_not_mem hj, zero_smul]).symm

/-- On the retained vectors: ⟨Σ_{j∈S} d_j u_j, u_i⟩_n = b_i for d = (gram u S)⁻¹ b. -/
lemma ip_solveOn {u : ℕ → Fin n → ℝ} {S : Finset ℕ} (hS : IsUnit (gramOn u S).det) (b : ℕ → ℝ) {i : ℕ}
    (hi : i ∈ S) : ip (∑ j ∈ S, solveOn u S b j • u j) (u i) = b i := by
  rw [ip_sum_left, ← sum_mul_solveMat hS b hi]
  exact sum_congr rfl fun j _ => by rw [ip_smul_left, ip_comm, mul_comm]

/-- **Normal equations on the span**: d = (gram u S)⁻¹ b with b_i = ⟨v_i, r⟩_n satisfies
    ⟨Σ_{j∈S} d_j u_j, u_t⟩_n = ⟨v_t, r⟩_n for every t with (u_t, v_t) one combination of the retained (u_j, v_j). -/
lemma ip_solveOn_span {u v : ℕ → Fin n → ℝ} {S : Finset ℕ} (hS : IsUnit (gramOn u S).det) (r : Fin n → ℝ)
    {t : ℕ} (ht : ∃ α : ℕ → ℝ, u t = ∑ j ∈ S, α j • u j ∧ v t = ∑ j ∈ S, α j • v j) :
    ip (∑ j ∈ S, solveOn u S (fun i => ip (v i) r) j • u j) (u t) = ip (v t) r := by
  obtain ⟨α, hu, hv⟩ := ht
  rw [hu, hv, ip_sum_right, ip_sum_left]
  exact sum_congr rfl fun j hj => by rw [ip_smul_right, ip_smul_left, ip_solveOn hS _ hj]

/-- A retained index is the combination of the retained ones with coefficient 1 on itself. -/
lemma span_of_mem {u v : ℕ → Fin n → ℝ} {S : Finset ℕ} {t : ℕ} (ht : t ∈ S) :
    ∃ α : ℕ → ℝ, u t = ∑ j ∈ S, α j • u j ∧ v t = ∑ j ∈ S, α j • v j :=
  ⟨fun j => if j = t then 1 else 0, by simp [ite_smul, ht], by simp [ite_smul, ht]⟩

variable {N : ℕ} (c : ℕ → Fin N) (x : ℕ → Fin n → ℝ) {k : ℕ} {cf : ℕ → ℝ}

/-- s_n² = t_n − b_nᵀc_n under the projection hypothesis. -/
lemma gsNrm_sq_eq (hcf : ∀ j < k, cf j ≠ 0 → c j = c k)
    (horth : ∀ s < k, c s = c k → ip (x k - ∑ j ∈ range k, cf j • x j) (x s) = 0) :
    gsNrm c x k ^ 2 = ip (x k) (x k) - ∑ j ∈ range k, cf j * ip (x j) (x k) := by
  have hr0 : ∑ j ∈ range k, cf j * ip (x j) (x k - ∑ j ∈ range k, cf j • x j) = 0 := sum_eq_zero fun j hj => by
    by_cases h0 : cf j = 0
    · rw [h0, zero_mul]
    · rw [ip_comm, horth j (mem_range.1 hj) (hcf j (mem_range.1 hj) h0), mul_zero]
  rw [← ip_res_self, ← resid_eq_gsRes c x hcf horth]
  rw [ip_sub_left (x k), ip_sum_left]
  simp_rw [ip_smul_left]
  rw [hr0, sub_zero, ip_comm, ip_sub_left, ip_sum_left]
  simp_rw [ip_smul_left]

variable {S : Finset ℕ}

/-- c_n = C_n⁻¹ b_n with b_n = ⟨X, x_k⟩_n (extended by 0). -/
abbrev cReg (S : Finset ℕ) (k : ℕ) : ℕ → ℝ := solveOn x S fun i => ip (x i) (x k)

/-- d_n = D_n⁻¹ (w_n − J_n c_n), (w_n − J_n c_n)_t = ⟨V_t, x_k − X c_n⟩_n (extended by 0). -/
abbrev dReg (V : ℕ → Fin n → ℝ) (SX SU : Finset ℕ) (k : ℕ) : ℕ → ℝ :=
  solveOn x SU fun t => ip (V t) (x k - ∑ j ∈ range k, cReg x SX k j • x j)

/-- If V_j = Σ_{s ≤ j} L_js y_s for j ≤ t and x_t = Σ_{j∈T} α_j x_j over earlier same-class inputs, then
    V_t = Σ_{j∈T} α_j V_j (the pivot of t is 0). -/
lemma transport_comb (y V : ℕ → Fin n → ℝ) {t : ℕ} {T : Finset ℕ}
    (hT : ∀ j ∈ T, j < t ∧ c j = c t) {α : ℕ → ℝ} (hx : x t = ∑ j ∈ T, α j • x j)
    (hV : ∀ j ≤ t, V j = ∑ s ∈ range (j + 1), gsL c x j s • y s) : V t = ∑ j ∈ T, α j • V j := by
  set α' : ℕ → ℝ := fun j => if j ∈ T then α j else 0
  have hTr : T ⊆ range t := fun j hj => mem_range.2 (hT j hj).1
  have hext : ∀ z : ℕ → Fin n → ℝ, ∑ j ∈ range t, α' j • z j = ∑ j ∈ T, α j • z j := fun z => by
    simp only [α', ite_smul, zero_smul, sum_ite_mem, inter_eq_right.2 hTr]
  have hcf : ∀ j < t, α' j ≠ 0 → c j = c t := fun j _ hj => by
    by_contra hc
    exact hj (ite_eq_right fun hm => hc (hT j hm).2)
  have hres : x t - ∑ j ∈ range t, α' j • x j = 0 := by rw [hext, ← hx, sub_self]
  have horth : ∀ s < t, c s = c t → ip (x t - ∑ j ∈ range t, α' j • x j) (x s) = 0 := fun s _ _ => by
    rw [hres, ip_zero_left]
  have hnrm : gsNrm c x t = 0 := by
    rw [gsNrm, ← resid_eq_gsRes c x hcf horth, hres, ip_zero_left, Real.sqrt_zero]
  rw [hV t le_rfl, sum_range_succ, gsL_diag, hnrm, zero_smul, add_zero, sum_gsL_transport c x y hcf horth,
    ← hext]
  exact sum_congr rfl fun j hj => by rw [hV j (mem_range.1 hj).le]

/-- Every earlier opposite-class pair (x_t, V_t) is one combination of the retained pairs. -/
lemma span_pair (y : ℕ → Fin n → ℝ) {V : ℕ → Fin n → ℝ} {w : Fin N}
    (hV : ∀ j < k, V j = ∑ s ∈ range (j + 1), gsL c x j s • y s) (hS : ∀ t ∈ S, t < k ∧ c t = w)
    (hspan : ∀ t < k, c t = w → t ∉ S → ∃ α : ℕ → ℝ, x t = ∑ j ∈ S with j < t, α j • x j)
    {t : ℕ} (ht : t < k) (hc : c t = w) :
    ∃ α : ℕ → ℝ, x t = ∑ j ∈ S, α j • x j ∧ V t = ∑ j ∈ S, α j • V j := by
  by_cases hm : t ∈ S
  · exact span_of_mem hm
  obtain ⟨α, hx⟩ := hspan t ht hc hm
  have hT : ∀ j ∈ S.filter (· < t), j < t ∧ c j = c t := fun j hj => by
    rw [mem_filter] at hj
    exact ⟨hj.2, (hS j hj.1).2.trans hc.symm⟩
  have hVt := transport_comb c x y V hT hx fun j hj => hV j (lt_of_le_of_lt hj ht)
  refine ⟨fun j => if j < t then α j else 0, ?_, ?_⟩
  · rw [hx, sum_filter]
    simp only [ite_smul, zero_smul]
  · rw [hVt, sum_filter]
    simp only [ite_smul, zero_smul]

/-- **The regression hypotheses on the basis event** (P76 (2.9)–(2.10)): c_n = C_n⁻¹b_n and
    d_n = D_n⁻¹(w_n − J_nc_n) satisfy the class supports, the projection equations and the opposite-class
    normal equations of `newCoord_regression`, for V_j = Σ_{s ≤ j} L_js y_s. -/
theorem regression_hyps_of_basis_event (y : ℕ → Fin n → ℝ)
    {V : ℕ → Fin n → ℝ} {w : Fin N} {SX SU : Finset ℕ}
    (hV : ∀ j < k, V j = ∑ s ∈ range (j + 1), gsL c x j s • y s)
    (hSX : ∀ j ∈ SX, j < k ∧ c j = c k) (hSU : ∀ t ∈ SU, t < k ∧ c t = w)
    (hspanX : ∀ s < k, c s = c k → ∃ α : ℕ → ℝ, x s = ∑ j ∈ SX, α j • x j)
    (hspanU : ∀ t < k, c t = w → t ∉ SU → ∃ α : ℕ → ℝ, x t = ∑ j ∈ SU with j < t, α j • x j)
    (hC : IsUnit (gramOn x SX).det) (hD : IsUnit (gramOn x SU).det) :
    (∀ j < k, cReg x SX k j ≠ 0 → c j = c k) ∧
    (∀ s < k, c s = c k → ip (x k - ∑ j ∈ range k, cReg x SX k j • x j) (x s) = 0) ∧
    (∀ t < k, dReg x V SX SU k t ≠ 0 → c t = w) ∧
    (∀ t < k, c t = w → ip (∑ t' ∈ range k, dReg x V SX SU k t' • x t') (x t)
      = ip (V t) (x k - ∑ j ∈ range k, cReg x SX k j • x j)) := by
  have hsub : ∀ {T : Finset ℕ} {p : ℕ → Prop}, (∀ j ∈ T, j < k ∧ p j) → T ⊆ range k :=
    fun hT j hj => mem_range.2 (hT j hj).1
  refine ⟨fun j _ hj => ?_, fun s hs hc => ?_, fun t _ ht => ?_, fun t ht hc => ?_⟩
  · by_contra hc
    exact hj (solveMat_of_not_mem fun hm => hc (hSX j hm).2)
  · obtain ⟨α, hx⟩ := hspanX s hs hc
    rw [ip_sub_left, sum_range_solveMat (hsub hSX),
      ip_solveOn_span (v := x) hC (x k) ⟨α, hx, hx⟩, ip_comm, sub_self]
  · by_contra hc
    exact ht (solveMat_of_not_mem fun hm => hc (hSU t hm).2)
  · rw [sum_range_solveMat (hsub hSU)]
    exact ip_solveOn_span hD _ (span_pair c x y hV hSU hspanU ht hc)

section GenX

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap)

/-- Π_opp e = (I − P_U) e = e − U D_n⁻¹ (Uᵀe/n) when the retained opposite-class inputs span all earlier ones. -/
theorem projOut_eq {G : Fin n → Fin k → ℝ} {SU : Finset ℕ}
    (hSU : ∀ t ∈ SU, t < k ∧ cls mat tr t = oppClass mat tr k)
    (hspan : ∀ t < k, cls mat tr t = oppClass mat tr k → ∃ α : ℕ → ℝ, GenX.xin X G t = ∑ j ∈ SU, α j • GenX.xin X G j)
    (hD : IsUnit (gramOn (GenX.xin X G) SU).det) (e : Fin n → ℝ) :
    GenX.projOut mat tr X G (oppClass mat tr k) k e
      = e - ∑ j ∈ SU, solveOn (GenX.xin X G) SU (fun i => ip (GenX.xin X G i) e) j • GenX.xin X G j := by
  set c := cls mat tr
  set x := GenX.xin X G
  set β := solveOn x SU fun i => ip (x i) e
  have hsub : SU ⊆ range k := fun j hj => mem_range.2 (hSU j hj).1
  have h := sum_eq_sum_gsDir c x (k := k) (w := oppClass mat tr k) (d := β) (ρ := fun u => ip (gsDir c x u) e)
    (fun t _ ht => by
      by_contra hc
      exact ht (solveMat_of_not_mem fun hm => hc (hSU t hm).2))
    (fun t ht hc => by
      obtain ⟨α, hx⟩ := hspan t ht hc
      rw [sum_range_solveMat hsub, ip_solveOn_span (v := x) hD e ⟨α, hx, hx⟩]
      conv_lhs => rw [eq_sum_gsDir c x t]
      rw [ip_sum_left]
      simp_rw [ip_smul_left])
  rw [← sum_range_solveMat hsub, h, GenX.projOut]
  congr 1
  rw [← Fin.sum_univ_eq_sum_range (fun u => (if c u = oppClass mat tr k then ip (gsDir c x u) e else 0) •
    gsDir c x u)]
  refine sum_congr rfl fun t _ => ?_
  split_ifs
  · rw [dotProduct_comm, dot_qd_smul_qd, ip_comm]
  · rw [zero_smul]

/-- **The resampled new G-var on the basis event** (P76 (2.9)–(2.10)): with retained bases S_X, S_U spanning the
    earlier inputs of each class (each non-retained opposite-class input spanned by the retained ones before it) and
    invertible restricted Grams, the new G-var of `resGen` is Y c_n + U d_n + s_n (I − P_U) e. -/
theorem resGen_basis_event (E : Fin n → Fin (k + 1) → ℝ) {G : Fin n → Fin k → ℝ}
    (hGE : GenX.resGen mat tr X k (fun i => Fin.init (E i)) = G) {SX SU : Finset ℕ}
    (hSX : ∀ j ∈ SX, j < k ∧ cls mat tr j = cls mat tr k)
    (hSU : ∀ t ∈ SU, t < k ∧ cls mat tr t = oppClass mat tr k)
    (hspanX : ∀ s < k, cls mat tr s = cls mat tr k →
      ∃ α : ℕ → ℝ, GenX.xin X G s = ∑ j ∈ SX, α j • GenX.xin X G j)
    (hspanU : ∀ t < k, cls mat tr t = oppClass mat tr k → t ∉ SU →
      ∃ α : ℕ → ℝ, GenX.xin X G t = ∑ j ∈ SU with j < t, α j • GenX.xin X G j)
    (hC : IsUnit (gramOn (GenX.xin X G) SX).det) (hD : IsUnit (gramOn (GenX.xin X G) SU).det) :
    GenX.colOf (GenX.resGen mat tr X (k + 1) E) k
      = ∑ j ∈ SX, cReg (GenX.xin X G) SX k j • GenX.colOf G j
        + ∑ t ∈ SU, dReg (GenX.xin X G) (GenX.colOf G) SX SU k t • GenX.xin X G t
        + gsNrm (cls mat tr) (GenX.xin X G) k • ((fun i => E i (Fin.last k)) - ∑ j ∈ SU,
          solveOn (GenX.xin X G) SU (fun i => ip (GenX.xin X G i) fun i => E i (Fin.last k)) j • GenX.xin X G j) := by
  subst hGE
  set A := GenX.ansS mat tr X k fun i => Fin.init (E i)
  have hV := colOf_Fprog mat tr X k A (GenX.colOf A) fun _ _ => rfl
  obtain ⟨hcf, horth, hd, hdn⟩ :=
    regression_hyps_of_basis_event (cls mat tr) _ _ hV hSX hSU hspanX hspanU hC hD
  rw [resGen_regression mat tr X E hcf horth hd hdn, sum_range_solveMat fun j hj => mem_range.2 (hSX j hj).1,
    sum_range_solveMat fun j hj => mem_range.2 (hSU j hj).1,
    projOut_eq mat tr X hSU (fun t ht hc => (span_pair _ _ _ hV hSU hspanU ht hc).imp fun _ h => h.1) hD]
  rfl

end GenX

end TensorEngine.Programs.Measurable
