/- The regression form of the new G-var (P76 (2.9)–(2.10), note N1; gap G5a).

   In the vocabulary of `GenX`: at stage k with G-vars G and answers a, if the columns of G are the transported
   inputs (column j = Σ_{s ≤ j} L_js γ_s, γ = `gam`), Σ_j c_j x_j is the projection of the input x_k on the earlier
   same-class inputs (r = x_k − Σ_j c_j x_j orthogonal to each of them), and d solves the opposite-class normal
   equations ⟨Σ_t d_t x_t, x_u⟩_n = ⟨G_u, r⟩_n (the paper's D_n d_n = w_n − J_n c_n), then the new G-var is
   Y c_n + U d_n + s_n a_k with s_n = ‖r‖_n (`newCoord_regression`); for a resampled answer a_k = Π_opp e
   (`resGen_regression`, where the column hypothesis always holds: `colOf_Fprog`). Deterministic: it holds for
   every answer array, hence on the basis event. -/
import TensorEngine.Proofs.Programs.General.X.LawG
import TensorEngine.Proofs.Programs.Measurable.GSRegress

open Finset

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap) {n k : ℕ}

/-- ⟨a, q_s⟩ q_t = ⟨a, e_s⟩_n e_t (Euclidean-unit directions q = e/√n). -/
lemma dot_qd_smul_qd (G : Fin n → Fin k → ℝ) (a : Fin n → ℝ) (s t : ℕ) :
    dotProduct a (GenX.qd (cls mat tr) X G s) • GenX.qd (cls mat tr) X G t
      = ip a (gsDir (cls mat tr) (GenX.xin X G) s) • gsDir (cls mat tr) (GenX.xin X G) t := by
  have hn : (Real.sqrt n)⁻¹ * (Real.sqrt n)⁻¹ = (n : ℝ)⁻¹ := by
    rw [← mul_inv, Real.mul_self_sqrt (Nat.cast_nonneg n)]
  simp only [GenX.qd, dotProduct, ip, Pi.smul_apply, smul_eq_mul, smul_smul]
  congr 1
  simp_rw [mul_left_comm _ (Real.sqrt n)⁻¹, ← mul_sum]
  rw [mul_right_comm, hn, div_eq_mul_inv, mul_comm]

variable {G : Fin n → Fin k → ℝ} {a : ℕ → Fin n → ℝ} {cf d : ℕ → ℝ}

/-- **Regression form of the new G-var** (P76 (2.9)): GenX.newCoord = Σ_j c_j G_j + Σ_t d_t x_t + s_n a_k. -/
theorem newCoord_regression
    (hG : ∀ j < k, GenX.colOf G j = ∑ s ∈ range (j + 1), gsL (cls mat tr) (GenX.xin X G) j s • GenX.gam mat tr X G a s)
    (hcf : ∀ j < k, cf j ≠ 0 → cls mat tr j = cls mat tr k)
    (horth : ∀ s < k, cls mat tr s = cls mat tr k →
      ip (GenX.xin X G k - ∑ j ∈ range k, cf j • GenX.xin X G j) (GenX.xin X G s) = 0)
    (hd : ∀ t < k, d t ≠ 0 → cls mat tr t = oppClass mat tr k)
    (hdn : ∀ t < k, cls mat tr t = oppClass mat tr k → ip (∑ t' ∈ range k, d t' • GenX.xin X G t') (GenX.xin X G t)
      = ip (GenX.colOf G t) (GenX.xin X G k - ∑ j ∈ range k, cf j • GenX.xin X G j)) :
    GenX.newCoord mat tr X G a = ∑ j ∈ range k, cf j • GenX.colOf G j + ∑ t ∈ range k, d t • GenX.xin X G t
      + gsNrm (cls mat tr) (GenX.xin X G) k • a k := by
  set c := cls mat tr
  set x := GenX.xin X G
  set r := x k - ∑ j ∈ range k, cf j • x j
  have hr : r = gsRes c x k := resid_eq_gsRes c x hcf horth
  have hY : ∑ s ∈ range k, gsL c x k s • GenX.gam mat tr X G a s = ∑ j ∈ range k, cf j • GenX.colOf G j := by
    rw [sum_gsL_transport c x (GenX.gam mat tr X G a) hcf horth]
    exact sum_congr rfl fun j hj => by rw [hG j (mem_range.1 hj)]
  have hgam : ∀ t < k, ∀ u ≤ t, c u = c t → c t = oppClass mat tr k →
      ip (GenX.gam mat tr X G a u) r = ip (a u) r := fun t htk u hut hcu hct => by
    have hadd : ∀ v w : Fin n → ℝ, ip (v + w) r = ip v r + ip w r := fun v w => by
      simp only [ip, Pi.add_apply, add_mul, sum_add_distrib, add_div]
    rw [GenX.gam, hadd, ip_sum_left, add_eq_left]
    refine sum_eq_zero fun t' _ => ?_
    split_ifs with hc'
    · have hck : c t' = c k := cls_eq_of_opp mat tr (hcu.trans hct) hc'
      unfold GenX.qd
      rw [ip_smul_left, ip_smul_left, hr, ip_comm,
        (gs_orth c x k t' (by
          have := t'.isLt
          omega) hck).1, mul_zero, mul_zero]
    · exact ip_zero_left _
  have hU : ∑ t ∈ range k, d t • x t = ∑ u ∈ range k,
      (if c u = oppClass mat tr k then ip (a u) r else 0) • gsDir c x u :=
    sum_eq_sum_gsDir c x hd fun t ht htw => by
      rw [hdn t ht htw, hG t ht, ip_sum_left]
      refine sum_congr rfl fun u hu => ?_
      rw [ip_smul_left]
      by_cases hcu : c u = c t
      · rw [hgam t ht u (Nat.lt_succ_iff.1 (mem_range.1 hu)) hcu htw]
      · rw [gsL_of_ne c x hcu, zero_mul, zero_mul]
  have hk : gsNrm c x k • (∑ t : Fin k, if c t = oppClass mat tr k then
      dotProduct (a t) (GenX.qd c X G k) • GenX.qd c X G t else 0) = ∑ t ∈ range k, d t • x t := by
    rw [hU, smul_sum, ← Fin.sum_univ_eq_sum_range (fun u => (if c u = oppClass mat tr k then ip (a u) r else 0) •
      gsDir c x u)]
    refine sum_congr rfl fun t _ => ?_
    split_ifs
    · rw [dot_qd_smul_qd, smul_smul, ← ip_smul_right, ← gsRes_eq, ← hr]
    · rw [smul_zero, zero_smul]
  rw [GenX.newCoord]
  change ∑ s : Fin (k + 1), gsL c x k s • GenX.gam mat tr X G a s = _
  rw [Fin.sum_univ_eq_sum_range (fun s => gsL c x k s • GenX.gam mat tr X G a s), sum_range_succ, hY,
    gsL_diag, GenX.gam, smul_add, hk]
  abel


/-- γ_s reads the answers a_0, ..., a_s only. -/
lemma gam_congr_ans {G : Fin n → Fin k → ℝ} {a a' : ℕ → Fin n → ℝ} {s : ℕ} (ha : ∀ t ≤ s, a t = a' t) :
    GenX.gam mat tr X G a s = GenX.gam mat tr X G a' s := by
  unfold GenX.gam
  rw [ha s le_rfl]
  exact congrArg _ (sum_congr rfl fun t _ => by rw [ha t t.isLt.le])

/-- γ_s (s ≤ k) does not see a G-var appended after stage k. -/
lemma gam_snoc (G : Fin n → Fin k → ℝ) (z : Fin n → ℝ) (a : ℕ → Fin n → ℝ) {s : ℕ} (hs : s ≤ k) :
    GenX.gam mat tr X (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) a s = GenX.gam mat tr X G a s := by
  unfold GenX.gam
  rw [GenX.qd_snoc _ X G z hs]
  exact congrArg _ (sum_congr rfl fun t _ => by rw [GenX.qd_snoc _ X G z (t.isLt.le.trans hs)])

/-- The column hypothesis of `newCoord_regression` holds for the G-vars of any answer array. -/
theorem colOf_Fprog : ∀ (k : ℕ) (A : Fin n → Fin k → ℝ) (a : ℕ → Fin n → ℝ), (∀ s < k, a s = GenX.colOf A s) →
    ∀ j < k, GenX.colOf (GenX.Fprog mat tr X k A) j = ∑ s ∈ range (j + 1),
      gsL (cls mat tr) (GenX.xin X (GenX.Fprog mat tr X k A)) j s • GenX.gam mat tr X (GenX.Fprog mat tr X k A) a s
  | 0, _, _, _, j, hj => absurd hj (Nat.not_lt_zero j)
  | k + 1, A', a, ha, j, hj => by
    obtain ⟨A, v, rfl⟩ : ∃ (A : Fin n → Fin k → ℝ) (v : Fin n → ℝ),
        A' = fun i => Fin.snoc (α := fun _ => ℝ) (A i) (v i) :=
      ⟨fun i => Fin.init (A' i), fun i => A' i (Fin.last k), funext fun i => (Fin.snoc_init_self _).symm⟩
    rw [GenX.Fprog_snoc]
    set G := GenX.Fprog mat tr X k A
    set z := GenX.newCoord mat tr X G (GenX.colOf fun i => Fin.snoc (α := fun _ => ℝ) (A i) (v i))
    have hjk : j ≤ k := Nat.lt_succ_iff.1 hj
    have hR : ∑ s ∈ range (j + 1), gsL (cls mat tr) (GenX.xin X fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) j s
        • GenX.gam mat tr X (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) a s
        = ∑ s ∈ range (j + 1), gsL (cls mat tr) (GenX.xin X G) j s • GenX.gam mat tr X G a s :=
      sum_congr rfl fun s hs => by
        rw [gsL_congr _ _ (fun b hb => GenX.xin_snoc X G z (hb.trans hjk)),
          gam_snoc mat tr X G z a ((Nat.lt_succ_iff.1 (mem_range.1 hs)).trans hjk)]
    rw [hR]
    rcases hjk.lt_or_eq with hlt | rfl
    · rw [GenX.colOf_snoc_lt G z hlt]
      exact colOf_Fprog k A a (fun s hs => (ha s (hs.trans (Nat.lt_succ_self k))).trans
        (GenX.colOf_snoc_lt A v hs)) j hlt
    · rw [GenX.colOf_snoc_last]
      simp only [z]
      unfold GenX.newCoord
      change ∑ s : Fin (j + 1), gsL (cls mat tr) (GenX.xin X G) j s • _ = _
      rw [Fin.sum_univ_eq_sum_range (fun s => gsL (cls mat tr) (GenX.xin X G) j s • GenX.gam mat tr X G
        (GenX.colOf fun i => Fin.snoc (α := fun _ => ℝ) (A i) (v i)) s)]
      exact sum_congr rfl fun s hs => by
        rw [gam_congr_ans mat tr X fun t ht => (ha t (by
          have := mem_range.1 hs
          omega)).symm]

/-- **Regression form of the resampled program** (P76 (2.9)–(2.10)): the new G-var of `resGen` at stage k + 1 is
    Σ_j c_j G_j + Σ_t d_t x_t + s_n Π_opp e for the fresh column e, under the projection and normal equations of
    `newCoord_regression` on the stage-k G-vars G. -/
theorem resGen_regression (E : Fin n → Fin (k + 1) → ℝ)
    (hcf : ∀ j < k, cf j ≠ 0 → cls mat tr j = cls mat tr k)
    (horth : ∀ s < k, cls mat tr s = cls mat tr k →
      ip (GenX.xin X (GenX.resGen mat tr X k fun i => Fin.init (E i)) k - ∑ j ∈ range k,
        cf j • GenX.xin X (GenX.resGen mat tr X k fun i => Fin.init (E i)) j)
        (GenX.xin X (GenX.resGen mat tr X k fun i => Fin.init (E i)) s) = 0)
    (hd : ∀ t < k, d t ≠ 0 → cls mat tr t = oppClass mat tr k)
    (hdn : ∀ t < k, cls mat tr t = oppClass mat tr k →
      ip (∑ t' ∈ range k, d t' • GenX.xin X (GenX.resGen mat tr X k fun i => Fin.init (E i)) t')
        (GenX.xin X (GenX.resGen mat tr X k fun i => Fin.init (E i)) t)
      = ip (GenX.colOf (GenX.resGen mat tr X k fun i => Fin.init (E i)) t)
        (GenX.xin X (GenX.resGen mat tr X k fun i => Fin.init (E i)) k - ∑ j ∈ range k,
          cf j • GenX.xin X (GenX.resGen mat tr X k fun i => Fin.init (E i)) j)) :
    GenX.colOf (GenX.resGen mat tr X (k + 1) E) k
      = ∑ j ∈ range k, cf j • GenX.colOf (GenX.resGen mat tr X k fun i => Fin.init (E i)) j
        + ∑ t ∈ range k, d t • GenX.xin X (GenX.resGen mat tr X k fun i => Fin.init (E i)) t
        + gsNrm (cls mat tr) (GenX.xin X (GenX.resGen mat tr X k fun i => Fin.init (E i))) k •
          GenX.projOut mat tr X (GenX.resGen mat tr X k fun i => Fin.init (E i)) (oppClass mat tr k) k
            (fun i => E i (Fin.last k)) := by
  set A := GenX.ansS mat tr X k fun i => Fin.init (E i)
  set G := GenX.resGen mat tr X k fun i => Fin.init (E i)
  set a := GenX.ansStepS mat tr X G fun i => E i (Fin.last k)
  have hres : GenX.resGen mat tr X (k + 1) E = GenX.Fprog mat tr X (k + 1)
      (fun i => Fin.snoc (α := fun _ => ℝ) (A i) (a i)) := rfl
  have hans : ∀ s < k, GenX.colOf (fun i => Fin.snoc (α := fun _ => ℝ) (A i) (a i)) s = GenX.colOf A s :=
    fun s hs => GenX.colOf_snoc_lt A a hs
  rw [hres, GenX.Fprog_snoc, GenX.colOf_snoc_last]
  rw [newCoord_regression mat tr X (colOf_Fprog mat tr X k A _ fun s hs => hans s hs) hcf horth hd hdn,
    GenX.colOf_snoc_last]
  unfold a GenX.ansStepS
  split_ifs with h0
  · rw [smul_zero, h0, zero_smul]
    rfl
  · rfl

end TensorEngine.Programs.Measurable
