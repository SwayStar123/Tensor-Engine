/- Row views of the layer model and the two sweeps that need no function: `cvP_kSu` (su upward), `cvP_kKappa` and
   `cvP_kR` (κ → 0 and R downward). -/
import TensorEngine.Soundness.LlnKAvg
import TensorEngine.Soundness.SignsK

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (CvP stdPi flipA flipA_measurePreserving)
open Programs.Training (LocPoly)

section Lln

variable {k d : ℕ} (S : Setup k d)

/-! ### Row views and test functions -/

/-- The parameter (a, b, c, e, 0, 0, 0). -/
def p4 (a b c e : ℝ) : Fin 7 → ℝ := ![a, b, c, e, 0, 0, 0]

lemma cvP_p4 {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} {a b c e : ∀ n, Ω n → ℝ}
    {a₀ b₀ c₀ e₀ : ℝ} (ha : CvP μ a a₀) (hb : CvP μ b b₀) (hc : CvP μ c c₀) (he : CvP μ e e₀) :
    ∀ i : Fin 7, CvP μ (fun n ω => p4 (a n ω) (b n ω) (c n ω) (e n ω) i) (p4 a₀ b₀ c₀ e₀ i) := by
  intro i
  fin_cases i
  exacts [ha, hb, hc, he, CvP.const 0, CvP.const 0, CvP.const 0]

private lemma integral_zero_flip {N : ℕ} (A : Finset (Fin N)) {g : (Fin N → ℝ) → ℝ}
    (hg : AEStronglyMeasurable g (stdPi N)) (hodd : ∀ w, g (flipA A w) = -g w) : ∫ w, g w ∂(stdPi N) = 0 := by
  have h := integral_map (φ := flipA A) (f := g) (flipA_measurePreserving A).measurable.aemeasurable
    (by rwa [(flipA_measurePreserving A).map_eq])
  rw [(flipA_measurePreserving A).map_eq] at h
  simp only [hodd, integral_neg] at h
  linarith

variable {S} {n : ℕ} (Q : RowsK k d n)

lemma rEta_up (u : Fin (k - 1)) (i : Fin n) : rEta Q (u.val + 1) i = Q.2 u i 1 := by
  simp [rEta]

lemma rEta_bot (i : Fin n) : rEta Q 0 i = Q.1 i (Fin.last d) := by
  simp [rEta]

/-- The activations of layer u + 1 are a layer-(u+1) row function at the input scale. -/
lemma kH_succ (u : Fin (k - 1)) (i : Fin n) {θ : Fin 7 → ℝ} (h0 : θ 0 = kSu S Q u.val) :
    kH S Q (u.val + 1) i = hUp S u θ (Q.2 u i) := by
  simp [kH, u.2, hUp, h0, kSu]

/-- The backprop recursion at every layer. -/
lemma kB_form {m : ℕ} (hm : m < k) : kB S Q m = fun j => deriv S.φ (kH S Q m j) *
    (rEta Q m j + kKappa S Q m * S.φ (kH S Q m j) / kSu S Q m) := by
  rcases lt_or_ge m (k - 1) with h | h
  · exact kB_hid S Q ⟨m, h⟩
  · obtain rfl : m = k - 1 := by omega
    have hk : kKappa S Q (k - 1) = 0 := by
      simp only [kKappa, show ¬ k - 1 + 1 < k by omega, ↓reduceIte]
    funext j
    rw [hk, kB_top S Q]
    simp

lemma tUp_congr (u : Fin (k - 1)) {θ θ' : Fin 7 → ℝ} (h0 : θ 0 = θ' 0) (h1 : θ 1 = θ' 1) (h2 : θ 2 = θ' 2)
    (h3 : θ 3 = θ' 3) (w : Fin 3 → ℝ) : tUp S u θ w = tUp S u θ' w := by
  simp [tUp, tB, hUp, h0, h1, h2, h3]

lemma kTh_succ_zero (σ : ℝ) (m : ℕ) : kTh S Q σ (m + 1) 0 = kSu S Q m := by simp [kTh]

lemma kTh_succ_one (σ : ℝ) (m : ℕ) : kTh S Q σ (m + 1) 1 = 1 / kSu S Q (m + 1) := by simp [kTh]

lemma kTh_succ_two (σ : ℝ) (m : ℕ) : kTh S Q σ (m + 1) 2 = kKappa S Q (m + 1) := by simp [kTh]

lemma kTh_succ_three (σ : ℝ) (m : ℕ) : kTh S Q σ (m + 1) 3 = 1 / kR S Q (m + 1) := by simp [kTh]

lemma kT_p4 (u : Fin (k - 1)) (i : Fin n) :
    kT S Q (u.val + 1) i = tUp S u (p4 (kSu S Q u.val) (1 / kSu S Q (u.val + 1)) (kKappa S Q (u.val + 1))
      (1 / kR S Q (u.val + 1))) (Q.2 u i) := by
  rw [kT_up S Q 1 u i]
  exact tUp_congr u (kTh_succ_zero Q 1 u.val) (kTh_succ_one Q 1 u.val) (kTh_succ_two Q 1 u.val)
    (kTh_succ_three Q 1 u.val) _

lemma kB_up (u : Fin (k - 1)) (i : Fin n) :
    kB S Q (u.val + 1) i = tUp S u (p4 (kSu S Q u.val) (1 / kSu S Q (u.val + 1)) (kKappa S Q (u.val + 1)) 1)
      (Q.2 u i) := by
  have e := congrFun (kB_form (S := S) Q (m := u.val + 1) (by
      have := u.2
      omega)) i
  rw [e, rEta_up, kH_succ Q u i (θ := p4 (kSu S Q u.val) (1 / kSu S Q (u.val + 1))
    (kKappa S Q (u.val + 1)) 1) rfl]
  unfold tUp tB
  change _ = deriv S.φ _ * (_ + kKappa S Q (u.val + 1) * S.φ _ * (1 / kSu S Q (u.val + 1))) * 1
  ring

lemma kB_bot (hk : 0 < k) (j : Fin n) :
    kB S Q 0 j = tBot S (p4 0 (1 / kSu S Q 0) (kKappa S Q 0) 1) (Q.1 j) := by
  have e := congrFun (kB_form (S := S) Q (m := 0) hk) j
  rw [e, rEta_bot]
  have e0 : kH S Q 0 j = hRowK S (Q.1 j) := rfl
  rw [e0]
  unfold tBot tB
  change _ = deriv S.φ _ * (_ + kKappa S Q 0 * S.φ _ * (1 / kSu S Q 0)) * 1
  ring

/-! ### Test functions of the downward pass -/

private lemma cont_aux (hS : Hyp S) : Continuous S.φ ∧ Continuous (deriv S.φ) :=
  ⟨hS.smooth.continuous, hS.smooth.continuous_deriv le_rfl⟩

section Inst

variable (hS : Hyp S) (u : Fin (k - 1)) {θs : Fin 8 → ℝ}

include hS

private lemma lp_phiH : LocPolyF 8 (fun θ (x : Fin 3 → ℝ) => S.φ (hUp S u (lo7 θ) x)) θs := by
  obtain ⟨K, hK⟩ := hS.lip
  exact lp_comp (lp_hUp S u) hK

private lemma iU1 : LocPolyF 8 (fun θ (x : Fin 3 → ℝ) => S.φ (hUp S u (lo7 θ) x) ^ 2) θs :=
  ((lp_phiH hS u).mul (lp_phiH hS u)).congr fun _ _ => (sq _).symm

private lemma iU2 : LocPolyF 8 (fun θ (x : Fin 3 → ℝ) => tUp S u (lo7 θ) x ^ 2) θs :=
  ((lp_tUp S u hS).mul (lp_tUp S u hS)).congr fun _ _ => (sq _).symm

private lemma iU3 : LocPolyF 8 (fun θ (x : Fin 3 → ℝ) => x 0 * tUp S u (lo7 θ) x) θs :=
  (lp_x 0).mul (lp_tUp S u hS)

private lemma iU4 : LocPolyF 8 (fun θ (x : Fin 3 → ℝ) => S.φ (hUp S u (lo7 θ) x) * x 1) θs :=
  (lp_phiH hS u).mul (lp_x 1)

lemma iU5 : LocPolyF 8 (fun θ (x : Fin 3 → ℝ) => tUp S u (lo7 θ) x * x 2) θs :=
  (lp_tUp S u hS).mul (lp_x 2)

private lemma iB2 : LocPolyF 8 (fun θ (r : Fin (d + 1) → ℝ) => tBot S (lo7 θ) r ^ 2) θs :=
  ((lp_tBot S hS).mul (lp_tBot S hS)).congr fun _ _ => (sq _).symm

private lemma iB3 : LocPolyF 8 (fun _ (r : Fin (d + 1) → ℝ) => S.φ (hRowK S r) * r (Fin.last d)) θs := by
  obtain ⟨K, hK⟩ := hS.lip
  exact (lp_comp (lp_hRow S hS) hK).mul lp_eta

private lemma zU3 {θs : Fin 7 → ℝ} (h2 : θs 2 = 0) : ∫ w, w 0 * tUp S u θs w ∂stdPi 3 = 0 := by
  obtain ⟨h1, h2'⟩ := cont_aux hS
  refine integral_zero_flip {1} (Continuous.aestronglyMeasurable (by
    unfold tUp tB hUp
    fun_prop)) fun w => ?_
  simp [tUp, tB, hUp, flipA, h2]

private lemma zU4 (θs : Fin 7 → ℝ) : ∫ w, S.φ (hUp S u θs w) * w 1 ∂stdPi 3 = 0 := by
  obtain ⟨h1, h2'⟩ := cont_aux hS
  refine integral_zero_flip {1} (Continuous.aestronglyMeasurable (by
    unfold hUp
    fun_prop)) fun w => ?_
  simp [hUp, flipA]

lemma zU5 (θs : Fin 7 → ℝ) : ∫ w, tUp S u θs w * w 2 ∂stdPi 3 = 0 := by
  obtain ⟨h1, h2'⟩ := cont_aux hS
  refine integral_zero_flip {2} (Continuous.aestronglyMeasurable (by
    unfold tUp tB hUp
    fun_prop)) fun w => ?_
  simp [tUp, tB, hUp, flipA]

private lemma zB3 : ∫ r, S.φ (hRowK S r) * r (Fin.last d) ∂stdPi (d + 1) = 0 := by
  obtain ⟨h1, h2'⟩ := cont_aux hS
  refine integral_zero_flip {Fin.last d}
    (Continuous.aestronglyMeasurable (by
      unfold hRowK
      fun_prop)) fun r => ?_
  simp [hRowK_flip, flipA]

end Inst

/-! ### su upward -/

section Su

variable (hS : Hyp S)

include hS

lemma cvP_kSu_zero : CvP (rowsLaw k d) (fun _ Q => kSu S Q 0) (suL S 0) :=
  (cvP_rowAvgBot (memLp_phi_hRowK S hS 2)).sqrt

lemma cvP_kSu_succ (u : Fin (k - 1)) (h : CvP (rowsLaw k d) (fun _ Q => kSu S Q u.val) (suL S u.val)) :
    CvP (rowsLaw k d) (fun _ Q => kSu S Q (u.val + 1)) (suL S (u.val + 1)) := by
  have h1 := (cvP_avgUp0 (k := k) (d := d) u (Ψ := fun θ x => S.φ (hUp S u θ x) ^ 2)
    (θs := p4 (suL S u.val) 0 0 0) (iU1 hS u) (θ := fun n Q => p4 (kSu S Q u.val) 0 0 0)
    (cvP_p4 h (CvP.const 0) (CvP.const 0) (CvP.const 0))).sqrt
  refine CvP.congr_lim ?_ (CvP.congr (fun n Q => ?_) h1)
  · simp only [suL, u.2, ↓reduceDIte]
    rfl
  · have e : ∀ i, kH S Q (u.val + 1) i = hUp S u (p4 (kSu S Q u.val) 0 0 0) (Q.2 u i) :=
      fun i => kH_succ Q u i rfl
    show _ = Real.sqrt ((∑ i, (S.φ (kH S Q (u.val + 1) i)) ^ 2) / n)
    simp only [e]

end Su

lemma cvP_kSu (S : Setup k d) (hS : Hyp S) {m : ℕ} (hm : m < k) :
    CvP (rowsLaw k d) (fun _ Q => kSu S Q m) (suL S m) := by
  induction m with
  | zero => exact cvP_kSu_zero hS
  | succ m ih => exact cvP_kSu_succ hS ⟨m, by omega⟩ (ih (by omega))

/-! ### κ → 0 and R downward -/

/-- The pair proved at layer m (downward induction). -/
def DownP (S : Setup k d) (m : ℕ) : Prop :=
  CvP (rowsLaw k d) (fun _ Q => kKappa S Q m) 0 ∧ CvP (rowsLaw k d) (fun _ Q => kR S Q m) (RL S m)

section Down

variable (hS : Hyp S)

include hS

lemma cvP_invSu {m : ℕ} (hm : m < k) :
    CvP (rowsLaw k d) (fun _ Q => 1 / kSu S Q m) (1 / suL S m) :=
  (CvP.const 1).div (cvP_kSu S hS hm) (suL_pos S hS hm).ne'

/-- The normalised backprop's row function at layer u + 1 has parameters converging as the next layer's do. -/
lemma cvP_thT {m : ℕ} (hm : m + 1 < k) (hn : DownP S (m + 1)) :
    ∀ i : Fin 7, CvP (rowsLaw k d)
      (fun _ Q => p4 (kSu S Q m) (1 / kSu S Q (m + 1)) (kKappa S Q (m + 1)) (1 / kR S Q (m + 1)) i)
      (p4 (suL S m) (1 / suL S (m + 1)) 0 (1 / RL S (m + 1)) i) :=
  cvP_p4 (cvP_kSu S hS (by omega)) (cvP_invSu hS hm) hn.1
    ((CvP.const 1).div hn.2 (RL_pos S hS hm).ne')

private lemma down_T1 {m : ℕ} (hm1 : m < k - 1) (hn : DownP S (m + 1)) :
    CvP (rowsLaw k d) (fun n Q => (∑ i, Q.2 ⟨m, hm1⟩ i 0 * kT S Q (m + 1) i) / n) 0 := by
  have h := cvP_avgUp0 (k := k) (d := d) ⟨m, hm1⟩ (Ψ := fun θ x => x 0 * tUp S ⟨m, hm1⟩ θ x)
    (θs := p4 (suL S m) (1 / suL S (m + 1)) 0 (1 / RL S (m + 1))) (iU3 hS ⟨m, hm1⟩)
    (θ := fun n Q => p4 (kSu S Q m) (1 / kSu S Q (m + 1)) (kKappa S Q (m + 1)) (1 / kR S Q (m + 1)))
    (cvP_thT hS (by omega) hn)
  rw [zU3 hS ⟨m, hm1⟩ rfl] at h
  refine CvP.congr (fun n Q => ?_) h
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [kT_p4 Q ⟨m, hm1⟩ i]

private lemma down_T2 {m : ℕ} (hm : m < k) :
    CvP (rowsLaw k d) (fun n Q => (∑ j, S.φ (kH S Q m j) * rEta Q m j) / n) 0 := by
  rcases m with _ | m'
  · have h := cvP_avgBot0 (k := k) (d := d) (Ψ := fun _ r => S.φ (hRowK S r) * r (Fin.last d))
      (θs := p4 0 0 0 0) (iB3 hS (θs := Fin.snoc (p4 0 0 0 0) 0)) (θ := fun n Q => p4 0 0 0 0)
      (fun c => CvP.const _)
    rw [zB3 hS] at h
    refine CvP.congr (fun n Q => ?_) h
    have e : ∀ j, kH S Q 0 j * 1 = hRowK S (Q.1 j) := fun j => by simp [kH]
    simp only [rEta_bot]
    rfl
  · have hm' : m' < k - 1 := by omega
    have h := cvP_avgUp0 (k := k) (d := d) ⟨m', hm'⟩ (Ψ := fun θ x => S.φ (hUp S ⟨m', hm'⟩ θ x) * x 1)
      (θs := p4 (suL S m') 0 0 0) (iU4 hS ⟨m', hm'⟩) (θ := fun n Q => p4 (kSu S Q m') 0 0 0)
      (cvP_p4 (cvP_kSu S hS (by omega)) (CvP.const 0) (CvP.const 0) (CvP.const 0))
    rw [zU4 hS ⟨m', hm'⟩] at h
    refine CvP.congr (fun n Q => ?_) h
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    have e1 := kH_succ Q ⟨m', hm'⟩ i (θ := p4 (kSu S Q m') 0 0 0) rfl
    have e2 := rEta_up Q ⟨m', hm'⟩ i
    simp only [e1, e2]

private lemma down_kappa {m : ℕ} (hm : m < k) (hn : m + 1 < k → DownP S (m + 1)) :
    CvP (rowsLaw k d) (fun _ Q => kKappa S Q m) 0 := by
  by_cases h1 : m + 1 < k
  swap
  · refine CvP.congr (fun n Q => ?_) (CvP.const (μ := rowsLaw k d) 0)
    simp [kKappa, h1]
  have hm1 : m < k - 1 := by omega
  have hT2' := ((down_T2 hS hm).div (cvP_kSu S hS hm) (suL_pos S hS hm).ne').congr_lim (zero_div _)
  have h := (down_T1 hS hm1 (hn h1)).sub hT2'
  rw [sub_zero] at h
  refine CvP.congr (fun n Q => ?_) h
  simp only [kKappa, h1, ↓reduceIte, kKap, hm1, ↓reduceDIte]
  rw [div_div]

private lemma down_kR {m : ℕ} (hm : m < k) (hκ : CvP (rowsLaw k d) (fun _ Q => kKappa S Q m) 0) :
    CvP (rowsLaw k d) (fun _ Q => kR S Q m) (RL S m) := by
  rcases m with _ | m'
  · have h := cvP_avgBot0 (k := k) (d := d) (Ψ := fun θ r => tBot S θ r ^ 2)
      (θs := p4 0 (1 / suL S 0) 0 1) (iB2 hS (θs := Fin.snoc (p4 0 (1 / suL S 0) 0 1) 0))
      (θ := fun n Q => p4 0 (1 / kSu S Q 0) (kKappa S Q 0) 1)
      (cvP_p4 (CvP.const 0) (cvP_invSu hS hm) hκ (CvP.const 1))
    have h2 := h.sqrt
    refine CvP.congr_lim ?_ (CvP.congr (fun n Q => ?_) h2)
    · simp [RL, tBot, tB, p4]
    · have e : ∀ j, kB S Q 0 j = tBot S (p4 0 (1 / kSu S Q 0) (kKappa S Q 0) 1) (Q.1 j) := fun j => kB_bot Q hm j
      show _ = Real.sqrt ((∑ j, kB S Q 0 j ^ 2) / n)
      simp only [e]
  · have hm' : m' < k - 1 := by omega
    set u : Fin (k - 1) := ⟨m', hm'⟩
    have h := cvP_avgUp0 (k := k) (d := d) u (Ψ := fun θ x => tUp S u θ x ^ 2)
      (θs := p4 (suL S m') (1 / suL S (m' + 1)) 0 1) (iU2 hS u)
      (θ := fun n Q => p4 (kSu S Q m') (1 / kSu S Q (m' + 1)) (kKappa S Q (m' + 1)) 1)
      (cvP_p4 (cvP_kSu S hS (by omega)) (cvP_invSu hS hm) hκ (CvP.const 1))
    have h2 := h.sqrt
    refine CvP.congr_lim ?_ (CvP.congr (fun n Q => ?_) h2)
    · simp only [RL, hm', ↓reduceDIte]
      simp [tUp, tB, p4, hUp, u]
    · have e : ∀ i, kB S Q (m' + 1) i = tUp S u (p4 (kSu S Q m') (1 / kSu S Q (m' + 1))
          (kKappa S Q (m' + 1)) 1) (Q.2 u i) := fun i => kB_up Q u i
      show _ = Real.sqrt ((∑ i, kB S Q (m' + 1) i ^ 2) / n)
      simp only [e]

private lemma down_all : ∀ j m, m + j + 1 = k → DownP S m := by
  intro j
  induction j with
  | zero =>
    intro m hm
    have hκ := down_kappa hS (m := m) (by omega) fun h => by omega
    exact ⟨hκ, down_kR hS (by omega) hκ⟩
  | succ j ih =>
    intro m hm
    have hκ := down_kappa hS (m := m) (by omega) fun _ => ih (m + 1) (by omega)
    exact ⟨hκ, down_kR hS (by omega) hκ⟩

end Down

lemma cvP_kKappa (S : Setup k d) (hS : Hyp S) {m : ℕ} (hm : m < k) :
    CvP (rowsLaw k d) (fun _ Q => kKappa S Q m) 0 :=
  (down_all hS (k - 1 - m) m (by omega)).1

lemma cvP_kR (S : Setup k d) (hS : Hyp S) {m : ℕ} (hm : m < k) :
    CvP (rowsLaw k d) (fun _ Q => kR S Q m) (RL S m) :=
  (down_all hS (k - 1 - m) m (by omega)).2

end Lln

end TensorEngine.Soundness
