/- Every layer's parameter converges: `cvP_layer` ((α, β', rv) and the random function F upward, with `cvP_kSu`,
   `cvP_kKappa`, `cvP_kR` below), by induction over the layers along the DAG. -/
import TensorEngine.Soundness.LlnKDown
import TensorEngine.Soundness.SignsKStep

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (CvP stdPi flipA flipA_measurePreserving)
open Programs.Training (LocPoly)

section Lln

variable {k d : ℕ} {S : Setup k d} {n : ℕ} (Q : RowsK k d n)

/-! ### Layer averages of pseudo-Lipschitz test functions -/

section Layer

/-- Layer m's parameter and function converge (the induction hypothesis of `cvP_layer`). -/
def LayerCv (S : Setup k d) (σ : ℝ) (m : ℕ) : Prop :=
  (∀ c, CvP (rowsLaw k d) (fun _ Q => kTh S Q σ m c) (thL S σ m c)) ∧
    (1 ≤ m → SupCvP (rowsLaw k d) (fun _ Q => kFn S Q σ m) (FL S σ m))

variable (hS : Hyp S) (σ : ℝ)

include hS

/-- The row average of a pseudo-Lipschitz g over layer m (parameter P → ps). -/
lemma cvP_layAvg4 {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) {m : ℕ} (hm : m < k) (h : LayerCv S σ m)
    {g : ℝ → ℝ → ℝ → ℝ → ℝ} (hg : PolyLip4 g) {P : ∀ n, RowsK k d n → ℝ} {ps : ℝ}
    (hP : CvP (rowsLaw k d) P ps) :
    CvP (rowsLaw k d) (fun n Q => (∑ j, g (P n Q) (kH S Q m j) (kH' S Q σ m j) (rEta Q m j)) / n)
      (layInt S σ m (thL S σ m) (FL S σ m) (g ps)) := by
  rcases m with _ | m'
  · have h1 := cvP_avgBot S hS σ hg (θ := fun n Q => kTh S Q σ 0) h.1 hP
    refine CvP.congr_lim rfl (CvP.congr (fun n Q => ?_) h1)
    refine congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun j _ => ?_)
    rw [kH'_bot S Q σ j, rEta_bot]
    rfl
  · have hm' : m' < k - 1 := by omega
    obtain ⟨L, hL⟩ := (layerInv S hS hσ (by omega) hm).lip
    have h1 := cvP_avgUp S hS ⟨m', hm'⟩ hg hL (θ := fun n Q => kTh S Q σ (m' + 1)) h.1 hP (h.2 (by omega))
    refine CvP.congr_lim (layInt_up S σ ⟨m', hm'⟩ _ _ _).symm (CvP.congr (fun n Q => ?_) h1)
    refine congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun i _ => ?_)
    rw [show kH S Q (m' + 1) i = kH S Q ((⟨m', hm'⟩ : Fin (k - 1)).val + 1) i from rfl, kH_up S Q σ ⟨m', hm'⟩ i,
      kH'_up S Q σ ⟨m', hm'⟩ i, rEta_up Q ⟨m', hm'⟩ i]

end Layer

/-! ### Test functions of the upward pass -/

section Inst4

variable (hS : Hyp S)

include hS

lemma pl_phi1 : PLf fun u : Fin 4 → ℝ => S.φ (u 1) := by
  obtain ⟨K, hK⟩ := hS.lip
  exact (PLf.coord 1).comp_lip hK

lemma pl_phi2 : PLf fun u : Fin 4 → ℝ => S.φ (u 2) := by
  obtain ⟨K, hK⟩ := hS.lip
  exact (PLf.coord 2).comp_lip hK

/-- φ(h) φ(h'). -/
lemma pl_gA : PolyLip4 fun _ h h' _ => S.φ h * S.φ h' := (pl_phi1 hS).mul (pl_phi2 hS)

/-- η (φ(h') - p φ(h)). -/
lemma pl_gB : PolyLip4 fun p h h' η => η * (S.φ h' - p * S.φ h) :=
  (PLf.coord 3).mul ((pl_phi2 hS).sub ((PLf.coord 0).mul (pl_phi1 hS)))

/-- (φ(h') - p φ(h))². -/
lemma pl_gC : PolyLip4 fun p h h' _ => (S.φ h' - p * S.φ h) ^ 2 :=
  ((pl_phi2 hS).sub ((PLf.coord 0).mul (pl_phi1 hS))).sq

/-- dn(s φ(h) p) φ(h'). -/
lemma pl_gD (s : ℝ) : PolyLip4 fun p h h' _ => S.dnK (s * S.φ h * p) * S.φ h' := by
  obtain ⟨K, hK⟩ := dnK_lip S hS
  exact ((((PLf.const s).mul (pl_phi1 hS)).mul (PLf.coord 0)).comp_lip hK).mul (pl_phi2 hS)

/-- |φ(h)| |φ(h')|. -/
lemma pl_gE1 : PolyLip4 fun _ h h' _ => |S.φ h| * |S.φ h'| := (pl_phi1 hS).abs.mul (pl_phi2 hS).abs

/-- |φ(h')|. -/
lemma pl_gE2 : PolyLip4 fun _ _ h' _ => |S.φ h'| := (pl_phi2 hS).abs

end Inst4

/-! ### (α, β', rv) and F upward -/

section Up

variable (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) {m : ℕ} (hm : m < k) (hL : LayerCv S σ m)

include hS hσ hm hL

lemma cvP_alpha : CvP (rowsLaw k d) (fun _ Q => stAl S (kH S Q m) (kH' S Q σ m)) (thL S σ (m + 1) 4) := by
  have h1 := cvP_layAvg4 hS hσ hm hL (pl_gA hS) (P := fun _ _ => 0) (CvP.const 0)
  have h2 := h1.div ((cvP_kSu S hS hm).comp (fun x => x ^ 2) (by fun_prop)) (pow_ne_zero 2 (suL_pos S hS hm).ne')
  exact CvP.congr_lim (thL_succ_four S σ m).symm (CvP.congr (fun n Q => rfl) h2)

lemma cvP_rv : CvP (rowsLaw k d) (fun _ Q => rms (stV S (kH S Q m) (kH' S Q σ m))) (thL S σ (m + 1) 6) := by
  have h1 := (cvP_layAvg4 hS hσ hm hL (pl_gC hS) (cvP_alpha hS hσ hm hL)).sqrt
  exact CvP.congr (fun n Q => rfl) h1

lemma cvP_betaA : CvP (rowsLaw k d) (fun n Q => (∑ j, rEta Q m j * stV S (kH S Q m) (kH' S Q σ m) j) / n)
    (thL S σ (m + 1) 5) := by
  have h1 := cvP_layAvg4 hS hσ hm hL (pl_gB hS) (cvP_alpha hS hσ hm hL)
  exact CvP.congr_lim (thL_succ_five S σ m).symm (CvP.congr (fun n Q => rfl) h1)

end Up

section Up2

variable (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) {m : ℕ} (hm : m + 1 < k) (hL : LayerCv S σ m)

include hS hm

lemma cvP_zeta : CvP (rowsLaw k d)
    (fun n Q => (∑ l, kT S Q (m + 1) l * Q.2 ⟨m, by omega⟩ l 2) / n) 0 := by
  have hm1 : m < k - 1 := by omega
  have h := cvP_avgUp0 (k := k) (d := d) ⟨m, hm1⟩ (Ψ := fun θ x => tUp S ⟨m, hm1⟩ θ x * x 2)
    (θs := p4 (suL S m) (1 / suL S (m + 1)) 0 (1 / RL S (m + 1))) (iU5 hS ⟨m, hm1⟩)
    (θ := fun n Q => p4 (kSu S Q m) (1 / kSu S Q (m + 1)) (kKappa S Q (m + 1)) (1 / kR S Q (m + 1)))
    (cvP_thT hS hm ⟨cvP_kKappa S hS hm, cvP_kR S hS hm⟩)
  rw [zU5 hS ⟨m, hm1⟩] at h
  refine CvP.congr (fun n Q => ?_) h
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [kT_up S Q 1 ⟨m, hm1⟩ i]
  exact congrArg (· * _) (tUp_congr ⟨m, hm1⟩ (kTh_succ_zero Q 1 m) (kTh_succ_one Q 1 m) (kTh_succ_two Q 1 m)
    (kTh_succ_three Q 1 m) _).symm

include hσ hL

lemma cvP_beta : CvP (rowsLaw k d) (fun _ Q => kBe S Q m (kH S Q m) (kH' S Q σ m)) (thL S σ (m + 1) 5) := by
  have h := (cvP_betaA hS hσ (by omega) hL).sub ((cvP_rv hS hσ (by omega) hL).mul (cvP_zeta hS hm))
  rw [mul_zero, sub_zero] at h
  refine CvP.congr (fun n Q => ?_) h
  simp [kBe, show m < k - 1 by omega]

end Up2

/-! ### The random function F upward -/

section Fn

private lemma supCvP_congr {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {F F' : ∀ n, Ω n → ℝ → ℝ} {Fl Fl' : ℝ → ℝ} (hF : ∀ n ω t, F n ω t = F' n ω t) (hl : ∀ t, Fl t = Fl' t)
    (h : SupCvP μ F Fl) : SupCvP μ F' Fl' := by
  have e1 : F = F' := funext fun n => funext fun ω => funext (hF n ω)
  have e2 : Fl = Fl' := funext hl
  rwa [← e1, ← e2]

lemma lln_layInt_mul (σ : ℝ) (m : ℕ) (θ : Fin 7 → ℝ) (F : ℝ → ℝ) (c : ℝ) (g : ℝ → ℝ → ℝ → ℝ) :
    layInt S σ m θ F (fun h h' η => c * g h h' η) = c * layInt S σ m θ F g := by
  cases m with
  | zero => simp [layInt, integral_const_mul]
  | succ m =>
    by_cases h : m < k - 1
    · simp [layInt, h, integral_const_mul]
    · simp [layInt, h]

/-- `stF` is Lipschitz in `t` (Adam: `dn` is, `|σ| = 1`). -/
private lemma abs_stF_sub_le {σ : ℝ} (hσ1 : |σ| = 1) {Ld : NNReal} (hLd : LipschitzWith Ld S.dnK) (h h' : Fin n → ℝ)
    (s t : ℝ) : |stF S σ h h' s - stF S σ h h' t| ≤
      Ld * (|1 / rms (S.φ ∘ h)| * ((∑ j, |S.φ (h j)| * |S.φ (h' j)|) / n)) * |s - t| := by
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  have h1 : stF S σ h h' s - stF S σ h h' t = (∑ j, (S.dnK (σ * s * (S.φ (h j) / rms (S.φ ∘ h))) -
      S.dnK (σ * t * (S.φ (h j) / rms (S.φ ∘ h)))) * S.φ (h' j)) / n := by
    simp only [stF, ← sub_div, ← Finset.sum_sub_distrib, sub_mul]
  have h2 : |∑ j, (S.dnK (σ * s * (S.φ (h j) / rms (S.φ ∘ h))) -
      S.dnK (σ * t * (S.φ (h j) / rms (S.φ ∘ h)))) * S.φ (h' j)| ≤
      Ld * |1 / rms (S.φ ∘ h)| * |s - t| * ∑ j, |S.φ (h j)| * |S.φ (h' j)| := by
    rw [Finset.mul_sum]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
    rw [abs_mul]
    have h3 := lip_abs hLd (σ * s * (S.φ (h j) / rms (S.φ ∘ h))) (σ * t * (S.φ (h j) / rms (S.φ ∘ h)))
    have h4 : |σ * s * (S.φ (h j) / rms (S.φ ∘ h)) - σ * t * (S.φ (h j) / rms (S.φ ∘ h))| =
        |1 / rms (S.φ ∘ h)| * |s - t| * |S.φ (h j)| := by
      rw [show σ * s * (S.φ (h j) / rms (S.φ ∘ h)) - σ * t * (S.φ (h j) / rms (S.φ ∘ h)) =
        σ * ((1 / rms (S.φ ∘ h)) * (s - t) * S.φ (h j)) by ring, abs_mul, hσ1, one_mul, abs_mul, abs_mul]
    rw [h4] at h3
    calc _ ≤ Ld * (|1 / rms (S.φ ∘ h)| * |s - t| * |S.φ (h j)|) * |S.φ (h' j)| :=
          mul_le_mul_of_nonneg_right h3 (abs_nonneg _)
      _ = _ := by ring
  rw [h1, abs_div, abs_of_nonneg hn]
  refine (div_le_div_of_nonneg_right h2 hn).trans_eq ?_
  ring

/-- Under Adam `|stF| ≤ (1/n) Σ |φ(h')|`. -/
private lemma abs_stF_le (hS : Hyp S) (hopt : S.opt = .adam) {σ : ℝ} (h h' : Fin n → ℝ) (t : ℝ) :
    |stF S σ h h' t| ≤ (∑ j, |S.φ (h' j)|) / n := by
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  rw [stF, abs_div, abs_of_nonneg hn]
  refine div_le_div_of_nonneg_right ((Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)) hn
  rw [abs_mul]
  exact mul_le_of_le_one_left (abs_nonneg _) (abs_dnK_le_one S hS hopt _)

variable (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) {m : ℕ} (hm : m < k) (hL : LayerCv S σ m)

include hS hσ hm hL

private lemma supCvP_sgd (hopt : S.opt = .sgd) :
    SupCvP (rowsLaw k d) (fun _ Q => kFn S Q σ (m + 1)) (FL S σ (m + 1)) := by
  have hA := cvP_layAvg4 hS hσ hm hL (pl_gA hS) (P := fun _ _ => 0) (CvP.const 0)
  have ha := ((CvP.const σ).mul (cvP_invSu hS hm)).mul hA
  refine supCvP_congr (fun n Q t => ?_) (fun t => ?_) (supCvP_linear ha)
  · simp only [kFn, stF, dnK_sgd S hopt]
    have hsum : ∑ j, σ * t * (S.φ (kH S Q m j) / rms (S.φ ∘ kH S Q m)) * S.φ (kH' S Q σ m j) =
        σ * t * (1 / kSu S Q m) * ∑ j, S.φ (kH S Q m j) * S.φ (kH' S Q σ m j) := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by
        show _ = _ * (1 / rms (S.φ ∘ kH S Q m)) * _
        ring
    rw [hsum]
    ring
  · rw [FL_succ]
    simp only [dnK_sgd S hopt]
    have e : (fun (h h' _ : ℝ) => σ * t * (S.φ h / suL S m) * S.φ h') =
        fun h h' (η : ℝ) => (σ * t / suL S m) * (S.φ h * S.φ h') := by
      funext h h' η
      ring
    rw [e, lln_layInt_mul]
    ring

private lemma supCvP_adam (hopt : S.opt = .adam) :
    SupCvP (rowsLaw k d) (fun _ Q => kFn S Q σ (m + 1)) (FL S σ (m + 1)) := by
  obtain ⟨Ld, hLd⟩ := dnK_lip S hS
  have hσ1 : |σ| = 1 := by rcases hσ with rfl | rfl <;> simp
  have hF : ∀ t, CvP (rowsLaw k d) (fun _ Q => kFn S Q σ (m + 1) t) (FL S σ (m + 1) t) := fun t => by
    have h := cvP_layAvg4 hS hσ hm hL (pl_gD hS (σ * t)) (P := fun _ Q => 1 / kSu S Q m) (cvP_invSu hS hm)
    refine CvP.congr_lim ?_ (CvP.congr (fun n Q => ?_) h)
    · rw [FL_succ]
      congr 1
      funext h h' η
      rw [show σ * t * (S.φ h / suL S m) = σ * t * S.φ h * (1 / suL S m) by ring]
    · simp only [kFn, stF]
      refine congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun j _ => ?_)
      rw [show σ * t * (S.φ (kH S Q m j) / rms (S.φ ∘ kH S Q m)) =
        σ * t * S.φ (kH S Q m j) * (1 / kSu S Q m) from by
          show _ = _ * (1 / rms (S.φ ∘ kH S Q m))
          ring]
  have hLn := (CvP.const (Ld : ℝ)).mul (((cvP_invSu hS hm).comp abs continuous_abs.continuousAt).mul
    (cvP_layAvg4 hS hσ hm hL (pl_gE1 hS) (P := fun _ _ => 0) (CvP.const 0)))
  have hCn := cvP_layAvg4 hS hσ hm hL (pl_gE2 hS) (P := fun _ _ => 0) (CvP.const 0)
  exact cvP_sup_randFun (F := fun _ Q => kFn S Q σ (m + 1)) hF (tight_of_cvP hLn) (tight_of_cvP hCn)
    (fun n Q s t => abs_stF_sub_le hσ1 hLd _ _ s t) (fun n Q t => abs_stF_le hS hopt _ _ t)

/-- F_n → F in the weighted sup norm (SGD: `supCvP_linear`; Adam: `cvP_sup_randFun`, |dn| ≤ 1). -/
lemma supCvP_kFn : SupCvP (rowsLaw k d) (fun _ Q => kFn S Q σ (m + 1)) (FL S σ (m + 1)) := by
  cases hopt : S.opt
  · exact supCvP_sgd hS hσ hm hL hopt
  · exact supCvP_adam hS hσ hm hL hopt

end Fn

/-- Upward: layer m's parameter and function (`cvP_upAvg` with the inner `kFn m`; SGD `supCvP_linear`, Adam
    `cvP_sup_randFun`). -/
theorem cvP_layer (S : Setup k d) (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) {m : ℕ} (hm : m < k) :
    (∀ c, CvP (rowsLaw k d) (fun _ Q => kTh S Q σ m c) (thL S σ m c)) ∧
      (1 ≤ m → SupCvP (rowsLaw k d) (fun _ Q => kFn S Q σ m) (FL S σ m)) := by
  induction m with
  | zero =>
    refine ⟨fun c => ?_, fun h => absurd h (by omega)⟩
    have h := cvP_p4 (μ := rowsLaw k d) (CvP.const 0) (cvP_invSu hS hm) (cvP_kKappa S hS hm)
      ((CvP.const 1).div (cvP_kR S hS hm) (RL_pos S hS hm).ne') c
    have e : thL S σ 0 = p4 0 (1 / suL S 0) 0 (1 / RL S 0) := rfl
    rw [e]
    exact h
  | succ m ih =>
    have hL : LayerCv S σ m := ih (by omega)
    refine ⟨fun c => ?_, fun _ => supCvP_kFn hS hσ (by omega) hL⟩
    fin_cases c
    · exact CvP.congr_lim (thL_succ_zero S σ m).symm (CvP.congr (fun n Q => (kTh_succ_zero Q σ m).symm)
        (cvP_kSu S hS (by omega)))
    · exact CvP.congr (fun n Q => (kTh_succ_one Q σ m).symm) (cvP_invSu hS hm)
    · exact CvP.congr_lim (thL_succ_two S σ m).symm (CvP.congr (fun n Q => (kTh_succ_two Q σ m).symm)
        (cvP_kKappa S hS hm))
    · exact CvP.congr_lim (thL_succ_three S σ m).symm (CvP.congr (fun n Q => (kTh_succ_three Q σ m).symm)
        ((CvP.const 1).div (cvP_kR S hS hm) (RL_pos S hS hm).ne'))
    · exact cvP_alpha hS hσ (by omega) hL
    · exact cvP_beta hS hσ hm hL
    · exact cvP_rv hS hσ (by omega) hL

end Lln

end TensorEngine.Soundness
