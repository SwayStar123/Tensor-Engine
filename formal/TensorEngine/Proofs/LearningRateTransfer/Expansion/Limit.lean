/- Horizon-independence of the limit output and a generic transfer lemma for in-probability limits. -/
import TensorEngine.Proofs.LearningRateTransfer.Expansion.Defs
import TensorEngine.Proofs.LearningRateTransfer.Instance.Identify
import TensorEngine.Proofs.LearningRateTransferNet
import TensorEngine.Proofs.NetLaw.Sgd
import TensorEngine.Proofs.NetLaw.Sym
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlpLimit

open MeasureTheory Filter Topology
open TensorEngine.Programs TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.LearningRateTransfer.Expansion

section Generic

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}

/-- A bound holding on events of non-vanishing probability, infinitely often, passes to the limits. -/
theorem limit_le_of_frequently_good [∀ n, IsProbabilityMeasure (μ n)] {X Y Z : ∀ n, Ω n → ℝ} {x y z : ℝ}
    (hX : CvP μ X x) (hY : CvP μ Y y) (hZ : CvP μ Z z) (G : ∀ n, Set (Ω n))
    (hG : ∃ c : ENNReal, 0 < c ∧ ∃ᶠ n in atTop, c ≤ μ n (G n)) (s B : ℝ)
    (hB : ∀ n, ∀ ω ∈ G n, |X n ω - Y n ω - s * (Z n ω - Y n ω)| ≤ B) :
    |x - y - s * (z - y)| ≤ B := by
  by_contra hlt
  rw [not_le] at hlt
  obtain ⟨c, hc, hev⟩ := hG
  have hD : CvP μ (fun n ω => X n ω - Y n ω - s * (Z n ω - Y n ω)) (x - y - s * (z - y)) :=
    (hX.sub hY).sub ((CvP.const s).mul (hZ.sub hY))
  have hε : 0 < |x - y - s * (z - y)| - B := sub_pos.mpr hlt
  have hz := hD _ hε
  have hsub : ∀ n, G n ⊆ {ω | |x - y - s * (z - y)| - B ≤
      |X n ω - Y n ω - s * (Z n ω - Y n ω) - (x - y - s * (z - y))|} := by
    intro n ω hω
    have h1 := hB n ω hω
    have h2 := abs_sub_abs_le_abs_sub (x - y - s * (z - y)) (X n ω - Y n ω - s * (Z n ω - Y n ω))
    rw [abs_sub_comm (x - y - s * (z - y))] at h2
    change |x - y - s * (z - y)| - B ≤ |X n ω - Y n ω - s * (Z n ω - Y n ω) - (x - y - s * (z - y))|
    linarith
  obtain ⟨n, hn, hlt'⟩ := (hev.and_eventually (hz.eventually (gt_mem_nhds hc))).exists
  exact absurd (hn.trans (measure_mono (hsub n))) (not_le.mpr hlt')

end Generic

section Network

variable {act dact dl : ℝ → ℝ} {B : ℝ}

/-- The T-free iid network output converges in probability to the T-step limit moment. -/
theorem sgd_limit_netLaw (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl) (η : ℝ)
    {T t : ℕ} (ht : t ≤ T) :
    CvP (fun n => netLawD 2 n) (fun n (θ : Params n) => netOut act (sgdRun act dact dl η θ t).2.1
      (sgdRun act dact dl η θ t).1 (sgdRun act dact dl η θ t).2.2 ![1, 0]) (limitingOutput act dact dl T t η) :=
  sgd_out_limit_netLaw act dact dl ha.continuous.measurable hd.continuous.measurable hl.continuous.measurable η T t
    (matsLaw_readsNet _) (tExec_out_limit_free ha hd hB hl ht)

/-- The limit output after `t` steps does not depend on the horizon T ≥ t. -/
theorem limitingOutput_indep (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl) (η : ℝ)
    {T T' t : ℕ} (h : t ≤ T) (h' : t ≤ T') :
    limitingOutput act dact dl T t η = limitingOutput act dact dl T' t η :=
  CvP.unique (sgd_limit_netLaw ha hd hB hl η h) (sgd_limit_netLaw ha hd hB hl η h')

/-- The squared-loss tanh output converges in probability to the T-step limit moment. -/
theorem sgd_limit_netLaw_tanh (y η : ℝ) {T t : ℕ} (ht : t ≤ T) :
    CvP (fun n => netLawD 2 n) (fun _ => sgdOut y η t)
      (limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t η) :=
  sgd_limit_netLaw lip_tanh lip_dtanh abs_dtanh_le_one (lip_sub y) η ht

/-- Before any step the limit output is zero, for every horizon. -/
theorem tanh_limitingOutput_zero (y η : ℝ) (T : ℕ) :
    limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T 0 η = 0 := by
  rw [limitingOutput_indep lip_tanh lip_dtanh abs_dtanh_le_one (lip_sub y) η (Nat.zero_le T) (Nat.zero_le 1),
    ← Instance.initial_output_zero y η (m := 5) (by norm_num),
    Instance.Identification.parameter_stage (tMat 1) (tTr 1) (fun _ => 1)
      (tPhi Real.tanh Instance.d (fun f => f - y) η 1) (tPsi Real.tanh Instance.d (fun f => f - y) η 1)
      (show 5 ≤ 5 by omega) 4 (by norm_num) (by norm_num),
    Instance.Identification.parameter_row (tMat 1) (tTr 1) (fun _ => 1)
      (tPhi Real.tanh Instance.d (fun f => f - y) η 1) (tPsi Real.tanh Instance.d (fun f => f - y) η 1) 4 le_rfl]
  rfl

end Network

#print axioms limit_le_of_frequently_good
#print axioms sgd_limit_netLaw
#print axioms limitingOutput_indep
#print axioms sgd_limit_netLaw_tanh
#print axioms tanh_limitingOutput_zero

end TensorEngine.LearningRateTransfer.Expansion
