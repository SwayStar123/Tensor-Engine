import TensorEngine.Proofs.VardimRate.BetaStar.ObservableControl

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- Joint pseudo-Lipschitz readout composition with finite scalar and vector read registers preserves a controlled envelope. -/
def jointObservable {k d e r : ℕ} {L K A J : ℝ}
    {g : (Fin (k+k) → ℝ) → ℝ} (hg : Limits.PseudoLipschitz g L d)
    (her : (d+1)*e ≤ r) (hK : 0 ≤ K) (hA : 0 ≤ A) (hJ : 0 ≤ J)
    (m : P.Params → Fin k → ℝ) (v : P.Params → (Fin P.T → ℝ) → Fin k → ℝ)
    (hm : ∀ θ, θ.Bounded K → ‖m θ‖ ≤ K)
    (hmd : ∀ θ ψ, ‖m θ-m ψ‖ ≤ θ.gap ψ)
    (hv_m : ∀ θ, Measurable (v θ))
    (hv : ∀ θ, θ.Bounded K → ∀ z, ‖v θ z‖ ≤ A*(1+‖z‖)^e)
    (hvd : ∀ θ ψ, θ.Bounded K → ψ.Bounded K → ∀ z,
      ‖v θ z-v ψ z‖ ≤ J*θ.gap ψ*(1+‖z‖)^e) :
    P.ObservableControl K r (fun θ z => g (Fin.append (m θ) (v θ z))) := by
  let a := (|g 0| +|L|)*(1+K+A)^(d+1)
  let b := |L| *(1+2*(K+A))^d*(1+J)
  let n := (d+1)*e
  have ha : 0 ≤ a := by
    unfold a
    positivity
  have hb : 0 ≤ b := by
    unfold b
    positivity
  refine ⟨a*(2:ℝ)^n,by positivity,b*(2:ℝ)^n,by positivity,?_,?_,?_⟩
  · intro θ hθ
    exact hg.continuous.measurable.comp (Measurable.of_eval fun i =>
      Fin.addCases (fun j => by simpa only [Fin.append_left] using measurable_const)
        (fun j => by
          simpa only [Fin.append_right,Function.comp_def] using (measurable_pi_apply j).comp (hv_m θ)) i)
  · intro θ hθ z
    let u := Fin.append (m θ) (v θ z)
    let W := 1+‖z‖
    have hW : 1 ≤ W := le_add_of_nonneg_right (norm_nonneg _)
    have hWe : 1 ≤ W^e := one_le_pow₀ hW
    have hbound : 1+‖u‖ ≤ (1+K+A)*W^e := by
      have h := (Programs.norm_append_le (m θ) (v θ z)).trans (add_le_add (hm θ hθ) (hv θ hθ z))
      change ‖u‖ ≤ K+A*W^e at h
      nlinarith only [h,mul_le_mul_of_nonneg_left hWe (add_nonneg zero_le_one hK)]
    calc
      _ ≤ (|g 0| +|L|)*(1+‖u‖)^(d+1) := hg.growth u
      _ ≤ (|g 0| +|L|)*((1+K+A)*W^e)^(d+1) :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hbound _) (by positivity)
      _ = a*W^n := by
        unfold a n
        rw [mul_pow,← pow_mul,Nat.mul_comm e, mul_assoc]
      _ ≤ _ := (mul_le_mul_of_nonneg_left (P.rowWeight_compare n r her z) ha).trans_eq (by ring)
  · intro θ ψ hθ hψ z
    have hΔ : 0 ≤ θ.gap ψ := le_trans (norm_nonneg _) (le_max_left _ _)
    have hW : 1 ≤ 1+‖z‖ := le_add_of_nonneg_right (norm_nonneg _)
    refine (pl_append_lip hg hK hA hJ hW hΔ (m θ) (m ψ) (v θ z) (v ψ z)
      (hm θ hθ) (hm ψ hψ) (hv θ hθ z) (hv ψ hψ z) (hmd θ ψ) (hvd θ ψ hθ hψ z)).trans ?_
    exact (mul_le_mul_of_nonneg_left (P.rowWeight_compare n r her z) (mul_nonneg hb hΔ)).trans_eq (by ring)

/-- Sparse vector reads inherit any envelope dominating the degree of every active read. -/
theorem readoutVector (p q : ℕ) (hp : P.Valid p q) (K : ℝ) (hK : 0 < K) {k e : ℕ}
    (ι : Fin k → Fin P.T) (keep : Finset ℕ)
    (hstep : ∀ i : Fin k, (ι i).val ∈ keep → (ι i).val ∈ P.steps)
    (hdegree : ∀ i : Fin k, (ι i).val ∈ keep → (p+1)^(P.rank (ι i)/2) ≤ e) :
    let v (θ : P.Params) (z : Fin P.T → ℝ) (i : Fin k) :=
      if (ι i).val ∈ keep then P.rowG θ z (ι i) else 0
    ∃ A ≥ (0 : ℝ), ∃ J ≥ (0 : ℝ), (∀ θ, Measurable (v θ)) ∧
      (∀ θ, θ.Bounded K → ∀ z, ‖v θ z‖ ≤ A*(1+‖z‖)^e) ∧
      ∀ θ ψ, θ.Bounded K → ψ.Bounded K → ∀ z,
        ‖v θ z-v ψ z‖ ≤ J*θ.gap ψ*(1+‖z‖)^e := by
  dsimp only
  obtain ⟨B,hB,hg⟩ := P.row_growth p q hp K hK
  obtain ⟨J,hJ,hd⟩ := P.row_parameter_lip p q hp K hK
  refine ⟨2*B,by positivity,2*J,by positivity,?_,?_,?_⟩
  · intro θ
    refine Measurable.of_eval fun j => ?_
    by_cases hj : (ι j).val ∈ keep
    · simpa only [if_pos hj] using (P.row_measurable p q hp θ (ι j)).1
    · simp only [if_neg hj]
      exact measurable_const
  · intro θ hθ z
    refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
    by_cases hi : (ι i).val ∈ keep
    · simp only [if_pos hi,Real.norm_eq_abs]
      refine ((hg θ hθ z (ι i) (hstep i hi)).1.trans
        (mul_le_mul_of_nonneg_left (P.rowWeight_enlarge _ z) hB.le)).trans ?_
      have hw : (1:ℝ) ≤ 1+‖z‖ := le_add_of_nonneg_right (norm_nonneg z)
      convert mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hw (hdegree i hi))
        (show 0 ≤ 2*B by positivity) using 1 <;> ring
    · rw [if_neg hi,norm_zero]
      positivity
  · intro θ ψ hθ hψ z
    have hΔ : 0 ≤ θ.gap ψ := le_trans (norm_nonneg _) (le_max_left _ _)
    refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
    by_cases hi : (ι i).val ∈ keep
    · simp only [Pi.sub_apply,if_pos hi,Real.norm_eq_abs]
      refine ((hd θ ψ hθ hψ z (ι i) (hstep i hi)).1.trans
        (mul_le_mul_of_nonneg_left (P.rowWeight_enlarge _ z) (mul_nonneg hJ.le hΔ))).trans ?_
      convert mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (by simp : 1 ≤ 1+‖z‖) (hdegree i hi))
        (show 0 ≤ 2*J*θ.gap ψ by positivity) using 1 <;> ring
    · simp only [Pi.sub_apply,if_neg hi,sub_zero,norm_zero]
      positivity

/-- Kept moment maps use at most the larger of the Gram and output degrees. -/
theorem momentObservable (p q : ℕ) (hp : P.Valid p q) (K : ℝ) (hK : 0 < K)
    (t : Fin P.T) (ht : P.keptMoment t) :
    let r := max (2*(p+1)^(P.depth/2))
      ((P.outDegree p q+1)*(p+1)^((P.depth-1)/2))
    Nonempty (P.ObservableControl K r (fun θ z => P.rowMoment θ z t)) := by
  let r := max (2*(p+1)^(P.depth/2))
    ((P.outDegree p q+1)*(p+1)^((P.depth-1)/2))
  let e := r/(p+1)
  let i (s : Fin t.val) : Fin P.T := Fin.castLE t.isLt.le s
  let keep := (P.momentReads t).vec
  let v (θ : P.Params) (z : Fin P.T → ℝ) (s : Fin t.val) :=
    if (i s).val ∈ keep then P.rowG θ z (i s) else 0
  have hr : (p+1)*e ≤ r := by
    unfold e
    rw [mul_comm]
    exact Nat.div_mul_le_self _ _
  have hstep (s : Fin t.val) (hs : (i s).val ∈ keep) : (i s).val ∈ P.steps :=
    (hp.moment_vec t t.isLt s hs).1
  have hdeg (s : Fin t.val) (hs : (i s).val ∈ keep) : (p+1)^(P.rank (i s)/2) ≤ e := by
    apply (Nat.le_div_iff_mul_le (Nat.succ_pos p)).mpr
    rw [mul_comm]
    exact P.kept_moment_degree_le p q hp t.isLt ht hs
  obtain ⟨A,hA,J,hJ,hvm,hv,hvd⟩ := P.readoutVector p q hp K hK i keep hstep hdeg
  obtain ⟨L,hL⟩ := hp.regularity
  let g (w : Fin (t.val+t.val) → ℝ) :=
    P.spec.ψ t (fun j => w (Fin.castAdd t.val j)) (fun j => w (Fin.natAdd t.val j))
  have hg : Limits.PseudoLipschitz g L p := hL.moment_pl t t.isLt
  have hm (θ : P.Params) (hθ : θ.Bounded K) : ‖P.momPrefix θ t‖ ≤ K :=
    (pi_norm_le_iff_of_nonneg hK.le).2 fun s => by
      simpa only [momPrefix,dif_pos (s.isLt.trans t.isLt),Real.norm_eq_abs] using
        hθ.2 ⟨s,s.isLt.trans t.isLt⟩
  have hmd (θ ψ : P.Params) : ‖P.momPrefix θ t-P.momPrefix ψ t‖ ≤ θ.gap ψ := by
    have hg : 0 ≤ θ.gap ψ := le_trans (norm_nonneg _) (le_max_left _ _)
    refine (pi_norm_le_iff_of_nonneg hg).2 fun s => ?_
    simpa only [momPrefix,Pi.sub_apply,dif_pos (s.isLt.trans t.isLt),Real.norm_eq_abs] using
      (P.coord_le_gap θ ψ ⟨s,s.isLt.trans t.isLt⟩ t).2.2
  have he : (fun θ z => P.rowMoment θ z t) = fun θ z => g (Fin.append (P.momPrefix θ t) (v θ z)) := by
    funext θ z
    unfold rowMoment
    simp only [g,Fin.append_left,Fin.append_right]
    refine hp.moment t t.isLt _ _ _ _ (fun _ _ => rfl) fun s hs => ?_
    simp only [v,i,Fin.val_castLE,keep,if_pos hs,if_pos (hp.moment_vec t t.isLt s hs).2.2]
  rw [he]
  exact ⟨P.jointObservable hg hr hK.le hA hJ (fun θ => P.momPrefix θ t) v hm hmd hvm hv hvd⟩

/-- The test uses at most the output degree, independently of the dimensions of the classes. -/
theorem testObservable (p q : ℕ) (hp : P.Valid p q) (K : ℝ) (hK : 0 < K) :
    let r := (P.outDegree p q+1)*(p+1)^((P.depth-1)/2)
    Nonempty (P.ObservableControl K r P.rowTest) := by
  let r := (P.outDegree p q+1)*(p+1)^((P.depth-1)/2)
  let e := r/(q+1)
  have hr : (q+1)*e ≤ r := by
    unfold e
    rw [mul_comm]
    exact Nat.div_mul_le_self _ _
  let v (θ : P.Params) (z : Fin P.T → ℝ) (s : Fin P.T) :=
    if s.val ∈ P.testReads.vec then P.rowG θ z s else 0
  have hstep (s : Fin P.T) (hs : s.val ∈ P.testReads.vec) : s.val ∈ P.steps := (hp.test_vec s hs).1
  have hdeg (s : Fin P.T) (hs : s.val ∈ P.testReads.vec) : (p+1)^(P.rank s/2) ≤ e := by
    apply (Nat.le_div_iff_mul_le (Nat.succ_pos q)).mpr
    rw [mul_comm]
    exact P.test_degree_le p q hp hs
  obtain ⟨A,hA,J,hJ,hvm,hv,hvd⟩ := P.readoutVector p q hp K hK id P.testReads.vec hstep hdeg
  obtain ⟨L,_,hg⟩ := hp.test_regularity
  have hm (θ : P.Params) (hθ : θ.Bounded K) : ‖θ.mu‖ ≤ K :=
    (pi_norm_le_iff_of_nonneg hK.le).2 fun s => by simpa only [Real.norm_eq_abs] using hθ.2 s
  have hmd (θ ψ : P.Params) : ‖θ.mu-ψ.mu‖ ≤ θ.gap ψ :=
    (le_max_right _ _).trans (le_max_right _ _)
  have he : P.rowTest = fun θ z => P.test (Fin.append θ.mu (v θ z)) := by
    funext θ z
    unfold rowTest
    refine hp.test _ _ _ _ (fun _ _ => rfl) fun s hs => ?_
    simp only [v,if_pos hs,if_pos (hp.test_vec s hs).2]
  rw [he]
  exact ⟨P.jointObservable hg hr hK.le hA hJ Params.mu v hm hmd hvm hv hvd⟩

end TensorEngine.VardimReal.BetaStar.Program
