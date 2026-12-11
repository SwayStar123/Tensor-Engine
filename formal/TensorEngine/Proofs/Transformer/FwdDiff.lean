/- The transformer's forward network `tfF` is differentiable with its stated derivatives (`tfF_diffAt`, the
   hypothesis `FNet.DiffAt` of the reverse-mode theorem `FNet.hasDerivAt_lossW`), hence its generated gradients are the
   loss gradients (`tfF_hasDerivAt_lossW`).

   Requirements beyond the structure: the activation has derivative `dact`, each position loss has gradient `dl`,
   εN > 0, and every RMS-norm mean square of the executed network is positive at the evaluated point (the scale sN
   has a kink at m = 0). The
   causal softmax row is smooth everywhere (`hasFDerivAt_causalSoftmaxRow`). -/
import TensorEngine.Proofs.AdamNet.FwdGrad
import TensorEngine.Proofs.Transformer.ExecFwd
import TensorEngine.Proofs.Transformer.Fwd

open Finset

noncomputable section

namespace TensorEngine.Programs.Transformer

open AdamNet GenX Ops

/-! ### The maps' derivatives -/

/-- sN has derivative `sNd` at every m > 0. -/
lemma hasDerivAt_sN {ε m : ℝ} (hε : 0 < ε) (hm : 0 < m) : HasDerivAt (NormNet.sN ε) (sNd ε m) m := by
  have hev : (fun x => 1 / Real.sqrt (x + ε)) =ᶠ[nhds m] NormNet.sN ε := by
    filter_upwards [lt_mem_nhds hm] with x hx
    simp [NormNet.sN, hx.le]
  have hpos : 0 < m + ε := by linarith
  have hs : HasDerivAt (fun x => Real.sqrt (x + ε)) (1 / (2 * Real.sqrt (m + ε))) m := by
    simpa using ((hasDerivAt_id m).add_const ε).sqrt hpos.ne'
  have h := hs.inv (Real.sqrt_pos.2 hpos).ne'
  refine (HasDerivAt.congr_of_eventuallyEq ?_ hev.symm)
  simp only [one_div]
  refine h.congr_deriv ?_
  have h2 : Real.sqrt (m + ε) ^ 2 = m + ε := Real.sq_sqrt hpos.le
  have hq := (Real.sqrt_pos.2 hpos).ne'
  simp only [sNd, NormNet.sN, max_eq_left hm.le]
  field_simp

/-- The unnormalised weight exp(u_j) of key j in row p, 0 for a masked key. -/
private def ew {S : ℕ} (p j : Fin S) (u : Fin S → ℝ) : ℝ := if j ≤ p then Real.exp (u j) else 0

private lemma hasFDerivAt_ew {S : ℕ} (p j : Fin S) (u : Fin S → ℝ) :
    HasFDerivAt (ew p j) (ew p j u • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => ℝ) j) u := by
  by_cases h : j ≤ p
  · have hf : ew p j = fun u => Real.exp (u j) := funext fun _ => by simp [ew, h]
    rw [hf]
    simpa [ew, h] using (hasFDerivAt_apply j u).exp
  · have hf : ew p j = fun _ => 0 := funext fun _ => by simp [ew, h]
    rw [hf]
    simpa [ew, h] using hasFDerivAt_const (0 : ℝ) u

private lemma csr_eq {S : ℕ} (p j : Fin S) (u : Fin S → ℝ) :
    causalSoftmaxRow p u j = ew p j u / ∑ i, ew p i u := by
  rw [causalSoftmaxRow_eq]
  by_cases h : j ≤ p <;> simp [ew, h]

private lemma smPartial_eq {S : ℕ} (p r j : Fin S) (u : Fin S → ℝ) :
    smPartial p r j u = ew p r u / (∑ i, ew p i u) * ((if r = j then 1 else 0) - ew p j u / ∑ i, ew p i u) := by
  simp [smPartial, causalSoftmaxBackRow, sumFin_eq_sum, csr_eq, ite_mul]

/-- The causal softmax row is differentiable everywhere, with the partials `smPartial` P_r (δ_rj - P_j). -/
lemma hasFDerivAt_causalSoftmaxRow {S : ℕ} (p r : Fin S) (u : Fin S → ℝ) :
    HasFDerivAt (fun u => causalSoftmaxRow p u r)
      (∑ j, smPartial p r j u • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => ℝ) j) u := by
  have hS : HasFDerivAt (fun u => ∑ i, ew p i u)
      (∑ i, ew p i u • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => ℝ) i) u :=
    HasFDerivAt.fun_sum fun i _ => hasFDerivAt_ew p i u
  have hpos : 0 < ∑ i, ew p i u :=
    lt_of_lt_of_le (by simpa [ew] using Real.exp_pos (u p))
      (Finset.single_le_sum (f := fun i => ew p i u) (fun i _ => by unfold ew; split_ifs <;> positivity)
        (Finset.mem_univ p))
  have hinv : HasFDerivAt (fun u => (∑ i, ew p i u)⁻¹) (-((∑ i, ew p i u) ^ 2)⁻¹ • ∑ i, ew p i u •
      ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => ℝ) i) u :=
    (hasDerivAt_inv hpos.ne').comp_hasFDerivAt u hS
  have hfun : (fun u => causalSoftmaxRow p u r) = fun u => ew p r u * (∑ i, ew p i u)⁻¹ :=
    funext fun u => by rw [csr_eq, div_eq_mul_inv]
  rw [hfun]
  refine ((hasFDerivAt_ew p r u).mul hinv).congr_fderiv ?_
  ext h
  simp only [smPartial_eq, _root_.sum_apply, add_apply, smul_apply, ContinuousLinearMap.proj_apply, smul_eq_mul]
  have h1 : ∑ j, ew p r u / (∑ i, ew p i u) * ((if r = j then 1 else 0) - ew p j u / ∑ i, ew p i u) * h j =
      ew p r u / (∑ i, ew p i u) * h r - ew p r u / (∑ i, ew p i u) ^ 2 * ∑ j, ew p j u * h j := by
    simp only [mul_sub, sub_mul, Finset.sum_sub_distrib, mul_ite, ite_mul, mul_one, mul_zero, zero_mul,
      Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte, Finset.mul_sum]
    congr 1
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [h1]
  field_simp
  ring

/-! ### The forward network -/

section Diff

variable {c : Cfg} {n : ℕ} {W : Mat c.L c.H → Fin n → Fin n → ℝ} {w : Vec c.L c.d c.O → Fin n → ℝ}

/-- Every RMS-norm mean square of the executed network `Weights.ofIR W w` is positive. -/
def NormPos (c : Cfg) {n : ℕ} (W : Mat c.L c.H → Fin n → Fin n → ℝ) (w : Vec c.L c.d c.O → Fin n → ℝ) :
    Prop :=
  (∀ l p, 0 < Stab.ms ((Weights.ofIR W w).x l p)) ∧ ∀ l p, 0 < Stab.ms (((Weights.ofIR W w).fwd l).y p)

/-- The mean squares are the moments of `tfF`. -/
lemma NormPos.ir (hp : NormPos c W w) : (∀ l p, 0 < (tfF c).net.momW W w ((tfF c).fw (.msx l p))) ∧
    ∀ l p, 0 < (tfF c).net.momW W w ((tfF c).fw (.msy l p)) := by
  have hF := fwd (agree_ofIR W w)
  refine ⟨fun l p => ?_, fun l p => ?_⟩
  · rw [tfF_momW W w (.msx l p)]
    show 0 < (tfNet c).momW W w (.msx l p)
    rw [hF.msx l p, meanSquare_eq]
    exact hp.1 l p
  · rw [tfF_momW W w (.msy l p)]
    show 0 < (tfNet c).momW W w (.msy l p)
    rw [(hF.block l).msy p, meanSquare_eq]
    exact hp.2 l p

lemma diffAt_fsmul (r : ℝ) {e : FE (FTag c.L c.H c.S c.O) (Vec c.L c.d c.O)} (he : e.DiffAt (tfF c) W w) :
    (fsmul r e).DiffAt (tfF c) W w :=
  ⟨fun _ => by simpa using ((hasDerivAt_id _).const_mul r), he⟩

lemma diffAt_fgnorm (hε : 0 < c.εN) (γ : Vec c.L c.d c.O) {ms : FTag c.L c.H c.S c.O}
    (hm : 0 < (tfF c).net.momW W w ((tfF c).fw ms)) {e : FE (FTag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (he : e.DiffAt (tfF c) W w) : (fgnorm c.εN γ ms e).DiffAt (tfF c) W w := by
  refine ⟨?_, he⟩
  have h := HasDerivAt.comp_hasFDerivAt (f := fun u : Fin 1 → ℝ => u 0) (h₂ := NormNet.sN c.εN)
    (fun _ : Fin 1 => (tfF c).net.momW W w ((tfF c).fw ms)) (hasDerivAt_sN hε hm)
    (hasFDerivAt_apply (𝕜 := ℝ) (F' := fun _ : Fin 1 => ℝ) 0 _)
  rw [Fin.sum_univ_one]
  exact h

lemma diffAt_ins (hε : 0 < c.εN) (hact : ∀ u, HasDerivAt c.act (c.dact u) u) (hn : NormPos c W w)
    (a : FTag c.L c.H c.S c.O) : ((tfF c).ins a).DiffAt (tfF c) W w := by
  replace hn := hn.ir
  cases a
  case x l p =>
    cases l using Fin.cases
    · exact fun _ => diffAt_fsmul _ trivial
    · simp only [tfF, tfFins, FIns.DiffAt, FE.DiffAt, Fin.cases_succ, Fin.forall_fin_two]
      exact ⟨trivial, diffAt_fsmul _ trivial⟩
  case a l p => exact diffAt_fgnorm hε (.gA l) (hn.1 _ _) trivial
  case y l p =>
    simp only [tfF, tfFins, FIns.DiffAt, FE.DiffAt, Fin.forall_fin_two]
    exact ⟨trivial, diffAt_fsmul _ fun _ => trivial⟩
  case b l p => exact diffAt_fgnorm hε (.gM l) (hn.2 _ _) trivial
  case z p => exact diffAt_fgnorm hε .gF (hn.1 _ _) trivial
  case dn l p => exact ⟨fun i => hact _, trivial⟩
  case A l h p =>
    refine fun r => ⟨?_, trivial⟩
    simpa [tfF, tfFins] using hasFDerivAt_causalSoftmaxRow p r _
  all_goals trivial

/-- The loss Σ_p ℓ_p(f_p) has the partials of `tfF` (`dℓ`) when each ℓ_p has gradient `dl`. -/
lemma hasFDerivAt_tfLoss (hloss : ∀ p f, HasFDerivAt (c.loss p)
      (∑ o, c.dl p f o • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => ℝ) o) f)
    (m : Fin (c.S * c.O) → ℝ) :
    HasFDerivAt (fun m : Fin (c.S * c.O) → ℝ => ∑ p, c.loss p fun o => m (lossIdx c (p, o)))
      (∑ i, c.dl ((lossIdx c).symm i).1 (fun o => m (lossIdx c (((lossIdx c).symm i).1, o)))
        ((lossIdx c).symm i).2 • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => ℝ) i) m := by
  have hp : ∀ p, HasFDerivAt (fun m : Fin (c.S * c.O) → ℝ => c.loss p fun o => m (lossIdx c (p, o)))
      (∑ o, c.dl p (fun o' => m (lossIdx c (p, o'))) o •
        ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => ℝ) (lossIdx c (p, o))) m := fun p => by
    have hlin : HasFDerivAt (fun m : Fin (c.S * c.O) → ℝ => fun o => m (lossIdx c (p, o)))
        (ContinuousLinearMap.pi fun o =>
          ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => ℝ) (lossIdx c (p, o))) m :=
      hasFDerivAt_pi'.2 fun o => hasFDerivAt_apply _ m
    refine ((hloss p _).comp m hlin).congr_fderiv ?_
    ext h
    simp
  refine (HasFDerivAt.fun_sum (u := univ) fun p _ => hp p).congr_fderiv ?_
  ext h
  simp only [_root_.sum_apply, smul_apply, ContinuousLinearMap.proj_apply, smul_eq_mul]
  calc ∑ p, ∑ o, c.dl p (fun o' => m (lossIdx c (p, o'))) o * h (lossIdx c (p, o))
      = ∑ po : Fin c.S × Fin c.O, c.dl po.1 (fun o' => m (lossIdx c (po.1, o'))) po.2 * h (lossIdx c po) :=
        (Fintype.sum_prod_type fun po : Fin c.S × Fin c.O =>
          c.dl po.1 (fun o' => m (lossIdx c (po.1, o'))) po.2 * h (lossIdx c po)).symm
    _ = _ := Fintype.sum_equiv (lossIdx c) _ _ fun po => by simp

/-- `tfF` is differentiable with its stated derivatives at every (W, w) whose RMS-norm mean squares are positive. -/
theorem tfF_diffAt (hε : 0 < c.εN) (hact : ∀ u, HasDerivAt c.act (c.dact u) u)
    (hloss : ∀ p f, HasFDerivAt (c.loss p)
      (∑ o, c.dl p f o • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => ℝ) o) f)
    (hn : NormPos c W w) : (tfF c).DiffAt W w :=
  ⟨diffAt_ins hε hact hn, hasFDerivAt_tfLoss hloss fun r => (tfF c).net.momW W w ((tfF c).fw ((tfF c).loss r))⟩

/-- The generated gradients of `tfF` are the loss gradients. -/
theorem tfF_hasDerivAt_lossW (hε : 0 < c.εN) (hact : ∀ u, HasDerivAt c.act (c.dact u) u)
    (hloss : ∀ p f, HasFDerivAt (c.loss p)
      (∑ o, c.dl p f o • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => ℝ) o) f)
    (hn : 0 < n) (dW : Mat c.L c.H → Fin n → Fin n → ℝ) (dw : Vec c.L c.d c.O → Fin n → ℝ)
    (hp : NormPos c W w) :
    HasDerivAt (fun s : ℝ => (tfF c).lossW (W + s • dW) (w + s • dw))
      ((∑ k, ∑ i, ∑ j, (tfF c).net.mOuterW W w k i j / (n * Real.sqrt n) * dW k i j) +
        ∑ v, ∑ i, (tfF c).net.vOuterW W w v i / n * dw v i) 0 :=
  FNet.hasDerivAt_lossW tfF_wf hn W dW w dw (tfF_diffAt hε hact hloss hp)

end Diff

end TensorEngine.Programs.Transformer
