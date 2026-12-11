/- The transformer's forward network `tfF` meets the kink hypothesis `FNet.Kinks` of the reverse-mode theorem
   `FNet.hasDerivAt_lossW_ae` (`tfF_kinks`), hence its generated gradients are the loss gradients off the kinks of the
   activation (`tfF_hasDerivAt_lossW_ae`).

   Requirements beyond the structure: the activation is locally Lipschitz with derivative `dact` off K, each position
   loss has gradient `dl`, εN > 0. The RMS scale sN is smooth on the half-line m ≥ 0 the mean squares live in (also at
   the right derivative at 0), and the causal softmax row is smooth everywhere (`hasFDerivAt_causalSoftmaxRow`). -/
import TensorEngine.Proofs.AdamNet.FwdKink
import TensorEngine.Proofs.Transformer.ExecFwd
import TensorEngine.Proofs.Transformer.Fwd

open Finset

noncomputable section

namespace TensorEngine.Programs.Transformer

open AdamNet GenX Ops

/-! ### The maps' derivatives -/

/-- sN has derivative `sNd` within [0, ∞) at every m ≥ 0, the right derivative at m = 0. -/
lemma hasDerivWithinAt_sN {ε m : ℝ} (hε : 0 < ε) (hm : 0 ≤ m) :
    HasDerivWithinAt (NormNet.sN ε) (sNd ε m) (Set.Ici 0) m := by
  have hev : Set.EqOn (fun x => 1 / Real.sqrt (x + ε)) (NormNet.sN ε) (Set.Ici 0) := fun x hx => by
    simp [NormNet.sN, Set.mem_Ici.1 hx]
  have hpos : 0 < m + ε := by linarith
  have hs : HasDerivAt (fun x => Real.sqrt (x + ε)) (1 / (2 * Real.sqrt (m + ε))) m := by
    simpa using ((hasDerivAt_id m).add_const ε).sqrt hpos.ne'
  have h := hs.inv (Real.sqrt_pos.2 hpos).ne'
  refine HasDerivWithinAt.congr_of_mem (f := fun x => 1 / Real.sqrt (x + ε)) ?_ hev.symm (Set.mem_Ici.2 hm)
  simp only [one_div]
  refine h.hasDerivWithinAt.congr_deriv ?_
  have h2 : Real.sqrt (m + ε) ^ 2 = m + ε := Real.sq_sqrt hpos.le
  have hq := (Real.sqrt_pos.2 hpos).ne'
  simp only [sNd, NormNet.sN, max_eq_left hm]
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

variable {c : Cfg} {K : Set ℝ} {n : ℕ}

/-- Every mean-square moment of `tfF` is nonnegative. -/
lemma momW_ms_nonneg {n : ℕ} (W : Mat c.L c.H → Fin n → Fin n → ℝ) (w : Vec c.L c.d c.O → Fin n → ℝ) :
    (∀ l p, 0 ≤ (tfF c).net.momW W w ((tfF c).fw (.msx l p))) ∧
      ∀ l p, 0 ≤ (tfF c).net.momW W w ((tfF c).fw (.msy l p)) := by
  have hF := fwd (agree_ofIR W w)
  refine ⟨fun l p => ?_, fun l p => ?_⟩
  · rw [tfF_momW W w (.msx l p)]
    show 0 ≤ (tfNet c).momW W w (.msx l p)
    rw [hF.msx l p]
    exact meanSquare_nonneg _ _
  · rw [tfF_momW W w (.msy l p)]
    show 0 ≤ (tfNet c).momW W w (.msy l p)
    rw [(hF.block l).msy p]
    exact meanSquare_nonneg _ _

lemma kinks_fsmul (r : ℝ) {e : FE (FTag c.L c.H c.S c.O) (Vec c.L c.d c.O)} (he : e.Kinks (tfF c) K) :
    (fsmul r e).Kinks (tfF c) K :=
  ⟨⟨(LipschitzWith.locallyLipschitz (K := ‖r‖₊) (LipschitzWith.of_dist_le_mul fun x y => by
      simp [Real.dist_eq, ← mul_sub, abs_mul])),
    fun _ _ => by simpa using (hasDerivAt_id _).const_mul r⟩, he⟩

lemma kinks_fgnorm (hε : 0 < c.εN) (γ : Vec c.L c.d c.O) {ms : FTag c.L c.H c.S c.O}
    (hm : ∀ {n : ℕ} (W : Mat c.L c.H → Fin n → Fin n → ℝ) (w : Vec c.L c.d c.O → Fin n → ℝ),
      0 ≤ (tfF c).net.momW W w ((tfF c).fw ms))
    {e : FE (FTag c.L c.H c.S c.O) (Vec c.L c.d c.O)} (he : e.Kinks (tfF c) K) :
    (fgnorm c.εN γ ms e).Kinks (tfF c) K := by
  refine ⟨⟨{u | 0 ≤ u 0}, fun W w => hm W w, fun u hu => ?_⟩, he⟩
  have h := (hasDerivWithinAt_sN hε hu).comp_hasFDerivWithinAt (f := fun u : Fin 1 → ℝ => u 0) u
    (hasFDerivAt_apply (𝕜 := ℝ) (F' := fun _ : Fin 1 => ℝ) 0 u).hasFDerivWithinAt (fun v hv => hv)
  rw [Fin.sum_univ_one]
  exact h

lemma kinks_ins (hε : 0 < c.εN) (hlip : LocallyLipschitz c.act) (hact : ∀ u ∉ K, HasDerivAt c.act (c.dact u) u)
    (a : FTag c.L c.H c.S c.O) : ∀ e ∈ (tfF c).exprs a, e.Kinks (tfF c) K := by
  have hn := fun {n} W w => momW_ms_nonneg (c := c) (n := n) W w
  cases a
  case x l p =>
    cases l using Fin.cases
    · simp only [FNet.exprs, tfF, tfFins, Fin.cases_zero, List.mem_singleton, forall_eq]
      exact fun _ => kinks_fsmul _ trivial
    · simp only [FNet.exprs, tfF, tfFins, Fin.cases_succ, List.mem_singleton, forall_eq]
      exact fun i => by fin_cases i <;> first | trivial | exact kinks_fsmul _ trivial
  case a l p =>
    simp only [FNet.exprs, tfF, tfFins, List.mem_singleton, forall_eq]
    exact kinks_fgnorm hε _ (fun W w => (hn W w).1 _ _) trivial
  case y l p =>
    simp only [FNet.exprs, tfF, tfFins, List.mem_singleton, forall_eq]
    exact fun i => by fin_cases i <;> first | trivial | exact kinks_fsmul _ fun _ => trivial
  case b l p =>
    simp only [FNet.exprs, tfF, tfFins, List.mem_singleton, forall_eq]
    exact kinks_fgnorm hε _ (fun W w => (hn W w).2 _ _) trivial
  case z p =>
    simp only [FNet.exprs, tfF, tfFins, List.mem_singleton, forall_eq]
    exact kinks_fgnorm hε _ (fun W w => (hn W w).1 _ _) trivial
  case dn l p =>
    simp only [FNet.exprs, tfF, tfFins, List.mem_singleton, forall_eq]
    exact ⟨⟨hlip, hact⟩, trivial⟩
  case A l h p =>
    simp only [FNet.exprs, tfF, tfFins, List.mem_singleton, forall_eq]
    exact fun r => ⟨⟨Set.univ, fun _ _ => Set.mem_univ _, fun u _ => by
      simpa [tfF, tfFins] using hasFDerivAt_causalSoftmaxRow p r u⟩, trivial⟩
  all_goals simp [FNet.exprs, tfF, tfFins, FE.Kinks]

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

lemma hit_fsmul (r : ℝ) (W : Mat c.L c.H → Fin n → Fin n → ℝ) (w : Vec c.L c.d c.O → Fin n → ℝ)
    (e : FE (FTag c.L c.H c.S c.O) (Vec c.L c.d c.O)) : (fsmul r e).Hit (tfF c) K W w ↔ e.Hit (tfF c) K W w := by
  refine or_iff_right_of_imp fun ⟨i, _, h⟩ => h.elim ?_
  simpa using (hasDerivAt_id _).const_mul r

/-- A hit of `tfF` is a pre-activation of the executed network in K. -/
lemma tfF_hit {n : ℕ} {W : Mat c.L c.H → Fin n → Fin n → ℝ} {w : Vec c.L c.d c.O → Fin n → ℝ}
    (h : (tfF c).Hit K W w) : ∃ l p i, ((Weights.ofIR W w).fwd l).hid p i ∈ K := by
  obtain ⟨a, e, he, hh⟩ := h
  cases a
  case dn l p =>
    simp only [FNet.exprs, tfF, tfFins, List.mem_singleton] at he
    subst he
    rcases hh with ⟨i, hi, _⟩ | hh
    · exact ⟨l, p, i, ((tfF_pass W w (.hid l p)).2 i).trans (((fwd (agree_ofIR W w)).block l).hid p i) ▸ hi⟩
    · exact hh.elim
  case x l p =>
    cases l using Fin.cases <;> simp only [FNet.exprs, tfF, tfFins, List.mem_singleton, Fin.cases_zero, Fin.cases_succ]
      at he <;> subst he <;> simp [FE.Hit, hit_fsmul] at hh
  all_goals
    simp only [FNet.exprs, tfF, tfFins, List.mem_cons, List.not_mem_nil, or_false] at he
    first | subst he | rcases he with rfl | rfl
    all_goals simp [FE.Hit, hit_fsmul, fgnorm, fnrm] at hh

/-- `tfF` meets the kink hypothesis. -/
theorem tfF_kinks (hε : 0 < c.εN) (hlip : LocallyLipschitz c.act) (hact : ∀ u ∉ K, HasDerivAt c.act (c.dact u) u)
    (hloss : ∀ p f, HasFDerivAt (c.loss p)
      (∑ o, c.dl p f o • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => ℝ) o) f) : (tfF c).Kinks K :=
  ⟨kinks_ins hε hlip hact, hasFDerivAt_tfLoss hloss⟩

end Diff

end TensorEngine.Programs.Transformer
