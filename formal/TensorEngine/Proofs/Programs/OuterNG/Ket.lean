/- TP4b Def 2.6.5 [TP4b:1097-1130] for Lean's NE⊗OR⊤ ket. The ket row `P.encoded.ketRow c K K ξ`, ξ ~ N(0, I_K), is
   (Z, H): Z_k the G-var ket of line k, H_k its register ket, x̃^k = σ_k H_k the vector line k multiplies. Z is the
   GenX limit of the frozen program (`Outer.zRow`), so `GenX.zdot_identification` with φ = `Outer.phiH` of the frozen
   registers and ψ = `Outer.psi0` gives Hat, Dot (eqn:dotket, Rem 2.6.6) and Init; OuterNonlin is `Outer.frz_eq`. -/
import TensorEngine.Proofs.Programs.General.X.MZdotId
import TensorEngine.Proofs.Programs.OuterAS.Primitive

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.OuterAS

variable {M V d : ℕ}

/-- The symbol a line multiplies by (TP4b's 1(W = U), Wᵀ distinct from W): matrix and orientation, an initial
    vector's label, none on a register line. -/
def PrimitiveStep.symbol : PrimitiveStep M V → Option ((Fin M × Bool) ⊕ Fin V)
  | .register => none
  | .matMul w t _ => some (.inl (w, t))
  | .input v => some (.inr v)

/-- Line t multiplies by the transpose of line k's matrix (eqn:dotket's Wᵀy for k's Wx). -/
def PrimitiveProgram.Opp (P : PrimitiveProgram M V d) (t k : ℕ) : Prop :=
  ∃ w b, (P.step k).symbol = some (.inl (w, b)) ∧ (P.step t).symbol = some (.inl (w, !b))

instance (P : PrimitiveProgram M V d) (t k : ℕ) : Decidable (P.Opp t k) := by
  unfold PrimitiveProgram.Opp
  infer_instance

/-- The G-var ket Z_k of line k (MatMul output, initial vector, 0 on a register line) at the latent row ξ. -/
abbrev ScalarProgram.ketZ {N : ℕ} (Q : ScalarProgram N d) (c : Fin d → ℝ) {K : ℕ} (ξ : Fin K → ℝ) (k : Fin K) :
    ℝ :=
  Q.ketRow c K K ξ (Fin.castAdd K k)

/-- The ket x̃^k = σ_k H_k of the vector line k multiplies, H_k its register ket. -/
abbrev ScalarProgram.ketIn {N : ℕ} (Q : ScalarProgram N d) (c : Fin d → ℝ) {K : ℕ} (ξ : Fin K → ℝ) (k : Fin K) :
    ℝ :=
  Q.scale k * Q.ketRow c K K ξ (Fin.natAdd K k)

/-- Rem 2.6.6's normal equations C a = b of line k over its earlier transposed uses t, t':
    C_tt' = E x̃ᵗ x̃ᵗ', b_t = E Ẑ_t x̃ᵏ. -/
def PrimitiveProgram.NormalEq (P : PrimitiveProgram M V d) (c : Fin d → ℝ) {K : ℕ}
    (Zh : (Fin K → ℝ) → Fin K → ℝ) (k : Fin K) (a : Fin K → ℝ) : Prop :=
  ∀ t : Fin k, P.Opp t k → ∑ t' : Fin k, (if P.Opp t' k then a (t'.castLE k.isLt.le) *
      ∫ ξ, P.encoded.ketIn c ξ (t.castLE k.isLt.le) * P.encoded.ketIn c ξ (t'.castLE k.isLt.le) ∂stdPi K
      else 0) = ∫ ξ, Zh ξ (t.castLE k.isLt.le) * P.encoded.ketIn c ξ k ∂stdPi K

lemma cls_encoded (P : PrimitiveProgram M V d) (i j : ℕ) :
    cls P.encoded.mat P.encoded.tr i = cls P.encoded.mat P.encoded.tr j ↔
      (P.step i).symbol = (P.step j).symbol := by
  rcases hi : P.step i with _ | ⟨w, t, s⟩ | v <;> rcases hj : P.step j with _ | ⟨w', t', s'⟩ | v' <;>
    simp [cls, PrimitiveProgram.encoded, hi, hj, PrimitiveStep.symbol, Fin.ext_iff] <;>
    (try have := w.isLt) <;> (try have := w'.isLt) <;> (try cases t) <;> (try cases t') <;> (try simp) <;> omega

lemma opp_encoded (P : PrimitiveProgram M V d) (t k : ℕ) :
    cls P.encoded.mat P.encoded.tr t = oppClass P.encoded.mat P.encoded.tr k ↔ P.Opp t k := by
  rcases ht : P.step t with _ | ⟨w, b, s⟩ | v <;> rcases hk : P.step k with _ | ⟨w', b', s'⟩ | v' <;>
    simp [cls, oppClass, fClass, bClass, PrimitiveProgram.Opp, PrimitiveProgram.encoded, ht, hk,
      PrimitiveStep.symbol] <;>
    (try have := w.isLt) <;> (try have := w'.isLt) <;> (try cases b) <;> (try cases b') <;>
    (try simp) <;> (try simp [Fin.ext_iff]) <;> omega

lemma vlim_one {j k : ℕ} (Φ : (Fin j → ℝ) → Fin k → ℝ) : ∀ r, Outer.vlim Φ r (fun _ => 1) = 1
  | 0 => rfl
  | r + 1 => by simp [Outer.vlim, vlim_one Φ r]

lemma vlim_of_order_zero {j k r : ℕ} (Φ : (Fin j → ℝ) → Fin k → ℝ) (hr : r = 0) (q : (Fin r → Fin k → ℝ) → ℝ) :
    Outer.vlim Φ r q = q (fun i => absurd i.isLt (by omega)) := by
  subst hr
  exact congrArg q (funext fun i => i.elim0)

section Bridge

variable {N : ℕ} (Q : ScalarProgram N d) (c : Fin d → ℝ) (K : ℕ)

lemma ketZ_eq_zRow (ξ : Fin K → ℝ) (j : Fin K) :
    Q.ketZ c ξ j = Outer.zRow Q.mat Q.tr Q.scale K K (Outer.frz Q.mat Q.tr Q.scale Q.order (Q.kernel c) K) ξ j := by
  simp only [ScalarProgram.ketZ, ScalarProgram.ketRow, Outer.ket, Outer.rowF, Fin.append_left]

lemma ketIn_eq_xStar (ξ : Fin K → ℝ) (j : Fin K) :
    Q.ketIn c ξ j = GenX.xStar Q.mat Q.tr Q.scale Outer.psi0
      (φ := Outer.phiH (Outer.frz Q.mat Q.tr Q.scale Q.order (Q.kernel c) K)) K j ξ := by
  simp only [ScalarProgram.ketIn, ScalarProgram.ketRow, Outer.ket, Outer.rowF, Fin.append_right, GenX.xStar,
    GenX.inpM, dite_eq_left j.isLt.le, Outer.phiH]
  rfl

/-- Order-0 kernels differentiable in the row give differentiable frozen registers. -/
lemma frz_differentiable (h : ∀ a, Q.order a = 0 ∧ ∀ w, Differentiable ℝ (fun x => Q.kernel c a x w)) :
    ∀ b, Differentiable ℝ (Outer.frz Q.mat Q.tr Q.scale Q.order (Q.kernel c) K b) := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
  have hrow : Differentiable ℝ (Outer.rowF (Outer.frz Q.mat Q.tr Q.scale Q.order (Q.kernel c) K) b) := by
    refine differentiable_pi.2 fun i => Fin.addCases (fun j => ?_) (fun j => ?_) i
    · simp only [Outer.rowF, Fin.append_left]
      exact differentiable_apply j
    · simp only [Outer.rowF, Fin.append_right]
      exact (ih j j.isLt).comp (differentiable_pi.2 fun e => differentiable_apply _)
  have e : Outer.frz Q.mat Q.tr Q.scale Q.order (Q.kernel c) K b = fun u =>
      Q.kernel c b (Outer.rowF (Outer.frz Q.mat Q.tr Q.scale Q.order (Q.kernel c) K) b u)
        (fun i => absurd i.isLt (by have := (h b).1; omega)) := funext fun u => by
    rw [Outer.frz_eq, vlim_of_order_zero _ (h b).1]
  rw [e]
  exact ((h b).2 _).comp hrow

end Bridge

end TensorEngine.Programs.OuterAS

namespace TensorEngine.Programs.OuterNG

open OuterAS

variable {M V d : ℕ}

/-- **TP4b Def 2.6.5 holds for Lean's ket** at every scalar tuple: Hat, Dot, Init, OuterNonlin. -/
theorem nexort_ket_identification (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (K : ℕ) :
    (∃ Zh : (Fin K → ℝ) →L[ℝ] (Fin K → ℝ),
      HasGaussianLaw Zh (stdPi K) ∧ (∀ k, ∫ ξ, Zh ξ k ∂stdPi K = 0) ∧
      (∀ i j : Fin K, ∫ ξ, Zh ξ i * Zh ξ j ∂stdPi K = if (P.step i).symbol = (P.step j).symbol then
        ∫ ξ, P.encoded.ketIn c ξ i * P.encoded.ketIn c ξ j ∂stdPi K else 0) ∧
      (∀ k : Fin K, IndepFun (fun ξ (j : Fin K) => if (P.step j).symbol = (P.step k).symbol then Zh ξ j else 0)
        (fun ξ (j : Fin K) => if (P.step j).symbol = (P.step k).symbol then 0 else Zh ξ j) (stdPi K)) ∧
      ∀ k : Fin K, (∃ a, P.NormalEq c Zh k a) ∧
        (∀ a, P.NormalEq c Zh k a → ∀ ξ, P.encoded.ketZ c ξ k = Zh ξ k + ∑ t : Fin k,
          if P.Opp t k then a (t.castLE k.isLt.le) * P.encoded.ketIn c ξ (t.castLE k.isLt.le) else 0) ∧
        (∀ Φ : (Fin k → ℝ) → ℝ, Differentiable ℝ Φ → (∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz Φ L p) →
          (∀ ξ, P.encoded.ketIn c ξ k = Φ (fun j => Zh ξ (j.castLE k.isLt.le))) →
          ∀ ξ, P.encoded.ketZ c ξ k = Zh ξ k + ∑ t : Fin k, if P.Opp t k then
            (∫ η, fderiv ℝ Φ (fun j => Zh η (j.castLE k.isLt.le)) (Pi.single t 1) ∂stdPi K) *
              P.encoded.ketIn c ξ (t.castLE k.isLt.le) else 0) ∧
        ((∀ a, P.order a = 0 ∧ ∀ w, Differentiable ℝ (fun x => P.lineKernel c a x w)) →
          ∃ Φ : (Fin k → ℝ) → ℝ, Differentiable ℝ Φ ∧ (∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz Φ L p) ∧
            ∀ ξ, P.encoded.ketIn c ξ k = Φ (fun j => Zh ξ (j.castLE k.isLt.le))) ∧
        ∀ v, P.step k = .input v → (∀ ξ, P.encoded.ketIn c ξ k = 1) ∧ (∀ ξ, P.encoded.ketZ c ξ k = Zh ξ k) ∧
          (stdPi K).map (fun ξ => Zh ξ k) = gaussianReal 0 1) ∧
    ∀ (k : Fin K) (ξ : Fin K → ℝ),
      (∀ j : Fin k, P.encoded.ketRow c K k (fun i => ξ (i.castLE k.isLt.le)) (Fin.castAdd k j)
          = P.encoded.ketRow c K K ξ (Fin.castAdd K (j.castLE k.isLt.le)) ∧
        P.encoded.ketRow c K k (fun i => ξ (i.castLE k.isLt.le)) (Fin.natAdd k j)
          = P.encoded.ketRow c K K ξ (Fin.natAdd K (j.castLE k.isLt.le))) ∧
      P.encoded.ketRow c K K ξ (Fin.natAdd K k) = Outer.vlim (P.encoded.ketRow c K k) (P.order k)
        (P.lineKernel c k (P.encoded.ketRow c K k (fun i => ξ (i.castLE k.isLt.le)))) := by
  set Fz := Outer.frz P.encoded.mat P.encoded.tr P.encoded.scale P.encoded.order (P.encoded.kernel c) K
  have hφ : GenX.JointPL (Outer.phiH Fz) := Outer.jointPL_phiH (Outer.frz_pl _ _ (kernPL_at P.encoded c) K)
  obtain ⟨hcov, hind, hk⟩ := GenX.zdot_identification P.encoded.mat P.encoded.tr P.encoded.scale Outer.psi0 hφ K
  set Zh := GenX.zHatL P.encoded.mat P.encoded.tr P.encoded.scale (Outer.phiH Fz) Outer.psi0 K K
  have hZh : ∀ ξ (j : Fin K),
      Zh ξ j = GenX.zHat P.encoded.mat P.encoded.tr P.encoded.scale (Outer.phiH Fz) Outer.psi0 K j ξ :=
    fun ξ j => congrFun (GenX.zHatL_apply _ _ _ Outer.psi0 K K ξ) j
  have hZ := ketZ_eq_zRow P.encoded c K
  have hX := ketIn_eq_xStar P.encoded c K
  have hgauss : HasGaussianLaw Zh (stdPi K) := (IsGaussian.hasGaussianLaw_id (μ := stdG (Fin K))).map_fun Zh
  have hmean : ∀ k, ∫ ξ, Zh ξ k ∂stdPi K = 0 := fun k => by
    simp only [hZh, GenX.zHat]
    rw [integral_finsetSum _ fun s _ =>
      Integrable.const_mul (μ := stdPi K) ((memLp_coord (A := Fin K) s).integrable one_le_two) _]
    refine Finset.sum_eq_zero fun s _ => ?_
    rw [integral_const_mul, show ∫ ξ : Fin K → ℝ, ξ s ∂stdPi K = 0 from
      (integral_stdPi_coord s (f := id) measurable_id).trans integral_id_gaussianReal, mul_zero]
  have hcov' : ∀ i j : Fin K, ∫ ξ, Zh ξ i * Zh ξ j ∂stdPi K = if (P.step i).symbol = (P.step j).symbol then
      ∫ ξ, P.encoded.ketIn c ξ i * P.encoded.ketIn c ξ j ∂stdPi K else 0 := fun i j => by
    simp only [hZh]
    rw [hcov i j i.isLt j.isLt]
    refine if_congr (cls_encoded P i j) ?_ rfl
    simp only [hX]
    rfl
  refine ⟨⟨Zh, hgauss, hmean, hcov', fun k => ?_, fun k => ?_⟩, fun k ξ => ?_⟩
  · convert hind (cls P.encoded.mat P.encoded.tr k) using 1
    · funext ξ j
      exact if_congr (cls_encoded P j k).symm (hZh ξ j) rfl
    · funext ξ j
      exact if_congr (cls_encoded P j k).symm rfl (hZh ξ j)
  · obtain ⟨hspan, -, huniq, hderiv, -⟩ := hk k k.isLt
    have hsum : ∀ (f : Fin k → ℝ) (g : Fin k → ℝ) (ξ : Fin K → ℝ), (∀ t : Fin k, P.Opp t k →
        f t * GenX.xStar P.encoded.mat P.encoded.tr P.encoded.scale Outer.psi0 (φ := Outer.phiH Fz) K t ξ
          = g t * P.encoded.ketIn c ξ (t.castLE k.isLt.le)) →
        (∑ t : Fin k, if cls P.encoded.mat P.encoded.tr t = oppClass P.encoded.mat P.encoded.tr k then
          f t * GenX.xStar P.encoded.mat P.encoded.tr P.encoded.scale Outer.psi0 (φ := Outer.phiH Fz) K t ξ
          else 0) = ∑ t : Fin k, if P.Opp t k then g t * P.encoded.ketIn c ξ (t.castLE k.isLt.le) else 0 :=
      fun f g ξ h => Finset.sum_congr rfl fun t _ => by
        by_cases ht : P.Opp t k
        · rw [ite_eq_left ((opp_encoded P t k).2 ht), ite_eq_left ht, h t ht]
        · rw [ite_eq_right (mt (opp_encoded P t k).1 ht), ite_eq_right ht]
    refine ⟨?_, fun a ha ξ => ?_, fun Φ hd hpl hΦ ξ => ?_, fun h0 => ?_, fun v hv => ?_⟩
    · obtain ⟨b, hb⟩ := GenX.zdot_span P.encoded.mat P.encoded.tr P.encoded.scale Outer.psi0 hφ k.isLt
      refine ⟨fun j => b j, fun t ht => ?_⟩
      have h := GenX.zdot_adjoint P.encoded.mat P.encoded.tr P.encoded.scale Outer.psi0 hφ k.isLt t.isLt
        ((opp_encoded P t k).2 ht)
      rw [hb, map_sum] at h
      refine (Finset.sum_congr rfl fun t' _ => ?_).trans (h.trans ?_)
      · rw [map_smul, smul_eq_mul]
        by_cases h' : P.Opp t' k
        · rw [ite_eq_left h', ite_eq_left ((opp_encoded P t' k).2 h')]
          simp only [hX]
          rfl
        · rw [ite_eq_right h', ite_eq_right (mt (opp_encoded P t' k).1 h'), zero_mul]
      · simp only [hZh, hX]
        rfl
    · have h := huniq (fun t => if h : t < K then a ⟨t, h⟩ else 0) (fun t ht htc => ?_) ξ
      · refine (hZ ξ k).trans (h.trans ?_)
        rw [hZh]
        congr 1
        exact hsum _ _ ξ fun t _ => by rw [dite_eq_left (t.isLt.trans k.isLt), hX]; rfl
      · refine (Finset.sum_congr rfl fun t' _ => ?_).trans ((ha ⟨t, ht⟩ ((opp_encoded P t k).1 htc)).trans ?_)
        · by_cases h' : P.Opp t' k
          · rw [ite_eq_left ((opp_encoded P t' k).2 h'), ite_eq_left h', dite_eq_left (t'.isLt.trans k.isLt)]
            simp only [hX]
            rfl
          · rw [ite_eq_right (mt (opp_encoded P t' k).1 h'), ite_eq_right h']
        · simp only [hZh, hX]
          rfl
    · have h := hderiv Φ hd hpl
        (fun η => (hX η k).symm.trans ((hΦ η).trans (congrArg Φ (funext fun j => hZh η _)))) ξ
      refine (hZ ξ k).trans (h.trans ?_)
      rw [hZh]
      congr 1
      exact hsum _ _ ξ fun t _ => by simp only [hZh, hX]; rfl
    · obtain ⟨Φ, hΦd, hΦpl, hΦ⟩ := GenX.unwinding_exists P.encoded.mat P.encoded.tr P.encoded.scale Outer.psi0 hφ
        (fun a _ => frz_differentiable P.encoded c K h0 a) k.isLt
      exact ⟨Φ, hΦd, hΦpl, fun ξ => (hX ξ k).trans
        ((hΦ ξ).trans (congrArg Φ (funext fun j => (hZh ξ (j.castLE k.isLt.le)).symm)))⟩
    · have hone : ∀ ξ, P.encoded.ketIn c ξ k = 1 := fun ξ => by
        have hs : P.encoded.scale k = 1 := by simp [PrimitiveProgram.encoded, hv]
        have hker : P.encoded.kernel c k = fun _ _ => 1 := by
          simp [PrimitiveProgram.encoded, PrimitiveProgram.lineKernel, hv]
        simp only [ScalarProgram.ketIn, ScalarProgram.ketRow, Outer.ket, Outer.rowF, Fin.append_right, hs, one_mul]
        rw [Outer.frz_eq, hker]
        exact vlim_one _ _
      have hz : ∀ ξ, P.encoded.ketZ c ξ k = Zh ξ k := fun ξ => by
        obtain ⟨b, hb⟩ := hspan
        refine (hZ ξ k).trans ((hb ξ).trans ?_)
        rw [hZh, Finset.sum_eq_zero fun t _ => ite_eq_right fun h => ?_, add_zero]
        obtain ⟨w, b, hw, -⟩ := (opp_encoded P t k).1 h
        simp [hv, PrimitiveStep.symbol] at hw
      have hG : HasGaussianLaw (fun ξ => Zh ξ k) (stdPi K) := hgauss.map_fun (ContinuousLinearMap.proj k)
      refine ⟨hone, hz, ?_⟩
      rw [hG.map_eq_gaussianReal, hmean k, variance_of_integral_eq_zero hG.aemeasurable (hmean k)]
      simp_rw [pow_two]
      rw [hcov' k k, ite_eq_left rfl]
      simp [hone]
  · have hst : ∀ j : Fin k, Outer.zRow P.encoded.mat P.encoded.tr P.encoded.scale K k Fz
        (fun i => ξ (i.castLE k.isLt.le)) j
        = Outer.zRow P.encoded.mat P.encoded.tr P.encoded.scale K K Fz ξ (j.castLE k.isLt.le) := fun j =>
      (GenX.zG_stage _ _ _ _ Outer.psi0 k.isLt.le ξ j).symm
    refine ⟨fun j => ⟨?_, ?_⟩, ?_⟩
    · simp only [ScalarProgram.ketRow, Outer.ket, Outer.rowF, Fin.append_left]
      exact hst j
    · simp only [ScalarProgram.ketRow, Outer.ket, Outer.rowF, Fin.append_right]
      congr 1
      funext i
      exact hst _
    · have e : (fun i : Fin k => Outer.zRow P.encoded.mat P.encoded.tr P.encoded.scale K K Fz ξ
          (i.castLE k.isLt.le)) = Outer.zRow P.encoded.mat P.encoded.tr P.encoded.scale K k Fz
          (fun i => ξ (i.castLE k.isLt.le)) := funext fun i => (hst i).symm
      simp only [ScalarProgram.ketRow, Outer.ket, Outer.rowF, Fin.append_right]
      rw [Outer.frz_eq, e]
      rfl

end TensorEngine.Programs.OuterNG
