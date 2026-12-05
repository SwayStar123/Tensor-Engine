/- TP4b Def 2.6.5 [TP4b:1097-1130] for Lean's NE⊗OR⊤ ket (`ScalarProgram.ketRow`, `ketZ`, `ketIn`). Z is the GenX
   limit of the frozen program (`Outer.zRow`), so `GenX.zdot_identification` with φ = `Outer.phiH` of the frozen
   registers and ψ = `Outer.psi0` gives Hat, Dot (Rem 2.6.6, eqn:dotket) and Init; OuterNonlin is `Outer.frz_eq`. -/
import TensorEngine.Proofs.Programs.General.X.MZdotId
import TensorEngine.Proofs.Programs.OuterAS.Primitive

open MeasureTheory ProbabilityTheory
open scoped Classical

noncomputable section

namespace TensorEngine.Programs.OuterAS

variable {M V d : ℕ}

/-- The symbol a line multiplies by (TP4b's 1(W = U), Wᵀ distinct from W): matrix and orientation, an initial
    vector's label, none on a register line. -/
def PrimitiveStep.symbol : PrimitiveStep M V → Option ((Fin M × Bool) ⊕ Fin V)
  | .register => none
  | .matMul w t _ => some (.inl (w, t))
  | .input v => some (.inr v)

variable (P : PrimitiveProgram M V d) (c : Fin d → ℝ) {K : ℕ}

/-- Line t multiplies by the transpose of line k's matrix (eqn:dotket's Wᵀy for k's Wx). -/
def PrimitiveProgram.Opp (t k : ℕ) : Prop :=
  ∃ w b, (P.step k).symbol = some (.inl (w, b)) ∧ (P.step t).symbol = some (.inl (w, !b))

/-- eqn:hatketcovar: ẑ = zHat ξ is centred Gaussian, E ẑ_i ẑ_j = [same symbol] E x̃ⁱ x̃ʲ, independent across symbols. -/
def PrimitiveProgram.HatKet (zHat : (Fin K → ℝ) →L[ℝ] (Fin K → ℝ)) : Prop :=
  HasGaussianLaw zHat (stdPi K) ∧ (∀ k, ∫ ξ, zHat ξ k ∂stdPi K = 0) ∧
    (∀ i j : Fin K, ∫ ξ, zHat ξ i * zHat ξ j ∂stdPi K = if (P.step i).symbol = (P.step j).symbol then
      ∫ ξ, P.encoded.ketIn c ξ i * P.encoded.ketIn c ξ j ∂stdPi K else 0) ∧
    ∀ k : Fin K, IndepFun (fun ξ (j : Fin K) => if (P.step j).symbol = (P.step k).symbol then zHat ξ j else 0)
      (fun ξ (j : Fin K) => if (P.step j).symbol = (P.step k).symbol then 0 else zHat ξ j) (stdPi K)

/-- Rem 2.6.6's normal equations C a = b over the earlier transposed uses of line k: C_tt' = E x̃ᵗ x̃ᵗ',
    b_t = E ẑ_t x̃ᵏ. -/
def PrimitiveProgram.NormalEq (zHat : (Fin K → ℝ) → Fin K → ℝ) (k : Fin K) (a : Fin k → ℝ) : Prop :=
  ∀ t : Fin k, P.Opp t k → ∑ t' : Fin k, (if P.Opp t' k then a t' *
      ∫ ξ, P.encoded.ketIn c ξ (t.castLE k.isLt.le) * P.encoded.ketIn c ξ (t'.castLE k.isLt.le) ∂stdPi K
      else 0) = ∫ ξ, zHat ξ (t.castLE k.isLt.le) * P.encoded.ketIn c ξ k ∂stdPi K

/-- Z_k = ẑ_k + Σ_t a_t x̃ᵗ over the earlier transposed uses t of line k, at every latent row. -/
def PrimitiveProgram.DotSum (zHat : (Fin K → ℝ) → Fin K → ℝ) (k : Fin K) (a : Fin k → ℝ) : Prop :=
  ∀ ξ, P.encoded.ketZ c ξ k = zHat ξ k + ∑ t : Fin k,
    if P.Opp t k then a t * P.encoded.ketIn c ξ (t.castLE k.isLt.le) else 0

/-- Rem 2.6.6: the normal equations of line k are solvable and every solution gives Ż_k. -/
def PrimitiveProgram.DotKet (zHat : (Fin K → ℝ) → Fin K → ℝ) (k : Fin K) : Prop :=
  (∃ a, P.NormalEq c zHat k a) ∧ ∀ a, P.NormalEq c zHat k a → P.DotSum c zHat k a

/-- A differentiable pseudo-Lipschitz unwinding x̃ᵏ = Φ(ẑ_<k) of line k's input through the earlier hats. -/
def PrimitiveProgram.Unwinding (zHat : (Fin K → ℝ) → Fin K → ℝ) (k : Fin K) (Φ : (Fin k → ℝ) → ℝ) : Prop :=
  Differentiable ℝ Φ ∧ (∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz Φ L p) ∧
    ∀ ξ, P.encoded.ketIn c ξ k = Φ (fun j => zHat ξ (j.castLE k.isLt.le))

/-- eqn:dotket: every unwinding gives Ż_k = Σ_t E[∂_tΦ] x̃ᵗ. -/
def PrimitiveProgram.DotDeriv (zHat : (Fin K → ℝ) → Fin K → ℝ) (k : Fin K) : Prop :=
  ∀ Φ, P.Unwinding c zHat k Φ → P.DotSum c zHat k fun t =>
    ∫ η, fderiv ℝ Φ (fun j => zHat η (j.castLE k.isLt.le)) (Pi.single t 1) ∂stdPi K

/-- Init: an input line multiplies 1, and its G-var ket is its hat, of law N(0, 1). -/
def PrimitiveProgram.InitKet (zHat : (Fin K → ℝ) → Fin K → ℝ) (k : Fin K) : Prop :=
  ∀ v, P.step k = .input v → (∀ ξ, P.encoded.ketIn c ξ k = 1) ∧ (∀ ξ, P.encoded.ketZ c ξ k = zHat ξ k) ∧
    (stdPi K).map (fun ξ => zHat ξ k) = gaussianReal 0 1

variable {N : ℕ} (Q : ScalarProgram N d) (K)

/-- The stage-k ket at the first k latent coordinates is the first k lines of the stage-K ket. -/
def ScalarProgram.StageConsistent : Prop :=
  ∀ (k : Fin K) (ξ : Fin K → ℝ) (j : Fin k),
    Q.ketRow c K k (fun i => ξ (i.castLE k.isLt.le)) (Fin.castAdd k j)
        = Q.ketRow c K K ξ (Fin.castAdd K (j.castLE k.isLt.le)) ∧
      Q.ketRow c K k (fun i => ξ (i.castLE k.isLt.le)) (Fin.natAdd k j)
        = Q.ketRow c K K ξ (Fin.natAdd K (j.castLE k.isLt.le))

/-- OuterNonlin: H_k is ψ_k at the earlier kets integrated against iid copies of the stage-k ket. -/
def ScalarProgram.OuterNonlinKet : Prop :=
  ∀ (k : Fin K) (ξ : Fin K → ℝ), Q.ketRow c K K ξ (Fin.natAdd K k)
    = Outer.vlim (Q.ketRow c K k) (Q.order k) (Q.kernel c k (Q.ketRow c K k (fun i => ξ (i.castLE k.isLt.le))))

variable {K}

lemma cls_encoded (i j : ℕ) :
    cls P.encoded.mat P.encoded.tr i = cls P.encoded.mat P.encoded.tr j ↔
      (P.step i).symbol = (P.step j).symbol := by
  rcases hi : P.step i with _ | ⟨w, t, s⟩ | v <;> rcases hj : P.step j with _ | ⟨w', t', s'⟩ | v' <;>
    simp [cls, PrimitiveProgram.encoded, hi, hj, PrimitiveStep.symbol, Fin.ext_iff] <;>
    (try have := w.isLt) <;> (try have := w'.isLt) <;> (try cases t) <;> (try cases t') <;> (try simp) <;> omega

lemma opp_encoded (t k : ℕ) :
    cls P.encoded.mat P.encoded.tr t = oppClass P.encoded.mat P.encoded.tr k ↔ P.Opp t k := by
  rcases ht : P.step t with _ | ⟨w, b, s⟩ | v <;> rcases hk : P.step k with _ | ⟨w', b', s'⟩ | v' <;>
    simp [cls, oppClass, fClass, bClass, PrimitiveProgram.Opp, PrimitiveProgram.encoded, ht, hk,
      PrimitiveStep.symbol] <;>
    (try have := w.isLt) <;> (try have := w'.isLt) <;> (try cases b) <;> (try cases b') <;>
    (try simp) <;> (try simp [Fin.ext_iff]) <;> omega

/-- GenX's sums over the class opposite to line k are the sums over its earlier transposed uses. -/
lemma sum_opp (k : ℕ) {f g : Fin k → ℝ} (h : ∀ t : Fin k, P.Opp t k → f t = g t) :
    (∑ t : Fin k, if cls P.encoded.mat P.encoded.tr t = oppClass P.encoded.mat P.encoded.tr k then f t else 0)
      = ∑ t : Fin k, if P.Opp t k then g t else 0 :=
  Finset.sum_congr rfl fun t _ => by
    by_cases ht : P.Opp t k
    · rw [ite_eq_left ((opp_encoded P t k).2 ht), ite_eq_left ht, h t ht]
    · rw [ite_eq_right (mt (opp_encoded P t k).1 ht), ite_eq_right ht]

lemma ketZ_eq_zRow (ξ : Fin K → ℝ) (j : Fin K) :
    Q.ketZ c ξ j = Outer.zRow Q.mat Q.tr Q.scale K K (Outer.frz Q.mat Q.tr Q.scale Q.order (Q.kernel c) K) ξ j := by
  simp only [ScalarProgram.ketZ, ScalarProgram.ketRow, Outer.ket, Outer.rowF, Fin.append_left]

lemma ketIn_eq_xStar (ξ : Fin K → ℝ) (j : Fin K) :
    Q.ketIn c ξ j = GenX.xStar Q.mat Q.tr Q.scale Outer.psi0
      (φ := Outer.phiH (Outer.frz Q.mat Q.tr Q.scale Q.order (Q.kernel c) K)) K j ξ := by
  simp only [ScalarProgram.ketIn, ScalarProgram.ketRow, Outer.ket, Outer.rowF, Fin.append_right, GenX.xStar,
    GenX.inpM, dite_eq_left j.isLt.le, Outer.phiH]
  rfl

/-- Order-0 kernels differentiable in the row give differentiable frozen registers up to line k. -/
lemma frz_differentiable (K : ℕ) {k : ℕ}
    (h : ∀ a ≤ k, Q.order a = 0 ∧ ∀ w, Differentiable ℝ (fun x => Q.kernel c a x w)) :
    ∀ b ≤ k, Differentiable ℝ (Outer.frz Q.mat Q.tr Q.scale Q.order (Q.kernel c) K b) := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
  intro hb
  have hrow : Differentiable ℝ (Outer.rowF (Outer.frz Q.mat Q.tr Q.scale Q.order (Q.kernel c) K) b) := by
    refine differentiable_pi.2 fun i => Fin.addCases (fun j => ?_) (fun j => ?_) i
    · simp only [Outer.rowF, Fin.append_left]
      exact differentiable_apply j
    · simp only [Outer.rowF, Fin.append_right]
      exact (ih j j.isLt (by omega)).comp (differentiable_pi.2 fun e => differentiable_apply _)
  have e : Outer.frz Q.mat Q.tr Q.scale Q.order (Q.kernel c) K b = fun u =>
      Q.kernel c b (Outer.rowF (Outer.frz Q.mat Q.tr Q.scale Q.order (Q.kernel c) K) b u)
        (fun i => absurd i.isLt (by have := (h b hb).1; omega)) := funext fun u => by
    rw [Outer.frz_eq, Outer.vlim_of_order_zero _ (h b hb).1]
  rw [e]
  exact ((h b hb).2 _).comp hrow

end TensorEngine.Programs.OuterAS

namespace TensorEngine.Programs.OuterNG

open OuterAS

variable {M V d : ℕ}

/-- **Lean's ket satisfies TP4b Def 2.6.5's clauses** at every scalar tuple: Hat, Dot, Init, OuterNonlin. -/
theorem nexort_ket_clauses (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (K : ℕ) :
    (∃ zHat : (Fin K → ℝ) →L[ℝ] (Fin K → ℝ), P.HatKet c zHat ∧ ∀ k : Fin K,
      P.DotKet c zHat k ∧ P.DotDeriv c zHat k ∧
      ((∀ a ≤ (k : ℕ), P.order a = 0 ∧ ∀ w, Differentiable ℝ (fun x => P.lineKernel c a x w)) →
        ∃ Φ, P.Unwinding c zHat k Φ) ∧ P.InitKet c zHat k) ∧
    P.encoded.StageConsistent c K ∧ P.encoded.OuterNonlinKet c K := by
  set Fz := Outer.frz P.encoded.mat P.encoded.tr P.encoded.scale P.encoded.order (P.encoded.kernel c) K
  have hFz : ∀ a, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (Fz a) L p :=
    Outer.frz_pl _ _ (kernPL_at P.encoded c) K
  have hφ : GenX.JointPL (Outer.phiH Fz) := Outer.jointPL_phiH hFz
  obtain ⟨hcov, hind, hk⟩ := GenX.zdot_identification P.encoded.mat P.encoded.tr P.encoded.scale Outer.psi0 hφ K
  set zHat := GenX.zHatL P.encoded.mat P.encoded.tr P.encoded.scale (Outer.phiH Fz) Outer.psi0 K K
  have hZh : ∀ ξ (j : Fin K),
      zHat ξ j = GenX.zHat P.encoded.mat P.encoded.tr P.encoded.scale (Outer.phiH Fz) Outer.psi0 K j ξ :=
    fun ξ j => congrFun (GenX.zHatL_apply _ _ _ Outer.psi0 K K ξ) j
  have hZ := ketZ_eq_zRow c P.encoded (K := K)
  have hX := ketIn_eq_xStar c P.encoded (K := K)
  have hst : ∀ (k : Fin K) (ξ : Fin K → ℝ) (j : Fin k),
      Outer.zRow P.encoded.mat P.encoded.tr P.encoded.scale K k Fz (fun i => ξ (i.castLE k.isLt.le)) j
        = Outer.zRow P.encoded.mat P.encoded.tr P.encoded.scale K K Fz ξ (j.castLE k.isLt.le) := fun k ξ j =>
    (GenX.zG_stage _ _ _ _ Outer.psi0 k.isLt.le ξ j).symm
  have hmean : ∀ k, ∫ ξ, zHat ξ k ∂stdPi K = 0 := fun k => by
    simp only [hZh, GenX.zHat]
    rw [integral_finsetSum _ fun s _ =>
      Integrable.const_mul (μ := stdPi K) ((memLp_coord (A := Fin K) s).integrable one_le_two) _]
    refine Finset.sum_eq_zero fun s _ => ?_
    rw [integral_const_mul, show ∫ ξ : Fin K → ℝ, ξ s ∂stdPi K = 0 from
      (integral_stdPi_coord s (f := id) measurable_id).trans integral_id_gaussianReal, mul_zero]
  have hgauss : HasGaussianLaw zHat (stdPi K) := (IsGaussian.hasGaussianLaw_id (μ := stdG (Fin K))).map_fun zHat
  have hcov' : ∀ i j : Fin K, ∫ ξ, zHat ξ i * zHat ξ j ∂stdPi K = if (P.step i).symbol = (P.step j).symbol then
      ∫ ξ, P.encoded.ketIn c ξ i * P.encoded.ketIn c ξ j ∂stdPi K else 0 := fun i j => by
    simp only [hZh]
    rw [hcov i j i.isLt j.isLt]
    refine if_congr (cls_encoded P i j) ?_ rfl
    simp only [hX]
    rfl
  refine ⟨⟨zHat, ⟨hgauss, hmean, hcov', fun k => ?_⟩, fun k => ?_⟩, fun k ξ j => ⟨?_, ?_⟩, fun k ξ => ?_⟩
  · convert hind (cls P.encoded.mat P.encoded.tr k) using 1
    · funext ξ j
      exact if_congr (cls_encoded P j k).symm (hZh ξ j) rfl
    · funext ξ j
      exact if_congr (cls_encoded P j k).symm rfl (hZh ξ j)
  · obtain ⟨hspan, -, huniq, hderiv, -⟩ := hk k k.isLt
    refine ⟨⟨?_, fun a ha ξ => ?_⟩, fun Φ ⟨hd, hpl, hΦ⟩ ξ => ?_, fun h0 => ?_, fun v hv => ?_⟩
    · obtain ⟨b, hb⟩ := GenX.zdot_span P.encoded.mat P.encoded.tr P.encoded.scale Outer.psi0 hφ k.isLt
      refine ⟨fun j => b j, fun t ht => ?_⟩
      have h := GenX.zdot_adjoint P.encoded.mat P.encoded.tr P.encoded.scale Outer.psi0 hφ k.isLt t.isLt
        ((opp_encoded P t k).2 ht)
      rw [hb, map_sum] at h
      simp only [map_smul, smul_eq_mul, ite_mul, zero_mul] at h
      refine (sum_opp P k fun t' _ => ?_).symm.trans (h.trans ?_)
      · simp only [hX]
        rfl
      · simp only [hZh, hX]
        rfl
    · have h := huniq (fun t => if h : t < k then a ⟨t, h⟩ else 0) (fun t ht htc => ?_) ξ
      · refine (hZ ξ k).trans (h.trans ?_)
        rw [hZh]
        congr 1
        exact sum_opp P k fun t _ => by rw [dite_eq_left t.isLt, hX]; rfl
      · refine (sum_opp P k fun t' _ => ?_).trans ((ha ⟨t, ht⟩ ((opp_encoded P t k).1 htc)).trans ?_)
        · rw [dite_eq_left t'.isLt]
          simp only [hX]
          rfl
        · simp only [hZh, hX]
          rfl
    · have h := hderiv Φ hd hpl
        (fun η => (hX η k).symm.trans ((hΦ η).trans (congrArg Φ (funext fun j => hZh η _)))) ξ
      refine (hZ ξ k).trans (h.trans ?_)
      rw [hZh]
      congr 1
      exact sum_opp P k fun t _ => by simp only [hZh, hX]; rfl
    · -- Unwind the program truncated after line k: up to line k it is P.
      have hagree : ∀ a < (k : ℕ), Fz a = Outer.trunc Fz (k + 1) a := fun a ha => (Outer.trunc_eq (by omega)).symm
      have hφ' : GenX.JointPL (Outer.phiH (Outer.trunc Fz (k + 1))) :=
        Outer.jointPL_phiH (Outer.pl_trunc fun a _ => hFz a)
      have hd : ∀ a (v : Fin a → ℝ), Differentiable ℝ (Outer.phiH (Outer.trunc Fz (k + 1)) a v) := fun a v => by
        by_cases ha : a < k + 1
        · rw [show Outer.phiH (Outer.trunc Fz (k + 1)) a v = Fz a from Outer.trunc_eq ha]
          exact frz_differentiable c P.encoded K h0 a (by omega)
        · show Differentiable ℝ fun u => if a < k + 1 then Fz a u else 0
          simp only [ha, ite_false]
          exact differentiable_const 0
      obtain ⟨Φ, hΦd, hΦpl, hΦ⟩ :=
        GenX.unwinding_exists P.encoded.mat P.encoded.tr P.encoded.scale Outer.psi0 hφ' hd k.isLt
      have hθ := GenX.thetaStarG_congr_at (φ := Outer.phiH Fz) (φ' := Outer.phiH (Outer.trunc Fz (k + 1)))
        (ψ := Outer.psi0) (ψ' := Outer.psi0) P.encoded.mat P.encoded.tr P.encoded.scale K k
        fun a ha u => ⟨congrFun (hagree a ha) u, rfl⟩
      have hchol : ∀ j < (k : ℕ), ∀ s, GenX.cholK P.encoded.mat P.encoded.tr P.encoded.scale
          (Outer.phiH (Outer.trunc Fz (k + 1))) Outer.psi0 K K j s
          = GenX.cholK P.encoded.mat P.encoded.tr P.encoded.scale (Outer.phiH Fz) Outer.psi0 K K j s := by
        intro j hj s
        by_cases hs : s ≤ j
        · rw [GenX.cholK, GenX.cholK, ← GenX.pg_star_chol _ _ _ _ hφ' (hj.trans k.isLt) hs,
            ← GenX.pg_star_chol _ _ _ _ hφ (hj.trans k.isLt) hs,
            ← GenX.pg_restrP k.isLt.le _ 0 hj (hs.trans_lt hj), ← GenX.pg_restrP k.isLt.le _ 0 hj (hs.trans_lt hj),
            GenX.restrP_thetaStarG, GenX.restrP_thetaStarG, hθ]
        · rw [GenX.cholK, GenX.cholK, cholRec_gt _ _ (by omega), cholRec_gt _ _ (by omega)]
      refine ⟨Φ, hΦd, hΦpl, fun ξ => ?_⟩
      have hin : P.encoded.ketIn c ξ k = GenX.xStar P.encoded.mat P.encoded.tr P.encoded.scale Outer.psi0
          (φ := Outer.phiH (Outer.trunc Fz (k + 1))) K k ξ := by
        simp only [ScalarProgram.ketIn, ScalarProgram.ketRow, Outer.ket, Outer.rowF, Fin.append_right,
          GenX.xStar, GenX.inpM, dite_eq_left k.isLt.le, Outer.phiH, Outer.trunc_eq (Nat.lt_succ_self k)]
        congr 2
        funext j
        rw [← hst k ξ j, GenX.zG_stage _ _ _ _ Outer.psi0 k.isLt.le ξ j,
          Outer.zRow_congr K fun a ha => hagree a ha]
        rfl
      rw [hin, hΦ ξ]
      congr 1
      funext j
      rw [hZh]
      simp only [GenX.zHat, hchol j j.isLt]
      rfl
    · have hone : ∀ ξ, P.encoded.ketIn c ξ k = 1 := fun ξ => by
        have hs : P.encoded.scale k = 1 := by simp [PrimitiveProgram.encoded, hv]
        have hker : P.encoded.kernel c k = fun _ _ => 1 := by
          simp [PrimitiveProgram.encoded, PrimitiveProgram.lineKernel, hv]
        simp only [ScalarProgram.ketIn, ScalarProgram.ketRow, Outer.ket, Outer.rowF, Fin.append_right, hs, one_mul]
        rw [Outer.frz_eq, hker]
        exact Outer.vlim_one _ _
      have hz : ∀ ξ, P.encoded.ketZ c ξ k = zHat ξ k := fun ξ => by
        obtain ⟨b, hb⟩ := hspan
        refine (hZ ξ k).trans ((hb ξ).trans ?_)
        rw [hZh, Finset.sum_eq_zero fun t _ => ite_eq_right fun h => ?_, add_zero]
        obtain ⟨w, b, hw, -⟩ := (opp_encoded P t k).1 h
        simp [hv, PrimitiveStep.symbol] at hw
      have hG : HasGaussianLaw (fun ξ => zHat ξ k) (stdPi K) := hgauss.map_fun (ContinuousLinearMap.proj k)
      refine ⟨hone, hz, ?_⟩
      rw [hG.map_eq_gaussianReal, hmean k, variance_of_integral_eq_zero hG.aemeasurable (hmean k)]
      simp_rw [pow_two]
      rw [hcov' k k, ite_eq_left rfl]
      simp [hone]
  · simp only [ScalarProgram.ketRow, Outer.ket, Outer.rowF, Fin.append_left]
    exact hst k ξ j
  · simp only [ScalarProgram.ketRow, Outer.ket, Outer.rowF, Fin.append_right]
    congr 1
    funext i
    exact hst _ _ _
  · have e : (fun i : Fin k => Outer.zRow P.encoded.mat P.encoded.tr P.encoded.scale K K Fz ξ
        (i.castLE k.isLt.le)) = Outer.zRow P.encoded.mat P.encoded.tr P.encoded.scale K k Fz
        (fun i => ξ (i.castLE k.isLt.le)) := funext fun i => (hst k ξ i).symm
    simp only [ScalarProgram.ketRow, Outer.ket, Outer.rowF, Fin.append_right]
    rw [Outer.frz_eq, e]
    rfl

end TensorEngine.Programs.OuterNG
