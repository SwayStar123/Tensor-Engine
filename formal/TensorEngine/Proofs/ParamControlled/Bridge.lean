import TensorEngine.Proofs.ParamControlled.BridgeAdjoint
import TensorEngine.Proofs.Programs.General.RowCvp

open Filter MeasureTheory

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

variable {M : ℕ} (p : Spec M)

open Programs.Measurable in
/-- The last-coordinate calculation uses Gram identification and equality of adjoints in the opposite span. -/
lemma frozen_last_eq_zRow {T : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : Programs.Measurable.TestClass p.mat p.tr p.σ p.frozen 1 T) (hφ : ∀ a, Measurable (p.frozen a))
    (hφT : ∀ a, T a (p.frozen a)) {k : ℕ} (hk : k < p.K)
    (ih : p.frozenRow k =ᵐ[stdPi k] Programs.Measurable.zRow p.mat p.tr p.σ p.frozen 1 k) :
    (fun e => p.frozenRow (k + 1) e (Fin.last k)) =ᵐ[stdPi (k+1)]
      fun e => Programs.Measurable.zRow p.mat p.tr p.σ p.frozen 1 (k + 1) e (Fin.last k) := by
  classical
  let u := k+1
  have hOne : (1 : ℕ → ℝ) = fun _ => 1 := rfl
  let q : Spec M := ⟨p.mat, p.tr, p.σ, phiMF p.frozen, psi0, p.K⟩
  let w := oppClass p.mat p.tr k
  let cl := cls p.mat p.tr
  let θ := q.star u
  let X (a : ℕ) := xL p.mat p.tr p.σ (fun _ => 1) hφ hT u a
  let B := l2B u
  let Γ := gramB B X
  let D := gsVec B cl X w
  have hq (m : ℕ) (ξ : Fin m → ℝ) : p.frozenRow m ξ = q.row m ξ :=
    zG_rel (rel_thetaStarG_gen p.mat p.tr p.σ (φ := p.frozen) psi0 p.K m) ξ
  have hφq (a : ℕ) : Measurable (NonSmooth.stacked (q.φ a)) :=
    (hφ a).comp (measurable_pi_iff.2 fun i => measurable_pi_apply (Fin.natAdd a i))
  have hBase (a : ℕ) : MemLp (fun ξ => inpM q.σ q.φ (q.star k) k a (q.row k ξ)) 2 (stdPi k) := by
    refine MemLp.ae_eq ?_ (memLp_l2Fun (xL p.mat p.tr p.σ (fun _ => 1) hφ hT k a))
    filter_upwards [ih] with ξ hξ
    change Programs.inp p.σ p.frozen k a (zRow p.mat p.tr p.σ p.frozen 1 k ξ) =
      inpM q.σ q.φ (q.star k) k a (q.row k ξ)
    rw [← hξ, hq k ξ]
    exact inp_eq_inpM p.σ p.frozen (q.star k) k a (q.row k ξ)
  have hXsmall (s : ℕ) (hs : s ≤ k) (a : ℕ) (ha : a ≤ s) :
      MemLp (fun ξ => inpM q.σ q.φ (q.star s) s a (q.row s ξ)) 2 (stdPi s) := by
    let F (ξ : Fin s → ℝ) := inpM q.σ q.φ (q.star s) s a (q.row s ξ)
    have hm : Measurable F := NonSmooth.measurable_inp_zGA q.mat q.tr q.σ hφq (q.star s) a
    have h : MemLp F 2 ((stdPi k).map (restrRow hs)) := by
      have hm' : AEStronglyMeasurable F ((stdPi k).map (restrRow hs)) := hm.aestronglyMeasurable
      apply (memLp_map_measure_iff hm' (measurable_restrRow hs).aemeasurable).2
      refine MemLp.ae_eq (Eventually.of_forall fun ξ => ?_) (hBase a)
      change inpM q.σ q.φ (q.star k) k a (q.row k ξ) = F (restrRow hs ξ)
      unfold F
      rw [inpM_stage q.mat q.tr q.σ q.φ q.ψ (ha.trans hs), inpM_stage q.mat q.tr q.σ q.φ q.ψ ha]
      rfl
    rwa [stdPi_map_restr] at h
  have hprior : ∀ᵐ ξ ∂(stdPi u), q.row k (Fin.init ξ) = zRow p.mat p.tr p.σ p.frozen 1 k (Fin.init ξ) := by
    have hp : ∀ᵐ ξ ∂(stdPi u), p.frozenRow k (Fin.init ξ) = zRow p.mat p.tr p.σ p.frozen 1 k (Fin.init ξ) :=
      ae_of_ae_map (p := fun e => p.frozenRow k e = zRow p.mat p.tr p.σ p.frozen 1 k e)
        (Programs.measurable_init k).aemeasurable (by rw [Programs.stdPi_map_init]; exact ih)
    filter_upwards [hp] with ξ hξ
    rwa [← hq k (Fin.init ξ)]
  have hInput (a : ℕ) (ha : a < u) :
      (fun ξ => inpM q.σ q.φ θ u a (q.row u ξ)) =ᵐ[stdPi u] (X a : (Fin u → ℝ) → ℝ) := by
    have ha' : a ≤ k := Nat.lt_succ_iff.mp ha
    filter_upwards [hprior] with ξ hξ
    change inpM p.σ (phiMF p.frozen) θ u a (q.row u ξ) =
      Programs.inp p.σ p.frozen u a (zRow p.mat p.tr p.σ p.frozen 1 u ξ)
    rw [← inp_eq_inpM p.σ p.frozen θ u a]
    rw [Programs.inp_init _ _ ha', Programs.inp_init _ _ ha', init_zRow]
    have hqinit : Fin.init (q.row u ξ) = q.row k (Fin.init ξ) := by
      change Fin.init (zG q.mat q.tr q.σ q.φ (k+1) (q.star (k+1)) ξ) = _
      rw [init_zGM]
      exact congrArg (fun θ => zG q.mat q.tr q.σ q.φ k θ (Fin.init ξ)) (restP_growP _ _)
    rw [hqinit, hξ]
  have hΓ (a b : ℕ) (ha : a < u) (hb : b < u) :
      Γ a b = gramG q.mat q.tr q.σ q.φ u θ a b := by
    change (∫ ξ, (X a : (Fin u → ℝ) → ℝ) ξ * (X b : (Fin u → ℝ) → ℝ) ξ ∂(stdPi u)) = _
    apply integral_congr_ae
    filter_upwards [hInput a ha, hInput b hb] with ξ h₁ h₂
    exact congrArg₂ (· * ·) h₁.symm h₂.symm
  have hΓpop (a b : ℕ) (ha : a ≤ k) (hb : b ≤ k) :
      Γ a b = popGram p.σ p.frozen (limLaw p.mat p.tr p.σ p.frozen 1 u) a b :=
    (popGram_eq_integral hφ le_rfl (ha.trans (Nat.le_succ k)) (hb.trans (Nat.le_succ k))).symm
  have hL (a b : ℕ) (ha : a ≤ k) :
      cholRec cl Γ a b = cholStar p.mat p.tr p.σ p.frozen 1 u a b :=
    cholRec_congr cl a (fun i j hi hj => hΓpop i j (hi.trans ha) (hj.trans ha)) b
  have hslot (a b : ℕ) (ha : a ≤ k) (hb : b ≤ a) :
      pg θ 0 a b = cholStar p.mat p.tr p.σ p.frozen 1 u a b := by
    rw [pg_star_own_chol q.mat q.tr q.σ q.ψ (Nat.lt_succ_of_le ha) hb]
    refine (cholRec_congr cl a (fun i j hi hj => ?_) b).trans (hL a b ha)
    exact (NonSmooth.gramA_stage q.mat q.tr q.σ hφq (ha.trans (Nat.le_succ k)) hi hj).symm.trans
      (hΓ i j (Nat.lt_succ_of_le (hi.trans ha)) (Nat.lt_succ_of_le (hj.trans ha))).symm
  have hused (a : ℕ) (ha : a < u) (hc : cl a = w) : usedLater q.mat q.K a := by
    have hae : a ≠ k := by
      intro hh
      subst a
      exact cls_ne_opp p.mat p.tr k hc
    have hak : a < k := lt_of_le_of_ne (Nat.lt_succ_iff.mp ha) hae
    exact ⟨k, Finset.mem_Ioo.2 ⟨hak, hk⟩, ((cls_eq_opp_iff p.mat p.tr).1 hc).1.symm⟩
  have hDir := starred_direction_ae_gs w hφq hused X hInput hΓ
  let O := oppSpan p.mat p.tr p.σ (fun _ => 1) hφ hT u k
  let β (t : Fin k) := cxU q.mat q.tr q.σ q.φ q.ψ q.K u k t
  let Y : l2Fun u := ∑ t : Fin k, if cl t = w then β t • D t else 0
  have hspanD (t : ℕ) (ht : t < k) (htc : cl t = w) : D t ∈ O := by
    induction t using Nat.strong_induction_on with
    | _ t ih =>
      change gsVec B cl X w t ∈ O
      rw [gsVec_eq]
      refine O.smul_mem _ (O.sub_mem ?_ (Submodule.sum_mem _ fun s _ => ?_))
      · exact Submodule.subset_span ⟨(⟨⟨t, ht⟩, htc⟩ : oppIdx p.mat p.tr k), rfl⟩
      · by_cases hs : cl s = w
        · simp only [hs, if_true]
          exact O.smul_mem _ (ih s s.isLt (s.isLt.trans ht) hs)
        · simp [hs]
  have hspan : Y ∈ O := by
    unfold Y
    refine Submodule.sum_mem _ fun t _ => ?_
    by_cases ht : cl t = w
    · simp only [ht, if_true]
      exact O.smul_mem _ (hspanD t t.isLt ht)
    · simp [ht]
  have hcross (a t : Fin k) (ha : cl a = w) (ht : cl t = w) :
      B (X a) (D t) = cholStar p.mat p.tr p.σ p.frozen 1 u a t := by
    have hsym (x y : l2Fun u) : B x y = B y x := by
      simp only [B, l2B_apply, mul_comm]
    have hpos (x : l2Fun u) : 0 ≤ B x x := integral_nonneg fun _ => mul_self_nonneg _
    exact (gs_bilin0_cross (B := B) (c := cl) (X := X) hsym hpos (m := k) (w := w) D
      (fun s _ _ => gsVec_eq B cl X w s) a a.isLt ha t t.isLt ht).trans (hL a t a.isLt.le)
  have hβ (t : Fin k) : β t = B (coordL (Fin.castSucc t)) (X k) := by
    unfold β cxU
    rw [show B (coordL (Fin.castSucc t)) (X k) =
      ∫ ξ, ξ (Fin.castSucc t) * (X k : (Fin u → ℝ) → ℝ) ξ ∂(stdPi u) from rfl]
    apply integral_congr_ae
    filter_upwards [hInput k (Nat.lt_succ_self k)] with ξ hξ
    rw [eg_fin _ (t.isLt.trans (Nat.lt_succ_self k)), hξ]
    exact congrArg (fun i : Fin u => ξ i * (X k).val ξ) (Fin.ext rfl)
  have hY (a : Fin k) (ha : cl a = w) :
      B (X a) Y = B (hatL p.mat p.tr p.σ p.frozen (fun _ => 1) u a) (X k) := by
    unfold Y B
    rw [map_sum, l2B_hatL, Fin.sum_univ_castSucc]
    have hlast : cholStar p.mat p.tr p.σ p.frozen (fun _ => 1) u a (Fin.last k) = 0 := cholStar_gt a.isLt
    rw [hlast, zero_mul, add_zero]
    refine Finset.sum_congr rfl fun t _ => ?_
    by_cases ht : cl t = w
    · rw [if_pos ht, map_smul, smul_eq_mul]
      change β t * B (X a) (D t) =
        cholStar p.mat p.tr p.σ p.frozen (fun _ => 1) u a t * B (coordL (Fin.castSucc t)) (X k)
      rw [hcross a t ha ht, hβ t, hOne]
      exact mul_comm _ _
    · have hne : cl t ≠ cl a := fun h => ht (h.trans ha)
      simp [ht, cholStar_of_ne hne]
  let W : l2Fun u := dotL p.mat p.tr p.σ (fun _ => 1) hφ hT u k
  have hTspan : W ∈ O := dotL_mem_oppSpan hφ hT k (Nat.lt_succ_self k)
  let V := Y - W
  have hVspan : V ∈ O := O.sub_mem hspan hTspan
  have hV (a : oppIdx p.mat p.tr k) : B (X a) V = 0 := by
    have hAdj := adjoint (θ := fun _ => 1) hφ hT (fun _ _ _ => rfl) (K := u) k (Nat.lt_succ_self k) a
      (a.1.isLt.trans (Nat.lt_succ_self k)) a.2
    change B (X a) (Y-W) = 0
    rw [map_sub, hY a a.2]
    simpa only [B, W, X, one_mul] using
      (sub_eq_zero.mpr hAdj.symm)
  have hV0 : B V V = 0 := l2B_eq_zero_of_mem_span hVspan (by
    rintro _ ⟨a, rfl⟩
    exact hV a)
  have hYae : (Y : (Fin u → ℝ) → ℝ) =ᵐ[stdPi u] (W : (Fin u → ℝ) → ℝ) := by
    change (∫ ξ, (V : (Fin u → ℝ) → ℝ) ξ * (V : (Fin u → ℝ) → ℝ) ξ ∂(stdPi u)) = 0 at hV0
    have hVae := (integral_eq_zero_iff_of_nonneg
      (f := fun ξ => V.val ξ * V.val ξ) (fun ξ => mul_self_nonneg _)
      ((memLp_l2Fun V).integrable_mul (memLp_l2Fun V))).mp hV0
    filter_upwards [hVae] with ξ hξ
    change V.val ξ * V.val ξ = 0 at hξ
    have h := mul_self_eq_zero.mp hξ
    change Y.val ξ - W.val ξ = 0 at h
    exact sub_eq_zero.mp h
  have hDir' (t : Fin k) : ∀ᵐ ξ ∂(stdPi u), cl t = w →
      sg (stG q.mat q.tr q.σ q.φ u θ ξ) 1 t = (D t : (Fin u → ℝ) → ℝ) ξ := by
    by_cases ht : cl t = w
    · exact (hDir t (t.isLt.trans (Nat.lt_succ_self k)) ht).mono fun _ h _ => h
    · exact Eventually.of_forall fun _ h => (ht h).elim
  filter_upwards [hYae, ae_all_iff.2 hDir'] with ξ hy hdir
  have hHat : (∑ s : Fin k, if cl s = cl k then pg θ 0 k s * eg ξ s else 0)
      + pg θ 0 k k * eg ξ k = zHat p.mat p.tr p.σ p.frozen 1 u k ξ := by
    unfold zHat
    rw [Fin.sum_univ_castSucc, Fin.val_last, ← hslot k k le_rfl le_rfl]
    rw [eg_fin _ (Nat.lt_succ_self k)]
    congr 1
    refine Finset.sum_congr rfl fun s _ => ?_
    by_cases hs : cl s = cl k
    · rw [if_pos hs, hslot k s le_rfl s.isLt.le, eg_fin _ (s.isLt.trans (Nat.lt_succ_self k))]
      exact congrArg (fun i : Fin u => cholStar p.mat p.tr p.σ p.frozen 1 u k s * ξ i) (Fin.ext rfl)
    · have hz : cholStar p.mat p.tr p.σ p.frozen 1 u k (Fin.castSucc s) = 0 :=
        cholStar_of_ne (show cls p.mat p.tr (Fin.castSucc s) ≠ cls p.mat p.tr k from hs)
      rw [if_neg hs, hz, zero_mul]
  have hDot : (∑ t : Fin k, if cl t = w then β t * sg (stG q.mat q.tr q.σ q.φ u θ ξ) 1 t else 0) =
      (Y : (Fin u → ℝ) → ℝ) ξ := by
    unfold Y
    simp only [Submodule.coe_sum, Finset.sum_apply]
    refine Finset.sum_congr rfl fun t _ => ?_
    by_cases ht : cl t = w
    · simp only [ht, if_true, Submodule.coe_smul, Pi.smul_apply, smul_eq_mul, hdir t ht]
    · simp [ht]
  rw [hq u ξ, starred_last_decomposition (q := q) hk hφq hXsmall ξ, hHat, hDot, hy]
  change zHat p.mat p.tr p.σ p.frozen (fun _ => 1) u k ξ +
    (dotL p.mat p.tr p.σ (fun _ => 1) hφ hT u (Fin.last k)).val ξ = _
  have hW : (dotL p.mat p.tr p.σ (fun _ => 1) hφ hT u (Fin.last k)).val ξ =
      zRow p.mat p.tr p.σ p.frozen (fun _ => 1) u ξ (Fin.last k) -
        zHat p.mat p.tr p.σ p.frozen (fun _ => 1) u k ξ :=
    coe_dotL (θ := fun _ => 1) (K := u) hφ hT (Fin.last k) ξ
  rw [hW, hOne]
  ring

/-- Assemble the previous rows via stdPi_map_init and ae_of_ae_map. -/
lemma frozen_snoc_ae {k : ℕ} (hk : k < p.K)
    (h : p.frozenRow k =ᵐ[stdPi k] Programs.Measurable.zRow p.mat p.tr p.σ p.frozen 1 k)
    (hl : (fun e => p.frozenRow (k+1) e (Fin.last k)) =ᵐ[stdPi (k+1)]
      fun e => Programs.Measurable.zRow p.mat p.tr p.σ p.frozen 1 (k+1) e (Fin.last k)) :
    p.frozenRow (k+1) =ᵐ[stdPi (k+1)] Programs.Measurable.zRow p.mat p.tr p.σ p.frozen 1 (k+1) := by
  have hi : (fun e : Fin (k+1) → ℝ => p.frozenRow k (Fin.init e)) =ᵐ[stdPi (k+1)]
      fun e => Programs.Measurable.zRow p.mat p.tr p.σ p.frozen 1 k (Fin.init e) := by
    change ∀ᵐ e ∂(stdPi (k+1)), p.frozenRow k (Fin.init e) =
      Programs.Measurable.zRow p.mat p.tr p.σ p.frozen 1 k (Fin.init e)
    exact ae_of_ae_map (μ := stdPi (k+1))
      (p := fun e => p.frozenRow k e = Programs.Measurable.zRow p.mat p.tr p.σ p.frozen 1 k e)
      (Programs.measurable_init k).aemeasurable (by rw [Programs.stdPi_map_init]; exact h)
  filter_upwards [hi, hl] with e he hlast
  have hf : Fin.init (p.frozenRow (k+1) e) = p.frozenRow k (Fin.init e) := by
    change Fin.init (Programs.zG p.mat p.tr p.σ p.frozen (k+1)
      (Programs.thetaStarG p.mat p.tr p.σ p.frozen p.K (k+1)) e) = _
    rw [Programs.init_zG] <;> exact congrArg (fun θ => Programs.zG p.mat p.tr p.σ p.frozen k θ (Fin.init e)) (Programs.restP_growP _ _)
  funext j
  refine Fin.lastCases hlast (fun i => ?_) j
  exact congrFun (hf.trans (he.trans (Programs.Measurable.init_zRow (mat := p.mat)
    (tr := p.tr) (σ := p.σ) (φ := p.frozen) (θ := 1) k e).symm)) i

/-- Almost-everywhere agreement of the Gaussian row maps. -/
theorem zG_eq_zRow_ae {T : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : Programs.Measurable.TestClass p.mat p.tr p.σ p.frozen 1 T) (hφ : ∀ a, Measurable (p.frozen a))
    (hφT : ∀ a, T a (p.frozen a)) : ∀ k ≤ p.K,
    p.frozenRow k =ᵐ[stdPi k] Programs.Measurable.zRow p.mat p.tr p.σ p.frozen 1 k := by
  intro k hk
  induction k with
  | zero => exact Filter.Eventually.of_forall fun _ => funext fun i => i.elim0
  | succ k ih =>
    have h := ih (Nat.le_of_succ_le hk)
    exact frozen_snoc_ae p hk h (frozen_last_eq_zRow p hT hφ hφT hk h)

/-- Law identification for a frozen program admitting a test class. -/
theorem limLaw_frozen_eq_map_zG {T : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : Programs.Measurable.TestClass p.mat p.tr p.σ p.frozen 1 T) (hφ : ∀ a, Measurable (p.frozen a))
    (hφT : ∀ a, T a (p.frozen a)) {k : ℕ} (hk : k ≤ p.K) :
    Programs.Measurable.limLaw p.mat p.tr p.σ p.frozen 1 k = (stdPi k).map (p.row k) := by
  rw [Programs.Measurable.limLaw_eq_map_zRow (mat := p.mat) (tr := p.tr) (σ := p.σ) (φ := p.frozen) (θ := 1) hφ,
    ← (frozen_star_bridge p hk).2]
  exact Measure.map_congr (zG_eq_zRow_ae p hT hφ hφT k hk).symm

#print axioms frozen_star_bridge
#print axioms zG_eq_zRow_ae
#print axioms limLaw_frozen_eq_map_zG

end TensorEngine.Programs.GenX.ParamControlled
