import TensorEngine.Proofs.BorelFeedback.VarDim.ActiveRegression

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical Matrix

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
  {P : Program C M L} {p : Scales} {v : Convention} {F : Filter (PosProfile C)}
  {D : WindowFamily C L} {q : StagePolicy L}

lemma gram_retained_coeff_tol (hL : ∀ j, MemLp (inp p.σ (P.freeze p) k j) 2 (P.pop p k).law)
    {ε : ℝ} (hε : 0 < ε) :
    let J := P.keep p k (cls P.mat P.tr k)
    let Γ₀ := popGram p.σ (P.freeze p) (P.pop p k).law
    ∃ δ > 0, ∀ Γ : ℕ → ℕ → ℝ,
      (∀ a ∈ insert k J, ∀ b ∈ insert k J, |Γ a b-Γ₀ a b| < δ) →
      IsUnit (gramMat Γ J).det ∧
      (∑ j ∈ J, |solveMat Γ J (fun i => Γ i k) j - P.coef p k j|) < ε := by
  classical
  intro J Γ₀
  let c (Γ : ℕ → ℕ → ℝ) := solveMat Γ J (fun i => Γ i k)
  let e := |(gramMat Γ₀ J).det|
  have he : 0 < e := abs_pos.2 (isUnit_det_gramMat_retained hL subset_rfl).ne_zero
  let g (Γ : ℕ → ℕ → ℝ) := |(gramMat Γ J).det-(gramMat Γ₀ J).det| + ∑ j ∈ J, |c Γ j - c Γ₀ j|
  have hJ (j : ℕ) (hj : j ∈ J) : j < k+1 :=
    ((mem_retained_iff.1 hj).1.trans (Nat.lt_succ_self k))
  have hdet : detF J (gramExt (k+1) (gramRestr (k+1) Γ₀)) ≠ 0 := by
    rw [detF,gramMat_ext_restr J (fun j hj => Finset.mem_range.2 (hJ j hj))]
    exact (isUnit_det_gramMat_retained hL subset_rfl).ne_zero
  have hcont : ContinuousAt g (gramExt (k+1) (gramRestr (k+1) Γ₀)) := by
    have hd : ContinuousAt (fun Γ : ℕ → ℕ → ℝ => |(gramMat Γ J).det-(gramMat Γ₀ J).det|)
        (gramExt (k+1) (gramRestr (k+1) Γ₀)) :=
      ((continuous_detF J).continuousAt.sub continuousAt_const).abs
    refine hd.add (tendsto_finsetSum _ fun j _ => ?_)
    exact ((continuousAt_solveMat J hdet k j).sub continuousAt_const).abs
  have hRead : ReadsBelow (k+1) g := by
    intro Γ Δ h
    have hEntry (a b : ℕ) (ha : a ∈ insert k J) (hb : b ∈ insert k J) : Γ a b = Δ a b := by
      have hlt (j : ℕ) (hj : j ∈ insert k J) : j < k+1 := (mem_insert.1 hj).elim
        (fun h => h ▸ k.lt_succ_self) (hJ j)
      exact h _ (hlt _ ha) _ (hlt _ hb)
    have hg : gramMat Γ J = gramMat Δ J := Matrix.ext fun a b =>
      hEntry a b (mem_insert_of_mem a.property) (mem_insert_of_mem b.property)
    have hc : c Γ = c Δ := solveMat_congr
      (fun a ha b hb => hEntry a b (mem_insert_of_mem ha) (mem_insert_of_mem hb))
      (fun a ha => hEntry a k (mem_insert_of_mem ha) (mem_insert_self _ _))
    simp only [g,hg,hc]
  obtain ⟨δ,hδ,hg⟩ := exists_delta_of_continuousAt hRead hcont (lt_min he hε)
  refine ⟨δ,hδ,fun Γ hΓ => ?_⟩
  let Δ (a b : ℕ) := if a ∈ insert k J ∧ b ∈ insert k J then Γ a b else Γ₀ a b
  have hΔ (a : ℕ) (_ : a < k+1) (b : ℕ) (_ : b < k+1) : |Δ a b-Γ₀ a b| < δ := by
    by_cases hab : a ∈ insert k J ∧ b ∈ insert k J
    · rw [show Δ a b = Γ a b from if_pos hab]
      exact hΓ a hab.1 b hab.2
    · rw [show Δ a b = Γ₀ a b from if_neg hab,sub_self,abs_zero]
      exact hδ
  have h₁ (a b : ℕ) (ha : a ∈ insert k J) (hb : b ∈ insert k J) : Δ a b = Γ a b :=
    if_pos ⟨ha,hb⟩
  have hD : gramMat Δ J = gramMat Γ J := Matrix.ext fun a b =>
    h₁ a b (mem_insert_of_mem a.property) (mem_insert_of_mem b.property)
  have hC : c Δ = c Γ := solveMat_congr
    (fun a ha b hb => h₁ a b (mem_insert_of_mem ha) (mem_insert_of_mem hb))
    (fun a ha => h₁ a k (mem_insert_of_mem ha) (mem_insert_self _ _))
  have hG₀ : g Γ₀ = 0 := by simp [g]
  have hGe : g Δ = g Γ := by simp only [g,hD,hC]
  have hclose := hg Δ hΔ
  rw [hG₀,sub_zero,hGe,abs_of_nonneg (by dsimp only [g]; positivity)] at hclose
  have hb : |(gramMat Γ J).det-(gramMat Γ₀ J).det| ≤ g Γ :=
    le_add_of_nonneg_right (Finset.sum_nonneg fun _ _ => abs_nonneg _)
  refine ⟨isUnit_iff_ne_zero.2 (fun hzero => ?_),?_⟩
  · rw [hzero,zero_sub,abs_neg] at hb
    exact (not_lt_of_ge hb) (hclose.trans_le (min_le_left _ _))
  · change (∑ j ∈ J, |c Γ j - c Γ₀ j|) < ε
    exact ((le_add_of_nonneg_left (abs_nonneg _) : _ ≤ g Γ).trans_lt hclose).trans_le (min_le_right _ _)

/-- A retained Gram and same-orientation coefficient cutoff is valid even at a zero pivot. -/
lemma family_zero_coefficient_cutoff (hD : Rate.RateClosed D.rate) (hLift : ProfileRatesLift F D)
    (h : Valid P p q K) (hl : ActiveLimits P v p F K) (hk : k < K)
    (hb : FamilySeedRates P v p D q k) (S : WindowSupportFor (D := D) P v p q k)
    (ε : ℝ) (hε : 0 < ε) :
    let J := P.keep p k (cls P.mat P.tr k)
    ∃ U : ∀ z : D.Index, Set (Fin (Width (D.profile z)) → Row k),
      (∀ z, MeasurableSet (U z) ∧ U z ⊆ S.good z) ∧
      familyResRate D (fun z => S.good z \ U z) ∧
      ∀ z E, E ∈ U z →
        let x := familyInput (P := P) (v := v) D z E
        IsUnit (gramOn x J).det ∧ (∑ a ∈ J, |cReg x J k a-P.coef p k a|) < ε := by
  intro J
  obtain ⟨δ,hδ,hC⟩ := gram_retained_coeff_tol (P := P) (p := p) (valid_population_inp_memLp h hk) hε
  obtain ⟨U,hU,hUr,hCut⟩ := family_regression_seed_cutoff_on hD hLift h.facts hl hk hb
    S.good S.measurable S.subset δ hδ
  exact ⟨U,hU,hUr,fun z E hE =>
    hC (familyGram (D := D) (P := P) (v := v) z E)
      (fun a ha b hb => (hCut z E hE).1 a b (Or.inl ⟨ha,hb⟩))⟩

/-- The empirical normal equations represent a vector already in the retained span. -/
lemma cReg_recovers_input {n : ℕ} {x : ℕ → Row n} {J : Finset ℕ}
    (hJ : IsUnit (gramOn x J).det) (a : ℕ → ℝ)
    (hx : x k = ∑ j ∈ J, a j • x j) :
    x k = ∑ j ∈ J, cReg x J k j • x j := by
  let G := gramOn x J
  let r (i : J) := ip (x i) (x k)
  have hr : G *ᵥ (fun j : J => a j) = r := by
    funext i
    dsimp [G,r,Matrix.mulVec,dotProduct,gramMat]
    rw [hx,ip_sum_right, ← Finset.sum_coe_sort J (fun j => ip (x i) (a j • x j))]
    apply Finset.sum_congr rfl
    intro j _
    rw [ip_smul_right,mul_comm]
    rfl
  have hsolve := congrArg (fun u => G⁻¹ *ᵥ u) hr
  rw [Matrix.mulVec_mulVec,Matrix.nonsing_inv_mul _ hJ,Matrix.one_mulVec] at hsolve
  rw [hx]
  apply Finset.sum_congr rfl
  intro j hj
  congr 1
  simpa only [cReg,solveOn,solveMat,dite_eq_left hj,G,r] using congrFun hsolve ⟨j,hj⟩

end TensorEngine.BorelFeedback.VarDim
