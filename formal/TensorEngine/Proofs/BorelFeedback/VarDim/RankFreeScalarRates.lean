import TensorEngine.Proofs.BorelFeedback.VarDim.RankFreeCoupling

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimRate VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
  {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)}

private lemma parameters_prefix (n : PosProfile C) (W : Draw M n) {a : ℕ} (ha : a ≤ k)
    (j : Fin L) (hj : P.time j ≤ a) :
    P.parameters v n a W j = P.parameters v n k W j := by
  unfold Program.parameters
  rw [← show (fun i => GenX.restrRow ha (P.run v n k W i)) = P.run v n a W from
    funext (window_run_prefix P v n W ha)]
  exact window_scalars_prefix n _ ha _ j hj

/-- The same frozen comparison controls a scalar moment and the terminal test. -/
private lemma coupled_average {c₀ : C} {f : Row K × Row L → ℝ}
    (h : RankFreeHyp P p K c₀ f) (hSc : ClassScales P p) (hl : ActiveLimits P v p F K)
    (hk : k ≤ K) (hRows : CoupledRowRates P p v F k) (c : C)
    (t : ∀ n : PosProfile C, Draw M n → Row L)
    (ht : ∀ δ > (0 : ℝ), MatrixRate F (fun n => {W | δ ≤ ‖t n W-(P.pop p k).θ‖}))
    {g : Row k × Row L → ℝ} (hg : HCont 2 (P.pop p k).law (P.pop p k).θ (P.classTest c g)) :
    Rate.CvI (Rate F) (fun n => matsLaw M (Width n))
      (fun n W => winAvg (n.1 c) fun i => g (P.mask c (P.run v n k W i), t n W))
      (∫ u, g (P.mask c u,(P.pop p k).θ) ∂P.classLaw p k c) := by
  let g₀ (u : Row k) := g (P.mask c u,(P.pop p k).θ)
  have hm : Measurable g₀ := hg.1.comp (measurable_id.prodMk measurable_const)
  have hp : PolyBounded g₀ := by
    obtain ⟨_,r,hr,A,_,_,_,hG,_⟩ := hg
    exact ⟨A,2,fun u => hG u _ (by simpa using hr.le)⟩
  have hB := rankfree_jointBorel P h
  have hM := polynomial_population hB (fun j hj => rankfree_frozen_growth P h hj) hk
  obtain ⟨hNull,hMom⟩ := frozen_reference_rates h hSc hl hk c
  have hΔ := quadratic_abs_increment (rankfree_class_localization hB hk hM c hg)
  let G n := (P.frozen p).run v n k
  have hD := rankfree_increment_window c G (P.run v · k) t hΔ hNull hMom ht (hRows c)
  have hF : Rate.CvI (Rate F) (fun n => matsLaw M (Width n))
      (fun n W => winAvg (n.1 c) fun i => g₀ (P.mask c (G n W i))) (∫ u, g₀ u ∂P.classLaw p k c) :=
    hMom g₀ hm hp
  have hI := rateClosed_profile F
  refine .of_approx hI fun ε hε =>
    ⟨_, _, _, hD _ (half_pos hε), (Rate.CvI.const hI (ε/2)).add hI hF.abs_sub,
      by simpa using half_lt_self hε, fun n W hw => ?_⟩
  refine (abs_sub_le _ (winAvg (n.1 c) fun i => g₀ (P.mask c (G n W i))) _).trans (add_le_add ?_ le_rfl)
  rw [← winAvg_sub]
  refine (abs_winAvg_le _ _).trans (le_of_not_ge ?_)
  simpa only [g₀,Program.classTest,Set.mem_setOf_eq,mask_idempotent] using hw

/-- Feedback moments use only the earlier members of their scalar block.
    Before comparing one moment, replace unread slots by their reference
    values; the already proved earlier scalar rates then suffice. -/
lemma coupled_scalar_rates {c₀ : C} {f : Row K × Row L → ℝ}
    (h : RankFreeHyp P p K c₀ f) (hSc : ClassScales P p) (hl : ActiveLimits P v p F K)
    (hk : k ≤ K) (hRows : ∀ a ≤ k, CoupledRowRates P p v F a) :
    CoupledScalarRates P p v F k := by
  let t (n : PosProfile C) (W : Draw M n) := P.parameters v n k W
  let θ := (P.pop p k).θ
  let bad (j : Fin L) (ε : ℝ) (n : PosProfile C) := {W | ε ≤ |t n W j-θ j|}
  have hB := rankfree_jointBorel P h
  have hI := rateClosed_profile F
  have hSlot (j : Fin L) : ∀ ε > (0 : ℝ), MatrixRate F (bad j ε) := by
    induction j using WellFoundedLT.induction with
    | ind j ih =>
      intro ε hε
      by_cases hj : P.time j ≤ k
      · let a := P.time j
        let s (n : PosProfile C) (W : Draw M n) := P.parameters v n a W
        let η := (P.pop p a).θ
        let Q (n : PosProfile C) (W : Draw M n) := scalarBefore j (s n W) η
        have hEarlier (i : Fin L) (hi : i < j) : P.time i ≤ a := P.ordered hi.le
        have ht (n : PosProfile C) (W : Draw M n) (i : Fin L) (hi : i ≤ j) : s n W i = t n W i :=
          parameters_prefix n W hj i (P.ordered hi)
        have hη (i : Fin L) (hi : i ≤ j) : η i = θ i := by
          exact (windowPopulation_slot_preserved p hj i (P.ordered hi)).symm
        have hQ : ∀ δ > (0 : ℝ), MatrixRate F (fun n => {W | δ ≤ ‖Q n W-η‖}) := by
          intro δ hδ
          let I := Finset.univ.filter (fun i : Fin L => i < j)
          apply hI.subset _ (hI.biUnion I (A := fun i => bad i δ)
            (fun i hi => ih i (Finset.mem_filter.1 hi).2 δ hδ))
          intro n W hW
          by_contra hnot
          have hsmall (i : Fin L) (hi : i < j) : |s n W i-η i| < δ := by
            rw [ht _ _ i hi.le,hη i hi.le]
            exact lt_of_not_ge fun h => hnot (Set.mem_iUnion₂.2 ⟨i,Finset.mem_filter.2 ⟨mem_univ _,hi⟩,h⟩)
          exact (not_lt_of_ge hW) (norm_scalarBefore_sub_lt j (s n W) η hδ hsmall)
        let G (n : PosProfile C) (W : Draw M n) := P.run v n a W
        have htInstr (n : PosProfile C) (W : Draw M n) := windowScalars_instruction n
          (fun _ : Fin L => none) (G n W) j (le_rfl : P.time j ≤ a)
        have hηInstr := windowPopulation_instruction p j (rfl : P.time j = a)
        cases he : P.scalar j with
        | map Φ =>
          have hC := h.1.2 j
          rw [he] at hC
          obtain ⟨δ,hδ,hΦ⟩ := Metric.continuousAt_iff.1 hC.2 ε hε
          apply hI.subset _ (hQ δ hδ)
          intro n W hW
          by_contra he'
          have hQ' : ‖Q n W-η‖ < δ := lt_of_not_ge he'
          have hP : dist (prior j (s n W)) (prior j η) < δ := by
            rw [← prior_scalarBefore j (s n W) η,dist_eq_norm]
            exact ((pi_norm_le_iff_of_nonneg (norm_nonneg (Q n W-η))).2 fun i =>
              norm_le_pi_norm (Q n W-η) (Fin.castLT i (i.isLt.trans j.isLt))).trans_lt hQ'
          have hΦ' := hΦ hP
          rw [dist_eq_norm,Real.norm_eq_abs] at hΦ'
          have htEq : t n W j = Φ (prior j (s n W)) := by
            rw [← ht n W j le_rfl]
            simpa only [s,Program.parameters,he] using htInstr n W
          have hθEq : θ j = Φ (prior j η) := by
            rw [← hη j le_rfl]
            simpa only [he] using hηInstr
          rw [← htEq,← hθEq] at hΦ'
          exact (not_lt_of_ge hW) hΦ'
        | moment ψ =>
          let c := P.momentClass j
          have hrSelf (u : Row (P.time j)) : GenX.restrRow (le_rfl : P.time j ≤ P.time j) u = u := rfl
          let g (x : Row a × Row L) := ψ (x.1,prior j x.2)
          let g₀ (u : Row a) := g (P.mask c u,η)
          have hg : HCont 2 (P.pop p a).law η (P.classTest c g) := by
            have hh := h.2.2.1 j
            rw [he] at hh
            exact hh
          have hgm : Measurable g₀ := hg.1.comp (measurable_id.prodMk measurable_const)
          let mean := ∫ u, g₀ u ∂P.classLaw p a c
          have hMean : mean = θ j := by
            unfold mean Program.classLaw
            rw [integral_map (measurable_mask c).aemeasurable hgm.aestronglyMeasurable,← hη j le_rfl]
            simp only [he] at hηInstr
            simpa only [g₀,g,η,a,c,Function.comp_apply,mask_idempotent,hrSelf] using hηInstr.symm
          have hav := coupled_average h hSc hl (hj.trans hk) (hRows a hj) c Q hQ hg
          apply hI.subset _ (hav ε hε)
          intro n W hBig
          have hE : t n W j = winAvg (n.1 c) (fun i => g (P.mask c (G n W i),Q n W)) := by
            rw [← ht n W j le_rfl]
            have hh := htInstr n W
            simp only [he,Program.parameters] at hh
            simpa only [s,Program.parameters,G,c,g,Q,prior_scalarBefore,Program.scalars,
              a,hrSelf] using hh
          change ε ≤ |t n W j-θ j| at hBig
          rw [hE,← hMean] at hBig
          exact hBig
      · intro s
        have hlt := lt_of_not_ge hj
        have he (n : PosProfile C) (W : Draw M n) : |t n W j-θ j| = 0 := by
          rw [show t n W j = 0 from windowScalars_future_zero n (fun _ => none) (P.run v n k W) j hlt,
            show θ j = 0 from windowPopulation_future_zero p j hlt,sub_zero,abs_zero]
        exact ⟨0,by simp,Filter.Eventually.of_forall fun n => by simp [bad,he,hε.not_ge]⟩
  intro ε hε
  have hn := Rate.CvI.norm_pi (μ := fun n => matsLaw M (Width n)) hI
    (Z := fun i n W => t n W i) (z := θ) hSlot
  simpa only [sub_zero, abs_of_nonneg (norm_nonneg _)] using hn ε hε

/-- One frozen-coupling recursion covers both normalization conventions. It
    consumes moment-free window rates; it does not prove those rates again. -/
lemma rankfree_coupling_tails {c : C} {f : Row K × Row L → ℝ}
    (h : RankFreeHyp P p K c f) (hSc : ClassScales P p) (hl : ActiveLimits P v p F K)
    (hW : RMSProfileBounds P v F K) :
    P.Tails F v K c f (fun _ => p) (allDraws M) := by
  have hRows : ∀ k ≤ K, CoupledRowRates P p v F k := by
    intro j
    induction j using Nat.strong_induction_on with
    | h j ih =>
      intro hj
      cases j with
      | zero => exact frozen_coupling_zero
      | succ j =>
        have hj' : j < K := Nat.succ_le_iff.1 hj
        have hG : ∀ a ≤ j, CoupledRowRates P p v F a := fun a ha =>
          ih a (ha.trans_lt (Nat.lt_succ_self j)) (ha.trans hj'.le)
        exact frozen_coupling_rows_succ h hSc hl hW hj' (hG j le_rfl)
          (coupled_scalar_rates h hSc hl hj'.le hG)
  have hT : CoupledScalarRates P p v F K := coupled_scalar_rates h hSc hl le_rfl hRows
  let θ := (P.pop p K).θ
  let f₀ (u : Row K) := f (P.mask c u,θ)
  have hm : Measurable f₀ := h.2.2.2.1.comp (measurable_id.prodMk measurable_const)
  have hMean : (∫ u, f₀ u ∂P.classLaw p K c) = P.realLimit p c f := by
    rw [Program.classLaw,integral_map (measurable_mask c).aemeasurable hm.aestronglyMeasurable]
    simp only [Program.realLimit,f₀,θ,mask_idempotent,Function.comp_apply]
  have hav := coupled_average h hSc hl le_rfl (hRows K le_rfl) c (P.parameters v · K) hT h.2.2.2
  have hI := rateClosed_profile F
  intro ε hε
  apply hI.subset _ (hI.union (hav.congr_lim hMean ε hε) (hT ε hε))
  exact fun _ _ hw => hw.2

end TensorEngine.BorelFeedback.VarDim
