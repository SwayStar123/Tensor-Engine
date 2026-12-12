import TensorEngine.Proofs.BorelFeedback.VarDim.RankFreeCoupling
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowTransfer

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
  have hM (a : ℕ) (ha : a ≤ K) : PolyMoments (P.pop p a).law :=
    polynomial_population hB (fun j hj => rankfree_frozen_growth P h hj) ha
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
          apply matrixRate_subset _ (matrixRate_biUnion I (fun i => bad i δ)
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
          apply matrixRate_subset _ (hQ δ hδ)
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
          let G₀ (n : PosProfile C) (W : Draw M n) := (P.frozen p).run v n a W
          have hg : HCont 2 (P.pop p a).law η (P.classTest c g) := by
            have hh := h.2.2.1 j
            rw [he] at hh
            exact hh
          have hgm : Measurable g₀ := hg.1.comp (measurable_id.prodMk measurable_const)
          have hgp : PolyBounded g₀ := by
            obtain ⟨_,r,hr,A,D,hE,hB',hG,_⟩ := hg
            exact ⟨A,2,fun u => hG u η (by simpa using hr.le)⟩
          obtain ⟨hNull,hMom⟩ := frozen_reference_rates h hSc hl (hj.trans hk) c
          have hΔ := quadratic_abs_increment
            (rankfree_class_localization hB (hj.trans hk) (hM a (hj.trans hk)) c hg)
          have hR := rankfree_increment_window c G₀ G Q hΔ hNull hMom hQ (hRows a hj c) (ε/2) (half_pos hε)
          let mean := ∫ u, g₀ u ∂P.classLaw p a c
          have hMean : mean = θ j := by
            unfold mean Program.classLaw
            rw [integral_map (measurable_mask c).aemeasurable hgm.aestronglyMeasurable,← hη j le_rfl]
            simp only [he] at hηInstr
            simpa only [g₀,g,η,a,c,Function.comp_apply,mask_idempotent,hrSelf] using hηInstr.symm
          have hFr := hMom g₀ hgm hgp (ε/2) (half_pos hε)
          apply matrixRate_subset _ (matrixRate_union hR hFr)
          intro n W hBig
          by_contra hno
          let U (i : Fin (Width n)) := g (P.mask c (G n W i),Q n W)
          let V (i : Fin (Width n)) := g₀ (P.mask c (G₀ n W i))
          have hD : winAvg (n.1 c) (fun i => |U i-V i|) < ε/2 := by
            apply lt_of_not_ge
            intro h
            apply hno
            left
            simpa only [U,V,g₀,η,a,Set.mem_setOf_eq,Program.classTest,mask_idempotent] using h
          have hC : |winAvg (n.1 c) V-mean| < ε/2 := lt_of_not_ge fun h => hno (Or.inr h)
          have hE : t n W j = winAvg (n.1 c) U := by
            rw [← ht n W j le_rfl]
            have hh := htInstr n W
            simp only [he,Program.parameters] at hh
            simpa only [s,Program.parameters,U,G,c,g,Q,prior_scalarBefore,Program.scalars,
              a,hrSelf] using hh
          have hM : |winAvg (n.1 c) U-mean| ≤
              winAvg (n.1 c) (fun i => |U i-V i|)+|winAvg (n.1 c) V-mean| := by
            refine (abs_sub_le _ (winAvg (n.1 c) V) _).trans ?_
            rw [← winAvg_sub]
            exact add_le_add (abs_winAvg_le _ _) le_rfl
          change ε ≤ |t n W j-θ j| at hBig
          rw [hE,← hMean] at hBig
          linarith
      · intro s
        have hlt := lt_of_not_ge hj
        have he (n : PosProfile C) (W : Draw M n) : |t n W j-θ j| = 0 := by
          rw [show t n W j = 0 from windowScalars_future_zero n (fun _ => none) (P.run v n k W) j hlt,
            show θ j = 0 from windowPopulation_future_zero p j hlt,sub_zero,abs_zero]
        exact ⟨0,by simp,Filter.Eventually.of_forall fun n => by simp [bad,he,hε.not_ge]⟩
  intro ε hε
  apply matrixRate_subset _ (matrixRate_biUnion Finset.univ (fun j => bad j ε)
    (fun j _ => hSlot j ε hε))
  intro n W hW
  by_contra hno
  have hh : ‖t n W-θ‖ < ε := by
    apply (pi_norm_lt_iff hε).2
    intro j
    exact lt_of_not_ge fun hj => hno (Set.mem_iUnion₂.2 ⟨j,mem_univ _,by
      simpa only [bad,Set.mem_setOf_eq,Pi.sub_apply,Real.norm_eq_abs] using hj⟩)
  exact (not_lt_of_ge hW) hh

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
  obtain ⟨hNull,hMom⟩ := frozen_reference_rates h hSc hl le_rfl c
  let θ := (P.pop p K).θ
  let f₀ (u : Row K) := f (P.mask c u,θ)
  have hm : Measurable f₀ := h.2.2.2.1.comp (measurable_id.prodMk measurable_const)
  have hp : PolyBounded f₀ := by
    obtain ⟨_,r,hr,A,D,hE,hB,hG,_⟩ := h.2.2.2
    exact ⟨A,2,fun u => hG u θ (by simpa only [θ,sub_self,norm_zero] using hr.le)⟩
  have hB := rankfree_jointBorel P h
  have hM := polynomial_population hB (fun j hj => rankfree_frozen_growth P h hj) (le_rfl : K ≤ K)
  have hΔ := quadratic_abs_increment (rankfree_class_localization hB le_rfl hM c h.2.2.2)
  have hD := rankfree_increment_window c ((P.frozen p).run v · K) (P.run v · K)
    (P.parameters v · K) hΔ hNull hMom hT (hRows K le_rfl c)
  have hMean : (∫ u, f₀ u ∂P.classLaw p K c) = P.realLimit p c f := by
    rw [Program.classLaw,integral_map (measurable_mask c).aemeasurable hm.aestronglyMeasurable]
    simp only [Program.realLimit,f₀,θ,mask_idempotent,Function.comp_apply]
  intro ε hε
  have hF := hMom f₀ hm hp (ε/2) (half_pos hε)
  apply matrixRate_subset _ (matrixRate_union (matrixRate_union (hD (ε/2) (half_pos hε)) hF) (hT ε hε))
  rintro n W ⟨_, hTest | hθ⟩
  · left
    by_contra H
    let U (i : Fin (Width n)) := f (P.mask c (P.run v n K W i), P.parameters v n K W)
    let V (i : Fin (Width n)) := f₀ (P.mask c ((P.frozen p).run v n K W i))
    have hA : winAvg (n.1 c) (fun i => |U i-V i|) < ε/2 := by
      apply lt_of_not_ge
      intro h
      apply H
      left
      simpa only [U,V,f₀,θ,Set.mem_setOf_eq,Program.classTest,mask_idempotent] using h
    have hF' : |winAvg (n.1 c) V-P.realLimit p c f| < ε/2 := by
      apply lt_of_not_ge
      intro h
      exact H (Or.inr (by simpa only [V,hMean,Set.mem_setOf_eq] using h))
    have hs : |winAvg (n.1 c) U - winAvg (n.1 c) V| ≤ winAvg (n.1 c) (fun i => |U i-V i|) := by
      rw [← winAvg_sub]
      exact abs_winAvg_le _ _
    have hBig : ε ≤ |winAvg (n.1 c) U-P.realLimit p c f| := hTest
    linarith [abs_sub_le (winAvg (n.1 c) U) (winAvg (n.1 c) V) (P.realLimit p c f)]
  · exact Or.inr hθ

end TensorEngine.BorelFeedback.VarDim
