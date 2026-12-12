import TensorEngine.Proofs.BorelFeedback.VarDim.ConditionalWindowKernel
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowMagnitude
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowCutoff
import TensorEngine.Proofs.BorelFeedback.VarDim.PositiveEventGeometry
import TensorEngine.Proofs.Programs.Measurable.CondFluct
import TensorEngine.Proofs.BorelFeedback.ConditionalGaussianMoment
import TensorEngine.Proofs.BorelFeedback.VarDim.ClassAppend

open Set Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical Matrix

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
variable {q : StagePolicy L} {D : WindowFamily C L}

/-- Seed-regression cutoffs and reconstructed class growth bound every empirical magnitude power. -/
lemma positive_window_magnitude_cutoff (hD : WindowRateAlgebra D) (hLift : ProfileRatesLift F D) (h : Valid P p q K) (hl : ActiveLimits P v p F K)
    (hk : k < K) (hp : 0 < P.pivot p k) (hs : FamilyInvariant (D := D) P v p (fun _ => PolyBounded) q k) (hb : FamilySeedRates P v p D q k)
    (T : FamilyPositiveWindow D P v p q k) (d : ℕ) :
    ∃ H : ℝ, ∃ B : ∀ n : D.Index, Set (Fin (Width (D.profile n)) → Row k),
      (∀ n, MeasurableSet (B n) ∧ B n ⊆ T.event n) ∧ familyResRate D (fun n => T.event n \ B n) ∧
      ∀ n E, E ∈ B n →
        winAvg ((D.profile n).1 (P.outputClass k)) (fun i => windowConditionalMagnitude (D := D) (P := P) (v := v) (p := p) n E i ^ d) ≤ H := by
  let c := P.outputClass k
  let J := sameBasis P p k
  let U := oppBasis P p k
  let A := ‖referenceRegCoef P p k‖ + 1
  let B := 1 + √(P.pivot p k)
  let C₀ := 2+B+A*(1+(J.card : ℝ)+U.card)
  have hC₀ : 0 ≤ C₀ := by dsimp only [C₀,A,B]; positivity
  obtain ⟨H,hH,Q,hQ,hQr,hQs⟩ := feature_energy_cutoff hD h hk hs T.event T.measurable T.subset d
  obtain ⟨S,hS,hSr,hCoef⟩ := family_regression_cutoff hD hLift h.facts hl hk hb T 1 one_pos
  refine ⟨H*C₀^d,fun z => S z ∩ Q z,
    fun z => ⟨(hS z).1.inter (hQ z).1,Set.inter_subset_left.trans (hS z).2⟩,?_,?_⟩
  · apply family_resRate_mono hD _ (family_resRate_union hD hSr hQr)
    intro z E hE
    by_cases he : E ∈ S z
    · exact Or.inr ⟨hE.1,fun hq => hE.2 ⟨he,hq⟩⟩
    · exact Or.inl ⟨hE.1,he⟩
  · rintro z E ⟨hES,hEQ⟩
    let n := D.profile z
    let X : GenX.InMap := P.paddedWith v n (D.seed z)
    let x := familyInput (P := P) (v := v) D z E
    let G := familyResampled (P := P) (v := v) D z E
    let t := P.scalarsWith n (D.seed z) G
    obtain ⟨hC,hq⟩ := hCoef z E hES
    have hA : ‖familyRegCoef (D := D) (P := P) (p := p) (v := v) z E‖ ≤ A := by
      rw [dist_eq_norm] at hC
      exact (norm_le_norm_add_norm_sub' _ (referenceRegCoef P p k)).trans
        (add_le_add le_rfl hC.le)
    have hB : gsNrm (cls P.mat P.tr) x k ≤ B := by
      dsimp only [B]
      change |gsNrm (cls P.mat P.tr) x k - √(P.pivot p k)| < 1 at hq
      linarith [le_abs_self (gsNrm (cls P.mat P.tr) x k - √(P.pivot p k))]
    have hM (i : Fin (Width n)) (hi : i.val < n.1 c) :
        windowConditionalMagnitude (D := D) (P := P) (v := v) (p := p) z E i ≤
          C₀*featureEnergy P p k (G i,t) := by
      have hD' := (T.fullBasis z E ((hS z).2 hES)).2.2.2.1
      have hℓ : 0 ≤ projU x U i i := projU_diag_nonneg hD' i
      have hsc : |condScale P.mat P.tr X U E i| ≤ B := by
        change |gsNrm (cls P.mat P.tr) x k * √(1-projU x U i i)| ≤ B
        have hn : 0 ≤ gsNrm (cls P.mat P.tr) x k := Real.sqrt_nonneg _
        rw [abs_of_nonneg (mul_nonneg hn (Real.sqrt_nonneg _))]
        refine (mul_le_mul_of_nonneg_left (c := (1 : ℝ)) ?_ hn).trans ?_
        · simpa using Real.sqrt_le_sqrt (show 1-projU x U i i ≤ 1 by linarith)
        · simpa using hB
      let H := featureEnergy P p k (G i,t)
      have hH : 1 ≤ H := featureEnergy_one_le _
      have hOld : ‖pick (classPos P p k c) (G i)‖ ≤ H := featureEnergy_reduced_norm (P := P) (p := p) (G i,t)
      have hMean := active_condMean_bound (D := D) hl hk z E i hi
      have hMean' : |condMean P.mat P.tr X J U E i| ≤ A*(1+(J.card : ℝ)+U.card)*H :=
        hMean.trans (mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_right hA (by positivity)) (zero_le_one.trans hH))
      have hB₀ : 0 ≤ B := by dsimp only [B]; positivity
      change 1 + ‖pick (classPos P p k c) (G i)‖ + |condMean P.mat P.tr X J U E i| +
        |condScale P.mat P.tr X U E i| ≤ C₀*H
      dsimp only [C₀]
      nlinarith [mul_nonneg hB₀ (sub_nonneg.2 hH)]
    have hF₀ : winAvg (n.1 c) (fun i => featureEnergy P p k (G i,t)^d) ≤ H := hQs z E hEQ
    refine (winAvg_mono _ (h := fun i => featureEnergy P p k (G i,t)^d*C₀^d)
      fun i hi => ?_).trans ?_
    · rw [mul_comm,← mul_pow]
      exact pow_le_pow_left₀ (conditionalMagnitude_nonneg _ _ _) (hM i hi) _
    · rw [winAvg_mul_const]
      exact mul_le_mul_of_nonneg_right hF₀ (pow_nonneg hC₀ _)


/-- Moment cutoff under active normalization; mere nondegeneracy leaves the innovation variance unbounded. -/
lemma positive_window_moments (hD : WindowRateAlgebra D) (hLift : ProfileRatesLift F D) (h : Valid P p q K) (hl : ActiveLimits P v p F K)
    (hk : k < K) (hp : 0 < P.pivot p k)
    (hs : FamilyInvariant (D := D) P v p (fun _ => PolyBounded) q k) (hb : FamilySeedRates P v p D q k) (T : FamilyPositiveWindow D P v p q k)
    {g : Row (Fintype.card ↑(classPos P p (k+1) (P.outputClass k))) → ℝ}
    (hm : Measurable g) (hg : PolyBounded g) (s : ℕ) :
    ∃ H : ℝ, ∃ B : ∀ n : D.Index, Set (Fin (Width (D.profile n)) → Row k),
      (∀ n, MeasurableSet (B n) ∧ B n ⊆ T.event n) ∧ familyResRate D (fun n => T.event n \ B n) ∧
      ∀ n E, E ∈ B n →
        (∀ i, MemLp (windowConditionalTest (D := D) (P := P) (p := p) (v := v) (P.outputClass k) g n E i)
          (4*s+4 : ℕ) (gaussianReal 0 1)) ∧
        winAvg ((D.profile n).1 (P.outputClass k)) (fun i => ∫ z,
          |windowConditionalTest (D := D) (P := P) (p := p) (v := v) (P.outputClass k) g n E i z| ^ (4*s+4)
          ∂gaussianReal 0 1) ≤ H := by
  let c := P.outputClass k
  let e := 4*s+4
  let g' := g ∘ classPositiveJoin (P := P) (p := p) hp (rfl : P.outputClass k = c)
  have hg' : PolyBounded g' := hg.comp _ (norm_classPositiveJoin_le hp rfl)
  have hm' : Measurable g' := hm.comp (measurable_classPositiveJoin hp rfl)
  obtain ⟨A,hA,d,hBound⟩ := hg'.exists_nonneg
  obtain ⟨M,B,hB,hRate,hM⟩ := positive_window_magnitude_cutoff hD hLift h hl hk hp hs hb T (d*e)
  let C₀ := A^e * ∫ z : ℝ, (1+|z|)^(d*e) ∂gaussianReal 0 1
  have hC₀ : 0 ≤ C₀ := mul_nonneg (pow_nonneg hA _) (integral_nonneg fun _ => by positivity)
  refine ⟨M*C₀,B,hB,hRate,fun n E hE => ?_⟩
  let X : GenX.InMap := P.paddedWith v (D.profile n) (D.seed n)
  let u (i : Fin (Width (D.profile n))) := pick (classPos P p k c) (familyResampled (P := P) (v := v) D n E i)
  let a := condMean P.mat P.tr X (sameBasis P p k) (oppBasis P p k) E
  let σ := condScale P.mat P.tr X (oppBasis P p k) E
  have he (i : Fin (Width (D.profile n))) (z : ℝ) :
      windowConditionalTest (D := D) (P := P) (p := p) (v := v) c g n E i z =
        g' (Fin.snoc (u i) (a i+σ i*z)) := by
    change g (pick (classPos P p (k+1) c) (Fin.snoc (familyResampled (P := P) (v := v) D n E i) (a i+σ i*z))) = _
    rw [pick_classPositive_snoc hp rfl]
    rfl
  constructor
  · intro i
    have heq : windowConditionalTest (D := D) (P := P) (p := p) (v := v)
        (P.outputClass k) g n E i = fun z => g' (Fin.snoc (u i) (a i+σ i*z)) := funext (he i)
    rw [heq]
    exact affine_snoc_test_memLp hm' hg' (u i) (a i) (σ i) e
  · refine (winAvg_mono _ (h := fun i =>
      (windowConditionalMagnitude (D := D) (P := P) (v := v) (p := p) n E i)^(d*e)*C₀)
      fun i hi => ?_).trans ?_
    · rw [show windowConditionalTest (D := D) (P := P) (p := p) (v := v) (P.outputClass k) g n E i =
        (fun z => g' (Fin.snoc (u i) (a i+σ i*z))) from funext (he i)]
      have h := affine_snoc_test_moment_le hA hm' hBound (u i) (a i) (σ i) e
      change _ ≤ (windowConditionalMagnitude (D := D) (P := P) (v := v) (p := p) n E i)^(d*e)*C₀
      exact h.trans_eq (by dsimp only [C₀,windowConditionalMagnitude,u,a,σ,c,X]; ring)
    · rw [winAvg_mul_const]
      exact mul_le_mul_of_nonneg_right (hM n E hE) hC₀

set_option maxHeartbeats 600000 in
/-- The first-window projected Gaussian estimate from P76, applied to the class observation. -/
lemma positive_window_fluctuation_bound (hB : P.jointBorel K) (hk : k < K)
    (T : FamilyPositiveWindow D P v p q k) (n : D.Index)
    (B : Set (Fin (Width (D.profile n)) → Row k)) (hBmeas : MeasurableSet B) (hBT : B ⊆ T.event n)
    (g : Row (Fintype.card ↑(classPos P p (k+1) (P.outputClass k))) → ℝ)
    (hm : Measurable g) (s : ℕ) (r : ℝ) (hr : 0 < r) (M₀ : ℝ)
    (hM : ∀ E ∈ B, (∀ i, MemLp (windowConditionalTest (D := D) (P := P) (p := p) (v := v)
      (P.outputClass k) g n E i) (4*s+4 : ℕ) (gaussianReal 0 1)) ∧
        winAvg ((D.profile n).1 (P.outputClass k)) (fun i => ∫ z,
          |windowConditionalTest (D := D) (P := P) (p := p) (v := v) (P.outputClass k) g n E i z| ^ (4*s+4)
          ∂gaussianReal 0 1) ≤ M₀) :
    Limits.weightLaw (Width (D.profile n)) (k+1) (initCol ⁻¹' B ∩ {E | r ≤
      |winAvg ((D.profile n).1 (P.outputClass k)) (fun i =>
        g (pick (classPos P p (k+1) (P.outputClass k)) (familyResampled (P := P) (v := v) D n E i))) -
        windowConditionalMean (D := D) (P := P) (p := p) (v := v) (P.outputClass k) g n (initCol E)|}) ≤
      ENNReal.ofReal (concG s M₀ r) / (minDim (D.profile n).1 : ℝ≥0∞)^s := by
  let X : GenX.InMap := P.paddedWith v (D.profile n) (D.seed n)
  let X' : GenX.InMap := clipInput X K
  let J := sameBasis P p k
  let U := oppBasis P p k
  let f := g ∘ pick (classPos P p (k+1) (P.outputClass k))
  let w := (D.profile n).1 (P.outputClass k)
  have hX : GenX.Meas X' := measurable_clip_padded_with (v := v) hB (D.profile n) (D.seed n)
  have hJ : ∀ j ∈ J, j < k ∧ cls P.mat P.tr j = cls P.mat P.tr k :=
    fun j hj => ⟨(mem_retained_iff.1 hj).1, (mem_retained_iff.1 hj).2.1⟩
  have hU : ∀ j ∈ U, j < k ∧ cls P.mat P.tr j = oppClass P.mat P.tr k :=
    fun j hj => ⟨(mem_retained_iff.1 hj).1, (mem_retained_iff.1 hj).2.1⟩
  have hf : Measurable f := hm.comp (measurable_pi_iff.2 fun _ => measurable_pi_apply _)
  have hOld : GenX.resGen P.mat P.tr X' (n := Width (D.profile n)) k = GenX.resGen P.mat P.tr X k :=
    clip_resampling _ _ X K (Width (D.profile n)) k hk.le
  have hNew : GenX.resGen P.mat P.tr X' (n := Width (D.profile n)) (k+1) = familyResampled (P := P) (v := v) D n :=
    clip_resampling _ _ X K (Width (D.profile n)) (k+1) (Nat.succ_le_iff.2 hk)
  have hXin (E : Fin (Width (D.profile n)) → Row k) : GenX.xin X' (GenX.resGen P.mat P.tr X' k E) =
      GenX.xin X (GenX.resGen P.mat P.tr X k E) := by rw [hOld]; exact clip_xin X hk _
  have hTest (E : Fin (Width (D.profile n)) → Row k) (i : Fin (Width (D.profile n))) (z : ℝ) :
      condF P.mat P.tr X' J U f E i z =
        windowConditionalTest (D := D) (P := P) (p := p) (v := v) (P.outputClass k) g n E i z := by
    unfold condF condMean condScale
    rw [hXin E,hOld]
    rfl
  have hGood (E : Fin (Width (D.profile n)) → Row k) (hE : E ∈ B) : GoodPrefix P.mat P.tr X' J U E := by
    simpa only [GoodPrefix, hXin] using T.fullBasis n E (hBT hE)
  have hLev (E : Fin (Width (D.profile n)) → Row k) (hE : E ∈ B) (i : Fin (Width (D.profile n))) :
      projU (GenX.xin X' (GenX.resGen P.mat P.tr X' k E)) U i i ≤ 1/2 := by
    rw [hXin E]
    exact T.leverage n E (hBT hE) i
  have ht := cond_fluct_le (Mb := M₀) (r := w) hX hBmeas hJ hU hGood hLev hf s
    (fun E hE i _ => by
      rw [show condF P.mat P.tr X' J U f E i = _ from funext (hTest E i)]
      exact (hM E hE).1 i)
    hr (le_outerWidth (D.profile n).1 (P.outputClass k)) (fun E hE => by
      simpa only [hTest] using (hM E hE).2)
  have hw : (0 : ℝ) < w := Nat.cast_pos.2 ((D.profile n).2 _)
  have hb : ENNReal.ofReal (concG s M₀ r / (w : ℝ)^s) ≤
      ENNReal.ofReal (concG s M₀ r) / (minDim (D.profile n).1 : ℝ≥0∞)^s := by
    rw [ENNReal.ofReal_div_of_pos (pow_pos hw _), ENNReal.ofReal_pow hw.le, ENNReal.ofReal_natCast]
    exact ENNReal.div_le_div_left (pow_le_pow_left' (by exact_mod_cast minDim_le (D.profile n).1 (P.outputClass k)) _) _
  exact (by
    simpa only [winAvg_sub, hNew, condK, hTest, f, Function.comp_apply, windowConditionalMean] using
      (ht.trans hb))

end TensorEngine.BorelFeedback.VarDim
