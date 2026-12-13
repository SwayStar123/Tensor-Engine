import TensorEngine.Proofs.BorelFeedback.Gaussian
import TensorEngine.Proofs.BorelFeedback.EnvelopeAlgebra
import TensorEngine.Proofs.BorelFeedback.ConditionalGaussianMoment

open Set Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable
variable {k d e l : ℕ}

/-- The joint Borel Gaussian integral with a fixed nondegenerate scale. -/
lemma measurable_window_smooth {g : Row (d+1) → ℝ} (hg : Measurable g) (s : ℝ) :
    Measurable fun u : Row d × ℝ =>
      smooth (fun z => g (Fin.snoc z.1 z.2)) u.1 u.2 s := by
  have h : Measurable (fun x : (Row d × ℝ) × ℝ =>
      g (Fin.snoc x.1.1 (x.1.2 + s*x.2))) :=
    hg.comp ((measurable_snoc d).comp ((measurable_fst.comp measurable_fst).prodMk
      ((measurable_snd.comp measurable_fst).add (measurable_const.mul measurable_snd))))
  exact h.stronglyMeasurable.integral_prod_right'.measurable

lemma smoothConstant_nonneg' {A lo hi : ℝ} (hA : 0 ≤ A) (hlo : 0 < lo) (hhi : 0 ≤ hi) (d : ℕ) :
    0 ≤ smoothConstant A d lo hi := by
  unfold smoothConstant
  exact mul_nonneg (div_nonneg (by positivity) hlo.le) (integral_nonneg fun _ => by positivity)

/-- When the finite regression error is small relative to the active feature
    energy, the smoothing error is a small coefficient times one higher power. -/
lemma window_smooth_error_le {f : Row d × ℝ → ℝ} (hf : Measurable f) {A : ℝ} (p : ℕ)
    (hA : 0 ≤ A) (hF : ∀ u y, |f (u,y)| ≤ A*(1+‖u‖+|y|)^p)
    {lo hi s s₀ K₁ K₂ δ E : ℝ} (hlo : 0 < lo) (hhi : 0 ≤ hi)
    (hs : s ∈ Set.Icc lo hi) (hs₀ : s₀ ∈ Set.Icc lo hi)
    (h₁ : 0 ≤ K₁) (h₂ : 0 ≤ K₂) (hδ : 0 ≤ δ) (hδ₁ : δ ≤ 1) (hE : 1 ≤ E)
    (u : Row d) (a a₀ : ℝ) (hu : ‖u‖ ≤ E) (ha₀ : |a₀| ≤ K₂*E)
    (ha : |a-a₀| ≤ δ*K₁*E) (hσ : |s-s₀| ≤ 2*δ) :
    |smooth f u a s - smooth f u a₀ s₀| ≤
      δ*(smoothConstant A p lo hi*(K₁+2)*(2^p+K₂^p+K₁^p+1))*E^(p+1) := by
  have hGa := gaussian_density_path hf p hF hlo hs hs₀ u a a₀
  have hS := smoothConstant_nonneg' hA hlo hhi p
  have hE₀ : 0 ≤ E := zero_le_one.trans hE
  have hE' : 1 ≤ E^p := one_le_pow₀ hE
  have hL : |a-a₀|+|s-s₀| ≤ δ*(K₁+2)*E := by
    nlinarith [mul_nonneg hδ (sub_nonneg.2 hE)]
  have ha' : |a-a₀| ≤ K₁*E := ha.trans ((mul_le_mul_of_nonneg_right hδ₁ h₁).trans_eq
    (by simp only [one_mul]) |> fun h => mul_le_mul_of_nonneg_right h hE₀)
  have hu' : (1+‖u‖)^p ≤ 2^p*E^p := by
    rw [← mul_pow]
    exact pow_le_pow_left₀ (by positivity) (by linarith) _
  have ha₀' : |a₀|^p ≤ K₂^p*E^p := by rw [← mul_pow]; exact pow_le_pow_left₀ (abs_nonneg _) ha₀ _
  have hd' : |a-a₀|^p ≤ K₁^p*E^p := by rw [← mul_pow]; exact pow_le_pow_left₀ (abs_nonneg _) ha' _
  have hR : (1+‖u‖)^p+|a₀|^p+|a-a₀|^p+1 ≤ (2^p+K₂^p+K₁^p+1)*E^p := by
    nlinarith
  refine hGa.trans ((mul_le_mul (mul_le_mul_of_nonneg_left hL hS) hR (by positivity) (by positivity)).trans_eq ?_)
  rw [pow_succ]
  ring

/-- Smooth in the innovation, not in the retained coordinates. H2(b) for
    the mean passes through a Gaussian kernel with a polynomial density derivative. -/
lemma smooth_window_oscillation {μ : Measure (Row k)} (hμ : PolyMoments μ)
    (A : Row k →L[ℝ] Row e) (θ : Row l) (Q : Row k →L[ℝ] Row d)
    (hQ : ∀ u, ‖Q u‖ ≤ ‖u‖)
    {g : Row (d+1) → ℝ} (hgm : Measurable g) (hgp : PolyBounded g)
    {a : (Row k × Row e) × Row l → ℝ} (ha : H2b μ A θ a) {s : ℝ} (hs : 0 < s) :
    H2b μ A θ (fun x => smooth (fun z => g (Fin.snoc z.1 z.2)) (Q x.1.1) (a x) s) := by
  obtain ⟨r₀,B,p,N,D,hO⟩ := ha
  obtain ⟨C,hC,q,hg⟩ := hgp.exists_nonneg
  let r := min 1 r₀
  have hr : 0 < r := lt_min one_pos hO.envelope.positive
  let s₀ := s/2
  have hs₀ : 0 < s₀ := half_pos hs
  have hs' : s ∈ Set.Icc s₀ s := ⟨by dsimp [s₀]; linarith,le_rfl⟩
  let F (z : Row d × ℝ) := g (Fin.snoc z.1 z.2)
  have hFm : Measurable F := hgm.comp (measurable_snoc d)
  have hF (u : Row d) (z : ℝ) : |F (u,z)| ≤ C*(1+‖u‖+|z|)^q := by
    refine (hg _).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ _) hC)
    linarith [Limits.norm_snoc_le u z]
  have hB : 0 ≤ B := by
    exact (abs_nonneg _).trans (by simpa using hO.growth 0 0 θ (by simpa using hO.envelope.positive.le))
  let M := B*(2+‖A‖)^p
  have hM : 0 ≤ M := by dsimp [M]; positivity
  let S := smoothConstant C q s₀ s
  have hS : 0 ≤ S := smoothConstant_nonneg' hC hs₀ hs.le q
  let W := S*(1+M^q+(2*M)^q+1)
  have hW : 0 ≤ W := by dsimp [W]; positivity
  let m := (p+1)*q
  let F' (x : (Row k × Row e) × Row l) := smooth F (Q x.1.1) (a x) s
  let J := ∫ z : ℝ, (1+|z|)^q ∂gaussianReal 0 1
  have hJ : 0 ≤ J := integral_nonneg fun _ => by positivity
  let L := 1+B+s
  have hL : 0 ≤ L := by dsimp [L]; positivity
  have hO' := hO.envelope.shrink hr (min_le_right _ _)
  have hEnv := envelope_radial_mul hμ hO' hW m
  refine ⟨r,C*L^q*J,m,N,fun δ u => W*(1+‖u‖)^m*D δ u,⟨?_,hEnv,hO.nullMeas,hO.null,?_,?_⟩⟩
  · exact (measurable_window_smooth hgm s).comp
      ((Q.continuous.measurable.comp (measurable_fst.comp measurable_fst)).prodMk hO.measurable)
  · intro u v t ht
    let U := 1+‖u‖+‖v‖
    have hU : 1 ≤ U := by dsimp [U]; linarith [norm_nonneg u,norm_nonneg v]
    have hpow : U ≤ U^(p+1) := by simpa only [pow_one] using pow_le_pow_right₀ hU (by omega : 1 ≤ p+1)
    have hpow' : U^p ≤ U^(p+1) := pow_le_pow_right₀ hU (Nat.le_succ _)
    have ha' := hO.growth u v t (ht.trans (min_le_right _ _))
    have hC' : conditionalMagnitude (Q u) (a ((u,v),t)) s ≤ L * U^(p+1) := by
      dsimp only [L,conditionalMagnitude]
      rw [abs_of_pos hs]
      nlinarith [hQ u,norm_nonneg v,one_le_pow₀ hU (n := p+1),
        mul_le_mul_of_nonneg_left hpow' hB,
        mul_le_mul_of_nonneg_left (one_le_pow₀ hU (n := p+1)) hs.le]
    have hInt := affine_snoc_test_moment_le hC hgm hg (Q u) (a ((u,v),t)) s 1
    simp only [pow_one,mul_one] at hInt
    apply abs_integral_le_integral_abs.trans (hInt.trans ?_)
    calc
      _ ≤ C*(L*U^(p+1))^q*J := mul_le_mul_of_nonneg_right
        (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (conditionalMagnitude_nonneg _ _ _) hC' _) hC) hJ
      _ = _ := by dsimp only [U,m]; rw [mul_pow,← pow_mul]; ring
  · intro δ hδ hδr u hu v t hv ht
    let w := 1+‖u‖
    have hw : 1 ≤ w := by dsimp [w]; linarith [norm_nonneg u]
    let a₁ := a ((u,v),t)
    let a₀ := a ((u,A u),θ)
    have hv₀ : ‖v‖ ≤ ‖A‖*‖u‖+1 := calc
      _ ≤ ‖v-A u‖ + ‖A u‖ := by simpa only [sub_add_cancel] using norm_add_le (v-A u) (A u)
      _ ≤ _ := by linarith [hv.trans (hδr.trans (min_le_left _ _)),A.le_opNorm u]
    have hb₀ : ‖A u‖ ≤ ‖A‖*‖u‖+1 := (A.le_opNorm _).trans (le_add_of_nonneg_right zero_le_one)
    have hQw : 1+‖Q u‖ ≤ w := by dsimp only [w]; linarith [hQ u]
    have hab (y : Row e) (hy : ‖y‖ ≤ ‖A‖*‖u‖+1) (x : Row l) (hx : ‖x-θ‖ ≤ r₀) :
        |a ((u,y),x)| ≤ M*w^p := by
      refine (hO.growth u y x hx).trans ?_
      have hnorm : 1+‖u‖+‖y‖ ≤ (2+‖A‖)*w := by dsimp [w]; nlinarith [norm_nonneg A]
      dsimp only [M]
      rw [mul_assoc,← mul_pow]
      exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hnorm _) hB
    have h₁ := hab v hv₀ t (ht.trans (hδr.trans (min_le_right _ _)))
    have h₀ := hab (A u) hb₀ θ (by simpa using hO.envelope.positive.le)
    have hd₁ : |a₁-a₀| ≤ 2*M * w^p :=
      (abs_sub _ _).trans (by change _ ≤ _ at h₁ h₀; nlinarith)
    have hδ₀ := hO.osc δ hδ (hδr.trans (min_le_right _ _)) u hu v t hv ht
    have hδD : 0 ≤ D δ u := (abs_nonneg _).trans hδ₀
    have hwq : w^q ≤ w^m := pow_le_pow_right₀ hw (by
      simpa only [one_mul] using Nat.mul_le_mul_right q (show 1 ≤ p+1 by omega))
    have hwp : w^(p*q) ≤ w^m := pow_le_pow_right₀ hw (Nat.mul_le_mul_right q (Nat.le_succ _))
    have hB' : (1+‖Q u‖)^q+|a₀|^q+|a₁-a₀|^q+1 ≤ (1+M^q+(2*M)^q+1)*w^m := by
      have he₀ : |a₀|^q ≤ M^q*w^m := by
        refine (pow_le_pow_left₀ (abs_nonneg _) h₀ _).trans ?_
        rw [mul_pow,← pow_mul]
        exact mul_le_mul_of_nonneg_left hwp (pow_nonneg hM _)
      have he₁ : |a₁-a₀|^q ≤ (2*M)^q*w^m := by
        refine (pow_le_pow_left₀ (abs_nonneg _) hd₁ _).trans ?_
        rw [mul_pow,← pow_mul]
        exact mul_le_mul_of_nonneg_left hwp (by positivity)
      have heQ := (pow_le_pow_left₀ (by positivity) hQw q).trans hwq
      nlinarith [one_le_pow₀ hw (n := m)]
    have hGa := gaussian_density_path hFm q hF hs₀ hs' hs' (Q u) a₁ a₀
    simp only [sub_self,abs_zero,add_zero] at hGa
    refine hGa.trans ?_
    calc
      _ ≤ S * D δ u * ((1+M^q+(2*M)^q+1)*w^m) :=
        mul_le_mul (mul_le_mul_of_nonneg_left hδ₀ hS) hB'
          (by positivity) (mul_nonneg hS hδD)
      _ = _ := by dsimp only [W,w]; ring

end TensorEngine.BorelFeedback.VarDim
