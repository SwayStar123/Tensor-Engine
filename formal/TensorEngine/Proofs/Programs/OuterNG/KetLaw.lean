/- TP4b Def 2.6.5 [TP4b:1097-1130] fixes the kets' law. `KetClauses` states the Hat, Dot (Rem 2.6.6's normal
   equations) and OuterNonlin (iid copies as a product measure) clauses for random hats and kets on any probability
   space; eqn:dotket's E ∂ coefficients solve the normal equations when line k's x̃ unwinds smoothly through the hats
   (`HatClauses.normalEq_dotket`, Stein's lemma for a centred Gaussian vector `stein_isGaussian`). By induction over
   lines (`ketAgree_succ`), every ket is a.s. a common measurable map of the hats below it, and those hats have one
   Gaussian law. Lean's ket satisfies the clauses, so any solution has its joint law (`nexort_ket_law`) and Def 2.6.5's
   c̊ is the compiled limit (`ketLimit_iff`). -/
import TensorEngine.Proofs.Programs.OuterNG.Ket
import TensorEngine.Proofs.Programs.OuterNG.ScalarHistory
import TensorEngine.Proofs.Programs.Training.Law
import TensorEngine.Proofs.Programs.Measurable.GaussStein

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)
open Matrix
open scoped MatrixOrder

/-- **Stein's identity for a centred Gaussian vector**: E[z_t Φ(z)] = Σ_s E[z_t z_s] E[∂_sΦ(z)] for Φ differentiable
    and pseudo-Lipschitz; ν is N(0, I)'s image under the square root S of its second-moment matrix R. -/
theorem stein_isGaussian {m : ℕ} (ν : Measure (Fin m → ℝ)) [IsGaussian ν] (h0 : ∀ i, ∫ z, z i ∂ν = 0)
    {Φ : (Fin m → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hpl : PseudoLipschitz Φ L p) (hd : Differentiable ℝ Φ) (t : Fin m) :
    ∫ z, z t * Φ z ∂ν = ∑ s, (∫ z, z t * z s ∂ν) * ∫ z, fderiv ℝ Φ z (Pi.single s 1) ∂ν := by
  set R : Matrix (Fin m) (Fin m) ℝ := Matrix.of fun i j => ∫ z, z i * z j ∂ν
  have hmem (a : Fin m) : MemLp (fun z : Fin m → ℝ => z a) 2 ν :=
    IsGaussian.memLp_dual ν (ContinuousLinearMap.proj a) 2 (by simp)
  have hR : R.PosSemidef := by
    refine Matrix.posSemidef_iff_dotProduct_mulVec.2 ⟨?_, fun x => ?_⟩
    · ext i j
      simp only [R, Matrix.conjTranspose_apply, Matrix.of_apply, star_trivial, mul_comm]
    have hint (i j : Fin m) : Integrable (fun z : Fin m → ℝ => x i * z i * (x j * z j)) ν :=
      ((hmem i).const_mul (x i)).integrable_mul ((hmem j).const_mul (x j))
    have e : star x ⬝ᵥ (R *ᵥ x) = ∫ z, (∑ i, x i * z i) ^ 2 ∂ν := by
      simp_rw [sq, Finset.sum_mul_sum]
      rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => hint i j]
      simp only [dotProduct, Matrix.mulVec, star_trivial, R, Matrix.of_apply, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [integral_finsetSum _ fun j _ => hint i j]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [show x i * ((∫ z, z i * z j ∂ν) * x j) = ∫ z, x i * x j * (z i * z j) ∂ν by
        rw [integral_const_mul]
        ring]
      exact integral_congr_ae (ae_of_all _ fun z => by ring)
    rw [e]
    exact integral_nonneg fun z => sq_nonneg _
  set S := CFC.sqrt R
  have hS (a b : Fin m) : S b a = S a b := by
    have := (CFC.sqrt_nonneg R).isHermitian
    rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] at this
    simpa [S] using congrFun (congrFun this a) b
  have hSS : S * S = R := CFC.sqrt_mul_sqrt_self R hR.nonneg
  set G : (Fin m → ℝ) →L[ℝ] (Fin m → ℝ) := LinearMap.toContinuousLinearMap (Matrix.toLin' S)
  have hG (ξ : Fin m → ℝ) : G ξ = S *ᵥ ξ := rfl
  have hνG : ν = (stdPi m).map G := by
    have : IsGaussian ((stdPi m).map G) := by
      rw [← stdG_fin]
      infer_instance
    refine Training.gaussian_ext_fin _ _ (fun a => ?_) fun a b => ?_
    · rw [h0, integral_map G.continuous.aemeasurable (measurable_pi_apply a).aestronglyMeasurable]
      simp only [hG, Matrix.mulVec, dotProduct]
      rw [integral_finsetSum _ fun b _ =>
        Integrable.const_mul (μ := stdPi m) ((memLp_coord (A := Fin m) b).integrable one_le_two) _]
      refine (Finset.sum_eq_zero fun b _ => ?_).symm
      rw [integral_const_mul, show ∫ ξ : Fin m → ℝ, ξ b ∂stdPi m = 0 from
        (integral_stdPi_coord b (f := id) measurable_id).trans integral_id_gaussianReal, mul_zero]
    · have hmv : (stdPi m).map G = (multivariateGaussian 0 R).map WithLp.ofLp := by
        rw [Measurable.multivariateGaussian_eq_map_stdPi, Measure.map_map (by fun_prop) (by fun_prop)]
        rfl
      rw [hmv, covariance_map (measurable_pi_apply a).aestronglyMeasurable
        (measurable_pi_apply b).aestronglyMeasurable (by fun_prop)]
      refine Eq.trans ?_ (covariance_eval_multivariateGaussian hR a b).symm
      simp only [covariance, h0, sub_zero]
      rfl
  have hPG : PseudoLipschitz (fun ξ => Φ (G ξ)) _ p := Programs.PseudoLipschitz.comp_mv hpl S
  have hdG : Differentiable ℝ fun ξ => Φ (G ξ) := hd.comp G.differentiable
  have hfd (ξ v : Fin m → ℝ) : fderiv ℝ (fun ξ => Φ (G ξ)) ξ v = fderiv ℝ Φ (G ξ) (G v) := by
    rw [show (fun ξ => Φ (G ξ)) = Φ ∘ G from rfl, fderiv_comp ξ (hd _) G.differentiableAt, G.fderiv]
    rfl
  have hGe (a : Fin m) : G (Pi.single a 1) = ∑ s, S s a • Pi.single s 1 := by
    ext i
    simp [hG, Matrix.mulVec_single, Pi.single_apply]
  have hD (s : Fin m) : Integrable (fun ξ => fderiv ℝ Φ (G ξ) (Pi.single s 1)) (stdPi m) :=
    GenX.integrable_fderiv_comp_clm hpl G _
  have hRS (s : Fin m) : ∫ z, z t * z s ∂ν = (S * S) t s := by rw [hSS]; rfl
  simp_rw [hRS]
  have htΦ : Continuous fun z : Fin m → ℝ => z t * Φ z := (continuous_apply t).mul hpl.continuous
  rw [hνG, integral_map G.continuous.aemeasurable htΦ.aestronglyMeasurable]
  simp_rw [integral_map G.continuous.aemeasurable (measurable_fderiv_apply_const ℝ Φ _).aestronglyMeasurable]
  calc ∫ ξ, G ξ t * Φ (G ξ) ∂stdPi m = ∑ a, S t a * ∫ ξ, ξ a * Φ (G ξ) ∂stdPi m := by
        simp only [hG, Matrix.mulVec, dotProduct, Finset.sum_mul]
        rw [integral_finsetSum _ fun a _ => ((GenX.integrable_coord_mul_pl a hPG).const_mul (S t a)).congr
          (ae_of_all _ fun ξ => by simp only [hG]; ring)]
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [← integral_const_mul]
        exact integral_congr_ae (ae_of_all _ fun ξ => by ring)
    _ = ∑ a, S t a * ∑ s, S s a * ∫ ξ, fderiv ℝ Φ (G ξ) (Pi.single s 1) ∂stdPi m := by
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [stein_stdPi_pl a hPG hdG]
        simp_rw [hfd, hGe, map_sum, map_smul, smul_eq_mul]
        rw [integral_finsetSum _ fun s _ => (hD s).const_mul _]
        simp_rw [integral_const_mul]
    _ = ∑ s, (S * S) t s * ∫ ξ, fderiv ℝ Φ (G ξ) (Pi.single s 1) ∂stdPi m := by
        simp_rw [Finset.mul_sum, Matrix.mul_apply, Finset.sum_mul]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun a _ => ?_
        rw [hS a s]
        ring

end TensorEngine.Programs

namespace TensorEngine.Programs.OuterAS

open scoped Classical
open Limits (PseudoLipschitz)

variable {M V d : ℕ} (P : PrimitiveProgram M V d) (c : Fin d → ℝ) {K : ℕ}

/-- The ket row of the first k lines in `Outer.rowF`'s layout: G-var kets z, then register kets h. -/
private def preRow (k : ℕ) (hk : k ≤ K) (z h : Fin K → ℝ) : Fin (k + k) → ℝ :=
  Fin.append (fun j : Fin k => z (j.castLE hk)) fun j => h (j.castLE hk)

/-- x̃ᵏ = σ_k H_k, the vector line k multiplies. -/
abbrev PrimitiveProgram.xt (h : Fin K → ℝ) (k : Fin K) : ℝ := P.encoded.scale k * h k

variable {Ω : Type*} [MeasurableSpace Ω]

/-- Hat (eqn:hatketcovar) for random hats ẑ and register kets H: jointly Gaussian and centred,
    E ẑ_i ẑ_j = [same symbol] E x̃ⁱ x̃ʲ. -/
structure PrimitiveProgram.HatClauses (μ : Measure Ω) (zh H : Ω → Fin K → ℝ) : Prop where
  hat : HasGaussianLaw zh μ
  hat_mean : ∀ k, ∫ ω, zh ω k ∂μ = 0
  hat_cov : ∀ i j, ∫ ω, zh ω i * zh ω j ∂μ =
    if (P.step i).symbol = (P.step j).symbol then ∫ ω, P.xt (H ω) i * P.xt (H ω) j ∂μ else 0

/-- Rem 2.6.6's normal equations of line k: Σ_t' a_t' E x̃ᵗ x̃ᵗ' = E ẑ_t x̃ᵏ over its earlier transposed uses t, t'. -/
def PrimitiveProgram.KetNormalEq (μ : Measure Ω) (zh H : Ω → Fin K → ℝ) (k : Fin K) (a : Fin k → ℝ) : Prop :=
  ∀ t : Fin k, P.Opp t k → ∑ t' : Fin k, (if P.Opp t' k then a t' *
    ∫ ω, P.xt (H ω) (t.castLE k.isLt.le) * P.xt (H ω) (t'.castLE k.isLt.le) ∂μ else 0) =
      ∫ ω, zh ω (t.castLE k.isLt.le) * P.xt (H ω) k ∂μ

/-- Z_k = ẑ_k + Σ_t a_t x̃ᵗ a.s., over line k's earlier transposed uses t. -/
def PrimitiveProgram.KetDotSum (μ : Measure Ω) (zh Z H : Ω → Fin K → ℝ) (k : Fin K) (a : Fin k → ℝ) : Prop :=
  ∀ᵐ ω ∂μ, Z ω k = zh ω k + ∑ t : Fin k, if P.Opp t k then a t * P.xt (H ω) (t.castLE k.isLt.le) else 0

/-- Dot (Rem 2.6.6): a solution a of line k's normal equations gives Z_k = ẑ_k + Σ_t a_t x̃ᵗ a.s. -/
def PrimitiveProgram.DotClause (μ : Measure Ω) (zh Z H : Ω → Fin K → ℝ) (k : Fin K) : Prop :=
  ∃ a, P.KetNormalEq μ zh H k a ∧ P.KetDotSum μ zh Z H k a

/-- TP4b Def 2.6.5's clauses [TP4b:1097-1130] for random hats ẑ, G-var kets Z and register kets H of lines < K. -/
structure PrimitiveProgram.KetClauses (μ : Measure Ω) (zh Z H : Ω → Fin K → ℝ) : Prop
    extends P.HatClauses μ zh H where
  dot : ∀ k, P.DotClause μ zh Z H k
  /-- OuterNonlin: H_k = f(row), f(y) = E ψ_k(y; r iid copies of the row). -/
  outer : ∀ k : Fin K, ∀ᵐ ω ∂μ, H ω k = ∫ w, P.lineKernel c k (preRow k k.isLt.le (Z ω) (H ω)) w
    ∂Measure.pi fun _ => μ.map fun ω => preRow k k.isLt.le (Z ω) (H ω)

private lemma PrimitiveProgram.opp_symbol {t s k : ℕ} (ht : P.Opp t k) :
    (P.step t).symbol = (P.step s).symbol ↔ P.Opp s k := by
  obtain ⟨w, b, hk, htt⟩ := ht
  refine ⟨fun h => ⟨w, b, hk, h.symm.trans htt⟩, fun ⟨w', b', hk', hs⟩ => ?_⟩
  rw [hk] at hk'
  obtain ⟨rfl, rfl⟩ : w = w' ∧ b = b' := by simpa using hk'
  rw [htt, hs]

variable {P} in
/-- **eqn:dotket gives Rem 2.6.6** [TP4b:1147-1170]: if line k's x̃ is a.s. a differentiable pseudo-Lipschitz map Φ of
    the hats below k, eqn:dotket's coefficients a_t = E ∂_tΦ solve line k's normal equations (Stein's lemma). -/
theorem PrimitiveProgram.HatClauses.normalEq_dotket {μ : Measure Ω} [IsProbabilityMeasure μ] {zh H : Ω → Fin K → ℝ}
    (h : P.HatClauses μ zh H) (k : Fin K) {Φ : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hpl : PseudoLipschitz Φ L p)
    (hd : Differentiable ℝ Φ) (hΦ : ∀ᵐ ω ∂μ, P.xt (H ω) k = Φ fun j => zh ω (j.castLE k.isLt.le)) :
    P.KetNormalEq μ zh H k fun t => ∫ ω, fderiv ℝ Φ (fun j => zh ω (j.castLE k.isLt.le)) (Pi.single t 1) ∂μ := by
  set Y : Ω → Fin k → ℝ := fun ω j => zh ω (j.castLE k.isLt.le)
  have hY : HasGaussianLaw Y μ :=
    h.hat.map_fun (ContinuousLinearMap.pi fun j : Fin k => ContinuousLinearMap.proj (j.castLE k.isLt.le))
  have := hY.isGaussian_map
  have hm := hY.aemeasurable
  have hst := stein_isGaussian (μ.map Y) (fun i => by
      rw [integral_map hm (measurable_pi_apply i).aestronglyMeasurable]
      exact h.hat_mean _) hpl hd
  intro t ht
  have e := hst t
  have htΦ : Continuous fun z : Fin k → ℝ => z t * Φ z := (continuous_apply t).mul hpl.continuous
  have hts (s : Fin k) : Continuous fun z : Fin k → ℝ => z t * z s := (continuous_apply t).mul (continuous_apply s)
  rw [integral_map hm htΦ.aestronglyMeasurable] at e
  simp_rw [integral_map hm (hts _).aestronglyMeasurable,
    integral_map hm (measurable_fderiv_apply_const ℝ Φ _).aestronglyMeasurable] at e
  have hx : ∫ ω, zh ω (t.castLE k.isLt.le) * P.xt (H ω) k ∂μ = ∫ ω, Y ω t * Φ (Y ω) ∂μ :=
    integral_congr_ae (hΦ.mono fun ω hω => by dsimp only; rw [hω])
  rw [hx, e]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [h.hat_cov]
  simp only [Fin.val_castLE, P.opp_symbol ht]
  split_ifs <;> ring

/-- The hats of the lines below l, zero elsewhere. -/
private def hatTrunc (K l : ℕ) : (Fin K → ℝ) →L[ℝ] Fin K → ℝ :=
  ContinuousLinearMap.pi fun i => if (i : ℕ) < l then ContinuousLinearMap.proj i else 0

private lemma hatTrunc_apply {l : ℕ} (u : Fin K → ℝ) (i : Fin K) :
    hatTrunc K l u i = if (i : ℕ) < l then u i else 0 := by
  by_cases h : (i : ℕ) < l <;> simp [hatTrunc, h]

private lemma hatTrunc_hatTrunc {l m : ℕ} (h : l ≤ m) (u : Fin K → ℝ) :
    hatTrunc K l (hatTrunc K m u) = hatTrunc K l u :=
  funext fun i => by
    simp only [hatTrunc_apply]
    by_cases hi : (i : ℕ) < l
    · simp [hi, hi.trans_le h]
    · simp [hi]

private lemma hatTrunc_self (u : Fin K → ℝ) : hatTrunc K K u = u :=
  funext fun i => by simp [hatTrunc_apply]

variable {μ : Measure Ω} {zh : Ω → Fin K → ℝ}

private lemma aemeasurable_hatTrunc (l : ℕ) (hz : AEMeasurable zh μ) : AEMeasurable (fun ω => hatTrunc K l (zh ω)) μ :=
  (hatTrunc K l).continuous.measurable.comp_aemeasurable hz

/-- A measurable map of the hats below l is pushed forward from their law. -/
private lemma map_hatTrunc {β : Type*} [MeasurableSpace β] {l : ℕ} {G : (Fin K → ℝ) → β} (hG : Measurable G)
    (hGl : ∀ u, G (hatTrunc K l u) = G u) (hz : AEMeasurable zh μ) :
    μ.map (fun ω => G (zh ω)) = (μ.map fun ω => hatTrunc K l (zh ω)).map G := by
  rw [AEMeasurable.map_map_of_aemeasurable hG.aemeasurable (aemeasurable_hatTrunc l hz)]
  simp only [Function.comp_def, hGl]

private lemma integral_hatTrunc {l : ℕ} {F : (Fin K → ℝ) → ℝ} (hF : Measurable F) (hFl : ∀ u, F (hatTrunc K l u) = F u)
    (hz : AEMeasurable zh μ) : ∫ ω, F (zh ω) ∂μ = ∫ u, F u ∂μ.map fun ω => hatTrunc K l (zh ω) := by
  rw [integral_map (aemeasurable_hatTrunc l hz) hF.aestronglyMeasurable]
  simp only [hFl]

private lemma integrable_hatTrunc {l : ℕ} {F : (Fin K → ℝ) → ℝ} (hF : Measurable F)
    (hFl : ∀ u, F (hatTrunc K l u) = F u) (hz : AEMeasurable zh μ) :
    Integrable (fun ω => F (zh ω)) μ ↔ Integrable F (μ.map fun ω => hatTrunc K l (zh ω)) := by
  rw [integrable_map_measure hF.aestronglyMeasurable (aemeasurable_hatTrunc l hz)]
  simp only [Function.comp_def, hFl]

variable {P c} {Z H : Ω → Fin K → ℝ}

private lemma PrimitiveProgram.KetClauses.hatTrunc_mean (h : P.KetClauses c μ zh Z H) (l : ℕ) (a : Fin K) :
    ∫ ω, hatTrunc K l (zh ω) a ∂μ = 0 := by
  simp only [hatTrunc_apply]
  split_ifs
  · exact h.hat_mean a
  · exact integral_zero _ _

private lemma PrimitiveProgram.KetClauses.hatTrunc_cov (h : P.KetClauses c μ zh Z H) (l : ℕ) (a b : Fin K) :
    cov[fun z => z a, fun z => z b; μ.map fun ω => hatTrunc K l (zh ω)] =
      if (a : ℕ) < l ∧ (b : ℕ) < l ∧ (P.step a).symbol = (P.step b).symbol then
        ∫ ω, P.xt (H ω) a * P.xt (H ω) b ∂μ else 0 := by
  rw [covariance_map (measurable_pi_apply a).aestronglyMeasurable (measurable_pi_apply b).aestronglyMeasurable
    (aemeasurable_hatTrunc l h.hat.aemeasurable)]
  simp only [covariance, Function.comp_def, hatTrunc_apply]
  by_cases ha : (a : ℕ) < l <;> by_cases hb : (b : ℕ) < l <;> simp [ha, hb, h.hat_mean, h.hat_cov]

/-- Rem 2.6.6: two solutions of the normal equations differ by a combination of zero second moment. -/
private lemma integral_sq_normal {m : ℕ} (S : Fin m → Prop) {X : Fin m → Ω → ℝ} (hX : ∀ t, MemLp (X t) 2 μ)
    (δ : Fin m → ℝ) (h : ∀ t, S t → ∑ t', (if S t' then δ t' * ∫ ω, X t ω * X t' ω ∂μ else 0) = 0) :
    ∫ ω, (∑ t, if S t then δ t * X t ω else 0) ^ 2 ∂μ = 0 := by
  have hint (t t' : Fin m) : Integrable (fun ω => (if S t then δ t * X t ω else 0) *
      (if S t' then δ t' * X t' ω else 0)) μ := by
    by_cases ht : S t <;> by_cases ht' : S t' <;> simp only [ht, ht', ite_true, ite_false, zero_mul, mul_zero]
    · exact ((hX t).const_mul (δ t)).integrable_mul ((hX t').const_mul (δ t'))
    all_goals exact integrable_zero _ _ _
  simp_rw [sq, Finset.sum_mul_sum]
  rw [integral_finsetSum _ fun t _ => integrable_finsetSum _ fun t' _ => hint t t']
  refine Finset.sum_eq_zero fun t _ => ?_
  rw [integral_finsetSum _ fun t' _ => hint t t']
  by_cases ht : S t
  · calc _ = δ t * ∑ t', (if S t' then δ t' * ∫ ω, X t ω * X t' ω ∂μ else 0) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun t' _ => ?_
          by_cases ht' : S t' <;> simp only [ht, ht', ite_true, ite_false, mul_zero, integral_zero]
          rw [← integral_const_mul, ← integral_const_mul]
          exact integral_congr_ae (ae_of_all _ fun ω => by ring)
      _ = 0 := by rw [h t ht, mul_zero]
  · simp [ht]

/-- The kets of the lines below k are a.s. the maps gZ, gH of the hats. -/
private def KetRep (k : ℕ) (gZ gH : Fin K → (Fin K → ℝ) → ℝ) (μ : Measure Ω) (zh Z H : Ω → Fin K → ℝ) : Prop :=
  ∀ j : Fin K, (j : ℕ) < k → (∀ᵐ ω ∂μ, Z ω j = gZ j (zh ω)) ∧ ∀ᵐ ω ∂μ, H ω j = gH j (zh ω)

private lemma preRow_ae {k : ℕ} (hk : k ≤ K) {gZ gH : Fin K → (Fin K → ℝ) → ℝ} (hr : KetRep k gZ gH μ zh Z H) :
    ∀ᵐ ω ∂μ, preRow k hk (Z ω) (H ω) = preRow k hk (fun j => gZ j (zh ω)) fun j => gH j (zh ω) := by
  have hZ : ∀ᵐ ω ∂μ, ∀ j : Fin k, Z ω (j.castLE hk) = gZ (j.castLE hk) (zh ω) :=
    ae_all_iff.2 fun j => (hr _ j.isLt).1
  have hH : ∀ᵐ ω ∂μ, ∀ j : Fin k, H ω (j.castLE hk) = gH (j.castLE hk) (zh ω) :=
    ae_all_iff.2 fun j => (hr _ j.isLt).2
  filter_upwards [hZ, hH] with ω hZ hH
  simp only [preRow, hZ, hH]

private lemma append_ae {gZ gH : Fin K → (Fin K → ℝ) → ℝ} (hr : KetRep K gZ gH μ zh Z H) :
    (fun ω => (zh ω, Fin.append (Z ω) (H ω))) =ᵐ[μ]
      fun ω => (zh ω, Fin.append (fun j => gZ j (zh ω)) fun j => gH j (zh ω)) := by
  filter_upwards [ae_all_iff.2 fun j => (hr j j.isLt).1, ae_all_iff.2 fun j => (hr j j.isLt).2] with ω hZ hH
  rw [funext hZ, funext hH]

/-- Stage k of the induction: common hat maps, reading only the hats below k, give the kets below k in both
    systems, and those hats have one law. -/
private def KetAgree {Ω₁ Ω₂ : Type*} [MeasurableSpace Ω₁] [MeasurableSpace Ω₂] (k : ℕ) (μ₁ : Measure Ω₁)
    (zh₁ Z₁ H₁ : Ω₁ → Fin K → ℝ) (μ₂ : Measure Ω₂) (zh₂ Z₂ H₂ : Ω₂ → Fin K → ℝ) : Prop :=
  ∃ gZ gH : Fin K → (Fin K → ℝ) → ℝ, (∀ j, Measurable (gZ j) ∧ Measurable (gH j) ∧
      ∀ u, gZ j (hatTrunc K k u) = gZ j u ∧ gH j (hatTrunc K k u) = gH j u) ∧
    KetRep k gZ gH μ₁ zh₁ Z₁ H₁ ∧ KetRep k gZ gH μ₂ zh₂ Z₂ H₂ ∧
    μ₁.map (fun ω => hatTrunc K k (zh₁ ω)) = μ₂.map fun ω => hatTrunc K k (zh₂ ω)

section Unique

variable {Ω₁ Ω₂ : Type*} [MeasurableSpace Ω₁] [MeasurableSpace Ω₂] {μ₁ : Measure Ω₁} {μ₂ : Measure Ω₂}
  {zh₁ Z₁ H₁ : Ω₁ → Fin K → ℝ} {zh₂ Z₂ H₂ : Ω₂ → Fin K → ℝ}

/-- The hats below l have one law once the second moments of the x̃ below l agree. -/
private lemma hatTrunc_law (h₁ : P.KetClauses c μ₁ zh₁ Z₁ H₁) (h₂ : P.KetClauses c μ₂ zh₂ Z₂ H₂) (l : ℕ)
    (hm : ∀ a b : Fin K, (a : ℕ) < l → (b : ℕ) < l →
      ∫ ω, P.xt (H₁ ω) a * P.xt (H₁ ω) b ∂μ₁ = ∫ ω, P.xt (H₂ ω) a * P.xt (H₂ ω) b ∂μ₂) :
    μ₁.map (fun ω => hatTrunc K l (zh₁ ω)) = μ₂.map fun ω => hatTrunc K l (zh₂ ω) := by
  have := (h₁.hat.map_fun (hatTrunc K l)).isGaussian_map
  have := (h₂.hat.map_fun (hatTrunc K l)).isGaussian_map
  refine Training.gaussian_ext_fin _ _ (fun a => ?_) fun a b => ?_
  · rw [integral_map (aemeasurable_hatTrunc l h₁.hat.aemeasurable) (measurable_pi_apply a).aestronglyMeasurable,
      integral_map (aemeasurable_hatTrunc l h₂.hat.aemeasurable) (measurable_pi_apply a).aestronglyMeasurable,
      h₁.hatTrunc_mean, h₂.hatTrunc_mean]
  · rw [h₁.hatTrunc_cov, h₂.hatTrunc_cov]
    by_cases hab : (a : ℕ) < l ∧ (b : ℕ) < l ∧ (P.step a).symbol = (P.step b).symbol
    · simp only [hab, and_self, ite_true, hm a b hab.1 hab.2.1]
    · simp only [hab, ite_false]

private lemma ketAgree_zero [IsProbabilityMeasure μ₁] [IsProbabilityMeasure μ₂] :
    KetAgree 0 μ₁ zh₁ Z₁ H₁ μ₂ zh₂ Z₂ H₂ := by
  have h0 (u : Fin K → ℝ) : hatTrunc K 0 u = 0 := funext fun i => by simp [hatTrunc_apply]
  refine ⟨fun _ _ => 0, fun _ _ => 0, fun _ => ⟨measurable_const, measurable_const, fun _ => ⟨rfl, rfl⟩⟩,
    fun j hj => absurd hj (Nat.not_lt_zero _), fun j hj => absurd hj (Nat.not_lt_zero _), ?_⟩
  simp only [h0, Measure.map_const, measure_univ, one_smul]

/-- **The induction step over lines**: the clauses fix line k's register (OuterNonlin against the common row law),
    the hats up to k (Hat), and line k's G-var (Dot, any normal-equation solution). -/
private lemma ketAgree_succ [IsProbabilityMeasure μ₁] [IsProbabilityMeasure μ₂] (h₁ : P.KetClauses c μ₁ zh₁ Z₁ H₁)
    (h₂ : P.KetClauses c μ₂ zh₂ Z₂ H₂) (hL : ∀ k, MemLp (fun ω => H₁ ω k) 2 μ₁) (k : Fin K)
    (hk : KetAgree k μ₁ zh₁ Z₁ H₁ μ₂ zh₂ Z₂ H₂) : KetAgree (k + 1) μ₁ zh₁ Z₁ H₁ μ₂ zh₂ Z₂ H₂ := by
  obtain ⟨gZ, gH, hg, hr₁, hr₂, hlaw⟩ := hk
  have hz₁ := h₁.hat.aemeasurable
  have hz₂ := h₂.hat.aemeasurable
  have htr (F : (Fin K → ℝ) → ℝ) (hF : Measurable F) (hFl : ∀ u, F (hatTrunc K k u) = F u) :
      ∫ ω, F (zh₁ ω) ∂μ₁ = ∫ ω, F (zh₂ ω) ∂μ₂ := by
    rw [integral_hatTrunc hF hFl hz₁, integral_hatTrunc hF hFl hz₂, hlaw]
  -- OuterNonlin: H_k is f at the stage row, f integrating ψ_k against copies of the common row law.
  let R : (Fin K → ℝ) → Fin (k + k) → ℝ := fun u => preRow k k.isLt.le (fun j => gZ j u) fun j => gH j u
  have hRm : Measurable R := measurable_pi_iff.2 fun i => Fin.addCases
    (fun j => by simpa only [R, preRow, Fin.append_left] using (hg _).1)
    (fun j => by simpa only [R, preRow, Fin.append_right] using (hg _).2.1) i
  have hRl (u : Fin K → ℝ) : R (hatTrunc K k u) = R u := by simp only [R, (hg _).2.2]
  have hrow₁ : ∀ᵐ ω ∂μ₁, preRow k k.isLt.le (Z₁ ω) (H₁ ω) = R (zh₁ ω) := preRow_ae _ hr₁
  have hrow₂ : ∀ᵐ ω ∂μ₂, preRow k k.isLt.le (Z₂ ω) (H₂ ω) = R (zh₂ ω) := preRow_ae _ hr₂
  have hν : (μ₂.map fun ω => preRow k k.isLt.le (Z₂ ω) (H₂ ω)) = μ₁.map fun ω => preRow k k.isLt.le (Z₁ ω) (H₁ ω) := by
    rw [Measure.map_congr hrow₁, Measure.map_congr hrow₂, map_hatTrunc hRm hRl hz₁, map_hatTrunc hRm hRl hz₂, hlaw]
  let f : (Fin (k + k) → ℝ) → ℝ := fun y => ∫ w, P.lineKernel c k y w
    ∂Measure.pi fun _ => μ₁.map fun ω => preRow k k.isLt.le (Z₁ ω) (H₁ ω)
  have hfm : Measurable f := by
    obtain ⟨L, p, hpl⟩ := kernPL_at P.encoded c k
    exact (StronglyMeasurable.integral_prod_right (f := fun y w => P.lineKernel c k y w)
      (ν := Measure.pi fun _ : Fin (P.order k) => μ₁.map fun ω => preRow k k.isLt.le (Z₁ ω) (H₁ ω))
      hpl.continuous.stronglyMeasurable).measurable
  let gH' := Function.update gH k fun u => f (R u)
  have hgH' (j : Fin K) : Measurable (gH' j) ∧ ∀ u, gH' j (hatTrunc K k u) = gH' j u := by
    rcases eq_or_ne j k with rfl | hj
    · simp only [gH', Function.update_self]
      exact ⟨hfm.comp hRm, fun u => by rw [hRl]⟩
    · simp only [gH', Function.update_of_ne hj]
      exact ⟨(hg j).2.1, fun u => ((hg j).2.2 u).2⟩
  have hrH (j : Fin K) (hj : (j : ℕ) < k + 1) :
      (∀ᵐ ω ∂μ₁, H₁ ω j = gH' j (zh₁ ω)) ∧ ∀ᵐ ω ∂μ₂, H₂ ω j = gH' j (zh₂ ω) := by
    rcases eq_or_ne j k with rfl | hjk
    · simp only [gH', Function.update_self]
      refine ⟨?_, ?_⟩
      · filter_upwards [h₁.outer j, hrow₁] with ω h1 h2
        rw [h1, h2]
      · filter_upwards [h₂.outer j, hrow₂] with ω h1 h2
        rw [h1, h2, hν]
    · have hjk' : (j : ℕ) < k := lt_of_le_of_ne (Nat.lt_succ_iff.1 hj) (Fin.val_ne_of_ne hjk)
      simp only [gH', Function.update_of_ne hjk]
      exact ⟨(hr₁ j hjk').2, (hr₂ j hjk').2⟩
  -- Hat: the second moments of x̃ up to line k, hence the hats up to line k, agree.
  have hxx (a b : Fin K) (ha : (a : ℕ) < k + 1) (hb : (b : ℕ) < k + 1) :
      ∫ ω, P.xt (H₁ ω) a * P.xt (H₁ ω) b ∂μ₁ = ∫ ω, P.xt (H₂ ω) a * P.xt (H₂ ω) b ∂μ₂ := by
    let F : (Fin K → ℝ) → ℝ := fun u => P.encoded.scale a * gH' a u * (P.encoded.scale b * gH' b u)
    have hF : Measurable F := ((hgH' a).1.const_mul _).mul ((hgH' b).1.const_mul _)
    calc ∫ ω, P.xt (H₁ ω) a * P.xt (H₁ ω) b ∂μ₁ = ∫ ω, F (zh₁ ω) ∂μ₁ := integral_congr_ae (by
          filter_upwards [(hrH a ha).1, (hrH b hb).1] with ω h1 h2
          simp only [PrimitiveProgram.xt, F, h1, h2])
      _ = ∫ ω, F (zh₂ ω) ∂μ₂ := htr F hF fun u => by simp only [F, (hgH' a).2, (hgH' b).2]
      _ = _ := integral_congr_ae (by
          filter_upwards [(hrH a ha).2, (hrH b hb).2] with ω h1 h2
          simp only [PrimitiveProgram.xt, F, h1, h2])
  -- Dot: system 2's normal equations are system 1's; two solutions differ by a null combination.
  have hzb (t : Fin k) : ∫ ω, zh₁ ω (t.castLE k.isLt.le) * P.xt (H₁ ω) k ∂μ₁ =
      ∫ ω, zh₂ ω (t.castLE k.isLt.le) * P.xt (H₂ ω) k ∂μ₂ := by
    let F : (Fin K → ℝ) → ℝ := fun u => u (t.castLE k.isLt.le) * (P.encoded.scale k * gH' k u)
    have hF : Measurable F := (measurable_pi_apply _).mul ((hgH' k).1.const_mul _)
    have hk1 := hrH k (Nat.lt_succ_self k)
    calc ∫ ω, zh₁ ω (t.castLE k.isLt.le) * P.xt (H₁ ω) k ∂μ₁ = ∫ ω, F (zh₁ ω) ∂μ₁ := integral_congr_ae (by
          filter_upwards [hk1.1] with ω h1
          simp only [PrimitiveProgram.xt, F, h1])
      _ = ∫ ω, F (zh₂ ω) ∂μ₂ := htr F hF fun u => by
          simp only [F, (hgH' k).2, hatTrunc_apply, Fin.val_castLE, t.isLt, ite_true]
      _ = _ := integral_congr_ae (by
          filter_upwards [hk1.2] with ω h1
          simp only [PrimitiveProgram.xt, F, h1])
  obtain ⟨a₁, hne₁, hZ₁⟩ := h₁.dot k
  obtain ⟨a₂, hne₂, hZ₂⟩ := h₂.dot k
  have hlt (t : Fin k) : ((t.castLE k.isLt.le : Fin K) : ℕ) < k + 1 := t.isLt.trans (Nat.lt_succ_self _)
  let δ := a₂ - a₁
  have hq : ∫ ω, (∑ t : Fin k, if P.Opp t k then δ t * P.xt (H₁ ω) (t.castLE k.isLt.le) else 0) ^ 2 ∂μ₁ = 0 :=
    integral_sq_normal (fun t : Fin k => P.Opp t k) (X := fun t ω => P.xt (H₁ ω) (t.castLE k.isLt.le))
      (fun t => (hL _).const_mul _) δ fun t ht => by
        calc
          _ = (∑ t' : Fin k, if P.Opp t' k then a₂ t' * ∫ ω, P.xt (H₁ ω) (t.castLE k.isLt.le) *
              P.xt (H₁ ω) (t'.castLE k.isLt.le) ∂μ₁ else 0) - ∑ t' : Fin k, if P.Opp t' k then a₁ t' *
              ∫ ω, P.xt (H₁ ω) (t.castLE k.isLt.le) * P.xt (H₁ ω) (t'.castLE k.isLt.le) ∂μ₁ else 0 := by
            rw [← Finset.sum_sub_distrib]
            refine Finset.sum_congr rfl fun t' _ => ?_
            split_ifs <;> simp [δ, sub_mul]
          _ = 0 := by
            rw [hne₁ t ht, sub_eq_zero, hzb t, ← hne₂ t ht]
            exact Finset.sum_congr rfl fun t' _ => by rw [hxx _ _ (hlt t) (hlt t')]
  let F : (Fin K → ℝ) → ℝ := fun u =>
    (∑ t : Fin k, if P.Opp t k then δ t * (P.encoded.scale (t.castLE k.isLt.le) * gH' (t.castLE k.isLt.le) u)
      else 0) ^ 2
  have hite (a : Fin k → ℝ) (t : Fin k) : Measurable fun u => if P.Opp t k then
      a t * (P.encoded.scale (t.castLE k.isLt.le) * gH' (t.castLE k.isLt.le) u) else 0 := by
    split_ifs
    exacts [((hgH' _).1.const_mul _).const_mul _, measurable_const]
  have hF : Measurable F := (Finset.measurable_sum _ fun t _ => hite δ t).pow_const 2
  have hFl (u : Fin K → ℝ) : F (hatTrunc K k u) = F u := by simp only [F, (hgH' _).2]
  have hall₁ : ∀ᵐ ω ∂μ₁, ∀ t : Fin k, H₁ ω (t.castLE k.isLt.le) = gH' (t.castLE k.isLt.le) (zh₁ ω) :=
    ae_all_iff.2 fun t => (hrH _ (hlt t)).1
  have hall₂ : ∀ᵐ ω ∂μ₂, ∀ t : Fin k, H₂ ω (t.castLE k.isLt.le) = gH' (t.castLE k.isLt.le) (zh₂ ω) :=
    ae_all_iff.2 fun t => (hrH _ (hlt t)).2
  have hF₁ : (fun ω => F (zh₁ ω)) =ᵐ[μ₁]
      fun ω => (∑ t : Fin k, if P.Opp t k then δ t * P.xt (H₁ ω) (t.castLE k.isLt.le) else 0) ^ 2 := by
    filter_upwards [hall₁] with ω h1
    simp only [F, PrimitiveProgram.xt, h1]
  have hint₂ : Integrable (fun ω => F (zh₂ ω)) μ₂ := by
    rw [integrable_hatTrunc hF hFl hz₂, ← hlaw, ← integrable_hatTrunc hF hFl hz₁]
    refine (MemLp.integrable_sq ?_).congr hF₁.symm
    refine memLp_finsetSum _ fun t _ => ?_
    by_cases ht : P.Opp t k
    · simpa only [ht, ite_true] using ((hL _).const_mul _).const_mul (δ t)
    · simp only [ht, ite_false]
      exact MemLp.zero
  have hzero : ∀ᵐ ω ∂μ₂, (∑ t : Fin k, if P.Opp t k then
      δ t * (P.encoded.scale (t.castLE k.isLt.le) * gH' (t.castLE k.isLt.le) (zh₂ ω)) else 0) = 0 := by
    have h0 : ∫ ω, F (zh₂ ω) ∂μ₂ = 0 := by rw [← htr F hF hFl, integral_congr_ae hF₁, hq]
    filter_upwards [(integral_eq_zero_iff_of_nonneg (fun ω => sq_nonneg _) hint₂).1 h0] with ω h
    exact pow_eq_zero_iff two_ne_zero |>.1 h
  let gZ' := Function.update gZ k fun u =>
    u k + ∑ t : Fin k, if P.Opp t k then a₁ t * (P.encoded.scale (t.castLE k.isLt.le) * gH' (t.castLE k.isLt.le) u)
      else 0
  have hk' (u : Fin K → ℝ) : hatTrunc K k (hatTrunc K (k + 1) u) = hatTrunc K k u :=
    hatTrunc_hatTrunc (Nat.le_succ k) u
  refine ⟨gZ', gH', fun j => ⟨?_, (hgH' j).1, fun u => ⟨?_, by rw [← (hgH' j).2, hk', (hgH' j).2]⟩⟩,
    fun j hj => ⟨?_, (hrH j hj).1⟩, fun j hj => ⟨?_, (hrH j hj).2⟩, hatTrunc_law h₁ h₂ (k + 1) hxx⟩
  · rcases eq_or_ne j k with rfl | hj
    · simp only [gZ', Function.update_self]
      exact (measurable_pi_apply _).add (Finset.measurable_sum _ fun t _ => hite a₁ t)
    · simp only [gZ', Function.update_of_ne hj]
      exact (hg j).1
  · rcases eq_or_ne j k with rfl | hj
    · simp only [gZ', Function.update_self, hatTrunc_apply, Nat.lt_succ_self, ite_true]
      simp only [← (hgH' _).2 u, ← (hgH' _).2 (hatTrunc K (j + 1) u), hk']
    · simp only [gZ', Function.update_of_ne hj]
      rw [← ((hg j).2.2 _).1, hk', ((hg j).2.2 u).1]
  · rcases eq_or_ne j k with rfl | hjk
    · simp only [gZ', Function.update_self]
      filter_upwards [hZ₁, hall₁] with ω h1 h2
      simp only [h1, PrimitiveProgram.xt, h2]
    · have hjk' : (j : ℕ) < k := lt_of_le_of_ne (Nat.lt_succ_iff.1 hj) (Fin.val_ne_of_ne hjk)
      simp only [gZ', Function.update_of_ne hjk]
      exact (hr₁ j hjk').1
  · rcases eq_or_ne j k with rfl | hjk
    · simp only [gZ', Function.update_self]
      filter_upwards [hZ₂, hall₂, hzero] with ω h1 h2 h3
      rw [h1]
      congr 1
      rw [← sub_eq_zero, ← Finset.sum_sub_distrib]
      refine Eq.trans (Finset.sum_congr rfl fun t _ => ?_) h3
      simp only [PrimitiveProgram.xt, h2 t]
      split_ifs
      · simp only [δ, Pi.sub_apply]
        ring
      · exact sub_self (0 : ℝ)
    · have hjk' : (j : ℕ) < k := lt_of_le_of_ne (Nat.lt_succ_iff.1 hj) (Fin.val_ne_of_ne hjk)
      simp only [gZ', Function.update_of_ne hjk]
      exact (hr₂ j hjk').1

/-- **The clauses fix the joint law** of hats and kets, given second moments of the registers in one system; the
    other system's joint row is then a.e. measurable. -/
private theorem ketClauses_law_eq [IsProbabilityMeasure μ₁] [IsProbabilityMeasure μ₂] (h₁ : P.KetClauses c μ₁ zh₁ Z₁ H₁)
    (h₂ : P.KetClauses c μ₂ zh₂ Z₂ H₂) (hL : ∀ k, MemLp (fun ω => H₁ ω k) 2 μ₁) :
    μ₁.map (fun ω => (zh₁ ω, Fin.append (Z₁ ω) (H₁ ω))) = μ₂.map (fun ω => (zh₂ ω, Fin.append (Z₂ ω) (H₂ ω))) ∧
      AEMeasurable (fun ω => (zh₂ ω, Fin.append (Z₂ ω) (H₂ ω))) μ₂ := by
  have hall : ∀ k ≤ K, KetAgree k μ₁ zh₁ Z₁ H₁ μ₂ zh₂ Z₂ H₂ := by
    intro k
    induction k with
    | zero => exact fun _ => ketAgree_zero
    | succ k ih => exact fun hk => ketAgree_succ h₁ h₂ hL ⟨k, hk⟩ (ih (Nat.le_of_succ_le hk))
  obtain ⟨gZ, gH, hg, hr₁, hr₂, hlaw⟩ := hall K le_rfl
  let G : (Fin K → ℝ) → (Fin K → ℝ) × (Fin (K + K) → ℝ) := fun u =>
    (u, Fin.append (fun j => gZ j u) fun j => gH j u)
  have hG : Measurable G := measurable_id.prodMk (measurable_pi_iff.2 fun i => Fin.addCases
    (fun j => by simpa only [Fin.append_left] using (hg j).1)
    (fun j => by simpa only [Fin.append_right] using (hg j).2.1) i)
  have hGl (u : Fin K → ℝ) : G (hatTrunc K K u) = G u := by rw [hatTrunc_self]
  refine ⟨?_, (hG.comp_aemeasurable h₂.hat.aemeasurable).congr (append_ae hr₂).symm⟩
  rw [Measure.map_congr (append_ae hr₁), Measure.map_congr (append_ae hr₂), map_hatTrunc hG hGl h₁.hat.aemeasurable,
    map_hatTrunc hG hGl h₂.hat.aemeasurable, hlaw]

end Unique

end TensorEngine.Programs.OuterAS

namespace TensorEngine.Programs.OuterNG

open OuterAS

variable {M V d : ℕ}

/-- Lean's ket row `P.encoded.ketRow c K K ξ`, ξ ~ N(0, I_K), satisfies Def 2.6.5's clauses (`nexort_ket_clauses`). -/
private lemma ketClauses_ket (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (K : ℕ) :
    ∃ zHat : (Fin K → ℝ) →L[ℝ] (Fin K → ℝ), P.KetClauses c (stdPi K) zHat
      (fun ξ k => P.encoded.ketRow c K K ξ (Fin.castAdd K k)) fun ξ k => P.encoded.ketRow c K K ξ (Fin.natAdd K k) := by
  obtain ⟨⟨zHat, ⟨hg, hm, hc, -⟩, hk⟩, hst, hout⟩ := nexort_ket_clauses P c K
  refine ⟨zHat, ⟨hg, hm, hc⟩, fun k => ?_, fun k => ?_⟩
  · obtain ⟨⟨a, ha⟩, hsum⟩ := (hk k).1
    exact ⟨a, ha, ae_of_all _ (hsum a ha)⟩
  · have hrow (ξ : Fin K → ℝ) : preRow k k.isLt.le (fun j => P.encoded.ketRow c K K ξ (Fin.castAdd K j))
        (fun j => P.encoded.ketRow c K K ξ (Fin.natAdd K j)) = P.encoded.ketRow c K k fun i => ξ (i.castLE k.isLt.le) :=
      funext fun i => Fin.addCases (fun j => by rw [preRow, Fin.append_left, (hst k ξ j).1])
        (fun j => by rw [preRow, Fin.append_right, (hst k ξ j).2]) i
    have hΦ : Outer.CoordPL (P.encoded.ketRow c K k) := (Outer.frRows_good (kernPL_at P.encoded c) k.isLt.le).1
    have hmap : ((stdPi K).map fun ξ => preRow k k.isLt.le (fun j => P.encoded.ketRow c K K ξ (Fin.castAdd K j))
        (fun j => P.encoded.ketRow c K K ξ (Fin.natAdd K j))) = (stdPi k).map (P.encoded.ketRow c K k) := by
      simp_rw [hrow]
      rw [← stdPi_map_castLE K k k.isLt.le, Measure.map_map hΦ.continuous.measurable
        (measurable_pi_iff.2 fun i => measurable_pi_apply _)]
      rfl
    obtain ⟨L, p, hpl⟩ := kernPL_at P.encoded c k
    refine ae_of_all _ fun ξ => ?_
    rw [hmap, hrow ξ, hout k ξ]
    exact Outer.vlim_eq_integral_pi hΦ _ hpl _

/-- Lean's registers have second moments. -/
private lemma memLp_ketReg (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (K : ℕ) (k : Fin K) :
    MemLp (fun ξ => P.encoded.ketRow c K K ξ (Fin.natAdd K k)) 2 (stdPi K) := by
  have hΦ : Outer.CoordPL (P.encoded.ketRow c K K) := (Outer.frRows_good (kernPL_at P.encoded c) le_rfl).1
  have hc : Continuous fun ξ => P.encoded.ketRow c K K ξ (Fin.natAdd K k) := (continuous_apply _).comp hΦ.continuous
  refine (memLp_two_iff_integrable_sq hc.aestronglyMeasurable).2 ((hΦ.integrable_pow 2).mono'
    (hc.pow 2).aestronglyMeasurable (ae_of_all _ fun ξ => ?_))
  have h1 : |P.encoded.ketRow c K K ξ (Fin.natAdd K k)| ≤ 1 + ‖P.encoded.ketRow c K K ξ‖ := by
    rw [← Real.norm_eq_abs]
    exact (norm_le_pi_norm _ _).trans (le_add_of_nonneg_left zero_le_one)
  rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), ← sq_abs]
  exact pow_le_pow_left₀ (abs_nonneg _) h1 2

/-- Lean's ket satisfies the clauses, and any solution has its joint law. -/
private theorem ket_law_unique (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (K : ℕ) :
    ∃ zHat : (Fin K → ℝ) →L[ℝ] (Fin K → ℝ),
      P.KetClauses c (stdPi K) zHat (fun ξ k => P.encoded.ketRow c K K ξ (Fin.castAdd K k))
        (fun ξ k => P.encoded.ketRow c K K ξ (Fin.natAdd K k)) ∧
      ∀ {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ] (zh Z H : Ω → Fin K → ℝ),
        P.KetClauses c μ zh Z H →
          μ.map (fun ω => (zh ω, Fin.append (Z ω) (H ω))) =
            (stdPi K).map (fun ξ => (zHat ξ, P.encoded.ketRow c K K ξ)) ∧
          ∀ f : (Fin (K + K) → ℝ) → ℝ, Measurable f →
            ∫ ω, f (Fin.append (Z ω) (H ω)) ∂μ = P.encoded.ketAvg f c := by
  obtain ⟨zHat, hcl⟩ := ketClauses_ket P c K
  refine ⟨zHat, hcl, fun μ _ zh Z H h => ?_⟩
  obtain ⟨hlaw, hmeas⟩ := ketClauses_law_eq hcl h (memLp_ketReg P c K)
  simp only [Fin.append_castAdd_natAdd] at hlaw
  refine ⟨hlaw.symm, fun f hf => ?_⟩
  have hΦ : Outer.CoordPL (P.encoded.ketRow c K K) := (Outer.frRows_good (kernPL_at P.encoded c) le_rfl).1
  rw [← integral_map (f := fun x : (Fin K → ℝ) × (Fin (K + K) → ℝ) => f x.2) hmeas
    (hf.comp measurable_snd).aestronglyMeasurable, ← hlaw, integral_map (f := fun x => f x.2)
    (zHat.continuous.measurable.prodMk hΦ.continuous.measurable).aemeasurable
    (hf.comp measurable_snd).aestronglyMeasurable]
  rfl

/-- **TP4b Def 2.6.5's clauses fix the kets' law** [TP4b:1097-1130]: Lean's ket satisfies them, any hats and kets
    satisfying them on any probability space have its joint law, so every Avg equals Lean's c̊; and eqn:dotket's
    E ∂ form of Dot, given a differentiable pseudo-Lipschitz unwinding, is the clause's normal-equation form. -/
theorem nexort_ket_law (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (K : ℕ) :
    (∃ zHat : (Fin K → ℝ) →L[ℝ] (Fin K → ℝ),
      P.KetClauses c (stdPi K) zHat (fun ξ k => P.encoded.ketRow c K K ξ (Fin.castAdd K k))
        (fun ξ k => P.encoded.ketRow c K K ξ (Fin.natAdd K k)) ∧
      ∀ {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ] (zh Z H : Ω → Fin K → ℝ),
        P.KetClauses c μ zh Z H →
          μ.map (fun ω => (zh ω, Fin.append (Z ω) (H ω))) =
            (stdPi K).map (fun ξ => (zHat ξ, P.encoded.ketRow c K K ξ)) ∧
          ∀ f : (Fin (K + K) → ℝ) → ℝ, Measurable f →
            ∫ ω, f (Fin.append (Z ω) (H ω)) ∂μ = P.encoded.ketAvg f c) ∧
    ∀ {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ] (zh Z H : Ω → Fin K → ℝ),
      P.HatClauses μ zh H → ∀ (k : Fin K) (Φ : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz Φ L p →
        Differentiable ℝ Φ → (∀ᵐ ω ∂μ, P.xt (H ω) k = Φ fun j => zh ω (j.castLE k.isLt.le)) →
        P.KetDotSum μ zh Z H k (fun t => ∫ ω, fderiv ℝ Φ (fun j => zh ω (j.castLE k.isLt.le)) (Pi.single t 1) ∂μ)
          → P.DotClause μ zh Z H k :=
  ⟨ket_law_unique P c K, fun _ _ _ _ _ h k _ _ _ hpl hd hΦ hZ => ⟨_, h.normalEq_dotket k hpl hd hΦ, hZ⟩⟩

/-- c̊ by Def 2.6.5 [TP4b:1097-1130]: each Avg is E of its slot under some hats and kets that satisfy the clauses of
    its prefix at the earlier c̊; the initial scalars are c₀. -/
def ScalarHistory.KetLimit (c₀ : Fin d → ℝ) : {r : ℕ} → ScalarHistory M V d r → (Fin r → ℝ) → Prop
  | _, .inputs, v => v = c₀
  | _, .avg (K := k) H P i, v => ScalarHistory.KetLimit c₀ H (Fin.tail v) ∧
    ∃ (Ω : Type) (_ : MeasurableSpace Ω) (μ : Measure Ω) (zh Z X : Ω → Fin k → ℝ), IsProbabilityMeasure μ ∧
      P.KetClauses (Fin.tail v) μ zh Z X ∧ v 0 = ∫ ω, Fin.append (Z ω) (X ω) i ∂μ

/-- Def 2.6.5's c̊ exists and is the compiled limit. -/
theorem ScalarHistory.ketLimit_iff (c₀ : Fin d → ℝ) {r : ℕ} (H : ScalarHistory M V d r) (v : Fin r → ℝ) :
    H.KetLimit c₀ v ↔ v = H.limit c₀ := by
  induction H with
  | inputs => exact Iff.rfl
  | @avg r K H P i ih =>
    constructor
    · rintro ⟨hH, Ω, _, μ, zh, Z, X, hμ, hcl, hv⟩
      have hv' := ((ket_law_unique P (Fin.tail v) K).choose_spec.2 μ zh Z X hcl).2 _ (measurable_pi_apply i)
      rw [← Fin.cons_self_tail v, hv, hv', (ih _).1 hH]
      rfl
    · rintro rfl
      obtain ⟨zHat, hcl⟩ := ketClauses_ket P (H.limit c₀) K
      refine ⟨(ih _).2 rfl, Fin K → ℝ, inferInstance, stdPi K, zHat, _, _, inferInstance, hcl, ?_⟩
      simp only [Fin.append_castAdd_natAdd]
      rfl

end TensorEngine.Programs.OuterNG
