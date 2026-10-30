/- Rectangular-class Ż: the block Ż coefficient. The Ż coefficient of the pair (k; a, b) on the opposite pair (t; b, a)
   is the projection E[ξ_(t; b, a) res_k(b)] of the channel residual over √(dI w) (`eZdotC_pair`, `zdotStar_eq_cov`
   with the channel residual `rect_res_channel`). Summed over the input channels b it is `bZdotC`; the Ż term of
   channel a is Σ_t bZdotC_t(a) D_t(a) (`rect_zdot_coef`), bounded by the Bessel inequality of the pair coordinates
   (`rect_zdot_bessel`), and zero when the residuals do not depend on the opposite pairs' Gaussians
   (`rect_zdot_gia`, `rect_zdot_gia_all`). -/
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Proofs.Blocks.RectZdot.Channel
import TensorEngine.Proofs.Blocks.RectZdot.Gauss
import TensorEngine.Proofs.Blocks.RectZdot.Orth
import TensorEngine.Proofs.TrainedRules.ZdotBound

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX
open Limits (PseudoLipschitz)

variable {D : ℕ} (S : Spec D)

/-! ### The residual and the directions are pseudo-Lipschitz in the horizon row -/

lemma plx_bDir (hPL : BlockPL S) (K : ℕ) (b : Fin D) (s : ℕ) : Plx fun ξ => bDir S K b ξ s := by
  have h : (fun ξ => bDir S K b ξ s) = ((gsVec (l2Form (K * (D * D))) (cls S.mat S.tr) (bInpPL S hPL K · b)
      (cls S.mat S.tr s) s : plSub (K * (D * D))) : (Fin (K * (D * D)) → ℝ) → ℝ) :=
    funext fun ξ => (gsVec_bDir S hPL K b s ξ).symm
  rw [h]
  exact (gsVec (l2Form (K * (D * D))) (cls S.mat S.tr) (bInpPL S hPL K · b) (cls S.mat S.tr s) s).2

lemma plx_bRes (hPL : BlockPL S) (K k : ℕ) (b : Fin D) : Plx (bRes S K k b) := by
  obtain ⟨L, p, h⟩ := plx_bInp S hPL K k b
  have h1 : Plx (bInp S K k b) := LocPL.of_pl h
  have h2 : Plx fun ξ => ∑ s : Fin k, if cls S.mat S.tr s = cls S.mat S.tr k then
      bChol S K b k s * bDir S K b ξ s else 0 := by
    refine LocPL.finset_sum _ fun s _ => ?_
    by_cases hs : cls S.mat S.tr s = cls S.mat S.tr k
    · simp only [hs, ite_true]
      exact (plx_const _).mul (plx_bDir S hPL K b s)
    · simp only [hs, ite_false]
      exact plx_const 0
  exact h1.sub h2

/-! ### The pairs opposite to (k; a, b) -/

/-- The opposite-class sum of the pair (k; a, b) is the sum over the earlier opposite uses t of the pairs (t; b, a). -/
lemma sum_opp_pair (hlab : LabInj S) {k : ℕ} (a : Fin (S.outD k)) (b : Fin (S.inD k)) (F : ℕ → ℝ) :
    (∑ t : Fin (eIdx k (S.chO k a) (S.chI k b)),
        if cls (eMat S) (eTr S) t = oppClass (eMat S) (eTr S) (eIdx k (S.chO k a) (S.chI k b)) then F t else 0)
      = ∑ t : Fin k, if OppUse S t k then F (eIdx t (S.chI k b) (S.chO k a)) else 0 := by
  rw [Fin.sum_univ_eq_sum_range (fun t => if cls (eMat S) (eTr S) t
      = oppClass (eMat S) (eTr S) (eIdx k (S.chO k a) (S.chI k b)) then F t else 0)
      (eIdx k (S.chO k a) (S.chI k b)),
    Fin.sum_univ_eq_sum_range (fun t => if OppUse S t k then F (eIdx t (S.chI k b) (S.chO k a)) else 0) k]
  have hpt : ∀ t, (if OppUse S t k then F (eIdx t (S.chI k b) (S.chO k a)) else 0)
      = if cls (eMat S) (eTr S) (eIdx t (S.chI k b) (S.chO k a))
          = oppClass (eMat S) (eTr S) (eIdx k (S.chO k a) (S.chI k b)) then F (eIdx t (S.chI k b) (S.chO k a))
        else 0 := by
    intro t
    have : cls (eMat S) (eTr S) (eIdx t (S.chI k b) (S.chO k a))
        = oppClass (eMat S) (eTr S) (eIdx k (S.chO k a) (S.chI k b)) ↔ OppUse S t k := by
      rw [oppClass_eIdx_iff S hlab a b]
      constructor
      · rintro ⟨t', ht', h⟩
        obtain ⟨rfl, -, -⟩ := eIdx_injective ht'
        exact h
      · intro h
        exact ⟨t, rfl, h⟩
    simp only [this]
  symm
  refine Finset.sum_bij_ne_zero (fun t _ _ => eIdx t (S.chI k b) (S.chO k a)) (fun t ht _ => ?_)
    (fun t _ _ t' _ _ h => (eIdx_injective h).1) (fun e he hne => ?_) (fun t _ _ => hpt t)
  · exact Finset.mem_range.2 (eIdx_lt_eIdx_of_lt (Finset.mem_range.1 ht) _ _ _ _)
  · have hc : cls (eMat S) (eTr S) e = oppClass (eMat S) (eTr S) (eIdx k (S.chO k a) (S.chI k b)) := by
      by_contra h
      exact hne (ite_eq_right h)
    obtain ⟨t, rfl, hopp⟩ := (oppClass_eIdx_iff S hlab a b e).1 hc
    have htk : t < k := by
      by_contra hge
      have hge' : k ≤ t := not_lt.1 hge
      rcases hge'.eq_or_lt with heq | hlt
      · rw [← heq] at hopp
        obtain ⟨-, htr⟩ := (cls_eq_opp_iff S.mat S.tr).1 hopp
        cases h : S.tr k <;> simp_all
      · exact absurd (Finset.mem_range.1 he) (not_lt.2 (eIdx_lt_eIdx_of_lt hlt _ _ _ _).le)
    refine ⟨t, Finset.mem_range.2 htk, ?_, rfl⟩
    rw [hpt]
    exact hne

/-! ### The pair coefficient is the projection of the channel residual -/

/-- **The pair coefficient.** The Ż coefficient of (k; a, b) on the opposite pair (t; b, a) is the projection of the
    channel-b residual on the Gaussian of that pair, over √(dI w). -/
theorem eZdotC_pair (hPL : BlockPL S) (hlab : LabInj S) {K k t : ℕ} (hk : k < K) (htk : t < k) (ht : OppUse S t k)
    (a : Fin (S.outD k)) (b : Fin (S.inD k)) :
    eZdotC S K (eIdx k (S.chO k a) (S.chI k b)) (eIdx t (S.chI k b) (S.chO k a))
      = bProj S K k t (S.chO k a) (S.chI k b) / Real.sqrt (S.dI (S.mat k)) := by
  have hφ := jointPL_eφ S hPL
  have hle := (eIdx_lt hk (S.chO k a) (S.chI k b)).le
  have he' : eIdx t (S.chI k b) (S.chO k a) < eIdx k (S.chO k a) (S.chI k b) :=
    eIdx_lt_eIdx_of_lt htk _ _ _ _
  have hc : cls (eMat S) (eTr S) (eIdx t (S.chI k b) (S.chO k a))
      = oppClass (eMat S) (eTr S) (eIdx k (S.chO k a) (S.chI k b)) :=
    (oppClass_eIdx_iff S hlab a b _).2 ⟨t, rfl, ht⟩
  have hcov := zdotStar_eq_cov (eMat S) (eTr S) (eσ S) (eψ S) hφ (K := K * (D * D)) he' hc
  obtain ⟨L, p, hres⟩ := locPL_resStar (eMat S) (eTr S) (eσ S) (eψ S) hφ (K * (D * D))
    (eIdx k (S.chO k a) (S.chI k b))
  have hcont : Continuous fun u : Fin (eIdx k (S.chO k a) (S.chI k b)) → ℝ =>
      u ⟨_, he'⟩ * resStar (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (K * (D * D))
        (eIdx k (S.chO k a) (S.chI k b)) u :=
    (continuous_apply _).mul hres.continuous
  show zdotC (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (K * (D * D)) _ _ = _
  unfold zdotC
  rw [hcov, ← integral_stdPi_castLE hle hcont, bProj, ← integral_div]
  congr 1
  funext ξ
  have h2 : Fin.castLE hle ⟨eIdx t (S.chI k b) (S.chO k a), he'⟩
      = ⟨eIdx t (S.chI k b) (S.chO k a), he'.trans_le hle⟩ := rfl
  rw [rect_res_channel S hPL hlab hk a b ξ, rd, dite_eq_left (he'.trans_le hle)]
  show ξ (Fin.castLE hle ⟨_, he'⟩) * _ = _
  rw [h2]
  ring

/-! ### The block Ż coefficient -/

/-- **The block Ż coefficient is the class-filtered Gaussian projection coefficient.** The Ż term of channel a of k
    is Σ_t bZdotC_t(a) · D_t(a) over the earlier opposite uses (`bDir`, no nondegeneracy), and the coefficient is the
    projection sum over the input channels b, over √(dI w). -/
theorem rect_zdot_coef (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K) (a : Fin (S.outD k)) :
    (∀ ξ : Fin (K * (D * D)) → ℝ, bZdot S K k (S.chO k a) ξ
      = ∑ t : Fin k, if OppUse S t k then bZdotC S K k t (S.chO k a) * bDir S K (S.chO k a) ξ t else 0) ∧
    ∀ t : ℕ, t < k → OppUse S t k →
      bZdotC S K k t (S.chO k a)
        = (∑ b : Fin (S.inD k), bProj S K k t (S.chO k a) (S.chI k b)) / Real.sqrt (S.dI (S.mat k)) := by
  refine ⟨fun ξ => ?_, fun t htk ht => ?_⟩
  · unfold bZdot
    rw [Finset.sum_congr rfl fun b _ => sum_opp_pair S hlab a b
      (fun t => eZdotC S K (eIdx k (S.chO k a) (S.chI k b)) t * sg (rSt S K ξ) 1 t)]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun t _ => ?_
    by_cases ht : OppUse S t k
    · simp only [ite_eq_left ht]
      unfold bZdotC
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun b _ => ?_
      rw [dir_eIdx_opp S hPL hlab hk t.isLt ht a b ξ]
    · simp only [ite_eq_right ht, Finset.sum_const_zero]
  · unfold bZdotC
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun b _ => eZdotC_pair S hPL hlab hk htk ht a b

/-! ### Bessel -/

/-- **ρ-weighted Bessel** (no nondegeneracy). The class-filtered projection of each channel's residual is at most the
    residual, and the squared block Ż coefficients summed over the output channels are at most inD / dI w times the
    built parts summed over the input channels. -/
theorem rect_zdot_bessel (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K) :
    (∀ b : Fin (S.inD k), bBuilt S K k (S.chI k b) ≤ ∫ ξ, bRes S K k (S.chI k b) ξ ^ 2 ∂(stdPi (K * (D * D)))) ∧
    ∑ a : Fin (S.outD k), ∑ t : Fin k, (if OppUse S t k then bZdotC S K k t (S.chO k a) ^ 2 else 0)
      ≤ (S.inD k : ℝ) / S.dI (S.mat k) * ∑ b : Fin (S.inD k), bBuilt S K k (S.chI k b) := by
  refine ⟨fun b => ?_, ?_⟩
  · obtain ⟨L, p, hF⟩ := (plx_bRes S hPL K k (S.chI k b)).pl
    let f : Fin k × Fin (S.outD k) → Fin (K * (D * D)) := fun q =>
      ⟨eIdx q.1 (S.chI k b) (S.chO k q.2), eIdx_lt (q.1.isLt.trans hk) _ _⟩
    have hf : Function.Injective f := by
      intro q q' h
      obtain ⟨h1, -, h3⟩ := eIdx_injective (congrArg Fin.val h)
      exact Prod.ext (Fin.ext h1) (Fin.ext (Fin.ext_iff.1 (Fin.castLE_injective _ h3)))
    have hbes := bessel_coords ((Finset.univ.filter fun q : Fin k × Fin (S.outD k) => OppUse S q.1 k).image f) hF
    rw [Finset.sum_image fun q _ q' _ h => hf h] at hbes
    have hbuilt : bBuilt S K k (S.chI k b) = ∑ q ∈ Finset.univ.filter fun q : Fin k × Fin (S.outD k) =>
        OppUse S q.1 k, (∫ ξ, ξ (f q) * bRes S K k (S.chI k b) ξ ∂(stdPi (K * (D * D)))) ^ 2 := by
      rw [Finset.sum_filter, Fintype.sum_prod_type]
      unfold bBuilt
      refine Finset.sum_congr rfl fun t _ => ?_
      by_cases ht : OppUse S t k
      · simp only [ite_eq_left ht]
        refine Finset.sum_congr rfl fun a _ => ?_
        unfold bProj
        congr 2
        funext ξ
        rw [rd, dite_eq_left (eIdx_lt (t.isLt.trans hk) _ _)]
      · simp only [ite_eq_right ht, Finset.sum_const_zero]
    rw [hbuilt]
    calc _ ≤ ∫ ξ, bRes S K k (S.chI k b) ξ * bRes S K k (S.chI k b) ξ ∂(stdPi (K * (D * D))) := hbes
      _ = _ := by simp only [sq]
  · have hd : (0 : ℝ) ≤ S.dI (S.mat k) := Nat.cast_nonneg _
    have hterm : ∀ (a : Fin (S.outD k)) (t : Fin k), (if OppUse S t k then bZdotC S K k t (S.chO k a) ^ 2 else 0)
        ≤ (S.inD k : ℝ) / S.dI (S.mat k) * ∑ b : Fin (S.inD k),
          (if OppUse S t k then bProj S K k t (S.chO k a) (S.chI k b) ^ 2 else 0) := by
      intro a t
      by_cases ht : OppUse S t k
      · simp only [ite_eq_left ht]
        rw [(rect_zdot_coef S hPL hlab hk a).2 t t.isLt ht, Finset.sum_div]
        calc _ ≤ (Finset.univ : Finset (Fin (S.inD k))).card
              * ∑ b : Fin (S.inD k), (bProj S K k t (S.chO k a) (S.chI k b) / Real.sqrt (S.dI (S.mat k))) ^ 2 :=
            sq_sum_le_card_mul_sum_sq
          _ = _ := by
            simp only [div_pow, Real.sq_sqrt hd, Finset.card_univ, Fintype.card_fin, ← Finset.sum_div]
            ring
      · simp only [ite_eq_right ht, Finset.sum_const_zero, mul_zero, le_refl]
    have hsw : ∀ g : Fin (S.outD k) → Fin k → Fin (S.inD k) → ℝ,
        ∑ a, ∑ t, ∑ b, g a t b = ∑ b, ∑ t, ∑ a, g a t b := fun g =>
      calc _ = ∑ a, ∑ b, ∑ t, g a t b := Finset.sum_congr rfl fun a _ => Finset.sum_comm
        _ = ∑ b, ∑ a, ∑ t, g a t b := Finset.sum_comm
        _ = _ := Finset.sum_congr rfl fun b _ => Finset.sum_comm
    calc _ ≤ ∑ a : Fin (S.outD k), ∑ t : Fin k, (S.inD k : ℝ) / S.dI (S.mat k) * ∑ b : Fin (S.inD k),
          (if OppUse S t k then bProj S K k t (S.chO k a) (S.chI k b) ^ 2 else 0) :=
        Finset.sum_le_sum fun a _ => Finset.sum_le_sum fun t _ => hterm a t
      _ = _ := by
        simp only [← Finset.mul_sum]
        congr 1
        refine (hsw fun a t b => if OppUse S t k then bProj S K k t (S.chO k a) (S.chI k b) ^ 2 else 0).trans ?_
        refine Finset.sum_congr rfl fun b _ => ?_
        unfold bBuilt
        refine Finset.sum_congr rfl fun t _ => ?_
        by_cases ht : OppUse S t k
        · simp only [ite_eq_left ht]
        · simp only [ite_eq_right ht, Finset.sum_const_zero]

/-! ### Gradient independence -/

/-- **Gradient independence at a use.** If no channel's residual depends on the Gaussian coordinates of the pairs of
    the opposite use t, every pair coefficient on t vanishes (no differentiability needed). -/
theorem rect_zdot_gia (hPL : BlockPL S) (hlab : LabInj S) {K k t : ℕ} (hk : k < K) (htk : t < k)
    (ht : OppUse S t k)
    (hind : ∀ (a : Fin (S.outD k)) (b : Fin (S.inD k)) (ξ : Fin (K * (D * D)) → ℝ) (x : ℝ),
      bRes S K k (S.chI k b) (updAt ξ (eIdx t (S.chI k b) (S.chO k a)) x) = bRes S K k (S.chI k b) ξ) :
    ∀ (a : Fin (S.outD k)) (b : Fin (S.inD k)),
      eZdotC S K (eIdx k (S.chO k a) (S.chI k b)) (eIdx t (S.chI k b) (S.chO k a)) = 0 := by
  intro a b
  obtain ⟨L, p, hF⟩ := (plx_bRes S hPL K k (S.chI k b)).pl
  rw [eZdotC_pair S hPL hlab hk htk ht a b, bProj,
    integral_rd_mul_eq_zero_of_update _ hF (hind a b), zero_div]

/-- Gradient independence for all opposite uses: the Ż term of every channel is identically 0. -/
theorem rect_zdot_gia_all (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K)
    (hind : ∀ t < k, OppUse S t k → ∀ (a : Fin (S.outD k)) (b : Fin (S.inD k)) (ξ : Fin (K * (D * D)) → ℝ) (x : ℝ),
      bRes S K k (S.chI k b) (updAt ξ (eIdx t (S.chI k b) (S.chO k a)) x) = bRes S K k (S.chI k b) ξ) :
    ∀ (a : Fin (S.outD k)) (ξ : Fin (K * (D * D)) → ℝ), bZdot S K k (S.chO k a) ξ = 0 := by
  intro a ξ
  rw [(rect_zdot_coef S hPL hlab hk a).1 ξ]
  refine Finset.sum_eq_zero fun t _ => ?_
  by_cases ht : OppUse S t k
  · have : bZdotC S K k t (S.chO k a) = 0 :=
      Finset.sum_eq_zero fun b _ => rect_zdot_gia S hPL hlab hk t.isLt ht (hind t t.isLt ht) a b
    rw [ite_eq_left ht, this, zero_mul]
  · rw [ite_eq_right ht]

end TensorEngine.Blocks
