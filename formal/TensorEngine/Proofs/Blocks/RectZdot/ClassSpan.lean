/- Rectangular-class Ż: the Ż term is one combination of the inputs for every output channel. For an input channel b,
   the projections E[ξ_(t; b, a) res_k(b)] of the residual on the opposite pairs are, for all output channels a at once,
   the transposed channel Cholesky factors applied to one vector μ_b: a perturbation of the pair coordinates whose
   Gaussian parts add to zero over the output channels leaves the residual fixed (`bRes_shift_prefix`), so it is
   orthogonal to the residual in the Gaussian row (`integral_lin_mul_eq_zero_of_invariant`), and a linear functional
   vanishing on a kernel is a combination of the functionals cutting it out. Hence, with the pivot-free Gram-Schmidt
   identity of the inputs (`bInp_eq_sum_dir`), the Ż term of channel a is Σ_j κ_j bInp_j(a), κ independent of a
   (`bZdot_eq_span`). -/
import TensorEngine.Proofs.Blocks.RectZdot.ClassGauss
import Mathlib.LinearAlgebra.Dual.Lemmas

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX
open Limits (PseudoLipschitz)

variable {D : ℕ} (S : Spec D)

/-! ### Perturbations of the opposite pair coordinates -/

/-- The row perturbation putting the weight d(a, t) on the coordinate (t; c, a) of every opposite use t < k. -/
def deltaOf (K k : ℕ) (c : Fin D) (d : Fin (S.outD k) → Fin k → ℝ) : Fin (K * (D * D)) → ℝ := fun i =>
  ∑ a : Fin (S.outD k), ∑ t : Fin k, if OppUse S t k ∧ (i : ℕ) = eIdx t c (S.chO k a) then d a t else 0

lemma eIdx_chO_inj {k t t' : ℕ} {c : Fin D} {a a' : Fin (S.outD k)}
    (h : eIdx t c (S.chO k a) = eIdx t' c (S.chO k a')) : t = t' ∧ a = a' := by
  obtain ⟨h1, -, h3⟩ := eIdx_injective h
  exact ⟨h1, Fin.ext (Fin.ext_iff.1 (Fin.castLE_injective _ h3))⟩

lemma rd_deltaOf {K k : ℕ} (hk : k < K) (c : Fin D) (d : Fin (S.outD k) → Fin k → ℝ) (u : Fin k)
    (a0 : Fin (S.outD k)) :
    rd (deltaOf S K k c d) (eIdx u c (S.chO k a0)) = if OppUse S u k then d a0 u else 0 := by
  have hlt := eIdx_lt (u.isLt.trans hk) c (S.chO k a0)
  simp only [rd, dite_eq_left hlt, deltaOf]
  rw [Finset.sum_eq_single a0]
  · rw [Finset.sum_eq_single u]
    · by_cases h : OppUse S u k <;> simp [h]
    · intro t _ htu
      have : ¬ (eIdx (u : ℕ) c (S.chO k a0) = eIdx (t : ℕ) c (S.chO k a0)) := fun h =>
        htu (Fin.ext (eIdx_chO_inj S h).1.symm)
      simp [this]
    · simp
  · intro a _ ha
    refine Finset.sum_eq_zero fun t _ => ?_
    have : ¬ (eIdx (u : ℕ) c (S.chO k a0) = eIdx (t : ℕ) c (S.chO k a)) := fun h =>
      ha (eIdx_chO_inj S h).2.symm
    simp [this]
  · simp

lemma sum_deltaOf_mul {K k : ℕ} (hk : k < K) (c : Fin D) (d : Fin (S.outD k) → Fin k → ℝ)
    (ξ : Fin (K * (D * D)) → ℝ) :
    ∑ i, deltaOf S K k c d i * ξ i
      = ∑ a : Fin (S.outD k), ∑ t : Fin k, if OppUse S t k then d a t * rd ξ (eIdx t c (S.chO k a)) else 0 := by
  simp only [deltaOf, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun t _ => ?_
  have hlt := eIdx_lt (t.isLt.trans hk) c (S.chO k a)
  rw [Finset.sum_eq_single ⟨eIdx t c (S.chO k a), hlt⟩]
  · by_cases h : OppUse S t k <;> simp [h, rd, hlt]
  · intro i _ hi
    have : ¬ ((i : ℕ) = eIdx t c (S.chO k a)) := fun h => hi (Fin.ext h)
    simp [this]
  · simp

lemma rd_smul {N : ℕ} (x : ℝ) (δ : Fin N → ℝ) (e : ℕ) : rd (x • δ) e = x * rd δ e := by
  unfold rd
  split_ifs <;> simp

/-- The support of the perturbation. -/
lemma deltaOf_supp {K k : ℕ} (c : Fin D) (hc : (c : ℕ) < S.inD k) (d : Fin (S.outD k) → Fin k → ℝ) (x : ℝ)
    (i : Fin (K * (D * D))) (hi : (x • deltaOf S K k c d) i ≠ 0) :
    ∃ (t : ℕ) (a : Fin (S.inD t)), (i : ℕ) = eIdx t c (S.chI t a) ∧ t < k ∧ S.mat t = S.mat k ∧
      S.tr t = !S.tr k ∧ (c : ℕ) < S.outD t := by
  have hne : deltaOf S K k c d i ≠ 0 := fun h => hi (by simp [h])
  obtain ⟨a, -, ha⟩ := Finset.exists_ne_zero_of_sum_ne_zero hne
  obtain ⟨t, -, ht⟩ := Finset.exists_ne_zero_of_sum_ne_zero ha
  have hcond : OppUse S t k ∧ (i : ℕ) = eIdx t c (S.chO k a) := by
    by_contra h
    exact ht (ite_eq_right h)
  obtain ⟨hopp, hit⟩ := hcond
  obtain ⟨hout, hin⟩ := S.dims_of_opp hopp
  obtain ⟨hmat, htr⟩ := (cls_eq_opp_iff S.mat S.tr).1 hopp
  refine ⟨t, ⟨a, by rw [hin]; exact a.isLt⟩, ?_, t.isLt, hmat, ?_, by rw [hout]; exact hc⟩
  · rw [hit]
    congr 2
  · cases h : S.tr k <;> simp_all

/-- The transposed channel Cholesky factors restricted to the opposite uses. -/
def Lcoef (K k : ℕ) (a : Fin (S.outD k)) (j t : ℕ) : ℝ :=
  if OppUse S j k ∧ OppUse S t k then bChol S K (S.chO k a) j t else 0

/-- A perturbation supported on the opposite pairs has zero Gaussian part at every non-opposite use. -/
lemma eGauss_deltaOf_zero (hlab : LabInj S) {K k : ℕ} (c : Fin D) (hc : (c : ℕ) < S.inD k)
    (d : Fin (S.outD k) → Fin k → ℝ) (x : ℝ) {t : ℕ} (a b' : Fin D) (hto : ¬ OppUse S t k) :
    eGauss S K (eIdx t a b') (x • deltaOf S K k c d) = 0 := by
  unfold eGauss
  refine Finset.sum_eq_zero fun v _ => ?_
  split_ifs with hv
  · by_cases hδ : (x • deltaOf S K k c d) v = 0
    · rw [hδ, mul_zero]
    · obtain ⟨t', a'', hvt, -, hw, ho, -⟩ := deltaOf_supp S c hc d x v hδ
      rw [hvt] at hv
      obtain ⟨hw', htr', -, -⟩ := eq_of_cls_eIdx S hlab hv.2
      refine absurd ((cls_eq_opp_iff S.mat S.tr).2 ⟨hw'.symm.trans hw, ?_⟩) hto
      rw [← htr', ho]
      cases S.tr k <;> simp
  · rfl

/-- **The Gaussian parts of the perturbation.** -/
lemma bGauss_deltaOf (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K) (b : Fin (S.inD k))
    (d : Fin (S.outD k) → Fin k → ℝ) (x : ℝ) {t : ℕ} (ht : t < k) :
    bGauss S K t (S.chI k b) (x • deltaOf S K k (S.chI k b) d)
      = x * (Real.sqrt (S.dI (S.mat k)))⁻¹ * ∑ a : Fin (S.outD k), ∑ u : Fin k, Lcoef S K k a t u * d a u := by
  by_cases hto : OppUse S t k
  · obtain ⟨hout, hin⟩ := S.dims_of_opp hto
    have hmat := ((cls_eq_opp_iff S.mat S.tr).1 hto).1
    rw [bGauss_formula S hPL hlab (ht.trans hk) (S.chI k b) (by rw [hout]; exact b.isLt) _ ht, hmat,
      sum_castLE_congr hin (S.inD_le t) (S.outD_le k)
        (fun a'' => ∑ u : Fin k, if cls S.mat S.tr u = cls S.mat S.tr t then
          bChol S K a'' t u * rd (x • deltaOf S K k (S.chI k b) d) (eIdx u (S.chI k b) a'') else 0)]
    have hiff : ∀ u : Fin k, cls S.mat S.tr u = cls S.mat S.tr t ↔ OppUse S u k := fun u => by
      rw [show cls S.mat S.tr t = oppClass S.mat S.tr k from hto]
    have hsum : (∑ a : Fin (S.outD k), ∑ u : Fin k, if cls S.mat S.tr u = cls S.mat S.tr t then
          bChol S K (S.chO k a) t u * rd (x • deltaOf S K k (S.chI k b) d) (eIdx u (S.chI k b) (S.chO k a))
          else 0)
        = x * ∑ a : Fin (S.outD k), ∑ u : Fin k, Lcoef S K k a t u * d a u := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun u _ => ?_
      rw [rd_smul, rd_deltaOf S hk (S.chI k b) d u a]
      by_cases hu : OppUse S u k
      · rw [ite_eq_left ((hiff u).2 hu), ite_eq_left hu, Lcoef, ite_eq_left ⟨hto, hu⟩]
        ring
      · rw [ite_eq_right (mt (hiff u).1 hu), Lcoef, ite_eq_right (fun h => hu h.2)]
        ring
    rw [hsum]
    ring
  · have h0 : ∀ a : Fin (S.inD t), eGauss S K (eIdx t (S.chI k b) (S.chI t a))
        (x • deltaOf S K k (S.chI k b) d) = 0 := fun a => eGauss_deltaOf_zero S hlab _ b.isLt d x _ _ hto
    unfold bGauss
    rw [Finset.sum_eq_zero fun a _ => h0 a]
    simp [Lcoef, hto]

/-! ### The projections are the transposed Cholesky factors of one vector -/

/-- A weight family whose Cholesky images cancel over the output channels is orthogonal to the residual. -/
lemma proj_ker (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K) (b : Fin (S.inD k))
    (d : Fin (S.outD k) → Fin k → ℝ) (hker : ∀ j : Fin k, ∑ a, ∑ u : Fin k, Lcoef S K k a j u * d a u = 0) :
    ∑ a : Fin (S.outD k), ∑ t : Fin k,
      (if OppUse S t k then d a t * bProj S K k t (S.chO k a) (S.chI k b) else 0) = 0 := by
  obtain ⟨L, p, hF⟩ := (plx_bRes S hPL K k (S.chI k b)).pl
  have hinv : ∀ (ξ : Fin (K * (D * D)) → ℝ) (x : ℝ),
      bRes S K k (S.chI k b) (ξ + x • deltaOf S K k (S.chI k b) d) = bRes S K k (S.chI k b) ξ := by
    intro ξ x
    refine bRes_shift_prefix S hPL hlab (S.chI k b) (S.mat k) (!S.tr k) (x • deltaOf S K k (S.chI k b) d)
      (fun i hi => deltaOf_supp S _ b.isLt d x i hi) (fun t ht => ?_) (S.chI k b) ξ
    rw [bGauss_deltaOf S hPL hlab hk b d x ht, hker ⟨t, ht⟩, mul_zero]
  have h := integral_lin_mul_eq_zero_of_invariant (deltaOf S K k (S.chI k b) d) hF hinv
  have hint : ∀ (a : Fin (S.outD k)) (t : Fin k), Integrable (fun ξ : Fin (K * (D * D)) → ℝ =>
      rd ξ (eIdx t (S.chI k b) (S.chO k a)) * bRes S K k (S.chI k b) ξ) (stdPi (K * (D * D))) :=
    fun a t => integrable_mul_plx (plx_rd _ _) (plx_bRes S hPL K k (S.chI k b))
  have e1 : ∀ ξ : Fin (K * (D * D)) → ℝ,
      (∑ a : Fin (S.outD k), ∑ t : Fin k, if OppUse S t k then d a t * rd ξ (eIdx t (S.chI k b) (S.chO k a)) else 0)
        * bRes S K k (S.chI k b) ξ
      = ∑ a : Fin (S.outD k), ∑ t : Fin k, if OppUse S t k then
          d a t * (rd ξ (eIdx t (S.chI k b) (S.chO k a)) * bRes S K k (S.chI k b) ξ) else 0 := by
    intro ξ
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun t _ => ?_
    split_ifs
    · ring
    · simp
  have hi : ∀ (a : Fin (S.outD k)) (t : Fin k), Integrable (fun ξ : Fin (K * (D * D)) → ℝ =>
      if OppUse S t k then d a t * (rd ξ (eIdx t (S.chI k b) (S.chO k a)) * bRes S K k (S.chI k b) ξ) else 0)
      (stdPi (K * (D * D))) := by
    intro a t
    by_cases ht : OppUse S t k
    · simp only [ite_eq_left ht]
      exact (hint a t).const_mul _
    · simp only [ite_eq_right ht]
      exact integrable_zero _ _ _
  simp only [sum_deltaOf_mul S hk, e1] at h
  rw [integral_finsetSum _ fun a _ => integrable_finsetSum _ fun t _ => hi a t] at h
  refine Eq.trans ?_ h
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [integral_finsetSum _ fun t _ => hi a t]
  refine Finset.sum_congr rfl fun t _ => ?_
  by_cases ht : OppUse S t k
  · simp only [ite_eq_left ht, bProj]
    rw [integral_const_mul]
  · simp only [ite_eq_right ht, integral_zero]

/-- **The projections of the residual of channel b are the transposed channel factors of one vector μ_b**, for every
    output channel at once. -/
lemma proj_eq_chol (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K) (b : Fin (S.inD k)) :
    ∃ μ : Fin k → ℝ, ∀ (a : Fin (S.outD k)) (t : Fin k), OppUse S t k →
      bProj S K k t (S.chO k a) (S.chI k b) = ∑ j : Fin k, μ j * Lcoef S K k a j t := by
  let Lm : Fin k → (Fin (S.outD k) → Fin k → ℝ) →ₗ[ℝ] ℝ := fun j =>
    { toFun := fun d => ∑ a, ∑ u : Fin k, Lcoef S K k a j u * d a u
      map_add' := fun d e => by
        simp only [Pi.add_apply, mul_add, Finset.sum_add_distrib]
      map_smul' := fun r d => by
        simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.mul_sum]
        refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun u _ => by ring }
  let gm : (Fin (S.outD k) → Fin k → ℝ) →ₗ[ℝ] ℝ :=
    { toFun := fun d => ∑ a : Fin (S.outD k), ∑ t : Fin k,
        (if OppUse S t k then d a t * bProj S K k t (S.chO k a) (S.chI k b) else 0)
      map_add' := fun d e => by
        simp only [Pi.add_apply, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun t _ => ?_
        split_ifs <;> ring
      map_smul' := fun r d => by
        simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.mul_sum]
        refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun t _ => ?_
        split_ifs <;> ring }
  have hle : (⨅ j, LinearMap.ker (Lm j)) ≤ LinearMap.ker gm := by
    intro d hd
    rw [Submodule.mem_iInf] at hd
    exact proj_ker S hPL hlab hk b d fun j => LinearMap.mem_ker.1 (hd j)
  obtain ⟨μ, hμ⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).1 (_root_.mem_span_of_iInf_ker_le_ker hle)
  refine ⟨μ, fun a t ht => ?_⟩
  have h := LinearMap.congr_fun hμ (fun a' t' => if a' = a then (if t' = t then 1 else 0) else 0)
  simp only [LinearMap.sum_apply, LinearMap.smul_apply, smul_eq_mul] at h
  have hg : gm (fun a' t' => if a' = a then (if t' = t then 1 else 0) else 0)
      = bProj S K k t (S.chO k a) (S.chI k b) := by
    show ∑ a' : Fin (S.outD k), ∑ t' : Fin k, (if OppUse S t' k then
      (if a' = a then (if t' = t then (1 : ℝ) else 0) else 0) * bProj S K k t' (S.chO k a') (S.chI k b) else 0) = _
    rw [Finset.sum_eq_single a]
    · rw [Finset.sum_eq_single t]
      · simp [ht]
      · intro t' _ ht'
        simp [ht']
      · simp
    · intro a' _ ha'
      refine Finset.sum_eq_zero fun t' _ => ?_
      simp [ha']
    · simp
  have hL : ∀ j : Fin k, Lm j (fun a' t' => if a' = a then (if t' = t then 1 else 0) else 0)
      = Lcoef S K k a j t := by
    intro j
    show ∑ a' : Fin (S.outD k), ∑ u : Fin k, Lcoef S K k a' j u *
      (if a' = a then (if u = t then (1 : ℝ) else 0) else 0) = _
    rw [Finset.sum_eq_single a]
    · rw [Finset.sum_eq_single t]
      · simp
      · intro u _ hu
        simp [hu]
      · simp
    · intro a' _ ha'
      refine Finset.sum_eq_zero fun u _ => ?_
      simp [ha']
    · simp
  rw [← hg, ← h]
  exact Finset.sum_congr rfl fun j _ => by rw [hL j]

/-- **The Ż term is one combination of the inputs for every output channel.** -/
theorem bZdot_eq_span (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K) :
    ∃ κ : Fin k → ℝ, ∀ (a : Fin (S.outD k)) (ξ : Fin (K * (D * D)) → ℝ),
      bZdot S K k (S.chO k a) ξ
        = ∑ j : Fin k, if OppUse S j k then κ j * bInp S K j (S.chO k a) ξ else 0 := by
  choose μ hμ using fun b : Fin (S.inD k) => proj_eq_chol S hPL hlab hk b
  refine ⟨fun j => (∑ b : Fin (S.inD k), μ b j) / Real.sqrt (S.dI (S.mat k)), fun a ξ => ?_⟩
  rw [(rect_zdot_coef S hPL hlab hk a).1 ξ]
  have hz : ∀ t : Fin k, OppUse S t k → bZdotC S K k t (S.chO k a)
      = ∑ j : Fin k, (∑ b : Fin (S.inD k), μ b j) / Real.sqrt (S.dI (S.mat k)) * Lcoef S K k a j t := by
    intro t ht
    rw [(rect_zdot_coef S hPL hlab hk a).2 t t.isLt ht, Finset.sum_div]
    simp only [hμ _ a t ht, Finset.sum_div, Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun b _ => ?_
    ring
  have h1 : ∀ t : Fin k, (if OppUse S t k then bZdotC S K k t (S.chO k a) * bDir S K (S.chO k a) ξ t else 0)
      = ∑ j : Fin k, (∑ b : Fin (S.inD k), μ b j) / Real.sqrt (S.dI (S.mat k)) *
          (Lcoef S K k a j t * bDir S K (S.chO k a) ξ t) := by
    intro t
    by_cases ht : OppUse S t k
    · rw [ite_eq_left ht, hz t ht, Finset.sum_mul]
      exact Finset.sum_congr rfl fun j _ => by ring
    · rw [ite_eq_right ht]
      symm
      refine Finset.sum_eq_zero fun j _ => ?_
      rw [Lcoef, ite_eq_right (fun h => ht h.2)]
      ring
  simp only [h1]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  by_cases hj : OppUse S j k
  · rw [ite_eq_left hj, bInp_eq_sum_fin S hPL K j.isLt (S.chO k a) ξ, ← Finset.mul_sum]
    congr 1
    refine Finset.sum_congr rfl fun t _ => ?_
    have hiff : cls S.mat S.tr t = cls S.mat S.tr j ↔ OppUse S t k := by
      rw [show cls S.mat S.tr (j : ℕ) = oppClass S.mat S.tr k from hj]
    by_cases ht : OppUse S t k
    · rw [ite_eq_left (hiff.2 ht), Lcoef, ite_eq_left ⟨hj, ht⟩]
    · rw [ite_eq_right (mt hiff.1 ht), Lcoef, ite_eq_right (fun h => ht h.2)]
      ring
  · rw [ite_eq_right hj]
    refine Finset.sum_eq_zero fun t _ => ?_
    rw [Lcoef, ite_eq_right (fun h => hj h.1)]
    ring

end TensorEngine.Blocks
