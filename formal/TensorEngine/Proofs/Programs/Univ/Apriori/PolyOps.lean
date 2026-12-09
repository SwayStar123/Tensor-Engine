/- Closure of `PolySmooth`, and of families sharing one profile (`PolySmoothFam`), under the operations the a-priori
   bounds use: constants, coordinates, sums, products, partial derivatives, restriction to the first coordinates,
   and compactly supported C^∞ functions. -/
import Mathlib.Analysis.Calculus.ContDiff.Bounds
import TensorEngine.Proofs.Programs.Univ.Defs

open scoped ContDiff

noncomputable section

namespace TensorEngine.Programs.Univ

/-- Partial derivative of f in coordinate a. -/
def pdv {j : ℕ} (f : (Fin j → ℝ) → ℝ) (a : Fin j) (y : Fin j → ℝ) : ℝ := fderiv ℝ f y (Pi.single a 1)

/-- Read the first `a` coordinates of a row of length `k`. -/
def restr {k a : ℕ} (h : a ≤ k) (u : Fin k → ℝ) : Fin a → ℝ := fun i => u (Fin.castLE h i)

/-- Dilations f(s·u), s ∈ [0, 1], of one polynomially smooth f share its profile. -/
theorem PolySmooth.dilate {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : PolySmooth f) :
    PolySmoothFam fun (s : Set.Icc (0 : ℝ) 1) u => f ((s : ℝ) • u) := by
  refine ⟨fun s => hf.1.comp (contDiff_const_smul _), fun r => ?_⟩
  obtain ⟨C, p, hC⟩ := hf.2 r
  have hC0 : 0 ≤ C := by
    by_contra hneg
    have hpos : (0 : ℝ) < (1 + ‖(0 : Fin k → ℝ)‖) ^ p := by positivity
    nlinarith [(norm_nonneg _).trans (hC 0)]
  refine ⟨C, p, fun s u => ?_⟩
  let g : (Fin k → ℝ) →L[ℝ] (Fin k → ℝ) := (s : ℝ) • ContinuousLinearMap.id ℝ _
  have hgu (v : Fin k → ℝ) : ‖g v‖ ≤ 1 * ‖v‖ := by
    simp only [g, FunLike.coe_smul, Pi.smul_apply, ContinuousLinearMap.id_apply, norm_smul, Real.norm_eq_abs,
      abs_of_nonneg s.2.1]
    exact mul_le_mul_of_nonneg_right s.2.2 (norm_nonneg _)
  have hg : ‖g‖ ≤ 1 := g.opNorm_le_bound zero_le_one hgu
  change ‖iteratedFDeriv ℝ r (f ∘ g) u‖ ≤ _
  rw [g.iteratedFDeriv_comp_right hf.1 u (by exact_mod_cast le_top)]
  calc _ ≤ ‖iteratedFDeriv ℝ r f (g u)‖ * ∏ _ : Fin r, ‖g‖ :=
        ContinuousMultilinearMap.norm_compContinuousLinearMap_le _ _
    _ ≤ C * (1 + ‖u‖) ^ p * 1 := by
        have hprod : ∏ _ : Fin r, ‖g‖ ≤ 1 := by
          simpa only [Finset.prod_const, Finset.card_univ, Fintype.card_fin] using pow_le_one₀ (norm_nonneg g) hg
        refine mul_le_mul ((hC _).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ p) hC0))
          hprod (by positivity) (by positivity)
        linarith [hgu u]
    _ = _ := mul_one _

variable {α : Type*}

/-- Nonnegative functions bounded by one polynomial in `1 + ‖u‖`. -/
private def PolyB {k : ℕ} (g : α → (Fin k → ℝ) → ℝ) : Prop :=
  ∃ (C : ℝ) (p : ℕ), 0 ≤ C ∧ ∀ t u, g t u ≤ C * (1 + ‖u‖) ^ p

private theorem polyB_mono_exp {k : ℕ} (u : Fin k → ℝ) {p q : ℕ} (h : p ≤ q) :
    (1 + ‖u‖) ^ p ≤ (1 + ‖u‖) ^ q :=
  pow_le_pow_right₀ (by linarith [norm_nonneg u]) h

private theorem polyB_zero {k : ℕ} : PolyB (fun (_ : α) (_ : Fin k → ℝ) => (0 : ℝ)) :=
  ⟨0, 0, le_rfl, fun _ u => by simp⟩

private theorem PolyB.add {k : ℕ} {g h : α → (Fin k → ℝ) → ℝ} (hg : PolyB g) (hh : PolyB h) :
    PolyB (fun t u => g t u + h t u) := by
  obtain ⟨C, p, hC, hg⟩ := hg
  obtain ⟨D, q, hD, hh⟩ := hh
  refine ⟨C + D, max p q, add_nonneg hC hD, fun t u => ?_⟩
  have h1 := polyB_mono_exp u (le_max_left p q)
  have h2 := polyB_mono_exp u (le_max_right p q)
  calc g t u + h t u ≤ C * (1 + ‖u‖) ^ p + D * (1 + ‖u‖) ^ q := add_le_add (hg t u) (hh t u)
    _ ≤ (C + D) * (1 + ‖u‖) ^ max p q := by
      have := mul_le_mul_of_nonneg_left h1 hC
      have := mul_le_mul_of_nonneg_left h2 hD
      nlinarith

private theorem PolyB.mul {k : ℕ} {g h : α → (Fin k → ℝ) → ℝ} (hg : PolyB g) (hh : PolyB h)
    (h0 : ∀ t u, 0 ≤ h t u) : PolyB (fun t u => g t u * h t u) := by
  obtain ⟨C, p, hC, hg⟩ := hg
  obtain ⟨D, q, hD, hh⟩ := hh
  refine ⟨C * D, p + q, mul_nonneg hC hD, fun t u => ?_⟩
  calc g t u * h t u ≤ (C * (1 + ‖u‖) ^ p) * (D * (1 + ‖u‖) ^ q) :=
        mul_le_mul (hg t u) (hh t u) (h0 t u) (mul_nonneg hC (by positivity))
    _ = C * D * (1 + ‖u‖) ^ (p + q) := by ring

private theorem PolyB.const_mul {k : ℕ} {g : α → (Fin k → ℝ) → ℝ} (hg : PolyB g) {c : ℝ} (hc : 0 ≤ c) :
    PolyB (fun t u => c * g t u) := by
  obtain ⟨C, p, hC, hg⟩ := hg
  exact ⟨c * C, p, mul_nonneg hc hC, fun t u => by nlinarith [mul_le_mul_of_nonneg_left (hg t u) hc]⟩

private theorem PolyB.sum {k : ℕ} {ι : Type*} (s : Finset ι) {g : ι → α → (Fin k → ℝ) → ℝ}
    (hg : ∀ i ∈ s, PolyB (g i)) : PolyB (fun t u => ∑ i ∈ s, g i t u) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using (polyB_zero (α := α) (k := k))
  | insert i s hi ih =>
    simp only [Finset.sum_insert hi]
    exact (hg i (Finset.mem_insert_self i s)).add (ih fun j hj => hg j (Finset.mem_insert_of_mem hj))

private theorem PolyB.mono {k : ℕ} {g h : α → (Fin k → ℝ) → ℝ} (hh : PolyB h) (hgh : ∀ t u, g t u ≤ h t u) :
    PolyB g := by
  obtain ⟨C, p, hC, hh⟩ := hh
  exact ⟨C, p, hC, fun t u => (hgh t u).trans (hh t u)⟩

/-- `PolySmoothFam` as polynomial bounds on the norms of the derivatives. -/
private theorem PolySmoothFam.polyB {k : ℕ} {f : α → (Fin k → ℝ) → ℝ} (hf : PolySmoothFam f) (r : ℕ) :
    PolyB (fun t u => ‖iteratedFDeriv ℝ r (f t) u‖) := by
  obtain ⟨C, p, hC⟩ := hf.2 r
  exact ⟨|C|, p, abs_nonneg C, fun t u => (hC t u).trans (by gcongr; exact le_abs_self C)⟩

private theorem polySmoothFam_of_polyB {k : ℕ} {f : α → (Fin k → ℝ) → ℝ} (hf : ∀ t, ContDiff ℝ ∞ (f t))
    (h : ∀ r, PolyB (fun t u => ‖iteratedFDeriv ℝ r (f t) u‖)) : PolySmoothFam f :=
  ⟨hf, fun r => by
    obtain ⟨C, p, -, hC⟩ := h r
    exact ⟨C, p, hC⟩⟩

private theorem polySmooth_of_polyB {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : ContDiff ℝ ∞ f)
    (h : ∀ r, PolyB (fun (_ : Unit) u => ‖iteratedFDeriv ℝ r f u‖)) : PolySmooth f :=
  (polySmoothFam_of_polyB (fun _ => hf) h).apply ()

theorem PolySmoothFam.growth {k : ℕ} {f : α → (Fin k → ℝ) → ℝ} (hf : PolySmoothFam f) :
    ∃ (C : ℝ) (p : ℕ), ∀ t u, |f t u| ≤ C * (1 + ‖u‖) ^ p := by
  obtain ⟨C, p, -, hC⟩ := hf.polyB 0
  exact ⟨C, p, fun t u => by simpa using hC t u⟩

theorem PolySmooth.growth {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : PolySmooth f) :
    ∃ (C : ℝ) (p : ℕ), ∀ u, |f u| ≤ C * (1 + ‖u‖) ^ p :=
  let ⟨C, p, hC⟩ := (hf.fam Unit).growth
  ⟨C, p, hC ()⟩

theorem polySmooth_const {k : ℕ} (c : ℝ) : PolySmooth (fun _ : Fin k → ℝ => c) := by
  refine polySmooth_of_polyB contDiff_const fun r => ?_
  rcases r with _ | r
  · exact ⟨|c|, 0, abs_nonneg c, fun _ u => by simp⟩
  · simpa [iteratedFDeriv_succ_const] using polyB_zero

/-- A continuous linear functional is `PolySmooth`. -/
private theorem polySmooth_clm {k : ℕ} (L : (Fin k → ℝ) →L[ℝ] ℝ) : PolySmooth (fun u => L u) := by
  refine polySmooth_of_polyB L.contDiff fun r => ?_
  rcases r with _ | _ | r
  · refine ⟨‖L‖, 1, norm_nonneg _, fun _ u => ?_⟩
    simpa using (L.le_opNorm u).trans (by gcongr; linarith)
  · refine ⟨‖L‖, 0, norm_nonneg _, fun _ u => ?_⟩
    simp
  · refine ⟨0, 0, le_rfl, fun _ u => ?_⟩
    simp [iteratedFDeriv_succ_eq_comp_right, iteratedFDeriv_succ_const]
    exact LinearIsometryEquiv.map_zero _

theorem polySmooth_coord {k : ℕ} (a : Fin k) : PolySmooth (fun u : Fin k → ℝ => u a) :=
  polySmooth_clm (ContinuousLinearMap.proj a)

theorem PolySmoothFam.add {k : ℕ} {f g : α → (Fin k → ℝ) → ℝ} (hf : PolySmoothFam f) (hg : PolySmoothFam g) :
    PolySmoothFam (fun t u => f t u + g t u) := by
  refine polySmoothFam_of_polyB (fun t => (hf.1 t).add (hg.1 t)) fun r => ?_
  refine ((hf.polyB r).add (hg.polyB r)).mono fun t u => ?_
  have := iteratedFDeriv_add_apply ((hf.1 t).contDiffAt.of_le (m := r) (by simp))
    ((hg.1 t).contDiffAt.of_le (m := r) (by simp)) (x := u)
  simp only [Pi.add_def] at this
  rw [this]
  exact norm_add_le _ _

theorem PolySmooth.add {k : ℕ} {f g : (Fin k → ℝ) → ℝ} (hf : PolySmooth f) (hg : PolySmooth g) :
    PolySmooth (fun u => f u + g u) :=
  ((hf.fam Unit).add (hg.fam Unit)).apply ()

theorem PolySmoothFam.sum {k : ℕ} {ι : Type*} (s : Finset ι) {f : ι → α → (Fin k → ℝ) → ℝ}
    (hf : ∀ i ∈ s, PolySmoothFam (f i)) : PolySmoothFam (fun t u => ∑ i ∈ s, f i t u) := by
  refine polySmoothFam_of_polyB (fun t => ContDiff.sum fun i hi => (hf i hi).1 t) fun r => ?_
  refine (PolyB.sum s fun i hi => (hf i hi).polyB r).mono fun t u => ?_
  have := iteratedFDeriv_sum_apply (u := s) (f := fun i => f i t) (n := r) (x := u)
    fun i hi => (((hf i hi).1 t).contDiffAt.of_le (m := r) (by simp))
  rw [show (fun u => ∑ i ∈ s, f i t u) = ∑ i ∈ s, f i t from by ext; simp, this]
  exact norm_sum_le _ _

theorem PolySmooth.sum {k : ℕ} {ι : Type*} (s : Finset ι) {f : ι → (Fin k → ℝ) → ℝ}
    (hf : ∀ i ∈ s, PolySmooth (f i)) : PolySmooth (fun u => ∑ i ∈ s, f i u) :=
  (PolySmoothFam.sum s (f := fun i (_ : Unit) => f i) fun i hi => (hf i hi).fam Unit).apply ()

theorem PolySmoothFam.mul {k : ℕ} {f g : α → (Fin k → ℝ) → ℝ} (hf : PolySmoothFam f) (hg : PolySmoothFam g) :
    PolySmoothFam (fun t u => f t u * g t u) := by
  refine polySmoothFam_of_polyB (fun t => (hf.1 t).mul (hg.1 t)) fun r => ?_
  refine (PolyB.sum (Finset.range (r + 1)) fun i _ =>
    ((hf.polyB i).const_mul (Nat.cast_nonneg (r.choose i))).mul (hg.polyB (r - i))
      fun _ _ => norm_nonneg _).mono fun t u => ?_
  exact norm_iteratedFDeriv_mul_le (hf.1 t) (hg.1 t) u (by simp)

theorem PolySmooth.mul {k : ℕ} {f g : (Fin k → ℝ) → ℝ} (hf : PolySmooth f) (hg : PolySmooth g) :
    PolySmooth (fun u => f u * g u) :=
  ((hf.fam Unit).mul (hg.fam Unit)).apply ()

theorem PolySmoothFam.pdv {k : ℕ} {f : α → (Fin k → ℝ) → ℝ} (hf : PolySmoothFam f) (a : Fin k) :
    PolySmoothFam (fun t => Univ.pdv (f t) a) := by
  have hfd (t : α) : ContDiff ℝ ∞ (fderiv ℝ (f t)) := (hf.1 t).fderiv_right le_rfl
  have hL (t : α) : Univ.pdv (f t) a =
      (ContinuousLinearMap.apply ℝ ℝ (Pi.single a 1 : Fin k → ℝ)) ∘ fderiv ℝ (f t) := rfl
  simp only [hL]
  refine polySmoothFam_of_polyB (fun t => (ContinuousLinearMap.contDiff _).comp (hfd t)) fun r => ?_
  refine ((hf.polyB (r + 1)).const_mul (zero_le_one' ℝ)).mono fun t u => ?_
  have hn : ‖ContinuousLinearMap.apply ℝ ℝ (Pi.single a 1 : Fin k → ℝ)‖ ≤ 1 := by
    refine ContinuousLinearMap.opNorm_le_bound _ zero_le_one fun v => ?_
    calc ‖v (Pi.single a 1)‖ ≤ ‖v‖ * ‖(Pi.single a 1 : Fin k → ℝ)‖ := v.le_opNorm _
      _ ≤ 1 * ‖v‖ := by
        rw [mul_comm]
        gcongr
        exact (Pi.norm_single (G := fun _ : Fin k => ℝ) (1 : ℝ)).le.trans (by simp)
  calc ‖iteratedFDeriv ℝ r (ContinuousLinearMap.apply ℝ ℝ (Pi.single a 1 : Fin k → ℝ) ∘ fderiv ℝ (f t)) u‖
      ≤ ‖ContinuousLinearMap.apply ℝ ℝ (Pi.single a 1 : Fin k → ℝ)‖ *
          ‖iteratedFDeriv ℝ r (fderiv ℝ (f t)) u‖ :=
        ContinuousLinearMap.norm_iteratedFDeriv_comp_left _ ((hfd t).contDiffAt.of_le (m := r) (by simp)) (by simp)
    _ ≤ 1 * ‖iteratedFDeriv ℝ (r + 1) (f t) u‖ := by
        rw [norm_iteratedFDeriv_fderiv]
        gcongr

theorem PolySmooth.pdv {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : PolySmooth f) (a : Fin k) :
    PolySmooth (Univ.pdv f a) :=
  ((hf.fam Unit).pdv a).apply ()

/-- `restr` as a continuous linear map; it does not increase the norm. -/
private def restrL {k a : ℕ} (h : a ≤ k) : (Fin k → ℝ) →L[ℝ] (Fin a → ℝ) :=
  ContinuousLinearMap.pi fun i => ContinuousLinearMap.proj (Fin.castLE h i)

private theorem restrL_norm_apply {k a : ℕ} (h : a ≤ k) (u : Fin k → ℝ) : ‖restrL h u‖ ≤ ‖u‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun i => norm_le_pi_norm u (Fin.castLE h i)

private theorem restrL_norm_le {k a : ℕ} (h : a ≤ k) : ‖restrL h‖ ≤ 1 :=
  ContinuousLinearMap.opNorm_le_bound _ zero_le_one fun u => by simpa using restrL_norm_apply h u

theorem PolySmoothFam.comp_restr {k a : ℕ} {f : α → (Fin a → ℝ) → ℝ} (hf : PolySmoothFam f) (h : a ≤ k) :
    PolySmoothFam (fun t u => f t (restr h u)) := by
  refine polySmoothFam_of_polyB (fun t => (hf.1 t).comp (restrL h).contDiff) fun r => ?_
  obtain ⟨C, p, hC, hb⟩ := hf.polyB r
  refine ⟨C, p, hC, fun t u => ?_⟩
  have hcomp := (restrL h).iteratedFDeriv_comp_right (hf.1 t) u (i := r) (by simp)
  calc ‖iteratedFDeriv ℝ r (fun u => f t (restr h u)) u‖
      = ‖(iteratedFDeriv ℝ r (f t) (restrL h u)).compContinuousLinearMap fun _ => restrL h‖ := hcomp ▸ rfl
    _ ≤ ‖iteratedFDeriv ℝ r (f t) (restrL h u)‖ * ∏ _ : Fin r, ‖restrL h‖ :=
        ContinuousMultilinearMap.norm_compContinuousLinearMap_le _ _
    _ ≤ ‖iteratedFDeriv ℝ r (f t) (restrL h u)‖ * 1 := by
        gcongr
        rw [Finset.prod_const, Finset.card_univ, Fintype.card_fin]
        exact pow_le_one₀ (norm_nonneg _) (restrL_norm_le h)
    _ ≤ C * (1 + ‖u‖) ^ p := by
        rw [mul_one]
        refine (hb t _).trans ?_
        gcongr
        exact restrL_norm_apply h u

theorem PolySmooth.comp_restr {k a : ℕ} {f : (Fin a → ℝ) → ℝ} (hf : PolySmooth f) (h : a ≤ k) :
    PolySmooth (fun u => f (restr h u)) :=
  ((hf.fam Unit).comp_restr h).apply ()

theorem polySmooth_of_hasCompactSupport {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : ContDiff ℝ ∞ f)
    (hc : HasCompactSupport f) : PolySmooth f := by
  refine polySmooth_of_polyB hf fun r => ?_
  obtain ⟨C, hC⟩ := (hf.continuous_iteratedFDeriv (m := r) (by simp)).norm.bounded_above_of_compact_support
    (hc.iteratedFDeriv r).norm
  exact ⟨max C 0, 0, le_max_right _ _, fun _ u => by
    rw [pow_zero, mul_one]
    exact (by simpa using hC u : ‖iteratedFDeriv ℝ r f u‖ ≤ C).trans (le_max_left _ _)⟩

end TensorEngine.Programs.Univ
