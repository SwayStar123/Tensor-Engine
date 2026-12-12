import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.MeshEndpoint
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.MeshBounds
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.MeshPredictable
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.MeshGrid
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.MeshSum
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic

/-! Marked mesh transport from local increment bounds and integrated conditional speed. -/

open MeasureTheory ProbabilityTheory Set Filter Topology Preorder
open scoped ENNReal ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

variable {Ω A H : Type*} [MeasurableSpace Ω] [MeasurableSpace A]
  [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H] [MeasurableSpace H]
  [BorelSpace H] [StandardBorelSpace H]

/-- Integration inside the kernel fixes the mark and the current point. -/
def markedMean (μ : Measure Ω) [IsProbabilityMeasure μ] (mark : Ω → A) (X v : Ω → H) :
    Ω → H :=
  fun ω => ∫ u, u ∂condDistrib v (fun z => (mark z, X z)) μ (mark ω, X ω)

/-- Uniform, finite-width first- and second-order increment bounds on a compact time interval. -/
structure MeshRegular (μ : Measure Ω) (X v : ℝ → Ω → H) (τ : ℝ) : Prop where
  measurable_X : ∀ t, Measurable (X t)
  measurable_v : ∀ t, Measurable (v t)
  increments : ∃ B₁ B₂ : Ω → ℝ,
    (∀ r : ℝ, 1 ≤ r → MemLp B₁ (ENNReal.ofReal r) μ ∧ MemLp B₂ (ENNReal.ofReal r) μ) ∧
    ∀ ω s t, s ∈ Icc 0 τ → t ∈ Icc 0 τ →
      ‖X s ω - X t ω‖ ≤ |s - t| * B₁ ω ∧
      ‖X s ω - X t ω - (s - t) • v t ω‖ ≤ (s - t)^2 * B₂ ω

private lemma markedMean_eq_condExp (μ : Measure Ω) [IsProbabilityMeasure μ] {mark : Ω → A}
    [SecondCountableTopology H] {X v : Ω → H} (hm : Measurable mark) (hX : Measurable X)
    (hvI : Integrable v μ) :
    μ[v | MeasurableSpace.comap (fun z => (mark z, X z)) inferInstance] =ᵐ[μ]
      markedMean μ mark X v := by
  exact condExp_ae_eq_integral_condDistrib' (hm.prodMk hX) hvI

private lemma mesh_of_bounds [SecondCountableTopology H] [StandardBorelSpace A] [MeasurableEq A] [Nonempty A]
    (μ : Measure Ω) [IsProbabilityMeasure μ] {mark : Ω → A} (hm : Measurable mark)
    (X v : ℕ → Ω → H) (hX : ∀ k, Measurable (X k)) (hv : ∀ k, Measurable (v k))
    {m : ℕ} {p h : ℝ} (hp : 2 ≤ p) (hh : 0 < h)
    (f : ℕ → ℝ) (B₁ B₂ : Ω → ℝ)
    (hB₁ : ∀ r : ℝ, 1 ≤ r → MemLp B₁ (ENNReal.ofReal r) μ)
    (hB₂ : MemLp B₂ (ENNReal.ofReal p) μ)
    (hd : ∀ i < m, ∀ ω, ‖X (i + 1) ω - X i ω‖ ≤ h * |B₁ ω|)
    (hr : ∀ i < m, ∀ ω, ‖X (i + 1) ω - X i ω - h • v i ω‖ ≤ h^2 * |B₂ ω|)
    (hvel : ∀ i < m, eLpNorm (markedMean μ mark (X i) (v i)) (ENNReal.ofReal p) μ ≤ ENNReal.ofReal (f i)) :
    let a := 2 * (eLpNorm B₁ 2 μ).toReal
    let b := 2 * eLpNorm B₁ (ENNReal.ofReal (2*p)) μ
    let c := eLpNorm B₂ (ENNReal.ofReal p) μ
    eLpNorm (fun z => dist z.2.1 z.2.2) (ENNReal.ofReal p) (resamplingPlan μ hm hX m).law ≤
      (∑ i : Fin m, ENNReal.ofReal h * ENNReal.ofReal (f i)) +
      ENNReal.ofReal ((m : ℝ) * h^2) * c +
      (ENNReal.ofReal (Real.sqrt m * (h * a)) * (ENNReal.ofReal ((m : ℝ) * h) * b)^(p-1))^(1/p) := by
  dsimp only
  let Y := fun k ω => (mark ω, X k ω)
  have hY (k : ℕ) : Measurable (Y k) := hm.prodMk (hX k)
  let ν := resamplingLaw μ Y
  have : IsProbabilityMeasure ν := resamplingLaw_prob μ Y (hY 0)
  let F := fun z : (A × H) × (A × H) => z.2.2 - z.1.2
  have hF : StronglyMeasurable F :=
    ((measurable_snd.comp measurable_snd).sub (measurable_snd.comp measurable_fst)).stronglyMeasurable
  let U (i : ℕ) ω := X (i + 1) ω - X i ω
  let W (i : ℕ) (z : ℕ → A × H) := (z (i + 1)).2 - (z i).2
  let P := ENNReal.ofReal p
  let Q := ENNReal.ofReal (2 * p)
  have hP : 1 ≤ P := ENNReal.one_le_ofReal.2 (by linarith)
  have hQ : 1 ≤ Q := ENNReal.one_le_ofReal.2 (by linarith)
  have hB12 : MemLp B₁ 2 μ := by simpa using hB₁ 2 (by norm_num)
  have hU (i : Fin m) {q : ℝ≥0∞} (hq : MemLp B₁ q μ) :
      MemLp (U i) q μ :=
    (hq.norm.const_smul h).of_le ((hX _).sub (hX _)).aestronglyMeasurable
      (ae_of_all _ fun ω => by simpa [U, Real.norm_eq_abs, abs_mul, abs_of_pos hh] using hd i i.isLt ω)
  have hUnorm (i : Fin m) {q : ℝ≥0∞} (hq : MemLp B₁ q μ) :
      eLpNorm (U i) q μ ≤ ENNReal.ofReal h * eLpNorm B₁ q μ := by
    have he := eLpNorm_mono_real (p := q) (hU i hq).aestronglyMeasurable (hd i i.isLt)
    change eLpNorm (U i) q μ ≤ eLpNorm (h • fun ω => ‖B₁ ω‖) q μ at he
    rwa [eLpNorm_const_smul, Real.enorm_of_nonneg hh.le, eLpNorm_norm B₁ hq.aestronglyMeasurable] at he
  have hWnorm (i : Fin m) (q : ℝ≥0∞) : eLpNorm (W i) q ν = eLpNorm (U i) q μ := by
    calc
      _ = eLpNorm F q (ν.map fun z => (z i, z (i.val + 1))) :=
        (eLpNorm_map_measure hF.aestronglyMeasurable
          ((measurable_pi_apply _).prodMk (measurable_pi_apply _)).aemeasurable).symm
      _ = eLpNorm F q (μ.map fun ω => (Y i ω, Y (i.val + 1) ω)) := by
        rw [resamplingLaw_adjacent μ Y hY]
      _ = _ := eLpNorm_map_measure hF.aestronglyMeasurable ((hY _).prodMk (hY _)).aemeasurable
  have hW (i : Fin m) : MemLp (W i) 2 ν :=
    by rw [memLp_iff, hWnorm]; exact hU i hB12
  let 𝓕 := MeasureTheory.Filtration.piLE (X := fun _ : ℕ => A × H)
  let M (i : Fin m) := ν[W i | 𝓕 i.val]
  let C (i : Fin m) := condExpL2 H ℝ (𝓕.le i.val) ((hW i).toLp (W i))
  let D (i : Fin m) : Lp H 2 ν := (hW i).toLp (W i) - (C i : Lp H 2 ν)
  have hD (i : Fin m) : (D i : (ℕ → A × H) → H) =ᵐ[ν] W i - M i :=
    (Lp.coeFn_sub _ _).trans ((hW i).coeFn_toLp.sub
      ((hW i).condExpL2_ae_eq_condExp (𝕜 := ℝ) (𝓕.le i.val)))
  have hzero (i : Fin m) : (condExpL2 H ℝ (𝓕.le i.val) (D i) : Lp H 2 ν) = 0 := by
    let proj := condExpL2 (μ := ν) H ℝ (𝓕.le i.val)
    have : Fact (𝓕 i.val ≤ (inferInstance : MeasurableSpace (ℕ → A × H))) := ⟨𝓕.le i.val⟩
    have hfix : proj (C i : Lp H 2 ν) = C i :=
      Submodule.orthogonalProjectionOnto_mem_subspace_eq_self (C i)
    change (proj ((hW i).toLp (W i) - (C i : Lp H 2 ν)) : Lp H 2 ν) = 0
    rw [map_sub, hfix]
    exact sub_self _
  have hprev (i j : Fin m) (hij : i < j) : AEStronglyMeasurable[𝓕 j.val] (D i) ν := by
    have heval (k : ℕ) (hk : k ≤ j.val) : Measurable[𝓕 j.val] (fun z : ℕ → A × H => z k) := by
      rw [MeasureTheory.Filtration.piLE_eq_comap_frestrictLe]
      exact (measurable_pi_apply (⟨k, Finset.mem_Iic.2 hk⟩ : Finset.Iic j.val)).comp (comap_measurable (frestrictLe (π := fun _ : ℕ => A × H) j.val))
    have hw : StronglyMeasurable[𝓕 j.val] (W i) :=
      ((heval (i.val+1) hij).snd.sub (heval i.val hij.le).snd).stronglyMeasurable
    have hm' : StronglyMeasurable[𝓕 j.val] (M i) :=
      stronglyMeasurable_condExp.mono (𝓕.mono hij.le)
    exact (hw.aestronglyMeasurable.sub hm'.aestronglyMeasurable).congr (hD i).symm
  have hDnorm (i : Fin m) {q : ℝ≥0∞} (hq : 1 ≤ q) (hB : MemLp B₁ q μ) :
      eLpNorm (D i) q ν ≤ 2 * (ENNReal.ofReal h * eLpNorm B₁ q μ) := by
    rw [eLpNorm_congr_ae (hD i)]
    exact (centred_increment_bound ν (𝓕 i.val) (W i) hq).trans
      (mul_le_mul' le_rfl ((hWnorm i q).trans_le (hUnorm i hB)))
  have hL2 (i : Fin m) : ‖D i‖ ≤ h * (2 * (eLpNorm B₁ 2 μ).toReal) := by
    rw [Lp.norm_def]
    have hu := hDnorm i (by norm_num : (1 : ℝ≥0∞) ≤ 2) hB12
    have hfin : 2 * (ENNReal.ofReal h * eLpNorm B₁ 2 μ) ≠ ∞ := by
      exact ENNReal.mul_ne_top (by norm_num) (ENNReal.mul_ne_top ENNReal.ofReal_ne_top hB12.ne)
    have hh' := ENNReal.toReal_mono hfin hu
    simpa only [ENNReal.toReal_mul, ENNReal.toReal_ofNat, ENNReal.toReal_ofReal hh.le, mul_left_comm] using hh'
  have hcent := centred_sum_bound ν D hp
    (show 0 ≤ h * (2 * (eLpNorm B₁ 2 μ).toReal) by positivity)
    (2 * (ENNReal.ofReal h * eLpNorm B₁ Q μ))
    (centred_increments_orthogonal D (fun i => 𝓕 i.val) (fun i => 𝓕.le _) hprev hzero)
    hL2 (fun i => hDnorm i hQ (hB₁ (2*p) (by linarith)))
  have hcent' := ENNReal.rpow_le_rpow hcent (one_div_nonneg.2 (by linarith : 0 ≤ p))
  rw [← ENNReal.rpow_mul, show p * (1/p) = 1 by field_simp, ENNReal.rpow_one] at hcent'
  have hMp (i : Fin m) :
      eLpNorm (M i) P ν ≤ ENNReal.ofReal h * ENNReal.ofReal (f i) +
        ENNReal.ofReal (h^2) * eLpNorm B₂ P μ := by
    let R := U i - h • v i
    have hRm : AEStronglyMeasurable R μ :=
      (((hX _).sub (hX _)).sub ((hv _).const_smul h)).aestronglyMeasurable
    have hRL : MemLp R P μ :=
      (hB₂.norm.const_smul (h^2)).of_le hRm
        (ae_of_all _ fun ω => by simpa [R, U, Real.norm_eq_abs, abs_mul, abs_of_nonneg (sq_nonneg h)] using hr i i.isLt ω)
    have hRN := eLpNorm_mono_real (p := P) hRm (hr i i.isLt)
    change eLpNorm R P μ ≤ eLpNorm ((h^2) • fun ω => ‖B₂ ω‖) P μ at hRN
    rw [eLpNorm_const_smul, Real.enorm_of_nonneg (sq_nonneg h), eLpNorm_norm B₂ hB₂.aestronglyMeasurable] at hRN
    have hUL := hU i (hB₁ p (by linarith))
    have hUI := hUL.integrable hP
    have hVI : Integrable (v i) μ := by
      have hEq : v i = h⁻¹ • (U i - R) := by
        ext ω
        simp [R, smul_smul, inv_mul_cancel₀ hh.ne']
      rw [hEq]
      exact (hUI.sub (hRL.integrable hP)).smul _
    change eLpNorm (ν[W i | 𝓕 i.val]) P ν ≤ _
    rw [MeasureTheory.Filtration.piLE_eq_comap_frestrictLe]
    change eLpNorm (ν[fun z => F (z i,z (i.val+1)) | _]) P ν ≤ _
    rw [resamplingLaw_predict_norm μ Y hY i hF hUI]
    refine (predictable_increment_bound μ _ hUI hVI h hP).trans (add_le_add ?_ hRN)
    rw [Real.enorm_of_nonneg hh.le, eLpNorm_congr_ae (markedMean_eq_condExp μ hm (hX _) hVI)]
    exact mul_le_mul' le_rfl (hvel i i.isLt)
  have hmnorm : eLpNorm (∑ i, M i) P ν ≤
      (∑ i : Fin m, ENNReal.ofReal h * ENNReal.ofReal (f i)) +
        ENNReal.ofReal ((m : ℝ) * h^2) * eLpNorm B₂ P μ := by
    refine (eLpNorm_sum_le hP).trans ((Finset.sum_le_sum fun i _ => hMp i).trans_eq ?_)
    rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      ← mul_assoc, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
  have htot : (fun z : ℕ → A × H => (z m).2 - (z 0).2) =ᵐ[ν]
      (∑ i, M i) + (fun z => ∑ i, D i z) := by
    filter_upwards [ae_all_iff.2 hD] with z hz
    simp only [Pi.add_apply, Finset.sum_apply]
    rw [← Finset.sum_add_distrib]
    symm
    calc
      _ = ∑ i : Fin m, W i z := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [hz i]
        simp only [Pi.sub_apply]
        abel
      _ = _ := by
        simp only [W]
        rw [Fin.sum_univ_eq_sum_range (f := fun i => (z (i+1)).2 - (z i).2),
          ]
        exact Finset.sum_range_sub (fun k => (z k).2) m
  have hnorm : AEStronglyMeasurable (fun z : ℕ → A × H => (z m).2 - (z 0).2) ν :=
    (((measurable_pi_apply m).snd.sub (measurable_pi_apply 0).snd).stronglyMeasurable).aestronglyMeasurable
  rw [resamplingPlan_cost]
  change eLpNorm (fun z : ℕ → A × H => dist (z 0).2 (z m).2) P ν ≤ _
  rw [show (fun z : ℕ → A × H => dist (z 0).2 (z m).2) =
    (fun z => ‖(z m).2 - (z 0).2‖) from funext fun z => (dist_comm _ _).trans (dist_eq_norm _ _)]
  rw [eLpNorm_norm _ hnorm, eLpNorm_congr_ae htot]
  refine (eLpNorm_add_le hP).trans (add_le_add hmnorm ?_)
  convert hcent' using 2
  rw [ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_natCast]
  simp only [Q, mul_assoc, mul_left_comm (ENNReal.ofReal h) 2]

/-- Marked mesh transport: only the two endpoint marked marginals are prescribed. -/
theorem marked_mesh [StandardBorelSpace A] [Nonempty A] [FiniteDimensional ℝ H] (μ : Measure Ω) [IsProbabilityMeasure μ] {mark : Ω → A} (hm_mark : Measurable mark)
    {X v : ℝ → Ω → H} {τ p η : ℝ} (hτ : 0 ≤ τ) (hp : 2 ≤ p) (hη : 0 < η)
    (hreg : MeshRegular μ X v τ) {f : ℝ → ℝ} (hf : ContinuousOn f (Icc 0 τ))
    (hvel : ∀ t ∈ Icc 0 τ, eLpNorm (markedMean μ mark (X t) (v t)) (ENNReal.ofReal p) μ
      ≤ ENNReal.ofReal (f t)) (hnn : ∀ t ∈ Icc 0 τ, 0 ≤ f t) :
    ∃ π : MarkedPlan (markedLaw μ mark (X 0)) (markedLaw μ mark (X τ)),
      eLpNorm (fun z => dist z.2.1 z.2.2) (ENNReal.ofReal p) π.law
        ≤ ENNReal.ofReal ((∫ t in (0 : ℝ)..τ, f t) + η) := by
  rcases hτ.eq_or_lt with hz | hτ
  · subst τ
    refine ⟨MarkedPlan.ofDraw hm_mark (hreg.measurable_X 0) (hreg.measurable_X 0), ?_⟩
    change eLpNorm _ _ (μ.map (fun ω => (mark ω, X 0 ω, X 0 ω))) ≤ _
    rw [eLpNorm_map_measure (measurable_snd.fst.dist measurable_snd.snd).aestronglyMeasurable
      (hm_mark.prodMk ((hreg.measurable_X 0).prodMk (hreg.measurable_X 0))).aemeasurable]
    simp [Function.comp_def]
  obtain ⟨B₁,B₂,hB,hreg'⟩ := hreg.increments
  let a := 2 * (eLpNorm B₁ 2 μ).toReal
  let b := 2 * (eLpNorm B₁ (ENNReal.ofReal (2*p)) μ).toReal
  let c := (eLpNorm B₂ (ENNReal.ofReal p) μ).toReal
  have hP' : 1 ≤ p := by linarith
  have hQ' : 1 ≤ 2*p := by linarith
  have hb : ENNReal.ofReal b = 2 * eLpNorm B₁ (ENNReal.ofReal (2*p)) μ := by
    change ENNReal.ofReal (2 * (eLpNorm B₁ (ENNReal.ofReal (2*p)) μ).toReal) = _
    rw [ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 2), ENNReal.ofReal_toReal (hB (2*p) hQ').1.ne,
      ENNReal.ofReal_ofNat]
  have hc : ENNReal.ofReal c = eLpNorm B₂ (ENNReal.ofReal p) μ :=
    ENNReal.ofReal_toReal (hB p hP').2.ne
  have ha0 : 0 ≤ a := by dsimp [a]; positivity
  have hb0 : 0 ≤ b := by dsimp [b]; positivity
  have hc0 : 0 ≤ c := ENNReal.toReal_nonneg
  let err₁ (m : ℕ) : ℝ := (τ^2 * c) / (m : ℝ)
  let err₂ (m : ℕ) : ℝ :=
    ((τ * a / Real.sqrt (m : ℝ)) * (τ * b)^(p-1))^(1/p)
  have hlim₁ : Tendsto err₁ atTop (nhds 0) := tendsto_const_div_atTop_nhds_zero_nat _
  have hlim₂' : Tendsto (fun m : ℕ => (τ*a / Real.sqrt (m : ℝ)) * (τ*b)^(p-1)) atTop (nhds 0) :=
    by simpa using (tendsto_const_nhds.div_atTop (Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop)
      : Tendsto (fun m : ℕ => (τ*a) / Real.sqrt (m : ℝ)) atTop (nhds 0)).mul_const ((τ*b)^(p-1))
  have hlim₂ : Tendsto err₂ atTop (nhds 0) := by
    have hx : ContinuousAt (fun x : ℝ => x^(1/p)) 0 :=
      continuousAt_id.rpow_const (Or.inr (by positivity))
    have ht := hx.tendsto.comp hlim₂'
    rw [show (0 : ℝ)^(1/p) = 0 from Real.zero_rpow (by positivity)] at ht
    exact ht
  obtain ⟨m, hm, hgrid, he₁, he₂⟩ := ((eventually_gt_atTop (0 : ℕ)).and
    ((mesh_left_sum_le hτ (by positivity : 0 < η/3) hf).and
      ((hlim₁.eventually (gt_mem_nhds (by positivity : 0 < η/3))).and
       (hlim₂.eventually (gt_mem_nhds (by positivity : 0 < η/3)))))).exists
  let h := τ / (m : ℝ)
  let t := fun k : ℕ => (k : ℝ) * h
  have hm₀ : 0 < (m : ℝ) := by exact_mod_cast hm
  have hh : 0 < h := div_pos hτ hm₀
  have ht0 : t 0 = 0 := by simp [t]
  have htm : t m = τ := by dsimp [t, h]; field_simp
  have hdiff (i : ℕ) : t (i+1) - t i = h := by simp only [t, Nat.cast_add, Nat.cast_one]; ring
  have htmem (i : ℕ) (hi : i ≤ m) : t i ∈ Icc 0 τ := by
    refine ⟨by dsimp [t]; positivity, ?_⟩
    rw [← htm]
    exact mul_le_mul_of_nonneg_right (by exact_mod_cast hi) hh.le
  let grid := fun k => X (t k)
  let π := resamplingPlan μ hm_mark (fun i => hreg.measurable_X (t i)) m
  have hbound := mesh_of_bounds μ hm_mark grid (fun k => v (t k)) (fun k => hreg.measurable_X _)
    (fun k => hreg.measurable_v _) hp hh (fun k => f (t k)) B₁ B₂
    (fun r hr => (hB r hr).1) (hB p hP').2
    (fun i hi ω => by
      have h := (hreg' ω (t (i+1)) (t i) (htmem _ hi) (htmem _ hi.le)).1
      rw [hdiff, abs_of_pos hh] at h
      exact h.trans (mul_le_mul_of_nonneg_left (le_abs_self _) hh.le))
    (fun i hi ω => by
      have h := (hreg' ω (t (i+1)) (t i) (htmem _ hi) (htmem _ hi.le)).2
      rw [hdiff] at h
      exact h.trans (mul_le_mul_of_nonneg_left (le_abs_self _) (sq_nonneg _)))
    (fun i hi => hvel _ (htmem _ hi.le))
  have heq₁ : (m : ℝ) * h^2 * c = err₁ m := by dsimp [h,err₁]; field_simp
  have heq₂ : Real.sqrt (m : ℝ) * (h * a) = τ*a / Real.sqrt (m : ℝ) := by
    have hs := Real.sq_sqrt hm₀.le
    have hs₀ := Real.sqrt_pos.2 hm₀
    dsimp [h]
    field_simp
    nlinarith [congrArg (fun u : ℝ => τ*a*u) hs]
  have heq₃ : (m : ℝ) * h = τ := by dsimp [h]; field_simp
  change eLpNorm (fun z => dist z.2.1 z.2.2) (ENNReal.ofReal p) π.law ≤
    (∑ i : Fin m, ENNReal.ofReal h * ENNReal.ofReal (f (t i))) +
    ENNReal.ofReal ((m : ℝ) * h^2) * eLpNorm B₂ (ENNReal.ofReal p) μ +
    (ENNReal.ofReal (Real.sqrt m * (h * a)) *
      (ENNReal.ofReal ((m : ℝ) * h) * (2 * eLpNorm B₁ (ENNReal.ofReal (2*p)) μ))^(p-1))^(1/p) at hbound
  have hsum0 : ∀ i : Fin m, 0 ≤ h * f (t i) := fun i =>
    mul_nonneg hh.le (hnn _ (htmem _ i.isLt.le))
  have he₁0 : 0 ≤ err₁ m := by dsimp [err₁]; positivity
  have he₂0 : 0 ≤ err₂ m := by dsimp [err₂]; positivity
  have hsum : (∑ i : Fin m, ENNReal.ofReal h * ENNReal.ofReal (f (t i))) =
      ENNReal.ofReal (∑ i : Fin m, h * f (t i)) := by
    rw [ENNReal.ofReal_sum_of_nonneg (fun i _ => hsum0 i)]
    exact Finset.sum_congr rfl fun i _ => (ENNReal.ofReal_mul hh.le).symm
  have hprod₁ : ENNReal.ofReal ((m : ℝ) * h^2) * eLpNorm B₂ (ENNReal.ofReal p) μ = ENNReal.ofReal (err₁ m) := by
    rw [← hc, ← ENNReal.ofReal_mul (by positivity), heq₁]
  have hprod₂ : (ENNReal.ofReal (Real.sqrt m * (h * a)) *
      (ENNReal.ofReal ((m : ℝ) * h) * (2 * eLpNorm B₁ (ENNReal.ofReal (2*p)) μ))^(p-1))^(1/p) =
      ENNReal.ofReal (err₂ m) := by
    rw [← hb, heq₂, heq₃, ← ENNReal.ofReal_mul hτ.le,
      ENNReal.ofReal_rpow_of_nonneg (show 0 ≤ τ*b by positivity) (show 0 ≤ (p-1 : ℝ) by linarith),
      ← ENNReal.ofReal_mul (show 0 ≤ τ*a / Real.sqrt (m : ℝ) by positivity),
      ENNReal.ofReal_rpow_of_nonneg (by positivity) (show 0 ≤ 1/p by positivity)]
  rw [hsum,hprod₁,hprod₂,
    ← ENNReal.ofReal_add (Finset.sum_nonneg fun i _ => hsum0 i) he₁0,
    ← ENNReal.ofReal_add (add_nonneg (Finset.sum_nonneg fun i _ => hsum0 i) he₁0) he₂0] at hbound
  have harr : (∑ i : Fin m, h * f (t i)) + err₁ m + err₂ m ≤ (∫ t in (0 : ℝ)..τ, f t) + η := by
    rw [Fin.sum_univ_eq_sum_range (f := fun i => h * f (t i))]
    change (∑ k ∈ Finset.range m, h * f (t k)) ≤ _ at hgrid
    linarith
  have hplan : ∃ q : MarkedPlan (markedLaw μ mark (X (t 0))) (markedLaw μ mark (X (t m))),
      eLpNorm (fun z => dist z.2.1 z.2.2) (ENNReal.ofReal p) q.law ≤
        ENNReal.ofReal ((∫ t in (0 : ℝ)..τ, f t) + η) :=
    ⟨π, hbound.trans (ENNReal.ofReal_le_ofReal harr)⟩
  have heq : (t 0, t m) = (0, τ) := Prod.ext ht0 htm
  exact (congrArg (fun z : ℝ × ℝ =>
    ∃ q : MarkedPlan (markedLaw μ mark (X z.1)) (markedLaw μ mark (X z.2)),
      eLpNorm (fun u => dist u.2.1 u.2.2) (ENNReal.ofReal p) q.law ≤
        ENNReal.ofReal ((∫ t in (0 : ℝ)..τ, f t) + η)) heq).mp hplan

end TensorEngine.Programs.OuterNG.Transcript
