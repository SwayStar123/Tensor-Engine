/- Proof of `route_multiscale_history_transfer_identity` (`tensor_engine/claims/topk_limit.py`). -/
import TensorEngine.Proofs.CLT.VaryingLimit
import TensorEngine.Proofs.TopKLimit.RouteCmpHistoryTransfer

open MeasureTheory Filter Topology Set

noncomputable section

namespace TensorEngine
open TopKLimit

variable {T B N m : ℕ}

private abbrev Levels (m T B N : ℕ) := Fin (m + 1) → CmpIdx T B N → ℝ
private abbrev Flags (m T B N : ℕ) := Fin m → CmpIdx T B N → ℝ
private abbrev Ratios (m T B N : ℕ) := Fin (m + 1) → Levels m T B N

private theorem eq_zero_before_lead (x : Levels m T B N) (i : CmpIdx T B N) {l : Fin (m + 1)}
    (hl : l < leadLevel x i) : x l i = 0 := by
  classical
  by_contra hn
  rw [leadLevel, dite_eq_left ⟨l, hn⟩] at hl
  exact (not_lt_of_ge (Finset.min'_le _ _ (by simp [hn]))) hl

private theorem ne_zero_at_lead (x : Levels m T B N) (i : CmpIdx T B N)
    (h : ∃ l, x l i ≠ 0) : levelCmp x i ≠ 0 := by
  classical
  rw [levelCmp, leadLevel, dite_eq_left h]
  exact (Finset.mem_filter.mp (Finset.min'_mem (Finset.univ.filter fun l => x l i ≠ 0) _)).2

private theorem ne_zero_at_lead_of_ne_last (x : Levels m T B N) (i : CmpIdx T B N)
    (h : leadLevel x i ≠ Fin.last m) : x (leadLevel x i) i ≠ 0 := by
  apply ne_zero_at_lead
  by_contra hn
  exact h (by simp [leadLevel, hn])

/-- On exact-zero flags, the polynomial weight is one at the lead and zero elsewhere. -/
private def leadWeight (z : Flags m T B N) (l : Fin (m + 1)) (i : CmpIdx T B N) : ℝ :=
  (∏ j ∈ Finset.univ.filter (fun j : Fin m => j.castSucc < l), z j i) *
    Fin.lastCases 1 (fun j => 1 - z j i) l

private theorem continuous_leadWeight (l : Fin (m + 1)) (i : CmpIdx T B N) :
    Continuous (fun z : Flags m T B N => leadWeight z l i) := by
  unfold leadWeight
  apply Continuous.mul
  · exact continuous_finsetProd _ fun j _ => (continuous_apply i).comp (continuous_apply j)
  · induction l using Fin.lastCases with
    | last => simpa only [Fin.lastCases_last] using (continuous_const : Continuous (fun _ : Flags m T B N => (1 : ℝ)))
    | cast j =>
      simp only [Fin.lastCases_castSucc]
      exact continuous_const.sub ((continuous_apply i).comp (continuous_apply j))

private theorem leadWeight_exact (x : Levels m T B N) (l : Fin (m + 1)) (i : CmpIdx T B N) :
    leadWeight (levelZero x) l i = if l = leadLevel x i then 1 else 0 := by
  classical
  have hprefix (hl : l ≤ leadLevel x i) :
      ∏ j ∈ Finset.univ.filter (fun j : Fin m => j.castSucc < l), levelZero x j i = 1 :=
    Finset.prod_eq_one fun j hj => by
      simp [levelZero, eq_zero_before_lead x i ((Finset.mem_filter.mp hj).2.trans_le hl)]
  rcases lt_trichotomy l (leadLevel x i) with h | rfl | h
  · obtain ⟨j, rfl⟩ := Fin.eq_castSucc_of_ne_last (h.trans_le (Fin.le_last _)).ne
    simp [leadWeight, h.ne, levelZero, eq_zero_before_lead x i h]
  · rw [ite_eq_left rfl, leadWeight, hprefix le_rfl, one_mul]
    by_cases h : leadLevel x i = Fin.last m
    · simp [h]
    · obtain ⟨j, hj⟩ := Fin.eq_castSucc_of_ne_last h
      have hlead := ne_zero_at_lead_of_ne_last x i h
      rw [← hj] at hlead ⊢
      simp [levelZero, hlead]
  · have hn := (h.trans_le (Fin.le_last _)).ne
    obtain ⟨j, hj⟩ := Fin.eq_castSucc_of_ne_last hn
    have hlead := ne_zero_at_lead_of_ne_last x i hn
    rw [← hj] at hlead h
    have hp : ∏ j ∈ Finset.univ.filter (fun j : Fin m => j.castSucc < l), levelZero x j i = 0 :=
      Finset.prod_eq_zero (i := j) (Finset.mem_filter.mpr ⟨Finset.mem_univ _, h⟩) (by simp [levelZero, hlead])
    have hne : l ≠ leadLevel x i := hj ▸ h.ne'
    simp [leadWeight, hp, hne]

private def tailRatio (ρ : ℕ → Levels m T B N) (n : ℕ) : Ratios m T B N :=
  fun a b i => if a < b then ρ n b i / ρ n a i else 0

private theorem tailRatio_zero {ρ : ℕ → Levels m T B N} (hρ : ∀ n l i, 0 < ρ n l i)
    (hρ0 : ∀ (l : Fin m) i, Tendsto (fun n => ρ n l.succ i / ρ n l.castSucc i) atTop (𝓝 0)) :
    Tendsto (tailRatio ρ) atTop (𝓝 0) := by
  refine tendsto_pi_nhds.mpr fun a => tendsto_pi_nhds.mpr fun b => tendsto_pi_nhds.mpr fun i => ?_
  have hratio (b : Fin (m + 1)) (hab : a < b) :
      Tendsto (fun n => ρ n b i / ρ n a i) atTop (𝓝 0) := by
    induction b using Fin.induction with
    | zero => exact (Fin.not_lt_zero _ hab).elim
    | succ l ih =>
      have ha : a ≤ l.castSucc := Nat.le_of_lt_succ hab
      rcases ha.lt_or_eq with h | rfl
      · have ht := (hρ0 l i).mul (ih h)
        rw [zero_mul] at ht
        exact ht.congr (fun n => div_mul_div_cancel₀ (hρ n l.castSucc i).ne')
      · exact hρ0 l i
  by_cases hab : a < b
  · simpa [tailRatio, hab] using hratio b hab
  · simp [tailRatio, hab]

/-- Read the leading level and add the later levels weighted by their scale ratios. -/
private def scaledLevels (p : (Levels m T B N × Flags m T B N) × Ratios m T B N) :
    CmpIdx T B N → ℝ :=
  fun i => ∑ a, leadWeight p.1.2 a i * (p.1.1 a i + ∑ b, p.2 a b i * p.1.1 b i)

private theorem continuous_scaledLevels :
    Continuous (scaledLevels (T := T) (B := B) (N := N) (m := m)) := by
  refine continuous_pi fun i => continuous_finsetSum _ fun a _ => ?_
  refine ((continuous_leadWeight a i).comp (continuous_snd.comp continuous_fst)).mul ?_
  have hx (b : Fin (m + 1)) :
      Continuous (fun p : (Levels m T B N × Flags m T B N) × Ratios m T B N => p.1.1 b i) := by
    fun_prop
  exact (hx a).add (continuous_finsetSum _ fun b _ => (by fun_prop : Continuous (fun p => p.2 a b i)).mul (hx b))

private theorem scaledLevels_exact (x : Levels m T B N) (R : Ratios m T B N) (i : CmpIdx T B N) :
    scaledLevels ((x, levelZero x), R) i =
      x (leadLevel x i) i + ∑ b, R (leadLevel x i) b i * x b i := by
  classical
  simp [scaledLevels, leadWeight_exact, ite_mul]

private theorem scaledLevels_tailRatio (x : Levels m T B N) (ρ : ℕ → Levels m T B N)
    (hρ : ∀ n l i, 0 < ρ n l i) (n : ℕ) (i : CmpIdx T B N) :
    scaledLevels ((x, levelZero x), tailRatio ρ n) i =
      (ρ n (leadLevel x i) i)⁻¹ * ∑ b, ρ n b i * x b i := by
  classical
  let a := leadLevel x i
  rw [scaledLevels_exact, Finset.mul_sum]
  change x a i + ∑ b, tailRatio ρ n a b i * x b i = _
  rw [← Finset.sum_erase_add _ _ (Finset.mem_univ a), show tailRatio ρ n a a i = 0 by simp [tailRatio],
    zero_mul, add_zero, ← Finset.sum_erase_add _ _ (Finset.mem_univ a)]
  have he : (ρ n a i)⁻¹ * (ρ n a i * x a i) = x a i := by
    rw [← mul_assoc, inv_mul_cancel₀ (hρ n a i).ne', one_mul]
  rw [he, add_comm (x a i)]
  congr 1
  apply Finset.sum_congr rfl
  intro b hb
  by_cases hab : a < b
  · simp [tailRatio, hab, div_eq_mul_inv, a, mul_assoc, mul_left_comm]
  · have hba : b < a := lt_of_le_of_ne (le_of_not_gt hab) (Finset.mem_erase.mp hb).1
    simp [tailRatio, hab, eq_zero_before_lead x i hba]

theorem route_multiscale_history_transfer_identity_holds : route_multiscale_history_transfer_identity := by
  intro T B N m k Ω _ P _ s ρ hρ hρ0 X hX μ _ hμ hz
  classical
  have : SecondCountableTopology (CmpIdx T B N → ℝ) := inferInstance
  have : BorelSpace (Levels m T B N × Flags m T B N) := Prod.borelSpace
  let r n (ω : Ω n) i := (ρ n (leadLevel (X n ω) i) i)⁻¹
  let G (p : Levels m T B N × Flags m T B N) := scaledLevels (p, 0)
  have hc (R : Ratios m T B N) :
      Continuous (fun p : Levels m T B N × Flags m T B N => scaledLevels (p, R)) :=
    continuous_scaledLevels.comp (continuous_id.prodMk continuous_const)
  have hG : AEMeasurable G μ := (hc 0).measurable.aemeasurable
  have hG_eq : G =ᵐ[μ] fun p => levelCmp p.1 := by
    filter_upwards [ae_iff.mpr hz] with p hp
    obtain ⟨x, z⟩ := p
    change z = levelZero x at hp
    subst z
    funext i
    simp [G, scaledLevels_exact, levelCmp]
  let ν := μ.map G
  have : IsProbabilityMeasure ν := (Measure.isProbabilityMeasure_map_iff hG).2 inferInstance
  have hν : ν = μ.map (fun p => levelCmp p.1) := Measure.map_congr hG_eq
  have hm : AEMeasurable (fun p : Levels m T B N × Flags m T B N => levelCmp p.1) μ :=
    hG.congr hG_eq
  have hlaw : InLawTo P (fun n ω => cmpField (r n ω) (s n ω)) ν := by
    have hLift := CLT.infinitePi_lift_tendstoInDistribution P (inLawTo_iff_tendstoInDistribution.mp hμ)
    have hRatios : TendstoInMeasure (Measure.infinitePi P)
        (fun n (_ : ∀ j, Ω j) => tailRatio ρ n) atTop (fun _ => 0) :=
      tendstoInMeasure_of_tendsto_ae (fun _ => aestronglyMeasurable_const)
        (Eventually.of_forall fun _ => tailRatio_zero hρ hρ0)
    have hL := hLift.continuous_comp_prodMk_of_tendstoInMeasure_const (E' := Ratios m T B N)
      continuous_scaledLevels hRatios (fun _ => aemeasurable_const)
    have he n (ω : Ω n) : scaledLevels ((X n ω, levelZero (X n ω)), tailRatio ρ n) =
        cmpField (r n ω) (s n ω) := by
      funext i
      rw [scaledLevels_tailRatio _ _ hρ]
      simp only [cmpField, r, hX]
    have hmeas n : AEMeasurable (fun ω => cmpField (r n ω) (s n ω)) (P n) := by
      exact ((hc (tailRatio ρ n)).measurable.comp_aemeasurable (hμ.1 n)).congr (Eventually.of_forall (he n))
    have hMap n : (Measure.infinitePi P).map
        (fun ω => scaledLevels ((X n (ω n), levelZero (X n (ω n))), tailRatio ρ n)) =
        (P n).map (fun ω => cmpField (r n ω) (s n ω)) := by
      simp only [he]
      exact (CLT.infinitePi_lift_identDistrib P n (hmeas n)).map_eq
    have hd := CLT.tendstoInDistribution_of_map_eq hL hmeas (fun n => (hMap n).symm)
    exact inLawTo_iff_tendstoInDistribution.mpr (CLT.tendstoInDistribution_id_of_map_eq hd rfl)
  have hh := route_cmp_history_transfer_identity_holds k P s r (fun n ω i => inv_pos.mpr (hρ n _ i)) ν hlaw
  have hstrict : MeasurableSet {D : CmpIdx T B N → ℝ | ¬ CutStrictHist k D} := by
    have he : (⋃ H ∈ (univ : Set (Hist T B N)), cutRegion k H) = {D | CutStrictHist k D} := by
      rw [iUnion_cutRegion]
      simp
    exact (he ▸ (isOpen_biUnion fun H _ => cutRegion_open k H).measurableSet).compl
  have hnull : ν {D | ¬ CutStrictHist k D} = μ {p | ¬ CutStrictHist k (levelCmp p.1)} := by
    rw [hν, Measure.map_apply_of_aemeasurable hm hstrict]
    rfl
  refine ⟨fun hs H => ?_, fun hk hatom => ?_⟩
  · have hs' := hnull.trans hs
    have hhist := aemeasurable_cutHist k ν hs'
    have hset : NullMeasurableSet {D | cutHist k D = H} (μ.map fun p => levelCmp p.1) :=
      hν ▸ hhist.nullMeasurable (measurableSet_singleton H)
    have he : ν {D | cutHist k D = H} = μ {p | cutHist k (levelCmp p.1) = H} :=
      (congrArg (fun η : Measure (CmpIdx T B N → ℝ) => η {D | cutHist k D = H}) hν).trans
        (Measure.map_apply₀ hm hset)
    rw [← he]
    exact hh.1 hs' H
  · rw [← hnull]
    apply hh.2 hk
    intro i hi
    obtain ⟨l, hl⟩ := hatom i hi
    have hzero : MeasurableSet {D : CmpIdx T B N → ℝ | D i = 0} :=
      measurableSet_eq_fun (measurable_pi_apply i) measurable_const
    rw [hν, Measure.map_apply_of_aemeasurable hm hzero]
    exact measure_mono_null (fun p hp => by
      have hall (b : Fin (m + 1)) : p.1 b i = 0 := by
        by_contra hb
        exact ne_zero_at_lead p.1 i ⟨b, hb⟩ hp
      exact ⟨fun b _ => hall b, hall l⟩) hl

end TensorEngine
