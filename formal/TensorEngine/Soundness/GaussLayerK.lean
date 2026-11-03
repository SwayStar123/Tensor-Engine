/- One hidden matrix, given by its three uses, is swapped for its rank-two conditional law `gaussUses (G, η, ζ)` over
   any past (`law_swap`): `gaussLayerT2` after freezing the three uses (`runTr_freeze`). -/
import TensorEngine.Soundness.Run

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (stdG)

section Swap

variable {k d n : ℕ} (S : Setup k d)

/-- The law of (G, η, ζ). -/
def g3Law (n : ℕ) : Measure (Fin 3 → Fin n → ℝ) := Measure.pi fun _ => stdG (Fin n)

instance : IsProbabilityMeasure (g3Law n) := by
  unfold g3Law
  infer_instance

/-! ### The data of `gaussLayerT2` at weight j -/

section Defs

variable {Ω' : Type*}

/-- The unit direction of weight j's init input. -/
def swu (Wi : Ω' → Fin n → Fin d → ℝ) (U : Ω' → Fin (k - 1) → Uses n) (j : Fin (k - 1)) (ω : Ω') :
    Fin n → ℝ :=
  unitDir (S.φ ∘ runH S (Wi ω) (U ω) j.val)

/-- The `fw` output from `G = W û`. -/
def swA (Win : Fin n → Fin d → ℝ) (L : Fin (k - 1) → Uses n) (j : Fin (k - 1)) (G : Fin n → ℝ) : Fin n → ℝ :=
  fun i => Real.sqrt (∑ l, (S.φ ∘ runH S Win L j.val) l ^ 2) * G i

/-- The backprop above weight j, given `G`. -/
def swY (Wi : Ω' → Fin n → Fin d → ℝ) (Z : Ω' → Fin n → ℝ) (U : Ω' → Fin (k - 1) → Uses n) (j : Fin (k - 1))
    (p : Ω' × (Fin n → ℝ)) : Fin n → ℝ :=
  frzY S (Wi p.1) (Z p.1) (U p.1) j (swA S (Wi p.1) (U p.1) j p.2)

/-- The moved input of weight j, given `G` and `ξ`. -/
def swU (Wi : Ω' → Fin n → Fin d → ℝ) (Z : Ω' → Fin n → ℝ) (U : Ω' → Fin (k - 1) → Uses n) (j : Fin (k - 1))
    (q : (Ω' × (Fin n → ℝ)) × (Fin n → ℝ)) : Fin n → ℝ :=
  frzU S (Wi q.1.1) (Z q.1.1) (U q.1.1) j (swA S (Wi q.1.1) (U q.1.1) j q.1.2) q.2

/-- The trace from the past, `G`, `ξ` and the third use. -/
def swPhi (Wi : Ω' → Fin n → Fin d → ℝ) (Z : Ω' → Fin n → ℝ) (U : Ω' → Fin (k - 1) → Uses n) (j : Fin (k - 1))
    (x : ((Ω' × (Fin n → ℝ)) × (Fin n → ℝ)) × (Fin n → ℝ)) : Tr k n :=
  runTr S (Wi x.1.1.1) (Z x.1.1.1) (Function.update (U x.1.1.1) j
    (fixUses (swA S (Wi x.1.1.1) (U x.1.1.1) j x.1.1.2) x.1.2 x.2))

end Defs

/-! ### Pointwise identities -/

section Pointwise

variable {Ω' : Type*} (Wi : Ω' → Fin n → Fin d → ℝ) (Z : Ω' → Fin n → ℝ) (U : Ω' → Fin (k - 1) → Uses n)
  (j : Fin (k - 1))

/-- The matrix's trace is the trace at its frozen uses (`runTr_freeze`). -/
lemma swap_mat (ω : Ω') (W : Fin n × Fin n → ℝ) :
    runTr S (Wi ω) (Z ω) (Function.update (U ω) j (matUses W))
      = swPhi S Wi Z U j (useW (swu S Wi U j) (swY S Wi Z U j) (swU S Wi Z U j) (ω, W)) := by
  have hA : (matUses W).fw (S.φ ∘ runH S (Wi ω) (U ω) j.val) = swA S (Wi ω) (U ω) j (rowLin (swu S Wi U j ω) W) := by
    funext i
    simp only [matUses, swA, rowLin, LinearMap.coe_mk, AddHom.coe_mk, swu, Finset.mul_sum]
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [mul_left_comm, ← eq_sqrt_mul_unitDir (S.φ ∘ runH S (Wi ω) (U ω) j.val) l]
  rw [runTr_freeze, hA]
  rfl

/-- The conditional law's trace is the trace at its frozen uses (`runTr_freeze`). -/
lemma swap_gauss (g : Fin 3 → Fin n → ℝ) (ω : Ω') :
    runTr S (Wi ω) (Z ω) (Function.update (U ω) j (gaussUses g))
      = swPhi S Wi Z U j (recombine (swu S Wi U j) (swY S Wi Z U j) (swU S Wi Z U j)
        (((ω, g 0), g 1), lawVec (unitDir (swY S Wi Z U j (ω, g 0))) (g 1)
          (thirdIn (swu S Wi U j) (swY S Wi Z U j) (swU S Wi Z U j) ((ω, g 0), g 1)) (g 2))) := by
  rw [runTr_freeze]
  rfl

end Pointwise

/-! ### Measurability -/

section Meas

variable {Ω' : Type*} [MeasurableSpace Ω'] {Wi : Ω' → Fin n → Fin d → ℝ} {Z : Ω' → Fin n → ℝ}
  {U : Ω' → Fin (k - 1) → Uses n} (hS : Hyp S) (j : Fin (k - 1))

lemma measUses_comp {Ω₁ : Type*} [MeasurableSpace Ω₁] {V : Ω' → Uses n} (hV : MeasUses V) {π : Ω₁ → Ω'}
    (hπ : Measurable π) : MeasUses fun x => V (π x) :=
  ⟨hV.1.comp (hπ.prodMap measurable_id), hV.2.1.comp (hπ.prodMap measurable_id),
    hV.2.2.comp (hπ.prodMap measurable_id)⟩

lemma measUses_update {V : Ω' → Uses n} (hU : ∀ m, MeasUses fun ω => U ω m) (hV : MeasUses V) :
    ∀ m, MeasUses fun ω => Function.update (U ω) j (V ω) m := by
  intro m
  by_cases h : m = j
  · subst h
    simpa using hV
  · simpa [Function.update_of_ne h] using hU m

variable (hWi : Measurable Wi) (hZ : Measurable Z) (hU : ∀ m, MeasUses fun ω => U ω m)

include hS hWi hZ hU

lemma measurable_runH_sw : Measurable fun ω => runH S (Wi ω) (U ω) j.val :=
  (measurable_pi_apply (⟨j.val, by omega⟩ : Fin k)).comp
    (measurable_fst.comp (measurable_fst.comp (measurable_runTr hS hWi hZ hU)))

lemma measurable_swu : Measurable (swu S Wi U j) := by
  have hφ := hS.smooth.continuous.measurable
  have h := measurable_runH_sw S hS j hWi hZ hU
  exact measurable_pi_iff.2 fun i => measurable_unitDir
    (fun l => hφ.comp ((measurable_pi_apply l).comp h)) i

/-- The trace at weight j's uses frozen at measurable outputs is measurable. -/
lemma measurable_fixTr {Ω₁ : Type*} [MeasurableSpace Ω₁] {π : Ω₁ → Ω'} (hπ : Measurable π)
    {a b c : Ω₁ → Fin n → ℝ} (ha : Measurable a) (hb : Measurable b) (hc : Measurable c) :
    Measurable fun x => runTr S (Wi (π x)) (Z (π x)) (Function.update (U (π x)) j (fixUses (a x) (b x) (c x))) :=
  measurable_runTr hS (hWi.comp hπ) (hZ.comp hπ)
    (measUses_update j (fun m => measUses_comp (hU m) hπ) (measUses_fix ha hb hc))

lemma measurable_swA {Ω₁ : Type*} [MeasurableSpace Ω₁] {π : Ω₁ → Ω'} (hπ : Measurable π)
    {G : Ω₁ → Fin n → ℝ} (hG : Measurable G) :
    Measurable fun x => swA S (Wi (π x)) (U (π x)) j (G x) := by
  have hφ := hS.smooth.continuous.measurable
  have h := (measurable_runH_sw S hS j hWi hZ hU).comp hπ
  refine measurable_pi_iff.2 fun i => ?_
  have hs : Measurable fun x => Real.sqrt (∑ l, (S.φ ∘ runH S (Wi (π x)) (U (π x)) j.val) l ^ 2) :=
    (Finset.measurable_sum _ fun l _ => (hφ.comp ((measurable_pi_apply l).comp h)).pow_const 2).sqrt
  exact hs.mul ((measurable_pi_apply i).comp hG)

lemma measurable_swY : Measurable (swY S Wi Z U j) := by
  have hA := measurable_swA S hS j hWi hZ hU (measurable_fst (α := Ω') (β := Fin n → ℝ)) measurable_snd
  have h := measurable_fixTr S hS j hWi hZ hU (measurable_fst (α := Ω') (β := Fin n → ℝ)) hA
    (b := fun _ => 0) (c := fun _ => 0) measurable_const measurable_const
  exact (measurable_pi_apply (⟨j.val + 1, by omega⟩ : Fin k)).comp
    (measurable_fst.comp (measurable_snd.comp (measurable_fst.comp h)))

lemma measurable_swU : Measurable (swU S Wi Z U j) := by
  have hφ := hS.smooth.continuous.measurable
  have hπ : Measurable fun q : (Ω' × (Fin n → ℝ)) × (Fin n → ℝ) => q.1.1 := measurable_fst.comp measurable_fst
  have hA := measurable_swA S hS j hWi hZ hU hπ (measurable_snd.comp measurable_fst)
  have h := measurable_fixTr S hS j hWi hZ hU hπ hA measurable_snd (c := fun _ => 0) measurable_const
  refine measurable_pi_iff.2 fun i => hφ.comp ((measurable_pi_apply i).comp ?_)
  exact (measurable_pi_apply (⟨j.val, by omega⟩ : Fin k)).comp
    (measurable_snd.comp (measurable_snd.comp (measurable_fst.comp h)))

lemma measurable_swPhi : Measurable (swPhi S Wi Z U j) := by
  have hπ : Measurable fun x : ((Ω' × (Fin n → ℝ)) × (Fin n → ℝ)) × (Fin n → ℝ) => x.1.1.1 :=
    measurable_fst.comp (measurable_fst.comp measurable_fst)
  exact measurable_fixTr S hS j hWi hZ hU hπ
    (measurable_swA S hS j hWi hZ hU hπ (measurable_snd.comp (measurable_fst.comp measurable_fst)))
    (measurable_snd.comp measurable_fst) measurable_snd

end Meas

/-! ### Three Gaussians -/

lemma mp_g3 (n : ℕ) : MeasurePreserving (fun g : Fin 3 → Fin n → ℝ => ((g 0, g 1), g 2)) (g3Law n)
    (((stdG (Fin n)).prod (stdG (Fin n))).prod (stdG (Fin n))) := by
  have h1 := measurePreserving_piFinSuccAbove (fun _ : Fin 3 => stdG (Fin n)) (Fin.last 2)
  have h2 := measurePreserving_piFinTwo (fun _ : Fin 2 => stdG (Fin n))
  have h3 := (h2.prod (MeasurePreserving.id (stdG (Fin n)))).comp
    ((Measure.measurePreserving_swap (μ := stdG (Fin n)) (ν := Measure.pi fun _ : Fin 2 => stdG (Fin n))).comp h1)
  unfold g3Law
  convert h3 using 1
  funext g
  simp [MeasurableEquiv.piFinSuccAbove_apply, MeasurableEquiv.piFinTwo_apply]
  exact ⟨rfl, rfl⟩

lemma mp_swapRows {Ω' : Type*} [MeasurableSpace Ω'] (μ : Measure Ω') [IsProbabilityMeasure μ] :
    MeasurePreserving (fun p : Ω' × (Fin 3 → Fin n → ℝ) => (((p.1, p.2 0), p.2 1), p.2 2)) (μ.prod (g3Law n))
      ((((μ.prod (stdG (Fin n))).prod (stdG (Fin n))).prod (stdG (Fin n)))) :=
  (((measurePreserving_prodAssoc μ (stdG (Fin n)) (stdG (Fin n))).symm.prod (MeasurePreserving.id _)).comp
    (measurePreserving_prodAssoc μ ((stdG (Fin n)).prod (stdG (Fin n))) (stdG (Fin n))).symm).comp
      ((MeasurePreserving.id μ).prod (mp_g3 n))

/-- `gaussLayerT2` with u = unitDir(φ(h_j)), Y = `swY`, U = `swU` (`runTr_freeze` on both sides). -/
theorem law_swap (hS : Hyp S) (hn : 0 < n) {Ω' : Type*} [MeasurableSpace Ω'] (μ : Measure Ω')
    [IsProbabilityMeasure μ] (j : Fin (k - 1)) {Wi : Ω' → Fin n → Fin d → ℝ} {Z : Ω' → Fin n → ℝ}
    {U : Ω' → Fin (k - 1) → Uses n} (hWi : Measurable Wi) (hZ : Measurable Z) (hU : ∀ m, MeasUses fun ω => U ω m) :
    (μ.prod (stdG (Fin n × Fin n))).map (fun p => runTr S (Wi p.1) (Z p.1) (Function.update (U p.1) j (matUses p.2)))
      = (μ.prod (g3Law n)).map
        (fun p => runTr S (Wi p.1) (Z p.1) (Function.update (U p.1) j (gaussUses p.2))) := by
  have hu := measurable_swu S hS j hWi hZ hU
  have hY := measurable_swY S hS j hWi hZ hU
  have hU' := measurable_swU S hS j hWi hZ hU
  have hΦ := measurable_swPhi S hS j hWi hZ hU
  have hT := gaussLayerT2 μ (swu S Wi U j) hu (fun ω => sum_sq_unitDir hn _) (swY S Wi Z U j) hY
    (swU S Wi Z U j) hU'
  have hF : Measurable (useW (swu S Wi U j) (swY S Wi Z U j) (swU S Wi Z U j)) := by
    have hpair : Measurable fun x : Ω' × (Fin n × Fin n → ℝ) =>
        ((x.1, rowLin (swu S Wi U j x.1) x.2), restLin (swu S Wi U j x.1) x.2) :=
      (measurable_fst.prodMk (measurable_rowLin hu)).prodMk (measurable_restLin hu)
    have h := (measurable_stepOut hu hY hU').comp hpair
    rwa [show useW (swu S Wi U j) (swY S Wi Z U j) (swU S Wi Z U j) = fun x =>
      stepOut (swu S Wi U j) (swY S Wi Z U j) (swU S Wi Z U j) (x.1, rowLin (swu S Wi U j x.1) x.2)
        (restLin (swu S Wi U j x.1) x.2) from funext useW_eq]
  have hq : Measurable fun q : ((Ω' × (Fin n → ℝ)) × (Fin n → ℝ)) × (Fin n → ℝ) =>
      (q.1, lawVec (unitDir (swY S Wi Z U j q.1.1)) q.1.2
        (thirdIn (swu S Wi U j) (swY S Wi Z U j) (swU S Wi Z U j) q.1) q.2) := by
    refine measurable_fst.prodMk (measurable_lawVec ?_ (measurable_snd.comp measurable_fst) ?_ measurable_snd)
    · exact (measurable_unitDir_Y hY).comp (measurable_fst.comp measurable_fst)
    · exact (measurable_thirdIn hu hY hU').comp measurable_fst
  have hR := measurable_recombine hu hY hU'
  have hT' : (μ.prod (stdG (Fin n × Fin n))).map (useW (swu S Wi U j) (swY S Wi Z U j) (swU S Wi Z U j))
      = ((((μ.prod (stdG (Fin n))).prod (stdG (Fin n))).prod (stdG (Fin n)))).map
        (recombine (swu S Wi U j) (swY S Wi Z U j) (swU S Wi Z U j) ∘ fun q => (q.1, lawVec
          (unitDir (swY S Wi Z U j q.1.1)) q.1.2
          (thirdIn (swu S Wi U j) (swY S Wi Z U j) (swU S Wi Z U j) q.1) q.2)) := by
    exact hT
  calc (μ.prod (stdG (Fin n × Fin n))).map
        (fun p => runTr S (Wi p.1) (Z p.1) (Function.update (U p.1) j (matUses p.2)))
      = (μ.prod (stdG (Fin n × Fin n))).map
        (swPhi S Wi Z U j ∘ useW (swu S Wi U j) (swY S Wi Z U j) (swU S Wi Z U j)) := by
        congr 1
        funext p
        exact swap_mat S Wi Z U j p.1 p.2
    _ = ((μ.prod (stdG (Fin n × Fin n))).map
        (useW (swu S Wi U j) (swY S Wi Z U j) (swU S Wi Z U j))).map (swPhi S Wi Z U j) :=
        (Measure.map_map hΦ hF).symm
    _ = (μ.prod (g3Law n)).map (swPhi S Wi Z U j ∘ (recombine (swu S Wi U j) (swY S Wi Z U j) (swU S Wi Z U j) ∘
        fun q => (q.1, lawVec (unitDir (swY S Wi Z U j q.1.1)) q.1.2
          (thirdIn (swu S Wi U j) (swY S Wi Z U j) (swU S Wi Z U j) q.1) q.2)) ∘
        fun p : Ω' × (Fin 3 → Fin n → ℝ) => (((p.1, p.2 0), p.2 1), p.2 2)) := by
        rw [hT', Measure.map_map hΦ (hR.comp hq), ← (mp_swapRows μ).map_eq,
          Measure.map_map (hΦ.comp (hR.comp hq)) (mp_swapRows μ).measurable]
        rfl
    _ = _ := by
        congr 1
        funext p
        exact (swap_gauss S Wi Z U j p.2 p.1).symm

end Swap

end TensorEngine.Soundness
