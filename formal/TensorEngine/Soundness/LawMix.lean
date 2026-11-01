/- One hidden weight of the draw swapped for its rank-two conditional law, the unused draw block and Gaussians
   marginalised (`law_mix_succ`, from `law_swap`). -/
import Mathlib.MeasureTheory.Constructions.Pi
import TensorEngine.Soundness.GaussLayerK
import TensorEngine.Soundness.RunExact
import TensorEngine.Soundness.Split

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (stdG)

section Mix

/-- The fresh (G, η, ζ) of every hidden weight. -/
abbrev GPart (k n : ℕ) := Fin (k - 1) → Fin 3 → Fin n → ℝ

instance (n : ℕ) : IsProbabilityMeasure (g3Law n) := by
  unfold g3Law
  infer_instance

def gLaw (k n : ℕ) : Measure (GPart k n) := Measure.pi fun _ => g3Law n

instance (k n : ℕ) : IsProbabilityMeasure (gLaw k n) := by
  unfold gLaw
  infer_instance

def mixLaw (k d n : ℕ) : Measure ((Par k d n → ℝ) × GPart k n) := (law k d n).prod (gLaw k n)

instance (k d n : ℕ) : IsProbabilityMeasure (mixLaw k d n) := by
  unfold mixLaw
  infer_instance

variable {k d n : ℕ} (S : Setup k d)

/-- Weights below j conditioned, the others matrices of the draw. -/
def mixUses (j : ℕ) (z : Par k d n → ℝ) (g : GPart k n) (m : Fin (k - 1)) : Uses n :=
  if m.val < j then gaussUses (g m) else matUses (zHid z m)

def mixTr (j : ℕ) (p : (Par k d n → ℝ) × GPart k n) : Tr k n := runTr S (zIn p.1) (zOutV p.1) (mixUses j p.1 p.2)

/-! ### Resampling one block of an iid family -/

/-- Replacing coordinate j of an iid family by a fresh independent draw preserves the law. -/
lemma mp_update {ι : Type*} [Fintype ι] [DecidableEq ι] {α : ι → Type*} [∀ i, MeasurableSpace (α i)]
    (μ : ∀ i, Measure (α i)) [∀ i, IsProbabilityMeasure (μ i)] (j : ι) :
    MeasurePreserving (fun p : (∀ i, α i) × α j => Function.update p.1 j p.2)
      ((Measure.pi μ).prod (μ j)) (Measure.pi μ) := by
  refine ⟨measurable_update', ?_⟩
  refine (Measure.pi_eq fun s hs => ?_).symm
  rw [Measure.map_apply measurable_update' (MeasurableSet.univ_pi hs)]
  have hpre : (fun p : (∀ i, α i) × α j => Function.update p.1 j p.2) ⁻¹' Set.univ.pi s =
      Set.univ.pi (Function.update s j Set.univ) ×ˢ s j := by
    ext p
    simp only [Set.mem_preimage, Set.mem_pi, Set.mem_univ, true_implies, Set.mem_prod]
    constructor
    · intro h
      refine ⟨fun i => ?_, by simpa using h j⟩
      by_cases hi : i = j
      · subst hi
        simp
      · simpa [Function.update_of_ne hi] using h i
    · rintro ⟨h1, h2⟩ i
      by_cases hi : i = j
      · subst hi
        simpa using h2
      · simpa [Function.update_of_ne hi] using h1 i
  rw [hpre, Measure.prod_prod, Measure.pi_pi, ← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ j),
    ← Finset.mul_prod_erase Finset.univ (fun i => μ i (s i)) (Finset.mem_univ j)]
  have : ∏ i ∈ Finset.univ.erase j, μ i (Function.update s j Set.univ i) = ∏ i ∈ Finset.univ.erase j, μ i (s i) :=
    Finset.prod_congr rfl fun i hi => by rw [Function.update_of_ne (Finset.ne_of_mem_erase hi)]
  rw [this]
  simp
  ring

/-- Hidden weight m of the draw redrawn as `b`. -/
def redraw (m : Fin (k - 1)) (z : Par k d n → ℝ) (b : Fin n × Fin n → ℝ) : Par k d n → ℝ :=
  hidAsm m (hidSplit m z).1 b

lemma mp_redraw (m : Fin (k - 1)) :
    MeasurePreserving (fun p : (Par k d n → ℝ) × (Fin n × Fin n → ℝ) => redraw m p.1 p.2)
      ((law k d n).prod (stdG (Fin n × Fin n))) (law k d n) :=
  (mp_hidAsm m n).comp
    ((measurePreserving_fst (μ := stdG (HidRest k d n m)) (ν := stdG (Fin n × Fin n))).prod
      (MeasurePreserving.id (stdG (Fin n × Fin n)))
      |>.comp ((mp_hidSplit m n).prod (MeasurePreserving.id (stdG (Fin n × Fin n)))))

lemma redraw_ne (m : Fin (k - 1)) (z : Par k d n → ℝ) (b : Fin n × Fin n → ℝ) {e : Par k d n}
    (he : ¬ layer e = hidL m) : redraw m z b e = z e :=
  hidAsm_ne m _ b he

lemma redraw_blk (m : Fin (k - 1)) (z : Par k d n → ℝ) (b : Fin n × Fin n → ℝ) (i l : Fin n) :
    redraw m z b (.inr (.inl (m, i, l))) = b (i, l) :=
  hidAsm_blk m _ b i l

lemma zIn_redraw (m : Fin (k - 1)) (z : Par k d n → ℝ) (b : Fin n × Fin n → ℝ) : zIn (redraw m z b) = zIn z := by
  funext i a
  exact redraw_ne m z b (by simp [layer, hidL, Fin.ext_iff])

lemma zOutV_redraw (m : Fin (k - 1)) (z : Par k d n → ℝ) (b : Fin n × Fin n → ℝ) :
    zOutV (redraw m z b) = zOutV z := by
  funext i
  refine redraw_ne m z b ?_
  have := m.isLt
  simp only [layer, hidL, Fin.ext_iff, Fin.val_last]
  omega

lemma zHid_redraw (m : Fin (k - 1)) (z : Par k d n → ℝ) (b : Fin n × Fin n → ℝ) :
    zHid (redraw m z b) m = b := by
  funext ⟨i, l⟩
  exact redraw_blk m z b i l

lemma zHid_redraw_ne {m m' : Fin (k - 1)} (h : m' ≠ m) (z : Par k d n → ℝ) (b : Fin n × Fin n → ℝ) :
    zHid (redraw m z b) m' = zHid z m' := by
  funext ⟨i, l⟩
  exact redraw_ne m z b (layer_hid_ne m h i l)

/-! ### Measurability -/

lemma measurable_zIn : Measurable (zIn (k := k) (d := d) (n := n)) := by
  refine measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun a => ?_
  exact measurable_pi_apply _

lemma measurable_zOutV : Measurable (zOutV (k := k) (d := d) (n := n)) :=
  measurable_pi_iff.2 fun _ => measurable_pi_apply _

lemma measurable_zHid (m : Fin (k - 1)) : Measurable (fun z : Par k d n → ℝ => zHid z m) :=
  measurable_pi_iff.2 fun _ => measurable_pi_apply _

lemma measUses_mixUses (j : ℕ) (m : Fin (k - 1)) :
    MeasUses fun ω : (Par k d n → ℝ) × GPart k n => mixUses j ω.1 ω.2 m := by
  by_cases h : m.val < j
  · simp only [mixUses, h, ite_true]
    exact measUses_gauss ((measurable_pi_apply m).comp measurable_snd)
  · simp only [mixUses, h, ite_false]
    exact measUses_mat ((measurable_zHid m).comp measurable_fst)

variable {S} in
lemma measurable_mixTr (hS : Hyp S) (j : ℕ) : Measurable (mixTr S (k := k) (d := d) (n := n) j) :=
  measurable_runTr hS (measurable_zIn.comp measurable_fst) (measurable_zOutV.comp measurable_fst)
    (measUses_mixUses j)

/-! ### The step -/

/-- Weight j's matrix redrawn, the Gaussians untouched. -/
def resW (J : Fin (k - 1)) (p : ((Par k d n → ℝ) × GPart k n) × (Fin n × Fin n → ℝ)) :
    (Par k d n → ℝ) × GPart k n :=
  (redraw J p.1.1 p.2, p.1.2)

/-- Weight j's Gaussians redrawn, the draw untouched. -/
def resG (J : Fin (k - 1)) (p : ((Par k d n → ℝ) × GPart k n) × (Fin 3 → Fin n → ℝ)) :
    (Par k d n → ℝ) × GPart k n :=
  (p.1.1, Function.update p.1.2 J p.2)

lemma mp_resW (J : Fin (k - 1)) :
    MeasurePreserving (resW (d := d) (n := n) J) ((mixLaw k d n).prod (stdG (Fin n × Fin n))) (mixLaw k d n) := by
  have hA := measurePreserving_prodAssoc (law k d n) (gLaw k n) (stdG (Fin n × Fin n))
  have hB := (MeasurePreserving.id (law k d n)).prod
    (Measure.measurePreserving_swap (μ := gLaw k n) (ν := stdG (Fin n × Fin n)))
  have hC := (measurePreserving_prodAssoc (law k d n) (stdG (Fin n × Fin n)) (gLaw k n)).symm
  have hD := (mp_redraw (d := d) (n := n) J).prod (MeasurePreserving.id (gLaw k n))
  have hf : resW (d := d) (n := n) J = (Prod.map (fun p => redraw J p.1 p.2) id) ∘
      (MeasurableEquiv.prodAssoc.symm ∘ ((Prod.map id Prod.swap) ∘ MeasurableEquiv.prodAssoc)) := by
    funext p
    rfl
  rw [hf]
  exact hD.comp (hC.comp (hB.comp hA))

lemma mp_resG (J : Fin (k - 1)) :
    MeasurePreserving (resG (d := d) (n := n) J) ((mixLaw k d n).prod (g3Law n)) (mixLaw k d n) := by
  have hA := measurePreserving_prodAssoc (law k d n) (gLaw k n) (g3Law n)
  have hB := (MeasurePreserving.id (law k d n)).prod (mp_update (fun _ : Fin (k - 1) => g3Law n) J)
  exact hB.comp hA

lemma mixUses_resW (J : Fin (k - 1)) (z : Par k d n → ℝ) (g : GPart k n) (W : Fin n × Fin n → ℝ) :
    mixUses J.val (redraw J z W) g = Function.update (mixUses J.val z g) J (matUses W) := by
  funext m
  by_cases hm : m = J
  · subst hm
    simp [mixUses, zHid_redraw]
  · simp [mixUses, Function.update_of_ne hm, zHid_redraw_ne hm]

lemma mixUses_resG (J : Fin (k - 1)) (z : Par k d n → ℝ) (g : GPart k n) (g3 : Fin 3 → Fin n → ℝ) :
    mixUses (J.val + 1) z (Function.update g J g3) = Function.update (mixUses J.val z g) J (gaussUses g3) := by
  funext m
  by_cases hm : m = J
  · subst hm
    simp [mixUses]
  · have hv : m.val ≠ J.val := fun h => hm (Fin.ext h)
    have hlt : m.val < J.val + 1 ↔ m.val < J.val := by omega
    simp [mixUses, Function.update_of_ne hm, hlt]

/-- `law_swap` at weight j, the past being the draw without weight j and the Gaussians (unused ones marginalised). -/
theorem law_mix_succ (hS : Hyp S) (hn : 0 < n) {j : ℕ} (hj : j < k - 1) :
    (mixLaw k d n).map (mixTr S (j + 1)) = (mixLaw k d n).map (mixTr S j) := by
  let J : Fin (k - 1) := ⟨j, hj⟩
  have hsw := law_swap S hS hn (mixLaw k d n) J (Wi := fun ω => zIn ω.1) (Z := fun ω => zOutV ω.1)
    (U := fun ω => mixUses j ω.1 ω.2) (measurable_zIn.comp measurable_fst)
    (measurable_zOutV.comp measurable_fst) (measUses_mixUses j)
  have hL : (fun p : ((Par k d n → ℝ) × GPart k n) × (Fin n × Fin n → ℝ) =>
      runTr S (zIn p.1.1) (zOutV p.1.1) (Function.update (mixUses j p.1.1 p.1.2) J (matUses p.2))) =
        mixTr S j ∘ resW J := by
    funext p
    simp only [Function.comp, mixTr, resW, zIn_redraw, zOutV_redraw]
    rw [← mixUses_resW J]
  have hR : (fun p : ((Par k d n → ℝ) × GPart k n) × (Fin 3 → Fin n → ℝ) =>
      runTr S (zIn p.1.1) (zOutV p.1.1) (Function.update (mixUses j p.1.1 p.1.2) J (gaussUses p.2))) =
        mixTr S (j + 1) ∘ resG J := by
    funext p
    simp only [Function.comp, mixTr, resG]
    rw [← mixUses_resG J]
  simp only [hL, hR] at hsw
  calc (mixLaw k d n).map (mixTr S (j + 1))
      = ((mixLaw k d n).prod (g3Law n)).map (mixTr S (j + 1) ∘ resG J) := by
        rw [← Measure.map_map (measurable_mixTr hS _) (mp_resG J).measurable, (mp_resG J).map_eq]
    _ = ((mixLaw k d n).prod (stdG (Fin n × Fin n))).map (mixTr S j ∘ resW J) := hsw.symm
    _ = (mixLaw k d n).map (mixTr S j) := by
        rw [← Measure.map_map (measurable_mixTr hS _) (mp_resW J).measurable, (mp_resW J).map_eq]

end Mix

end TensorEngine.Soundness
