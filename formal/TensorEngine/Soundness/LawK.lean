/- The draw's trace has the law of iid per-layer rows (`law_drawTr`): `law_mix_succ` iterated over the hidden layers,
   then the unused draw blocks marginalised and the iid Gaussians regrouped into rows. -/
import Mathlib.Probability.ProductMeasure
import TensorEngine.Soundness.LawMix

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (stdG)

section Law

/-- Layer 0 rows (W_in row, η₀) and layer u + 1 rows (G_u, η_{u+1} or Z_out, ζ_u). -/
abbrev RowsK (k d n : ℕ) := (Fin n → Fin (d + 1) → ℝ) × (Fin (k - 1) → Fin n → Fin 3 → ℝ)

def rowsLaw (k d n : ℕ) : Measure (RowsK k d n) :=
  (Limits.weightLaw n (d + 1)).prod (Measure.pi fun _ => Limits.weightLaw n 3)

instance (k d n : ℕ) : IsProbabilityMeasure (rowsLaw k d n) := by
  unfold rowsLaw
  infer_instance

variable {k d n : ℕ} (S : Setup k d)

def rWin (Q : RowsK k d n) : Fin n → Fin d → ℝ := fun i a => Q.1 i a.castSucc

/-- The η read on layer m's rows (Z_out on the last layer). -/
def rEta (Q : RowsK k d n) (m : ℕ) : Fin n → ℝ :=
  if m = 0 then fun j => Q.1 j (Fin.last d) else if h : m - 1 < k - 1 then fun j => Q.2 ⟨m - 1, h⟩ j 1 else 0

/-- Weight m's (G, η, ζ). -/
def rGs (Q : RowsK k d n) (m : Fin (k - 1)) : Fin 3 → Fin n → ℝ :=
  ![fun i => Q.2 m i 0, rEta Q m.val, fun i => Q.2 m i 2]

/-- The rows' trace. -/
def gaussTr (Q : RowsK k d n) : Tr k n := runTr S (rWin Q) (rEta Q (k - 1)) fun m => gaussUses (rGs Q m)

/-! ### Measurability -/

lemma measurable_drawTr (hS : Hyp S) : Measurable (drawTr S (n := n)) :=
  measurable_runTr hS measurable_zIn measurable_zOutV fun m => measUses_mat (measurable_zHid m)

private lemma measurable_rWin : Measurable (rWin (k := k) (d := d) (n := n)) :=
  measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun _ =>
    (measurable_pi_apply _).comp ((measurable_pi_apply i).comp measurable_fst)

private lemma measurable_rEta (m : ℕ) : Measurable fun Q : RowsK k d n => rEta Q m := by
  unfold rEta
  split_ifs with h0 h1
  · exact measurable_pi_iff.2 fun j => (measurable_pi_apply _).comp ((measurable_pi_apply j).comp measurable_fst)
  · exact measurable_pi_iff.2 fun j => (measurable_pi_apply 1).comp ((measurable_pi_apply j).comp
      ((measurable_pi_apply _).comp measurable_snd))
  · exact measurable_const

private lemma measurable_rGs (m : Fin (k - 1)) : Measurable fun Q : RowsK k d n => rGs Q m := by
  refine measurable_pi_iff.2 fun c => ?_
  fin_cases c
  · exact measurable_pi_iff.2 fun i => (measurable_pi_apply 0).comp ((measurable_pi_apply i).comp
      ((measurable_pi_apply m).comp measurable_snd))
  · exact measurable_rEta m.val
  · exact measurable_pi_iff.2 fun i => (measurable_pi_apply 2).comp ((measurable_pi_apply i).comp
      ((measurable_pi_apply m).comp measurable_snd))

lemma measurable_gaussTr (hS : Hyp S) : Measurable (gaussTr S (n := n)) :=
  measurable_runTr hS measurable_rWin (measurable_rEta (k - 1)) fun m => measUses_gauss (measurable_rGs m)

/-! ### The unconditioned end -/

/-- A function of the first coordinate is ae measurable only if it is ae measurable in that coordinate. -/
private lemma aemeasurable_of_comp_fst {α β γ : Type*} [MeasurableSpace α] [MeasurableSpace β] [MeasurableSpace γ]
    {μ : Measure α} {ν : Measure β} [SFinite μ] [IsProbabilityMeasure ν] {F : α → γ}
    (h : AEMeasurable (fun p : α × β => F p.1) (μ.prod ν)) : AEMeasurable F μ := by
  obtain ⟨g, hg, hFg⟩ := h
  have hsw : ∀ᵐ q ∂ν.prod μ, F q.2 = g q.swap :=
    (Measure.measurePreserving_swap (μ := ν) (ν := μ)).quasiMeasurePreserving.ae hFg
  obtain ⟨w, hw⟩ := (Measure.ae_ae_of_ae_prod hsw).exists
  exact (hg.comp measurable_prodMk_right).aemeasurable.congr (hw.mono fun z hz => hz.symm)

lemma law_mix_zero : (mixLaw k d n).map (mixTr S 0) = (law k d n).map (drawTr S) := by
  have h : mixTr S 0 = drawTr S ∘ Prod.fst (β := GPart k n) := by
    funext p
    unfold mixTr drawTr
    congr 1
  have hmap := (measurePreserving_fst (μ := law k d n) (ν := gLaw k n)).map_eq
  rw [h]
  by_cases hm : AEMeasurable (drawTr S) (law k d n)
  · have := AEMeasurable.map_map_of_aemeasurable (μ := mixLaw k d n) (g := drawTr S) (f := Prod.fst)
      (by rw [mixLaw, hmap]; exact hm) measurable_fst.aemeasurable
    rw [mixLaw] at this ⊢
    rw [← this, hmap]
  · rw [Measure.map_of_not_aemeasurable_of_ne_zero hm (IsProbabilityMeasure.ne_zero _),
      Measure.map_of_not_aemeasurable_of_ne_zero _ (IsProbabilityMeasure.ne_zero (mixLaw k d n))]
    exact fun h => hm (aemeasurable_of_comp_fst h)

/-! ### The rows as a marginal of the iid draw -/

/-- The independent Gaussians of the draw: the draw's entries, then every weight's (G, η, ζ). -/
private abbrev SrcIdx (k d n : ℕ) := Par k d n ⊕ (Fin (k - 1) × Fin 3 × Fin n)

/-- The row entries: layer 0 row entries (i, a), a ≤ d, then (m, i, c) of weight m's rows. -/
private abbrev RowIdx (k d n : ℕ) := (Fin n × Fin (d + 1)) ⊕ (Fin (k - 1) × Fin n × Fin 3)

/-- Where each row entry is read: η₀ is weight 0's η, layer m + 1's η slot is weight (m + 1)'s η, the last slot
    the readout. -/
private def rowSrc (hk : 2 ≤ k) : RowIdx k d n → SrcIdx k d n
  | .inl (i, a) => Fin.lastCases (motive := fun _ => SrcIdx k d n) (.inr (⟨0, by omega⟩, 1, i))
      (fun b => .inl (.inl (i, b))) a
  | .inr (m, i, c) => ![.inr (m, 0, i),
      if h : m.val + 1 < k - 1 then .inr (⟨m.val + 1, h⟩, 1, i) else .inl (.inr (.inr i)), .inr (m, 2, i)] c

private lemma rowSrc_last (hk : 2 ≤ k) (i : Fin n) :
    rowSrc (d := d) hk (.inl (i, Fin.last d)) = .inr (⟨0, by omega⟩, 1, i) := by
  simp [rowSrc]

private lemma rowSrc_cast (hk : 2 ≤ k) (i : Fin n) (b : Fin d) :
    rowSrc hk (.inl (i, b.castSucc)) = .inl (.inl (i, b)) := by
  simp [rowSrc]

private lemma rowSrc_zero (hk : 2 ≤ k) (m : Fin (k - 1)) (i : Fin n) :
    rowSrc (d := d) hk (.inr (m, i, 0)) = .inr (m, 0, i) := rfl

private lemma rowSrc_one (hk : 2 ≤ k) (m : Fin (k - 1)) (i : Fin n) :
    rowSrc (d := d) hk (.inr (m, i, 1)) =
      if h : m.val + 1 < k - 1 then .inr (⟨m.val + 1, h⟩, 1, i) else .inl (.inr (.inr i)) := rfl

private lemma rowSrc_two (hk : 2 ≤ k) (m : Fin (k - 1)) (i : Fin n) :
    rowSrc (d := d) hk (.inr (m, i, 2)) = .inr (m, 2, i) := rfl

private lemma rowSrc_injective (hk : 2 ≤ k) : Function.Injective (rowSrc (d := d) (n := n) hk) := by
  rintro (⟨i, a⟩ | ⟨m, i, c⟩) (⟨i', a'⟩ | ⟨m', i', c'⟩) h
  · induction a using Fin.lastCases <;> induction a' using Fin.lastCases <;>
      simp_all [rowSrc_last, rowSrc_cast]
  · induction a using Fin.lastCases <;> fin_cases c' <;>
      simp_all [rowSrc_last, rowSrc_cast, rowSrc_zero, rowSrc_one, rowSrc_two] <;> split_ifs at h <;> simp_all
  · induction a' using Fin.lastCases <;> fin_cases c <;>
      simp_all [rowSrc_last, rowSrc_cast, rowSrc_zero, rowSrc_one, rowSrc_two] <;> split_ifs at h <;> simp_all
  · have := m.isLt
    have := m'.isLt
    fin_cases c <;> fin_cases c' <;>
      simp_all [rowSrc_zero, rowSrc_one, rowSrc_two] <;> split_ifs at h <;> simp_all <;>
      exact Fin.ext (by omega)

lemma mp_curry' (ι κ : Type*) [Fintype ι] [Fintype κ] : MeasurePreserving (MeasurableEquiv.curry ι κ ℝ)
    (Measure.pi fun _ : ι × κ => gaussianReal 0 1)
    (Measure.pi fun _ : ι => Measure.pi fun _ : κ => gaussianReal 0 1) := by
  refine ⟨MeasurableEquiv.measurable _, ?_⟩
  simp_rw [← Measure.infinitePi_eq_pi]
  exact Measure.infinitePi_map_curry (fun _ _ => gaussianReal 0 1)

/-- The marginal of an iid Gaussian family on an injective choice of coordinates. -/
lemma mp_comp_inj {ι κ : Type*} [Fintype ι] [Fintype κ] {e : κ → ι} (he : Function.Injective e) :
    MeasurePreserving (fun f : ι → ℝ => f ∘ e) (Measure.pi fun _ : ι => gaussianReal 0 1)
      (Measure.pi fun _ : κ => gaussianReal 0 1) := by
  classical
  have hm : Measurable fun f : ι → ℝ => f ∘ e := measurable_pi_iff.2 fun l => measurable_pi_apply (e l)
  refine ⟨hm, (Measure.pi_eq fun s hs => ?_).symm⟩
  rw [Measure.map_apply hm (MeasurableSet.univ_pi hs)]
  let s' : ι → Set ℝ := fun i => if h : ∃ l, e l = i then s h.choose else Set.univ
  have hs' : ∀ l, s' (e l) = s l := fun l => by
    have h : ∃ l', e l' = e l := ⟨l, rfl⟩
    simp only [s', h, ↓reduceDIte, he h.choose_spec]
  have hpre : (fun f : ι → ℝ => f ∘ e) ⁻¹' Set.univ.pi s = Set.univ.pi s' := by
    ext f
    simp only [Set.mem_preimage, Set.mem_pi, Set.mem_univ, true_implies, Function.comp]
    refine ⟨fun h i => ?_, fun h l => by simpa [hs'] using h (e l)⟩
    by_cases hi : ∃ l, e l = i
    · obtain ⟨l, rfl⟩ := hi
      rw [hs']
      exact h l
    · simp [s', hi]
  rw [hpre, Measure.pi_pi]
  have hsub : ∏ i, gaussianReal 0 1 (s' i) = ∏ i ∈ Finset.univ.image e, gaussianReal 0 1 (s' i) := by
    refine (Finset.prod_subset (Finset.subset_univ _) fun i _ hi => ?_).symm
    have : ¬ ∃ l, e l = i := fun ⟨l, hl⟩ => hi (Finset.mem_image.2 ⟨l, Finset.mem_univ _, hl⟩)
    simp [s', this]
  rw [hsub, Finset.prod_image fun a _ b _ h => he h]
  exact Finset.prod_congr rfl fun l _ => by rw [hs']

/-- The draw's Gaussians and every weight's (G, η, ζ) as one iid family. -/
private def srcOf (p : (Par k d n → ℝ) × GPart k n) : SrcIdx k d n → ℝ :=
  (MeasurableEquiv.sumPiEquivProdPi (fun _ : SrcIdx k d n => ℝ)).symm (p.1, fun x => p.2 x.1 x.2.1 x.2.2)

private lemma mp_srcOf :
    MeasurePreserving (srcOf (k := k) (d := d) (n := n)) (mixLaw k d n)
      (Measure.pi fun _ : SrcIdx k d n => gaussianReal 0 1) := by
  let E : (Fin (k - 1) × Fin 3 × Fin n → ℝ) ≃ᵐ GPart k n :=
    (MeasurableEquiv.curry (Fin (k - 1)) (Fin 3 × Fin n) ℝ).trans
      (MeasurableEquiv.piCongrRight fun _ => MeasurableEquiv.curry (Fin 3) (Fin n) ℝ)
  have hE : MeasurePreserving E (Measure.pi fun _ => gaussianReal 0 1) (gLaw k n) :=
    (measurePreserving_pi (fun _ : Fin (k - 1) => Measure.pi fun _ : Fin 3 × Fin n => gaussianReal 0 1)
      (fun _ : Fin (k - 1) => g3Law n) (f := fun _ => MeasurableEquiv.curry (Fin 3) (Fin n) ℝ)
      fun _ => mp_curry' (Fin 3) (Fin n)).comp (mp_curry' (Fin (k - 1)) (Fin 3 × Fin n))
  exact (measurePreserving_sumPiEquivProdPi_symm (X := fun _ : SrcIdx k d n => ℝ)
    fun _ => gaussianReal 0 1).comp ((MeasurePreserving.id (law k d n)).prod (hE.symm E))

private lemma srcOf_inl (p : (Par k d n → ℝ) × GPart k n) (e : Par k d n) : srcOf p (.inl e) = p.1 e := rfl

private lemma srcOf_inr (p : (Par k d n → ℝ) × GPart k n) (m : Fin (k - 1)) (c : Fin 3) (i : Fin n) :
    srcOf p (.inr (m, c, i)) = p.2 m c i := rfl

/-- The draw regrouped into rows. -/
private def rowsOfDraw (hk : 2 ≤ k) (p : (Par k d n → ℝ) × GPart k n) : RowsK k d n :=
  (fun i a => srcOf p (rowSrc hk (.inl (i, a))), fun m i c => srcOf p (rowSrc hk (.inr (m, i, c))))

private lemma mp_rowsOfDraw (hk : 2 ≤ k) :
    MeasurePreserving (rowsOfDraw (d := d) (n := n) hk) (mixLaw k d n) (rowsLaw k d n) := by
  let E : (Fin (k - 1) × Fin n × Fin 3 → ℝ) ≃ᵐ (Fin (k - 1) → Fin n → Fin 3 → ℝ) :=
    (MeasurableEquiv.curry (Fin (k - 1)) (Fin n × Fin 3) ℝ).trans
      (MeasurableEquiv.piCongrRight fun _ => MeasurableEquiv.curry (Fin n) (Fin 3) ℝ)
  have hE : MeasurePreserving E (Measure.pi fun _ => gaussianReal 0 1)
      (Measure.pi fun _ => Limits.weightLaw n 3) :=
    (measurePreserving_pi (fun _ : Fin (k - 1) => Measure.pi fun _ : Fin n × Fin 3 => gaussianReal 0 1)
      (fun _ : Fin (k - 1) => Limits.weightLaw n 3) (f := fun _ => MeasurableEquiv.curry (Fin n) (Fin 3) ℝ)
      fun _ => mp_curry' (Fin n) (Fin 3)).comp (mp_curry' (Fin (k - 1)) (Fin n × Fin 3))
  have hR := ((mp_curry' (Fin n) (Fin (d + 1))).prod hE).comp
    (measurePreserving_sumPiEquivProdPi (X := fun _ : RowIdx k d n => ℝ) fun _ => gaussianReal 0 1)
  exact hR.comp ((mp_comp_inj (rowSrc_injective hk)).comp mp_srcOf)

private lemma rWin_draw (hk : 2 ≤ k) (p : (Par k d n → ℝ) × GPart k n) : rWin (rowsOfDraw hk p) = zIn p.1 := by
  funext i a
  show srcOf p (rowSrc hk (.inl (i, a.castSucc))) = p.1 (.inl (i, a))
  rw [rowSrc_cast]
  rfl

private lemma rEta_draw_last (hk : 2 ≤ k) (p : (Par k d n → ℝ) × GPart k n) :
    rEta (rowsOfDraw hk p) (k - 1) = zOutV p.1 := by
  funext j
  have h0 : k - 1 ≠ 0 := by omega
  have h1 : k - 1 - 1 < k - 1 := by omega
  simp only [rEta, h0, h1, ↓reduceIte, ↓reduceDIte, rowsOfDraw]
  rw [rowSrc_one]
  split_ifs with h
  · simp only at h
    omega
  · rfl

private lemma rEta_draw (hk : 2 ≤ k) (p : (Par k d n → ℝ) × GPart k n) (m : Fin (k - 1)) :
    rEta (rowsOfDraw hk p) m.val = p.2 m 1 := by
  funext j
  by_cases hm : m.val = 0
  · simp only [rEta, hm, ↓reduceIte, rowsOfDraw]
    rw [rowSrc_last]
    exact congrArg (fun m => p.2 m 1 j) (Fin.ext hm.symm)
  · have h1 : m.val - 1 < k - 1 := by omega
    have := m.isLt
    simp only [rEta, hm, h1, ↓reduceIte, ↓reduceDIte, rowsOfDraw]
    rw [rowSrc_one]
    split_ifs with h
    · exact congrArg (fun m => p.2 m 1 j) (Fin.ext (by simp; omega))
    · simp only at h
      omega

private lemma rGs_draw (hk : 2 ≤ k) (p : (Par k d n → ℝ) × GPart k n) (m : Fin (k - 1)) :
    rGs (rowsOfDraw hk p) m = p.2 m := by
  funext c
  fin_cases c
  · funext i
    show srcOf p (rowSrc hk (.inr (m, i, 0))) = p.2 m 0 i
    rw [rowSrc_zero]
    rfl
  · funext i
    simpa [rGs] using congrFun (rEta_draw hk p m) i
  · funext i
    show srcOf p (rowSrc hk (.inr (m, i, 2))) = p.2 m 2 i
    rw [rowSrc_two]
    rfl

private lemma gaussTr_rowsOfDraw (hk : 2 ≤ k) (p : (Par k d n → ℝ) × GPart k n) :
    gaussTr S (rowsOfDraw hk p) = mixTr S (k - 1) p := by
  unfold gaussTr mixTr
  rw [rWin_draw, rEta_draw_last]
  congr 1
  funext m
  simp [mixUses, rGs_draw hk p m]

lemma law_mix_rows (hS : Hyp S) (hk : 2 ≤ k) :
    (mixLaw k d n).map (mixTr S (k - 1)) = (rowsLaw k d n).map (gaussTr S) := by
  rw [← (mp_rowsOfDraw hk).map_eq, Measure.map_map (measurable_gaussTr S hS) (mp_rowsOfDraw hk).measurable]
  congr 1
  funext p
  exact (gaussTr_rowsOfDraw S hk p).symm

/-- `law_mix_zero`, `law_mix_succ` k - 1 times, `law_mix_rows`. -/
theorem law_drawTr (hS : Hyp S) (hk : 2 ≤ k) (hn : 0 < n) :
    (law k d n).map (drawTr S) = (rowsLaw k d n).map (gaussTr S) := by
  have h : ∀ j, j ≤ k - 1 → (mixLaw k d n).map (mixTr S j) = (mixLaw k d n).map (mixTr S 0) := by
    intro j
    induction j with
    | zero => exact fun _ => rfl
    | succ j ih => exact fun hj => (law_mix_succ S hS hn (by omega)).trans (ih (by omega))
  rw [← law_mix_zero, ← h (k - 1) le_rfl, law_mix_rows S hS hk]

end Law

end TensorEngine.Soundness
