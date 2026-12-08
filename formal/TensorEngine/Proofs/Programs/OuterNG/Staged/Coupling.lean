/- Theorem S (task 136, G10 S7 §2.4): a Setup 2.6.4 draw with independent Gaussian auxiliaries is mapped row by row by
   Theorem AB to an exact Setup 2.6.3 draw, and a staged program's rows move by Õ(n^-1/2) in every Lᵖ
   (`staged_coupling`); hence its rows' laws are Õ(n^-1/2) apart in the tensor W_q (`nongaussian_rows_wasserstein`). -/
import Mathlib.Probability.ProductMeasure
import TensorEngine.Proofs.Programs.OuterNG.PLWasserstein
import TensorEngine.Proofs.Programs.OuterNG.Staged.Adapted
import TensorEngine.Proofs.Programs.OuterNG.Staged.History
import TensorEngine.Proofs.Programs.OuterNG.Swap.Chain

open MeasureTheory ProbabilityTheory Filter Topology Function
open scoped ENNReal Matrix

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS OuterRate Swap

variable {M V d K n : ℕ}

instance (E : EntryLaws M) (n : ℕ) (e : Idx M n) : IsProbabilityMeasure (E.law n e) := (E.std n e).prob

/-- The auxiliary Gaussians, per label and row: z ∈ ℝ^K and g ∈ ℝ^n. -/
abbrev Aux (M K n : ℕ) := Fin M × Fin n → (Fin K → ℝ) × (Fin n → ℝ)

abbrev auxLaw (M K n : ℕ) : Measure (Aux M K n) := Measure.pi fun _ => (stdPi K).prod (stdPi n)

/-- 𝒫_n: a Setup 2.6.4 draw with independent auxiliary Gaussians. -/
abbrev coupleLaw (E : EntryLaws M) (V K n : ℕ) : Measure (PrimitiveDraw M V n × Aux M K n) :=
  (drawLaw E V n).prod (auxLaw M K n)

/-- Row α of label w in orientation t: entry β sits at (w, α, β), or at (w, β, α) when t w. -/
def orient (t : Fin M → Bool) (n : ℕ) : (Fin M × Fin n) × Fin n ≃ Idx M n where
  toFun p := if t p.1.1 then (p.1.1, p.2, p.1.2) else (p.1.1, p.1.2, p.2)
  invFun e := if t e.1 then ((e.1, e.2.2), e.2.1) else ((e.1, e.2.1), e.2.2)
  left_inv p := by
    by_cases h : t p.1.1 <;> simp [h]
  right_inv e := by
    by_cases h : t e.1 <;> simp [h]

private lemma orient_symm_label (t : Fin M → Bool) (e : Idx M n) : ((orient t n).symm e).1.1 = e.1 := by
  by_cases h : t e.1 <;> simp [orient, h]

/-- A matrix draw read as its rows in orientation t. -/
def rowsEquiv (t : Fin M → Bool) (n : ℕ) : (Idx M n → ℝ) ≃ᵐ (Fin M × Fin n → Fin n → ℝ) :=
  (MeasurableEquiv.arrowCongr' (orient t n).symm (MeasurableEquiv.refl ℝ)).trans (MeasurableEquiv.curry _ _ ℝ)

@[simp] lemma rowsEquiv_apply (t : Fin M → Bool) (Ws : Idx M n → ℝ) (i : Fin M × Fin n) (β : Fin n) :
    rowsEquiv t n Ws i β = Ws (orient t n (i, β)) := rfl

@[simp] lemma rowsEquiv_symm_apply (t : Fin M → Bool) (G : Fin M × Fin n → Fin n → ℝ) (e : Idx M n) :
    (rowsEquiv t n).symm G e = G ((orient t n).symm e).1 ((orient t n).symm e).2 := rfl

/-- The rows of independent entries are independent rows of independent entries. -/
theorem measurePreserving_rowsEquiv (t : Fin M → Bool) (ρ : Idx M n → Measure ℝ) [∀ e, IsProbabilityMeasure (ρ e)] :
    MeasurePreserving (rowsEquiv t n) (Measure.pi ρ)
      (Measure.pi fun i => Measure.pi fun β => ρ (orient t n (i, β))) := by
  have hcurry : MeasurePreserving (MeasurableEquiv.curry (Fin M × Fin n) (Fin n) ℝ)
      (Measure.pi fun p : (Fin M × Fin n) × Fin n => ρ (orient t n (p.1, p.2)))
      (Measure.pi fun i => Measure.pi fun β => ρ (orient t n (i, β))) :=
    ⟨(MeasurableEquiv.curry _ _ ℝ).measurable, by
      simpa only [Measure.infinitePi_eq_pi] using Measure.infinitePi_map_curry fun i β => ρ (orient t n (i, β))⟩
  exact hcurry.comp (measurePreserving_arrowCongr' ρ _ (orient t n).symm (MeasurableEquiv.refl ℝ) fun e => by
    simp only [Prod.mk.eta, Equiv.apply_symm_apply]
    exact MeasurePreserving.id (ρ e))

instance (ν : Fin n → Measure ℝ) [∀ β, IsProbabilityMeasure (ν β)] (k : ℕ) : IsProbabilityMeasure (swapLaw ν k) := by
  unfold swapLaw
  infer_instance

/-- The entry laws along row i in orientation t. -/
abbrev rowLaw (E : EntryLaws M) (t : Fin M → Bool) (n : ℕ) (i : Fin M × Fin n) : Fin n → Measure ℝ :=
  fun β => E.law n (orient t n (i, β))

/-- Theorem AB's inputs, per label and row: the matrix row in orientation t and its auxiliaries. -/
abbrev Blocks (M K n : ℕ) := Fin M × Fin n → (Fin n → ℝ) × (Fin K → ℝ) × (Fin n → ℝ)

def blocks (t : Fin M → Bool) (z : PrimitiveDraw M V n × Aux M K n) : (Fin n → Fin V → ℝ) × Blocks M K n :=
  (z.1.1, fun i => (rowsEquiv t n z.1.2 i, z.2 i))

/-- The draw read back from the blocks. -/
def unblock (t : Fin M → Bool) (y : (Fin n → Fin V → ℝ) × Blocks M K n) : PrimitiveDraw M V n :=
  (y.1, (rowsEquiv t n).symm fun i => (y.2 i).1)

private lemma unblock_blocks (t : Fin M → Bool) (z : PrimitiveDraw M V n × Aux M K n) : unblock t (blocks t z) = z.1 :=
  Prod.ext rfl ((rowsEquiv t n).symm_apply_apply z.1.2)

private lemma measurable_unblock (t : Fin M → Bool) : Measurable (unblock (V := V) (K := K) (n := n) t) :=
  measurable_fst.prodMk ((rowsEquiv t n).symm.measurable.comp
    (measurable_pi_iff.2 fun i => measurable_fst.comp ((measurable_pi_apply i).comp measurable_snd)))

/-- The blocks of 𝒫_n are independent Theorem AB inputs. -/
private theorem measurePreserving_blocks (E : EntryLaws M) (t : Fin M → Bool) :
    MeasurePreserving (blocks (V := V) (K := K) (n := n) t) (coupleLaw E V K n)
      ((Measure.pi fun _ : Fin n => stdPi V).prod (Measure.pi fun i => swapLaw (rowLaw E t n i) K)) := by
  have hrows := (measurePreserving_rowsEquiv t (E.law n)).prod (MeasurePreserving.id (auxLaw M K n))
  have hzip := (measurePreserving_arrowProdEquivProdArrow (Fin n → ℝ) ((Fin K → ℝ) × (Fin n → ℝ)) (Fin M × Fin n)
    (fun i => Measure.pi (rowLaw E t n i)) fun _ => (stdPi K).prod (stdPi n)).symm
  exact (MeasurePreserving.id _).prod (hzip.comp hrows) |>.comp
    (measurePreserving_prodAssoc (Measure.pi fun _ : Fin n => stdPi V) (Univ.prodLaw (E.law n)) (auxLaw M K n))

/-- Rows written to the slot of a register: the register of that line. -/
theorem rows_reg_slot (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (x : PrimitiveDraw M V n) (j : Fin K) (α : Fin n) :
    P.rows K c x α (Fin.natAdd K j) = (P.line j).reg c (P.rows j c x) α := by
  have hj : (j : ℕ) + 1 ≤ K := j.isLt
  have hslot : (Fin.natAdd K j : Fin (K + K)) = mapSlot (Fin.castLE hj) (Fin.natAdd (j + 1) (Fin.last j)) := by
    simp only [mapSlot, Fin.addCases_right]
    rfl
  rw [hslot, rows_mapSlot P c x hj, rows_succ, next_last_reg]

namespace Stage

variable {P : PrimitiveProgram M V d} (S : Stage P K) (c : Fin d → ℝ)

/-- A_w(x): column j is s_j·reg_j(x)/√n on the lines j of w's run, zero elsewhere. -/
def runMat (x : PrimitiveDraw M V n) (w : Fin M) : Fin n → Fin K → ℝ := fun β j =>
  if S.start w ≤ j ∧ (j : ℕ) < S.stop w then P.encoded.scale j / Real.sqrt n * P.rows K c x β (Fin.natAdd K j) else 0

private lemma measurable_runMat (w : Fin M) : Measurable fun x : PrimitiveDraw M V n => S.runMat c x w := by
  refine measurable_pi_iff.2 fun β => measurable_pi_iff.2 fun j => ?_
  by_cases h : S.start w ≤ j ∧ (j : ℕ) < S.stop w
  · simp only [runMat, h, and_self, ↓reduceIte]
    exact measurable_const.mul ((measurable_pi_apply _).comp ((measurable_pi_apply β).comp (measurable_rows P K c n)))
  · simp only [runMat, h, ↓reduceIte]
    exact measurable_const

/-- A_w reads the draw only through the vectors and the labels whose runs start before w's. -/
private theorem runMat_congr {x x' : PrimitiveDraw M V n} {w : Fin M} (h₁ : x.1 = x'.1)
    (h₂ : ∀ w', S.start w' < S.start w → blk x.2 w' = blk x'.2 w') : S.runMat c x w = S.runMat c x' w := by
  funext β j
  unfold runMat
  split_ifs with hj
  · rw [rows_reg_slot, rows_reg_slot, S.run_reg_eq c x hj.1 hj.2, S.run_reg_eq c x' hj.1 hj.2,
      S.rows_congr c (hj.1.trans j.isLt.le) h₁ h₂]
  · rfl

private theorem runMat_unblock_congr {w : Fin M} (θ : Fin n → Fin V → ℝ) {ω ω' : Blocks M K n}
    (h : ∀ j : Fin M × Fin n, S.start j.1 < S.start w → ω j = ω' j) :
    S.runMat c (unblock S.flag (θ, ω)) w = S.runMat c (unblock S.flag (θ, ω')) w :=
  S.runMat_congr c rfl fun w' hw' => funext₂ fun a b => by
    simp only [blk, unblock, rowsEquiv_symm_apply]
    rw [h _ (by rwa [orient_symm_label])]

@[simp] private lemma runMat_unblock_update (i : Fin M × Fin n) (θ : Fin n → Fin V → ℝ) (ω : Blocks M K n)
    (a : (Fin n → ℝ) × (Fin K → ℝ) × (Fin n → ℝ)) :
    S.runMat c (unblock S.flag (θ, update ω i a)) i.1 = S.runMat c (unblock S.flag (θ, ω)) i.1 :=
  S.runMat_unblock_congr c θ fun j hj => by
    rw [update_of_ne]
    rintro rfl
    exact lt_irrefl _ hj

/-- ‖A_w‖ ≤ n^(-1/2)·Σ_j |s_j|·‖rows‖. -/
private lemma norm_runMat_le (x : PrimitiveDraw M V n) (w : Fin M) :
    ‖S.runMat c x w‖ ≤ (n : ℝ) ^ (-(1 / 2 : ℝ)) * ((∑ j : Fin K, |P.encoded.scale j|) * ‖P.rows K c x‖) := by
  have hn : (n : ℝ) ^ (-(1 / 2 : ℝ)) = 1 / Real.sqrt n := by
    rw [Real.sqrt_eq_rpow, Real.rpow_neg (Nat.cast_nonneg n), inv_eq_one_div]
  rw [hn]
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun β => (pi_norm_le_iff_of_nonneg (by positivity)).2 fun j => ?_
  rw [Real.norm_eq_abs]
  unfold runMat
  split_ifs
  · have hr : |P.rows K c x β (Fin.natAdd K j)| ≤ ‖P.rows K c x‖ := by
      rw [← Real.norm_eq_abs]
      exact (norm_le_pi_norm (P.rows K c x β) _).trans (norm_le_pi_norm (P.rows K c x) β)
    have hs : |P.encoded.scale j| ≤ ∑ j : Fin K, |P.encoded.scale j| :=
      Finset.single_le_sum (f := fun j : Fin K => |P.encoded.scale j|) (fun _ _ => abs_nonneg _) (Finset.mem_univ j)
    rw [abs_mul, abs_div, abs_of_nonneg (Real.sqrt_nonneg _)]
    calc |P.encoded.scale j| / Real.sqrt n * |P.rows K c x β (Fin.natAdd K j)|
        ≤ (∑ j : Fin K, |P.encoded.scale j|) / Real.sqrt n * ‖P.rows K c x‖ := by gcongr
      _ = _ := by ring
  · rw [abs_zero]
    positivity

/-- A run line's G-var on a draw x' at x's register is A_w(x)ᵀ applied to row α of x''s matrix. -/
private theorem stepValue_run {k : ℕ} (hk : k < K) {w : Fin M} {t : Bool} {s : ℝ} (hs : P.step k = .matMul w t s)
    (x x' : PrimitiveDraw M V n) (α : Fin n) :
    stepValue (.matMul w t s) x' ((P.line k).reg c (P.rows k c x)) α =
      ((Matrix.of (S.runMat c x w))ᵀ *ᵥ rowsEquiv S.flag n x'.2 (w, α)) ⟨k, hk⟩ := by
  obtain ⟨h₁, h₂⟩ := S.only k hk w t s hs
  have hscale : P.encoded.scale k = s := by simp only [PrimitiveProgram.encoded, hs]
  obtain rfl := S.flag_eq hk hs
  simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply, rowsEquiv_apply, orient, Equiv.coe_fn_mk]
  cases S.flag w <;>
  · simp only [stepValue, Bool.false_eq_true, ↓reduceIte, Ops.linear_apply, Ops.linearT_apply, blk, Finset.sum_mul]
    refine Finset.sum_congr rfl fun β _ => ?_
    simp only [Matrix.of_apply, runMat, Fin.val_mk, h₁, h₂, and_self, ↓reduceIte, hscale, rows_reg_slot]
    ring

variable (E : EntryLaws M)

/-- Φ_n [s7 §2.4]: row (w, α) of each matrix, read in w's run orientation, is replaced by Theorem AB's Gaussian row
    against A_w(x) and the row's auxiliaries; the vectors are kept. -/
def couple (z : PrimitiveDraw M V n × Aux M K n) : PrimitiveDraw M V n :=
  (z.1.1, (rowsEquiv S.flag n).symm fun i =>
    swapCouple (rowLaw E S.flag n i) (Matrix.of (S.runMat c z.1 i.1)) (rowsEquiv S.flag n z.1.2 i, z.2 i))

/-- Theorem AB on every block, A_w read off the blocks. -/
def swapBlocks (y : (Fin n → Fin V → ℝ) × Blocks M K n) : (Fin n → Fin V → ℝ) × (Fin M × Fin n → Fin n → ℝ) :=
  (y.1, fun i => swapCouple (rowLaw E S.flag n i) (Matrix.of (S.runMat c (unblock S.flag y) i.1)) (y.2 i))

/-- Theorem AB's error on row i, read off the blocks. -/
def blockGap (i : Fin M × Fin n) (y : (Fin n → Fin V → ℝ) × Blocks M K n) : Fin K → ℝ :=
  (Matrix.of (S.runMat c (unblock S.flag y) i.1))ᵀ *ᵥ (y.2 i).1 -
    (Matrix.of (S.runMat c (unblock S.flag y) i.1))ᵀ *ᵥ (S.swapBlocks c E y).2 i

private lemma measurable_runMat_unblock (w : Fin M) :
    Measurable fun y : (Fin n → Fin V → ℝ) × Blocks M K n => Matrix.of (S.runMat c (unblock S.flag y) w) :=
  (Matrix.measurable_of _ _ _).comp ((S.measurable_runMat c w).comp (measurable_unblock S.flag))

private lemma measurable_swapRow (i : Fin M × Fin n) :
    Measurable fun y : (Fin n → Fin V → ℝ) × Blocks M K n => (S.swapBlocks c E y).2 i := by
  have h := (measurable_swapCouple (k := K) (rowLaw E S.flag n i)).comp ((S.measurable_runMat_unblock c i.1).prodMk
    ((measurable_pi_apply (X := fun _ : Fin M × Fin n => (Fin n → ℝ) × (Fin K → ℝ) × (Fin n → ℝ)) i).comp
      (measurable_snd (α := Fin n → Fin V → ℝ))))
  exact h

private lemma measurable_swapBlocks : Measurable (S.swapBlocks c E (V := V) (K := K) (n := n)) :=
  measurable_fst.prodMk (measurable_pi_iff.2 (S.measurable_swapRow c E))

private lemma measurable_blockGap (i : Fin M × Fin n) : Measurable (S.blockGap c E (V := V) i) := by
  have hT : Continuous fun q : Matrix (Fin n) (Fin K) ℝ × (Fin n → ℝ) => q.1ᵀ *ᵥ q.2 :=
    continuous_fst.matrix_transpose.matrix_mulVec continuous_snd
  exact (hT.measurable.comp ((S.measurable_runMat_unblock c i.1).prodMk
    (measurable_fst.comp ((measurable_pi_apply i).comp measurable_snd)))).sub
    (hT.measurable.comp ((S.measurable_runMat_unblock c i.1).prodMk (S.measurable_swapRow c E i)))

/-- Φ_n through the blocks: Theorem AB row by row, then the rows read back as a matrix draw. -/
private lemma couple_eq : S.couple c E (V := V) (K := K) (n := n) =
    Prod.map id (rowsEquiv S.flag n).symm ∘ S.swapBlocks c E ∘ blocks S.flag := by
  funext z
  simp only [comp_apply, Prod.map_apply, id_eq, swapBlocks, unblock_blocks]
  rfl

private lemma measurable_couple : Measurable (S.couple c E (V := V) (K := K) (n := n)) := by
  rw [couple_eq]
  exact (measurable_id.prodMap (rowsEquiv S.flag n).symm.measurable).comp
    ((S.measurable_swapBlocks c E).comp (measurePreserving_blocks E S.flag).measurable)

private lemma lex_lt {m : ℕ} {a a' : Fin M} (b b' : Fin m) (h : a < a') :
    finProdFinEquiv (a, b) < finProdFinEquiv (a', b') := by
  rw [Fin.lt_def]
  simp only [finProdFinEquiv, Equiv.coe_fn_mk]
  have ha : (a : ℕ) + 1 ≤ a' := h
  nlinarith [b.isLt, Nat.zero_le (b' : ℕ)]

/-- Exact law: Φ_n pushes 𝒫_n to Setup 2.6.3's Gaussian draw. -/
private theorem map_couple : (coupleLaw E V K n).map (S.couple c E) = primitiveLaw M V n := by
  let σ : Fin (M * n) ≃ Fin M × Fin n := finProdFinEquiv.symm.trans (S.order.prodCongr (Equiv.refl _))
  have hσ (i : Fin M × Fin n) : σ.symm i = finProdFinEquiv (S.order.symm i.1, i.2) := rfl
  have hAB : ((Measure.pi fun _ : Fin n => stdPi V).prod (Measure.pi fun i => swapLaw (rowLaw E S.flag n i) K)).map
      (S.swapBlocks c E) = (Measure.pi fun _ : Fin n => stdPi V).prod (Measure.pi fun _ : Fin M × Fin n => stdPi n) :=
    map_prod_adapted_pi σ _ (f := fun i θ ω => (S.swapBlocks c E (θ, ω)).2 i) (S.measurable_swapRow c E)
      (fun i θ ω ω' h => by
        simp only [swapBlocks]
        rw [h i le_rfl, S.runMat_unblock_congr c θ fun j hj => h j ?_]
        rw [hσ, hσ]
        refine (lex_lt _ _ (S.lt_of_start_lt ?_)).le
        simpa only [Equiv.apply_symm_apply] using hj)
      fun i θ ω => by
        simp only [swapBlocks, update_self, runMat_unblock_update]
        exact swapCouple_law _ _
  have hG : MeasurePreserving (Prod.map id (rowsEquiv S.flag n).symm)
      ((Measure.pi fun _ : Fin n => stdPi V).prod (Measure.pi fun _ : Fin M × Fin n => stdPi n)) (primitiveLaw M V n) :=
    (MeasurePreserving.id _).prod (measurePreserving_rowsEquiv S.flag fun _ : Idx M n => gaussianReal 0 1).symm
  have hB := (measurePreserving_blocks (V := V) (K := K) (n := n) E S.flag).measurable
  have hS := S.measurable_swapBlocks c E (V := V) (K := K) (n := n)
  rw [couple_eq, ← Measure.map_map hG.measurable (hS.comp hB), ← Measure.map_map hS hB,
    (measurePreserving_blocks E S.flag).map_eq, hAB, hG.map_eq]

/-- Conditioning on every coordinate but i: a section bound in Lᵖ that does not read coordinate i bounds the Lᵖ
    norm. -/
private lemma eLpNorm_prod_pi_le {Θ ι : Type*} [MeasurableSpace Θ] [Fintype ι] [DecidableEq ι] {X : ι → Type*}
    [∀ i, MeasurableSpace (X i)] (ν : Measure Θ) [SFinite ν] {μ : ∀ i, Measure (X i)}
    [∀ i, IsProbabilityMeasure (μ i)] {p : ℝ} (hp : 0 < p) (i : ι) {G B : Θ × (∀ j, X j) → ℝ} (hG : Measurable G)
    (hB : Measurable B) (hB₀ : ∀ y, 0 ≤ B y) (hBi : ∀ θ ω a, B (θ, update ω i a) = B (θ, ω))
    (h : ∀ θ ω, eLpNorm (fun a => G (θ, update ω i a)) (ENNReal.ofReal p) (μ i) ≤ ENNReal.ofReal (B (θ, ω))) :
    eLpNorm G (ENNReal.ofReal p) (ν.prod (Measure.pi μ)) ≤ eLpNorm B (ENNReal.ofReal p) (ν.prod (Measure.pi μ)) := by
  have hp' : ENNReal.ofReal p ≠ 0 := (ENNReal.ofReal_pos.2 hp).ne'
  rw [eLpNorm_eq_lintegral_rpow_enorm_toReal hp' ENNReal.ofReal_ne_top hG.aestronglyMeasurable,
    eLpNorm_eq_lintegral_rpow_enorm_toReal hp' ENNReal.ofReal_ne_top hB.aestronglyMeasurable,
    ENNReal.toReal_ofReal hp.le]
  refine ENNReal.rpow_le_rpow ?_ (by positivity)
  rw [lintegral_prod _ (hG.enorm.pow_const _).aemeasurable, lintegral_prod _ (hB.enorm.pow_const _).aemeasurable]
  refine lintegral_mono fun θ => ?_
  obtain ⟨ω₀⟩ : Nonempty (∀ j, X j) := ⟨fun j => (nonempty_of_isProbabilityMeasure (μ j)).some⟩
  have hGθ : Measurable fun ω => ‖G (θ, ω)‖ₑ ^ p := (hG.comp measurable_prodMk_left).enorm.pow_const _
  have hBθ : Measurable fun ω => ‖B (θ, ω)‖ₑ ^ p := (hB.comp measurable_prodMk_left).enorm.pow_const _
  rw [lintegral_eq_lmarginal_univ ω₀, lintegral_eq_lmarginal_univ ω₀, lmarginal_erase' _ hGθ (Finset.mem_univ i),
    lmarginal_erase' _ hBθ (Finset.mem_univ i)]
  refine lmarginal_mono (fun ω => ?_) ω₀
  have hsec := h θ ω
  rw [eLpNorm_eq_lintegral_rpow_enorm_toReal (f := fun a => G (θ, update ω i a)) hp' ENNReal.ofReal_ne_top
    (hG.comp (measurable_const.prodMk (measurable_update ω))).aestronglyMeasurable, ENNReal.toReal_ofReal hp.le]
    at hsec
  simp only [hBi, lintegral_const, measure_univ, mul_one]
  rw [Real.enorm_of_nonneg (hB₀ _)]
  calc ∫⁻ a, ‖G (θ, update ω i a)‖ₑ ^ p ∂μ i = ((∫⁻ a, ‖G (θ, update ω i a)‖ₑ ^ p ∂μ i) ^ (1 / p)) ^ p := by
        rw [← ENNReal.rpow_mul, one_div_mul_cancel hp.ne', ENNReal.rpow_one]
    _ ≤ _ := ENNReal.rpow_le_rpow hsec hp.le

/-- Theorem AB on row i: A_w does not read the row, so the row's error is at most C n^δ ‖A_w‖ in Lᵖ. -/
private lemma eLpNorm_blockGap_le {p δ C : ℝ} (hp : 1 ≤ p) (hC : 0 ≤ C) (i : Fin M × Fin n)
    (h : ∀ A : Fin n → Fin K → ℝ, eLpNorm (fun x => (Matrix.of A)ᵀ *ᵥ x.1 -
      (Matrix.of A)ᵀ *ᵥ swapCouple (rowLaw E S.flag n i) (Matrix.of A) x)
      (ENNReal.ofReal p) (swapLaw (rowLaw E S.flag n i) K) ≤ ENNReal.ofReal (C * ‖A‖ * n ^ δ)) :
    eLpNorm (fun z => ‖S.blockGap c E i (blocks S.flag z)‖) (ENNReal.ofReal p) (coupleLaw E V K n) ≤
      eLpNorm (fun z : PrimitiveDraw M V n × Aux M K n => (n : ℝ) ^ δ * (C * ‖S.runMat c z.1 i.1‖))
        (ENNReal.ofReal p) (coupleLaw E V K n) := by
  have hQ := measurePreserving_blocks (V := V) (K := K) (n := n) E S.flag
  have hB : Measurable fun y : (Fin n → Fin V → ℝ) × Blocks M K n =>
      (n : ℝ) ^ δ * (C * ‖S.runMat c (unblock S.flag y) i.1‖) :=
    measurable_const.mul (measurable_const.mul ((S.measurable_runMat c i.1).comp (measurable_unblock S.flag)).norm)
  have hBz : (fun z : PrimitiveDraw M V n × Aux M K n => (n : ℝ) ^ δ * (C * ‖S.runMat c z.1 i.1‖)) =
      (fun y => (n : ℝ) ^ δ * (C * ‖S.runMat c (unblock S.flag y) i.1‖)) ∘ blocks S.flag :=
    funext fun z => by simp only [comp_apply, unblock_blocks]
  rw [hBz, eLpNorm_comp_measurePreserving hB.aestronglyMeasurable hQ,
    show (fun z => ‖S.blockGap c E i (blocks S.flag z)‖) = (fun y => ‖S.blockGap c E i y‖) ∘ blocks S.flag from rfl,
    eLpNorm_comp_measurePreserving (S.measurable_blockGap c E i).norm.aestronglyMeasurable hQ]
  refine eLpNorm_prod_pi_le _ (by linarith) i (S.measurable_blockGap c E i).norm hB
    (fun y => mul_nonneg (by positivity) (mul_nonneg hC (norm_nonneg _))) (fun θ ω a => by
      simp only [runMat_unblock_update]) fun θ ω => ?_
  have hL : Continuous fun v : Fin n → ℝ => (Matrix.of (S.runMat c (unblock S.flag (θ, ω)) i.1))ᵀ *ᵥ v :=
    continuous_const.matrix_mulVec continuous_id
  simp only [blockGap, swapBlocks, update_self, runMat_unblock_update]
  refine (eLpNorm_norm _ ?_).trans_le ((h _).trans (ENNReal.ofReal_le_ofReal (le_of_eq (by ring))))
  exact ((hL.measurable.comp measurable_fst).sub (hL.measurable.comp
    ((measurable_swapCouple (rowLaw E S.flag n i)).comp (measurable_const.prodMk measurable_id)))).aestronglyMeasurable

/-- **Theorem S** [s7 §2.4]: Φ_n is measurable, keeps the vectors, pushes 𝒫_n exactly to Setup 2.6.3's Gaussian draw,
    and moves the rows of the staged program by Õ(n^-1/2) in every Lᵖ, from some width on (referee F4). -/
theorem staged_coupling :
    (∀ n, Measurable (S.couple c E (V := V) (K := K) (n := n))) ∧
      (∀ n (z : PrimitiveDraw M V n × Aux M K n), (S.couple c E z).1 = z.1.1) ∧
      (∀ n, (coupleLaw E V K n).map (S.couple c E) = primitiveLaw M V n) ∧
      OTilde (coupleLaw E V K) (-(1 / 2)) fun _ z => traceDistance (P.rows K c z.1) (P.rows K c (S.couple c E z)) := by
  refine ⟨fun _ => S.measurable_couple c E, fun _ _ => rfl, fun _ => S.map_couple c E, ?_⟩
  refine rows_otilde ⟨S⟩ (E := gaussianEntries M) (fun n => measurable_fst)
    (fun n => ⟨S.measurable_couple c E, S.map_couple c E⟩) (fun n => aemeasurable_const)
    (by simpa only [sub_self, norm_zero] using OTilde.zero) fun k hk => ?_
  rcases hs : P.step k with _ | ⟨w, t, s⟩ | v
  · simpa [Stab.ms] using OTilde.zero (ν := coupleLaw E V K) (a := -(1 / 2))
  · have hrows : OTilde (coupleLaw E V K) 0 fun n z => ‖P.rows K c z.1‖ :=
      OTilde.comp (fun n => measurePreserving_fst) (fun n => (measurable_rows P K c n).norm.aestronglyMeasurable)
        (staged_maxRow ⟨S⟩ E c le_rfl)
    have hA : OTilde (coupleLaw E V K) (-(1 / 2)) fun n z => ‖S.runMat c z.1 w‖ := by
      have h := (hrows.const_mul (∑ j : Fin K, |P.encoded.scale j|)).width_mul (-(1 / 2))
      rw [zero_add] at h
      exact h.mono (fun n => ((S.measurable_runMat c w).comp measurable_fst).norm.aestronglyMeasurable) fun n z => by
        rw [abs_norm]
        exact S.norm_runMat_le c z.1 w
    have hgap (n : ℕ) (z : PrimitiveDraw M V n × Aux M K n) (α : Fin n) :
        stepValue (.matMul w t s) z.1 ((P.line k).reg c (P.rows k c z.1)) α -
          stepValue (.matMul w t s) (S.couple c E z) ((P.line k).reg c (P.rows k c z.1)) α =
        S.blockGap c E (w, α) (blocks S.flag z) ⟨k, hk⟩ := by
      rw [S.stepValue_run c hk hs, S.stepValue_run c hk hs]
      simp only [blockGap, swapBlocks, unblock_blocks]
      simp only [couple, blocks, MeasurableEquiv.apply_symm_apply, Pi.sub_apply]
    simp only [hgap]
    have hY (n : ℕ) (α : Fin n) :
        Measurable fun z : PrimitiveDraw M V n × Aux M K n => ‖S.blockGap c E (w, α) (blocks S.flag z)‖ :=
      ((S.measurable_blockGap c E (w, α)).comp (measurePreserving_blocks E S.flag).measurable).norm
    refine (OTilde.sup hY fun p hp ε hε => ?_).mono (fun n => ?_) fun n z => ?_
    · obtain ⟨m, hm⟩ := E.moments
      obtain ⟨C₀, hC₀⟩ := swapCouple_lp K m hp (half_pos hε)
      obtain ⟨C', hC'⟩ := ((hA.const_mul (max C₀ 0)).width_mul (ε / 2)) p hp (ε / 2) (half_pos hε)
      refine ⟨C', hC'.mono fun n hn α => (S.eLpNorm_blockGap_le c E hp (le_max_right C₀ 0) (w, α) fun A =>
        ((hC₀ n _ (fun β => ⟨E.std n _, hm n _⟩) (Matrix.of A) ‖A‖ fun β => norm_le_pi_norm A β).2).trans
          (ENNReal.ofReal_le_ofReal (by gcongr; exact le_max_left C₀ 0))).trans (hn.trans_eq ?_)⟩
      rw [show -(1 / 2 : ℝ) + ε / 2 + ε / 2 = -(1 / 2) + ε by ring]
    · exact ((Finset.measurable_sum _ fun α _ => ((measurable_pi_apply _).comp
        ((S.measurable_blockGap c E (w, α)).comp (measurePreserving_blocks E S.flag).measurable)).pow_const 2).div_const
          _).sqrt.aestronglyMeasurable
    · rw [abs_of_nonneg (Real.sqrt_nonneg _)]
      refine (sqrt_ms_le (A := ‖fun α => ‖S.blockGap c E (w, α) (blocks S.flag z)‖‖) (B := 0) (u := fun _ => 0)
        (norm_nonneg _) le_rfl (fun _ => le_rfl) fun α => ?_).trans_eq (by simp)
      rw [mul_zero, add_zero, ← Real.norm_eq_abs]
      exact (norm_le_pi_norm _ _).trans ((norm_norm _).symm.le.trans
        (norm_le_pi_norm (fun α => ‖S.blockGap c E (w, α) (blocks S.flag z)‖) α))
  · simpa [Stab.ms, couple] using OTilde.zero (ν := coupleLaw E V K) (a := -(1 / 2))

end Stage

/-- Rows on one space at tensor distance Õ(n^-1/2) in every Lᵖ: any columns of their laws are Õ(n^-1/2) apart in the
    tensor W_q, q ≥ 1. -/
theorem OTilde.tensorWasserstein {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {ν : ∀ n, Measure (Ω n)} {k m : ℕ}
    {A B : ∀ n, Ω n → Rows n k} (hA : ∀ n, AEMeasurable (A n) (ν n)) (hB : ∀ n, AEMeasurable (B n) (ν n))
    (h : OTilde ν (-(1 / 2)) fun n ω => traceDistance (A n ω) (B n ω)) (σ : Fin m → Fin k) {q : ℝ} (hq : 1 ≤ q)
    {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) ^ ((1 / 2 : ℝ) - ε) * tensorWasserstein q
      ((ν n).map fun ω α j => A n ω α (σ j)) ((ν n).map fun ω α j => B n ω α (σ j))) atTop (𝓝 0) := by
  have hlim := ENNReal.Tendsto.const_mul (h.tendsto hq hε) (Or.inr (ENNReal.ofReal_ne_top (r := Real.sqrt m)))
  rw [mul_zero] at hlim
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hlim (fun _ => zero_le) fun n => ?_
  refine (mul_le_mul_right ?_ _).trans_eq (mul_left_comm _ _ _)
  let sel (R : Rows n k) : Rows n m := fun α j => R α (σ j)
  have hsel : Measurable sel := measurable_pi_iff.2 fun α => measurable_pi_iff.2 fun j =>
    (measurable_pi_apply (σ j)).comp (measurable_pi_apply α)
  have hπ : AEMeasurable (fun ω => (sel (A n ω), sel (B n ω))) (ν n) :=
    (hsel.comp_aemeasurable (hA n)).prodMk (hsel.comp_aemeasurable (hB n))
  have h₁ : ((ν n).map fun ω => (sel (A n ω), sel (B n ω))).map Prod.fst = (ν n).map fun ω => sel (A n ω) := by
    rw [AEMeasurable.map_map_of_aemeasurable measurable_fst.aemeasurable hπ]
    rfl
  have h₂ : ((ν n).map fun ω => (sel (A n ω), sel (B n ω))).map Prod.snd = (ν n).map fun ω => sel (B n ω) := by
    rw [AEMeasurable.map_map_of_aemeasurable measurable_snd.aemeasurable hπ]
    rfl
  refine (tensorWasserstein_le (by linarith) h₁ h₂).trans ?_
  rw [eLpNorm_map_measure measurable_traceDistance.aestronglyMeasurable hπ]
  calc
    _ ≤ eLpNorm (Real.sqrt m • fun ω => traceDistance (A n ω) (B n ω)) (ENNReal.ofReal q) (ν n) :=
      eLpNorm_mono_real (measurable_traceDistance.comp_aemeasurable hπ).aestronglyMeasurable fun ω => by
        rw [Pi.smul_apply, smul_eq_mul, comp_apply,
          Real.norm_of_nonneg (show 0 ≤ traceDistance _ _ from Real.sqrt_nonneg _)]
        exact traceDistance_cols_le σ (A n ω) (B n ω)
    _ = _ := by rw [eLpNorm_const_smul, Real.enorm_of_nonneg (Real.sqrt_nonneg _)]

/-- (U) [s7 §2.4]: any columns of a staged program's rows at fixed scalars have laws within Õ(n^-1/2) under Setup
    2.6.4 and Setup 2.6.3 draws, in the tensor W_q for every finite real q ≥ 1. -/
theorem nongaussian_rows_wasserstein {P : PrimitiveProgram M V d} (hP : Staged P K) (E : EntryLaws M)
    (c : Fin d → ℝ) {m : ℕ} (σ : Fin m → Fin (K + K)) {q : ℝ} (hq : 1 ≤ q) {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) ^ ((1 / 2 : ℝ) - ε) * tensorWasserstein q
      ((drawLaw E V n).map fun x α j => P.rows K c x α (σ j))
      ((primitiveLaw M V n).map fun x α j => P.rows K c x α (σ j))) atTop (𝓝 0) := by
  obtain ⟨S⟩ := hP
  obtain ⟨hΦm, -, hΦ, hrate⟩ := S.staged_coupling c E
  refine (hrate.tensorWasserstein (fun n => ((measurable_rows P K c n).comp measurable_fst).aemeasurable)
    (fun n => ((measurable_rows P K c n).comp (hΦm n)).aemeasurable) σ hq hε).congr fun n => ?_
  have hsel : Measurable fun x : PrimitiveDraw M V n => fun α j => P.rows K c x α (σ j) :=
    measurable_pi_iff.2 fun α => measurable_pi_iff.2 fun j =>
      (measurable_pi_apply (σ j)).comp ((measurable_pi_apply α).comp (measurable_rows P K c n))
  rw [← (measurePreserving_fst (μ := drawLaw E V n) (ν := auxLaw M K n)).map_eq, ← hΦ n,
    Measure.map_map hsel measurable_fst, Measure.map_map hsel (hΦm n)]
  rfl

end TensorEngine.Programs.OuterNG
