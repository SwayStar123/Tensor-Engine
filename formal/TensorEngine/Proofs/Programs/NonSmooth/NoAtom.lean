/- No atoms from the structure of the limit (round 3, area NonSmooth, part A).

   In the limit row map of a NETSOR⊤+ program (`GenX.zG`) the G-var coordinate of instruction j is affine in the
   Gaussian row coordinate ξ_j with slope its pivot L_jj (`GenX.zG_update_self`), and no earlier coordinate depends on
   ξ_j (`GenX.stG_update_lt`). So a variable of the form a·ξ_j + b with a ≠ 0, where a and b do not depend on ξ_j
   (a preactivation h = W x plus any terms computed from earlier rows), has an absolutely continuous law: Fubini over
   ξ_j (`stdPi_null_of_sections`). Statements:
   * `stdPi_null_of_sections`: a measurable set whose sections along one coordinate are Lebesgue-null is null;
   * `stdPi_null_of_affine`: if every section along j lies in the zero set of a nonconstant affine function of
     x = ξ_j, the set is null (empty sections included, so it also covers piecewise statements);
   * `stdPi_preimage_null_of_affine`: a function affine with nonzero slope along j maps null sets to null sets
     (no atoms anywhere, absolutely continuous law);
   * `pi_null_of_sections`, `pi_null_of_affine`: the same on any finite index set; `sum_update_inj`: updating one
     entry of an injectively indexed linear form;
   * `zG_noAtom`: the G-var coordinate j of the row map (any parameters, measurable nonlinearities) has an
     absolutely continuous law when its pivot is nonzero. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.General.X.MPivot

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

/-- **Fubini over one coordinate.** A measurable set whose every section along coordinate j is Lebesgue-null has
    standard Gaussian measure 0. -/
theorem stdPi_null_of_sections {k : ℕ} (j : Fin k) {S : Set (Fin k → ℝ)} (hS : MeasurableSet S)
    (h : ∀ ξ : Fin k → ℝ, volume {x : ℝ | Function.update ξ j x ∈ S} = 0) : stdPi k S = 0 := by
  cases k with
  | zero => exact j.elim0
  | succ k =>
    have hmp := measurePreserving_piFinSuccAbove (fun _ : Fin (k + 1) => gaussianReal 0 1) j
    set e := MeasurableEquiv.piFinSuccAbove (fun _ : Fin (k + 1) => ℝ) j
    have hS' : MeasurableSet (e.symm ⁻¹' S) := e.symm.measurable hS
    have h1 : stdPi (k + 1) S
        = ((gaussianReal 0 1).prod (Measure.pi fun _ : Fin k => gaussianReal 0 1)) (e.symm ⁻¹' S) := by
      rw [← hmp.measure_preimage_equiv]
      congr 1
      ext ξ
      simp
    rw [h1, Measure.prod_apply_symm hS']
    have hz : ∀ y : Fin k → ℝ, gaussianReal 0 1 ((fun x : ℝ => (x, y)) ⁻¹' (e.symm ⁻¹' S)) = 0 := by
      intro y
      have hsec : (fun x : ℝ => (x, y)) ⁻¹' (e.symm ⁻¹' S)
          = {x : ℝ | Function.update (j.insertNth (0 : ℝ) y) j x ∈ S} := by
        ext x
        simp only [Set.mem_preimage, Set.mem_setOf_eq, Fin.update_insertNth]
        simp [e, MeasurableEquiv.piFinSuccAbove_symm_apply, Fin.insertNthEquiv]
      rw [hsec]
      exact gaussianReal_absolutelyContinuous 0 one_ne_zero (h _)
    simp [hz]

/-- If every section of S along coordinate j lies in the zero set of a nonconstant affine function of the
    coordinate, S has standard Gaussian measure 0. -/
theorem stdPi_null_of_affine {k : ℕ} (j : Fin k) {S : Set (Fin k → ℝ)} (hS : MeasurableSet S)
    (h : ∀ ξ : Fin k → ℝ, ∃ a b : ℝ, a ≠ 0 ∧ ∀ x, Function.update ξ j x ∈ S → a * x + b = 0) :
    stdPi k S = 0 := by
  refine stdPi_null_of_sections j hS fun ξ => ?_
  obtain ⟨a, b, ha, hab⟩ := h ξ
  refine measure_mono_null (t := {-b / a}) (fun x hx => ?_) (Real.volume_singleton)
  have := hab x hx
  simp only [Set.mem_singleton_iff]
  field_simp
  linarith

/-- No atom at 0: if κ is affine with nonzero slope along coordinate j (slope and intercept may depend on the other
    coordinates), then P(κ(ξ) = 0) = 0. -/
theorem stdPi_zero_null_of_affine {k : ℕ} (j : Fin k) {κ : (Fin k → ℝ) → ℝ} (hκ : Measurable κ)
    (h : ∀ ξ, ∃ a b : ℝ, a ≠ 0 ∧ ∀ x, κ (Function.update ξ j x) = a * x + b) :
    stdPi k {ξ | κ ξ = 0} = 0 := by
  refine stdPi_null_of_affine j (hκ (measurableSet_singleton 0)) fun ξ => ?_
  obtain ⟨a, b, ha, hab⟩ := h ξ
  exact ⟨a, b, ha, fun x hx => (hab x).symm.trans hx⟩

/-- **Absolutely continuous law.** If κ is affine with nonzero slope along coordinate j, then P(κ(ξ) ∈ N) = 0 for
    every Lebesgue-null measurable N. -/
theorem stdPi_preimage_null_of_affine {k : ℕ} (j : Fin k) {κ : (Fin k → ℝ) → ℝ} (hκ : Measurable κ)
    (h : ∀ ξ, ∃ a b : ℝ, a ≠ 0 ∧ ∀ x, κ (Function.update ξ j x) = a * x + b)
    {N : Set ℝ} (hN : MeasurableSet N) (hN0 : volume N = 0) : stdPi k (κ ⁻¹' N) = 0 := by
  refine stdPi_null_of_sections j (hκ hN) fun ξ => ?_
  obtain ⟨a, b, ha, hab⟩ := h ξ
  have hsec : {x : ℝ | Function.update ξ j x ∈ κ ⁻¹' N} = (fun x => a * x) ⁻¹' ((fun y => y + b) ⁻¹' N) := by
    ext x
    simp [hab]
  rw [hsec, Real.volume_preimage_mul_left ha, measure_preimage_add_right, hN0, mul_zero]

/-- Fubini over one coordinate of a product Gaussian on any finite index set. -/
theorem pi_null_of_sections {ι : Type*} [Fintype ι] [DecidableEq ι] (i0 : ι) {S : Set (ι → ℝ)}
    (hS : MeasurableSet S) (h : ∀ ξ : ι → ℝ, volume {x : ℝ | Function.update ξ i0 x ∈ S} = 0) :
    Measure.pi (fun _ : ι => gaussianReal 0 1) S = 0 := by
  have hmp := measurePreserving_piCongrLeft (fun _ : ι => gaussianReal 0 1) (Fintype.equivFin ι).symm
  rw [← hmp.measure_preimage hS.nullMeasurableSet]
  have hΦ : ∀ ξ : Fin (Fintype.card ι) → ℝ, MeasurableEquiv.piCongrLeft (fun _ : ι => ℝ) (Fintype.equivFin ι).symm ξ
      = fun i => ξ (Fintype.equivFin ι i) := by
    intro ξ
    funext i
    rw [MeasurableEquiv.coe_piCongrLeft]
    simp [Equiv.piCongrLeft_apply_eq_cast]
  refine stdPi_null_of_sections (Fintype.equivFin ι i0)
    ((MeasurableEquiv.piCongrLeft (fun _ : ι => ℝ) (Fintype.equivFin ι).symm).measurable hS) fun ξ => ?_
  have hset : {x : ℝ | Function.update ξ (Fintype.equivFin ι i0) x
      ∈ (MeasurableEquiv.piCongrLeft (fun _ : ι => ℝ) (Fintype.equivFin ι).symm) ⁻¹' S}
      = {x : ℝ | Function.update (fun i => ξ (Fintype.equivFin ι i)) i0 x ∈ S} := by
    ext x
    simp only [Set.mem_preimage, Set.mem_setOf_eq, hΦ]
    congr! 1
    funext i
    by_cases hi : i = i0
    · subst hi
      simp
    · simp [hi, (Fintype.equivFin ι).apply_eq_iff_eq]
  rw [hset]
  exact h _

/-- If every section along `i0` lies in the zero set of a nonconstant affine function, the set is null. -/
theorem pi_null_of_affine {ι : Type*} [Fintype ι] [DecidableEq ι] (i0 : ι) {S : Set (ι → ℝ)} (hS : MeasurableSet S)
    (h : ∀ ξ : ι → ℝ, ∃ a b : ℝ, a ≠ 0 ∧ ∀ x, Function.update ξ i0 x ∈ S → a * x + b = 0) :
    Measure.pi (fun _ : ι => gaussianReal 0 1) S = 0 := by
  refine pi_null_of_sections i0 hS fun ξ => ?_
  obtain ⟨a, b, ha, hab⟩ := h ξ
  refine measure_mono_null (t := {-b / a}) (fun x hx => ?_) Real.volume_singleton
  have := hab x hx
  simp only [Set.mem_singleton_iff]
  field_simp
  linarith

/-- Updating one entry inside an injectively indexed linear form. -/
lemma sum_update_inj {ι κ : Type*} [Fintype κ] [DecidableEq ι] (g : κ → ι) (hg : Function.Injective g)
    (ξ : ι → ℝ) (k0 : κ) (v : ℝ) (c : κ → ℝ) :
    ∑ k, Function.update ξ (g k0) v (g k) * c k = ∑ k, ξ (g k) * c k + (v - ξ (g k0)) * c k0 := by
  classical
  have e : ∀ k, Function.update ξ (g k0) v (g k) * c k
      = ξ (g k) * c k + if k = k0 then (v - ξ (g k0)) * c k0 else 0 := by
    intro k
    by_cases hk : k = k0
    · subst hk
      simp only [Function.update_self, if_true]
      ring
    · have : g k ≠ g k0 := fun h => hk (hg h)
      simp [Function.update_of_ne this, hk]
  simp only [e, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, if_true]

/-! ### The row map -/

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- Measurability of the row map in the row, for fixed parameters, when every nonlinearity is measurable in the
    row for each fixed moment vector. -/
theorem measurable_stG (hφ : ∀ a (m : Fin a → ℝ), Measurable (φ a m)) :
    ∀ (k : ℕ) (θ : ParG k) (s : Fin k) (q : Fin 2), Measurable fun e => stG mat tr σ φ k θ e s q
  | 0, _, s, _ => s.elim0
  | k + 1, θ, s, q => by
      have hS : ∀ (s : Fin k) (q : Fin 2), Measurable fun e : Fin (k + 1) → ℝ =>
          stG mat tr σ φ k (restP θ) (Fin.init e) s q := fun s q =>
        (measurable_stG hφ k (restP θ) s q).comp (Programs.measurable_init k)
      have hsg : ∀ (q : Fin 2) (t : ℕ), Measurable fun e : Fin (k + 1) → ℝ =>
          sg (stG mat tr σ φ k (restP θ) (Fin.init e)) q t := by
        intro q t
        unfold sg
        by_cases ht : t < k
        · simp only [dif_pos ht]; exact hS _ q
        · simp only [dif_neg ht]; exact measurable_const
      have heg : ∀ s : ℕ, Measurable fun e : Fin (k + 1) → ℝ => eg e s := by
        intro s
        unfold eg
        by_cases hs : s < k + 1
        · simp only [dif_pos hs]; exact measurable_pi_apply _
        · simp only [dif_neg hs]; exact measurable_const
      have haRow : ∀ s : ℕ, Measurable fun e : Fin (k + 1) → ℝ =>
          aRow mat tr θ (stG mat tr σ φ k (restP θ) (Fin.init e)) (eg e) s := by
        intro s
        unfold aRow
        refine (heg s).sub (Finset.measurable_sum _ fun t _ => ?_)
        split_ifs
        · exact measurable_const.mul (hsg 1 t)
        · exact measurable_const
      have hgam : ∀ s : ℕ, Measurable fun e : Fin (k + 1) → ℝ =>
          gamRow mat tr θ (stG mat tr σ φ k (restP θ) (Fin.init e)) (eg e) s := by
        intro s
        unfold gamRow
        refine measurable_const.mul ((measurable_const.mul (haRow s)).add
          (Finset.measurable_sum _ fun t _ => ?_))
        split_ifs
        · exact measurable_const.mul (hsg 1 t)
        · exact measurable_const
      have hinp : Measurable fun e : Fin (k + 1) → ℝ =>
          inpM σ φ θ k k (fun s => stG mat tr σ φ k (restP θ) (Fin.init e) s 0) := by
        unfold inpM
        simp only [dif_pos (le_refl k)]
        exact measurable_const.mul ((hφ k _).comp (measurable_pi_iff.2 fun c => hS _ 0))
      refine Fin.lastCases ?_ (fun s' => ?_) s
      · have hG : Measurable fun e : Fin (k + 1) → ℝ =>
            newG mat tr θ (stG mat tr σ φ k (restP θ) (Fin.init e)) (eg e) := by
          unfold newG
          refine ((Finset.measurable_sum _ fun s _ => ?_).add (measurable_const.mul (haRow k))).add
            (Finset.measurable_sum _ fun t _ => ?_)
          · split_ifs
            · exact measurable_const.mul (hgam s)
            · exact measurable_const
          · split_ifs
            · exact measurable_const.mul (hsg 1 t)
            · exact measurable_const
        have hD : Measurable fun e : Fin (k + 1) → ℝ =>
            newD mat tr σ φ θ (stG mat tr σ φ k (restP θ) (Fin.init e)) := by
          unfold newD
          refine measurable_const.mul (hinp.sub (Finset.measurable_sum _ fun u _ => ?_))
          split_ifs
          · exact measurable_const.mul (hsg 1 u)
          · exact measurable_const
        have e : (fun e => stG mat tr σ φ (k + 1) θ e (Fin.last k) q)
            = fun e => if q = 0 then newG mat tr θ (stG mat tr σ φ k (restP θ) (Fin.init e)) (eg e)
                else newD mat tr σ φ θ (stG mat tr σ φ k (restP θ) (Fin.init e)) := by
          funext e
          simp only [stG, Fin.snoc_last]
          fin_cases q <;> simp
        rw [e]
        split_ifs
        · exact hG
        · exact hD
      · have e : (fun e => stG mat tr σ φ (k + 1) θ e (Fin.castSucc s') q)
            = fun e => stG mat tr σ φ k (restP θ) (Fin.init e) s' q := by
          funext e
          simp only [stG, Fin.snoc_castSucc]
        rw [e]
        exact hS s' q

/-- **The G-var coordinate j of the row map has no atoms when its pivot is nonzero**: for any parameters θ with
    pg θ 0 j j ≠ 0 (the limit pivot L*_jj) and every Lebesgue-null measurable N, P(Z_j ∈ N) = 0 under ξ ~ N(0, I_u).
    In particular P(Z_j = y) = 0 for every y. -/
theorem zG_noAtom (hφ : ∀ a (m : Fin a → ℝ), Measurable (φ a m)) {u : ℕ} (θ : ParG u) (j : Fin u)
    (hpiv : pg θ 0 j j ≠ 0) {N : Set ℝ} (hN : MeasurableSet N) (hN0 : volume N = 0) :
    stdPi u ((fun ξ => zG mat tr σ φ u θ ξ j) ⁻¹' N) = 0 :=
  stdPi_preimage_null_of_affine j (measurable_stG mat tr σ φ hφ u θ j 0) (fun ξ =>
    ⟨pg θ 0 j j, zG mat tr σ φ u θ ξ j - pg θ 0 j j * ξ j, hpiv, fun x => by
      show zG mat tr σ φ u θ (Function.update ξ j x) j = _
      rw [zG_update_self]; ring⟩) hN hN0

end TensorEngine.Programs.GenX.NonSmooth
