/- Lebesgue measure on the active coordinates of a row, zero elsewhere (P484 §15.2 item 1), and the triangular
Gaussian density of the population row law with respect to it. -/
import TensorEngine.Proofs.DyckTracking.Population

open MeasureTheory ProbabilityTheory Finset Real
open scoped Classical ENNReal

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback Programs.Measurable

local notation "γ" => gaussianReal 0 1

section Measure

variable {k : ℕ}

/-- The row with the coordinates `x` on `A` and zero elsewhere. -/
def insertZero (A : Finset (Fin k)) (x : A → ℝ) : Row k := fun j => if h : j ∈ A then x ⟨j, h⟩ else 0

/-- Lebesgue measure on the coordinates in `A`, zero elsewhere. -/
def actLeb (A : Finset (Fin k)) : Measure (Row k) := (volume : Measure (A → ℝ)).map (insertZero A)

/-- The coordinate measure of `actLeb`: Lebesgue on active coordinates, the point mass at zero on the others. -/
def actCoord (A : Finset (Fin k)) (j : Fin k) : Measure ℝ := if j ∈ A then volume else Measure.dirac 0

instance (A : Finset (Fin k)) (j : Fin k) : SigmaFinite (actCoord A j) := by
  unfold actCoord
  split_ifs <;> infer_instance

lemma measurable_insertZero (A : Finset (Fin k)) : Measurable (insertZero A) :=
  measurable_pi_iff.mpr fun j => by
    unfold insertZero
    split_ifs
    exacts [measurable_pi_apply _, measurable_const]

lemma actLeb_eq_pi (A : Finset (Fin k)) : actLeb A = Measure.pi (actCoord A) := by
  refine (Measure.pi_eq fun s hs => ?_).symm
  rw [actLeb, Measure.map_apply (measurable_insertZero A) (MeasurableSet.univ_pi hs)]
  by_cases h0 : ∀ j ∉ A, (0 : ℝ) ∈ s j
  · have e : insertZero A ⁻¹' Set.univ.pi s = Set.univ.pi fun j : A => s j := by
      ext x
      simp only [Set.mem_preimage, Set.mem_pi, Set.mem_univ, true_implies, insertZero]
      refine ⟨fun hx j => by simpa [j.2] using hx j, fun hx j => ?_⟩
      by_cases hj : j ∈ A
      · simpa [hj] using hx ⟨j, hj⟩
      · simpa [hj] using h0 j hj
    have hp (j : Fin k) : actCoord A j (s j) = if j ∈ A then volume (s j) else 1 := by
      unfold actCoord
      by_cases hj : j ∈ A
      · simp [hj]
      · simp [hj, Measure.dirac_apply_of_mem (h0 j hj)]
    rw [e, volume_pi, Measure.pi_pi]
    simp_rw [hp]
    rw [prod_ite_mem univ A (fun j => volume (s j)), univ_inter, ← Finset.prod_coe_sort A]
  · push Not at h0
    obtain ⟨j, hj, hs0⟩ := h0
    have e : insertZero A ⁻¹' Set.univ.pi s = ∅ := by
      refine Set.eq_empty_of_forall_notMem fun x hx => hs0 ?_
      simpa [insertZero, hj] using hx j (Set.mem_univ j)
    rw [e, measure_empty]
    exact (prod_eq_zero (mem_univ j) (by simp [actCoord, hj, hs0])).symm

lemma actLeb_zero (A : Finset (Fin 0)) : actLeb A = Measure.dirac Fin.elim0 := by
  rw [actLeb_eq_pi, Measure.pi_of_empty]
  exact congrArg Measure.dirac (Subsingleton.elim _ _)

/-- Lebesgue measure with every coordinate active is the volume. -/
lemma actLeb_univ_eq (k : ℕ) : actLeb (univ : Finset (Fin k)) = (volume : Measure (Row k)) := by
  rw [actLeb_eq_pi, volume_pi]
  exact congrArg Measure.pi (funext fun j => by simp [actCoord])

instance (k : ℕ) : NeZero (actLeb (univ : Finset (Fin k))) := by
  rw [actLeb_univ_eq]
  infer_instance

instance (A : Finset (Fin k)) : SigmaFinite (actLeb A) := by
  rw [actLeb_eq_pi]
  infer_instance

/-- Appending a coordinate: the measure on the longer rows is the product of the prefix measure and the last
coordinate's. -/
lemma actLeb_snoc {A : Finset (Fin k)} {A' : Finset (Fin (k+1))} (hA : ∀ j : Fin k, j.castSucc ∈ A' ↔ j ∈ A) :
    actLeb A' = ((actLeb A).prod (actCoord A' (Fin.last k))).map fun p => append p.1 p.2 := by
  rw [actLeb_eq_pi, actLeb_eq_pi]
  refine Measure.pi_eq fun s hs => ?_
  rw [Measure.map_apply (f := fun p : Row k × ℝ => append p.1 p.2) (measurable_snoc k)
    (MeasurableSet.univ_pi hs)]
  have e : (fun p : Row k × ℝ => append p.1 p.2) ⁻¹' Set.univ.pi s =
      (Set.univ.pi fun j : Fin k => s j.castSucc) ×ˢ s (Fin.last k) := by
    ext ⟨u, y⟩
    simp [append, Set.mem_pi, Fin.forall_fin_succ']
  rw [e, Measure.prod_prod, Measure.pi_pi, Fin.prod_univ_castSucc]
  congr 1
  refine Finset.prod_congr rfl fun j _ => ?_
  simp [actCoord, hA j]

section Step

variable {m : Row k → ℝ} {s : ℝ} {A : Finset (Fin k)} {A' : Finset (Fin (k+1))} {d : Row k → ℝ≥0∞}

lemma gaussDens_pos {s : ℝ} (hs : 0 < s) (m y : ℝ) : 0 < gaussDens m s y := by
  unfold gaussDens
  positivity

private lemma lintegral_actLeb_snoc (hA : ∀ j : Fin k, j.castSucc ∈ A' ↔ j ∈ A) {f : Row (k+1) → ℝ≥0∞}
    (hf : Measurable f) : ∫⁻ w, f w ∂actLeb A' =
      ∫⁻ u, ∫⁻ y, f (append u y) ∂actCoord A' (Fin.last k) ∂actLeb A := by
  rw [actLeb_snoc hA, lintegral_map (g := fun p : Row k × ℝ => append p.1 p.2) hf (measurable_snoc k),
    lintegral_prod (fun p : Row k × ℝ => f (append p.1 p.2)) (hf.comp (measurable_snoc k)).aemeasurable]

/-- A live step maps a density against `actLeb A` to the density against `actLeb A'` with the Gaussian factor. -/
lemma map_extend_live (hm : Measurable m) (hs : 0 < s) (hd : Measurable d)
    (hA : ∀ j : Fin k, j.castSucc ∈ A' ↔ j ∈ A) (hl : Fin.last k ∈ A') :
    (((actLeb A).withDensity d).prod γ).map (extend m s) =
      (actLeb A').withDensity fun w => d (Fin.init w) * ENNReal.ofReal (gaussDens (m (Fin.init w)) s (w (Fin.last k))) := by
  have hE := measurable_extend hm s
  have hD : Measurable fun w : Row (k+1) =>
      d (Fin.init w) * ENNReal.ofReal (gaussDens (m (Fin.init w)) s (w (Fin.last k))) :=
    (hd.comp (measurable_pi_iff.mpr fun j => measurable_pi_apply _)).mul
      (ENNReal.measurable_ofReal.comp (by unfold gaussDens; fun_prop :
        Measurable fun w : Row (k+1) => gaussDens (m (Fin.init w)) s (w (Fin.last k))))
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  have hfy (u : Row k) : Measurable fun y => f (append u y) :=
    hf.comp ((measurable_snoc k).comp (measurable_const.prodMk measurable_id))
  have hG : Measurable fun u => ∫⁻ y, ENNReal.ofReal (gaussDens (m u) s y) * f (append u y) := by
    refine Measurable.lintegral_prod_right' (f := fun p : Row k × ℝ =>
      ENNReal.ofReal (gaussDens (m p.1) s p.2) * f (append p.1 p.2)) ?_
    exact (ENNReal.measurable_ofReal.comp (by unfold gaussDens; fun_prop :
      Measurable fun p : Row k × ℝ => gaussDens (m p.1) s p.2)).mul (hf.comp (measurable_snoc k))
  have hin (u : Row k) : ∫⁻ z, f (extend m s (u, z)) ∂γ =
      ∫⁻ y, ENNReal.ofReal (gaussDens (m u) s y) * f (append u y) :=
    lintegral_affine_gaussianReal hs (m u) (hfy u)
  have hEq : actCoord A' (Fin.last k) = volume := by simp [actCoord, hl]
  rw [lintegral_map hf hE, lintegral_withDensity_eq_lintegral_mul _ hD hf, lintegral_actLeb_snoc hA (hD.mul hf),
    lintegral_prod (fun p : Row k × ℝ => f (extend m s p)) (hf.comp hE).aemeasurable]
  simp_rw [hin]
  rw [lintegral_withDensity_eq_lintegral_mul _ hd hG, hEq]
  refine lintegral_congr fun u => ?_
  simp only [Pi.mul_apply, append, Fin.init_snoc, Fin.snoc_last, mul_assoc]
  exact (lintegral_const_mul (d u) ((ENNReal.measurable_ofReal.comp (by unfold gaussDens; fun_prop :
    Measurable fun y => gaussDens (m u) s y)).mul (hfy u))).symm

/-- A dead step appends a zero coordinate. -/
lemma map_extend_dead (hm : Measurable m) (hm0 : ∀ u, m u = 0) (hs : s = 0) (hd : Measurable d)
    (hA : ∀ j : Fin k, j.castSucc ∈ A' ↔ j ∈ A) (hl : Fin.last k ∉ A') :
    (((actLeb A).withDensity d).prod γ).map (extend m s) = (actLeb A').withDensity fun w => d (Fin.init w) := by
  have hE := measurable_extend hm s
  have he : extend m s = fun p => append p.1 0 := funext fun p => by simp [extend, hm0, hs]
  have hD : Measurable fun w : Row (k+1) => d (Fin.init w) :=
    hd.comp (measurable_pi_iff.mpr fun j => measurable_pi_apply _)
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  have hfy : Measurable fun u : Row k => f (append u 0) :=
    hf.comp ((measurable_snoc k).comp (measurable_id.prodMk measurable_const))
  have hEq : actCoord A' (Fin.last k) = Measure.dirac 0 := by simp [actCoord, hl]
  rw [lintegral_map hf hE, lintegral_withDensity_eq_lintegral_mul _ hD hf, lintegral_actLeb_snoc hA (hD.mul hf),
    lintegral_prod (fun p : Row k × ℝ => f (extend m s p)) (hf.comp hE).aemeasurable,
    lintegral_withDensity_eq_lintegral_mul _ hd (by simpa [he] using hfy), hEq]
  refine lintegral_congr fun u => ?_
  simp [he, append]

end Step

end Measure

section Population

open BorelFeedback.VarDim Programs VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ} {U : Usage C M L}
  {n : PosProfile C} {S : Set (PosProfile C)}

lemma measurable_meanAt (h : Reusable U K) (hk : k < K) (n : PosProfile C) : Measurable (meanAt U n k) := by
  have hm : Measurable (extend (meanAt U n k) (√(pivot U n k))) :=
    measurable_population_step (p := moving U n) h.borel hk
  have e : meanAt U n k = fun u => extend (meanAt U n k) (√(pivot U n k)) (u, 0) (Fin.last k) := by
    funext u
    simp [extend, append]
  rw [e]
  exact (measurable_pi_apply _).comp (hm.comp (measurable_id.prodMk measurable_const))

omit [Fintype C] [Nonempty C] in
lemma pivot_nonneg (h : Admissible U K) (hk : k < K) (n : PosProfile C) : 0 ≤ pivot U n k := by
  rw [h.simple.pivot_eq n hk]
  exact integral_nonneg fun _ => sq_nonneg _

variable (U)

/-- The steps with a positive pivot at the profile. -/
def live (n : PosProfile C) (k : ℕ) : Finset (Fin k) := univ.filter fun j => 0 < pivot U n j

/-- The steps with a positive pivot at some profile of `S`. -/
def act (S : Set (PosProfile C)) (k : ℕ) : Finset (Fin k) := univ.filter fun j => ∃ n ∈ S, 0 < pivot U n j

/-- A step with a positive pivot at one profile of `S` has one at every profile of `S`. -/
def LiveAgree (S : Set (PosProfile C)) (k : ℕ) : Prop :=
  ∀ j : Fin k, ∀ m ∈ S, 0 < pivot U m j → ∀ n ∈ S, 0 < pivot U n j

/-- The triangular Gaussian density of the population rows: each live step contributes its Gaussian factor in the
new coordinate given the earlier ones. -/
def dens (n : PosProfile C) : ∀ k, Row k → ℝ≥0∞
  | 0 => fun _ => 1
  | k+1 => fun w => dens n k (Fin.init w) *
      if 0 < pivot U n k then ENNReal.ofReal (gaussDens (meanAt U n k (Fin.init w)) (√(pivot U n k)) (w (Fin.last k)))
      else 1

variable {U}

omit [Fintype C] [Nonempty C] in
lemma dens_pos (n : PosProfile C) : ∀ (k : ℕ) (w : Row k), 0 < dens U n k w
  | 0, w => by simp [dens]
  | k+1, w => by
    simp only [dens]
    refine ENNReal.mul_pos (dens_pos n k _).ne' ?_
    split_ifs with hp
    · exact (ENNReal.ofReal_pos.mpr (gaussDens_pos (Real.sqrt_pos.mpr hp) _ _)).ne'
    · exact one_ne_zero

lemma measurable_dens (h : Reusable U K) (n : PosProfile C) : ∀ k ≤ K, Measurable (dens U n k)
  | 0, _ => measurable_const
  | k+1, hk => by
    have hi := (measurable_dens h n k (Nat.le_of_succ_le hk)).comp
      (measurable_pi_iff.mpr fun j => measurable_pi_apply _ : Measurable (Fin.init : Row (k+1) → Row k))
    have hm := measurable_meanAt h hk n
    simp only [dens]
    split_ifs
    · exact hi.mul (ENNReal.measurable_ofReal.comp (by unfold gaussDens; fun_prop :
        Measurable fun w : Row (k+1) => gaussDens (meanAt U n k (Fin.init w)) (√(pivot U n k)) (w (Fin.last k))))
    · simp only [mul_one]
      exact hi

variable (U) in
/-- A step is live (positive pivot) or dead (zero pivot and zero conditional mean). -/
def LiveOrDead (n : PosProfile C) (k : ℕ) : Prop := 0 < pivot U n k ∨ (pivot U n k = 0 ∧ meanAt U n k = 0)

lemma Admissible.liveOrDead (h : Admissible U K) (hk : k < K) (n : PosProfile C) : LiveOrDead U n k := by
  rcases (pivot_nonneg h hk n).lt_or_eq with hp | hz
  · exact Or.inl hp
  · exact Or.inr ⟨hz.symm, h.meanAt_zero hk n hz.symm⟩

/-- Each population row law has the triangular Gaussian density against `actLeb` of its live steps. -/
theorem lawAt_withDensity_live (h : Reusable U K) (n : PosProfile C) :
    ∀ k ≤ K, (∀ j < k, LiveOrDead U n j) → lawAt U n k = (actLeb (live U n k)).withDensity (dens U n k)
  | 0, _, _ => by
    rw [actLeb_zero]
    exact withDensity_one.symm
  | k+1, hk, hd => by
    have hk' : k < K := hk
    have hd' := measurable_dens h n k hk'.le
    have hA : ∀ j : Fin k, j.castSucc ∈ live U n (k+1) ↔ j ∈ live U n k := fun j => by simp [live]
    have e : lawAt U n (k+1) = ((lawAt U n k).prod γ).map (extend (meanAt U n k) (√(pivot U n k))) :=
      population_step_law
    rw [e, lawAt_withDensity_live h n k hk'.le fun j hj => hd j (hj.trans (Nat.lt_succ_self k))]
    by_cases hp : 0 < pivot U n k
    · rw [map_extend_live (measurable_meanAt h hk' n) (Real.sqrt_pos.mpr hp) hd' hA (by simp [live, hp])]
      simp [dens, hp]
    · obtain ⟨hz, hm⟩ := (hd k (Nat.lt_succ_self k)).resolve_left hp
      rw [map_extend_dead (measurable_meanAt h hk' n) (fun u => congrFun hm u) (by rw [hz, Real.sqrt_zero]) hd' hA
        (by simp [live, hp])]
      simp [dens, hp]

omit [Fintype C] [Nonempty C] in
lemma Population.dichotomy {ι : Type} {N : ι → PosProfile C} {ρ : ι → ℝ} (H : Population U N ρ k) :
    LiveAgree U (Set.range N) k := by
  rintro j _ ⟨i, rfl⟩ hp _ ⟨i', rfl⟩
  rcases (H.pivots j j.2).1 with hz | hpos
  · exact absurd (hz i ▸ hp) (lt_irrefl _)
  · exact hpos i'

omit [Fintype C] [Nonempty C] in
lemma live_eq_act (hd : LiveAgree U S k) (hn : n ∈ S) : live U n k = act U S k := by
  ext j
  simp only [live, act, mem_filter, mem_univ, true_and]
  exact ⟨fun hp => ⟨n, hn, hp⟩, fun ⟨m, hm, hp⟩ => hd j m hm hp n hn⟩

/-- The population row law and `actLeb` of its live steps have the same null sets. -/
theorem lawAt_equiv_live (h : Reusable U K) (hk : k ≤ K) (n : PosProfile C) (hd : ∀ j < k, LiveOrDead U n j) :
    lawAt U n k ≪ actLeb (live U n k) ∧ actLeb (live U n k) ≪ lawAt U n k := by
  rw [lawAt_withDensity_live h n k hk hd]
  exact ⟨withDensity_absolutelyContinuous _ _, withDensity_absolutelyContinuous'
    (measurable_dens h n k hk).aemeasurable (ae_of_all _ fun w => (dens_pos n k w).ne')⟩

/-- On a set of profiles whose live steps agree, the population row law and `actLeb` of the steps live on the set
have the same null sets. -/
theorem lawAt_equiv_actLeb (h : Admissible U K) (hk : k ≤ K) (hd : LiveAgree U S k) (hn : n ∈ S) :
    lawAt U n k ≪ actLeb (act U S k) ∧ actLeb (act U S k) ≪ lawAt U n k := by
  rw [← live_eq_act hd hn]
  exact lawAt_equiv_live h.toReusable hk n fun j hj => h.liveOrDead (hj.trans_le hk) n

end Population

end TensorEngine.DyckTracking
