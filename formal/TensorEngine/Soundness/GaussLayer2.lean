/- Rank-two Gaussian conditioning: the third use `W U'` of a matrix, after `G = W u` and `ξ = Wᵀ y`, has the law
   `(u·U') G + (η·v) e + ‖v‖ (ζ − (e·ζ) e)` (`gaussLayerT2`), by splitting `W = G uᵀ + W (I − u uᵀ)`
   (`map_row_rest`) and applying `gaussLayerT` to the transposed remainder. -/
import TensorEngine.Soundness.BackpropStep

open MeasureTheory ProbabilityTheory
open TensorEngine.Programs (stdG coefOf map_linear_orthonormal map_prod_congr)

noncomputable section

namespace TensorEngine.Soundness

variable {n : ℕ}

/-! ### Transpose -/

/-- `W ↦ Wᵀ`, as a matrix. -/
def trLin : (Fin n × Fin n → ℝ) →ₗ[ℝ] (Fin n × Fin n → ℝ) where
  toFun W c := W (c.2, c.1)
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

lemma coefOf_trLin (c a : Fin n × Fin n) : coefOf trLin c a = if a = (c.2, c.1) then 1 else 0 := by
  obtain ⟨i, j⟩ := c
  obtain ⟨i', j'⟩ := a
  simp only [coefOf, trLin, LinearMap.coe_mk, AddHom.coe_mk, Pi.single_apply, Prod.mk.injEq]
  by_cases h : i' = j ∧ j' = i <;> simp [h, eq_comm]

/-- The transpose of a standard Gaussian matrix is a standard Gaussian matrix. -/
lemma map_trLin : (stdG (Fin n × Fin n)).map trLin = stdG (Fin n × Fin n) := by
  refine map_linear_orthonormal _ fun c c' => ?_
  simp_rw [coefOf_trLin]
  rw [Finset.sum_eq_single (c.2, c.1)]
  · by_cases h : c = c'
    · simp [h]
    · have h' : ¬(c.2, c.1) = (c'.2, c'.1) := fun h' =>
        h (Prod.ext (congrArg Prod.snd h') (congrArg Prod.fst h'))
      simp [h, h']
  · intro b _ hb
    simp [hb]
  · simp

/-! ### Splitting `W` along `u` -/

/-- `Wᵀ y` of the part `W (I − u uᵀ)` is `|y| (g − u (u·g))` for `g = Wᵀ (y / |y|)`. -/
lemma restLin_col (u y : Fin n → ℝ) (W : Fin n × Fin n → ℝ) (j : Fin n) :
    ∑ i, restLin u W (i, j) * y i
      = Real.sqrt (∑ i, y i ^ 2) *
        ((∑ i, W (i, j) * unitDir y i) - u j * ∑ l, u l * ∑ i, W (i, l) * unitDir y i) := by
  have hsplit := colSum_split u (unitDir y) W j
  have hg : ∑ i, (∑ l, W (i, l) * u l) * unitDir y i = ∑ l, u l * ∑ i, W (i, l) * unitDir y i := by
    simp_rw [Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun i _ => by ring
  rw [hg] at hsplit
  have hy : ∑ i, restLin u W (i, j) * y i
      = Real.sqrt (∑ i, y i ^ 2) * ∑ i, restLin u W (i, j) * unitDir y i := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by rw [mul_left_comm, ← eq_sqrt_mul_unitDir y i]
  rw [hy]
  congr 1
  linarith

/-- `W a` of the part `W (I − u uᵀ)` is `W` applied to the part of `a` orthogonal to `u`. -/
lemma restLin_row (u a : Fin n → ℝ) (W : Fin n × Fin n → ℝ) (i : Fin n) :
    ∑ j, restLin u W (i, j) * a j = ∑ j, W (i, j) * (a j - (∑ l, u l * a l) * u j) := by
  simp only [restLin_apply, sub_mul, mul_sub, Finset.sum_sub_distrib, Finset.mul_sum, Finset.sum_mul]
  congr 1
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun l _ => by ring

/-! ### The maps involved -/

section Maps

variable {Ω' : Type*} [MeasurableSpace Ω']

/-- The part of `a` orthogonal to `u`. -/
def perp (u a : Fin n → ℝ) : Fin n → ℝ := fun j => a j - (∑ l, u l * a l) * u j

/-- The vector fed to the transposed matrix: the orthogonal part of `U'`, with `ξ` rebuilt from its Gaussian `g`. -/
def thirdIn (u : Ω' → Fin n → ℝ) (Y : Ω' × (Fin n → ℝ) → Fin n → ℝ)
    (U : (Ω' × (Fin n → ℝ)) × (Fin n → ℝ) → Fin n → ℝ) (q : (Ω' × (Fin n → ℝ)) × (Fin n → ℝ)) :
    Fin n → ℝ :=
  perp (u q.1.1) (U (q.1, lawVec (u q.1.1) q.1.2 (Y q.1) q.2))

/-- `((past, G), g, out) ↦ ((past, G), ξ), (u·U') G + out)` with `ξ = lawVec u G y g` and `U' = U (…, ξ)`. -/
def recombine (u : Ω' → Fin n → ℝ) (Y : Ω' × (Fin n → ℝ) → Fin n → ℝ)
    (U : (Ω' × (Fin n → ℝ)) × (Fin n → ℝ) → Fin n → ℝ)
    (x : ((Ω' × (Fin n → ℝ)) × (Fin n → ℝ)) × (Fin n → ℝ)) :
    ((Ω' × (Fin n → ℝ)) × (Fin n → ℝ)) × (Fin n → ℝ) :=
  let ξ := lawVec (u x.1.1.1) x.1.1.2 (Y x.1.1) x.1.2
  ((x.1.1, ξ), fun i => (∑ l, u x.1.1.1 l * U (x.1.1, ξ) l) * x.1.1.2 i + x.2 i)

/-- `((past, G), ξ), W U'` from `G = W u` and `W₀ = W (I − u uᵀ)`. -/
def stepOut (u : Ω' → Fin n → ℝ) (Y : Ω' × (Fin n → ℝ) → Fin n → ℝ)
    (U : (Ω' × (Fin n → ℝ)) × (Fin n → ℝ) → Fin n → ℝ) (p : Ω' × (Fin n → ℝ))
    (W₀ : Fin n × Fin n → ℝ) : ((Ω' × (Fin n → ℝ)) × (Fin n → ℝ)) × (Fin n → ℝ) :=
  let ξ := fun j => u p.1 j * ∑ i, p.2 i * Y p i + ∑ i, W₀ (i, j) * Y p i
  ((p, ξ), fun i => (∑ l, u p.1 l * U (p, ξ) l) * p.2 i + ∑ j, W₀ (i, j) * U (p, ξ) j)

lemma measurable_lawVec {α : Type*} [MeasurableSpace α] {u G y ζ : α → Fin n → ℝ} (hu : Measurable u)
    (hG : Measurable G) (hy : Measurable y) (hζ : Measurable ζ) :
    Measurable fun x => lawVec (u x) (G x) (y x) (ζ x) := by
  have hc : ∀ (f : α → Fin n → ℝ), Measurable f → ∀ l, Measurable fun x => f x l := fun f hf l =>
    (measurable_pi_apply l).comp hf
  refine measurable_pi_iff.2 fun j => ?_
  unfold lawVec
  have := hc u hu
  have := hc G hG
  have := hc y hy
  have := hc ζ hζ
  fun_prop

lemma measurable_perp {α : Type*} [MeasurableSpace α] {u a : α → Fin n → ℝ} (hu : Measurable u)
    (ha : Measurable a) : Measurable fun x => perp (u x) (a x) := by
  refine measurable_pi_iff.2 fun j => ?_
  unfold perp
  have := fun l => (measurable_pi_apply l).comp hu
  have := fun l => (measurable_pi_apply l).comp ha
  fun_prop

variable {u : Ω' → Fin n → ℝ} {Y : Ω' × (Fin n → ℝ) → Fin n → ℝ}
  {U : (Ω' × (Fin n → ℝ)) × (Fin n → ℝ) → Fin n → ℝ}

lemma measurable_thirdIn (hu : Measurable u) (hY : Measurable Y) (hU : Measurable U) :
    Measurable (thirdIn u Y U) := by
  have hu' : Measurable fun q : (Ω' × (Fin n → ℝ)) × (Fin n → ℝ) => u q.1.1 :=
    hu.comp (measurable_fst.comp measurable_fst)
  refine measurable_perp hu' (hU.comp (measurable_fst.prodMk ?_))
  exact measurable_lawVec hu' (measurable_snd.comp measurable_fst) (hY.comp measurable_fst) measurable_snd

lemma measurable_recombine (hu : Measurable u) (hY : Measurable Y) (hU : Measurable U) :
    Measurable (recombine u Y U) := by
  have hu' : Measurable fun x : ((Ω' × (Fin n → ℝ)) × (Fin n → ℝ)) × (Fin n → ℝ) => u x.1.1.1 :=
    hu.comp (measurable_fst.comp (measurable_fst.comp measurable_fst))
  have hp : Measurable fun x : ((Ω' × (Fin n → ℝ)) × (Fin n → ℝ)) × (Fin n → ℝ) => x.1.1 :=
    measurable_fst.comp measurable_fst
  have hξ := measurable_lawVec hu' (measurable_snd.comp hp) (hY.comp hp) (measurable_snd.comp measurable_fst)
  have hUx := hU.comp (hp.prodMk hξ)
  refine (hp.prodMk hξ).prodMk (measurable_pi_iff.2 fun i => ?_)
  have := fun l => (measurable_pi_apply l).comp hu'
  have := fun l => (measurable_pi_apply l).comp hUx
  have hw : Measurable fun x : ((Ω' × (Fin n → ℝ)) × (Fin n → ℝ)) × (Fin n → ℝ) => x.2 := measurable_snd
  have := (measurable_pi_apply i).comp (measurable_snd.comp hp)
  have := (measurable_pi_apply i).comp hw
  fun_prop

lemma measurable_stepOut (hu : Measurable u) (hY : Measurable Y) (hU : Measurable U) :
    Measurable fun x : (Ω' × (Fin n → ℝ)) × (Fin n × Fin n → ℝ) => stepOut u Y U x.1 x.2 := by
  have hu' : Measurable fun x : (Ω' × (Fin n → ℝ)) × (Fin n × Fin n → ℝ) => u x.1.1 :=
    hu.comp (measurable_fst.comp measurable_fst)
  have hp : Measurable fun x : (Ω' × (Fin n → ℝ)) × (Fin n × Fin n → ℝ) => x.1 := measurable_fst
  have hW : Measurable fun x : (Ω' × (Fin n → ℝ)) × (Fin n × Fin n → ℝ) => x.2 := measurable_snd
  have hY' := hY.comp hp
  have hG : Measurable fun x : (Ω' × (Fin n → ℝ)) × (Fin n × Fin n → ℝ) => x.1.2 :=
    measurable_snd.comp measurable_fst
  have hξ : Measurable fun x : (Ω' × (Fin n → ℝ)) × (Fin n × Fin n → ℝ) =>
      fun j => u x.1.1 j * ∑ i, x.1.2 i * Y x.1 i + ∑ i, x.2 (i, j) * Y x.1 i := by
    refine measurable_pi_iff.2 fun j => ?_
    have := fun l => (measurable_pi_apply l).comp hu'
    have := fun l => (measurable_pi_apply l).comp hY'
    have := fun l => (measurable_pi_apply l).comp hG
    have := fun c => (measurable_pi_apply c).comp hW
    fun_prop
  have hUx := hU.comp (hp.prodMk hξ)
  refine (hp.prodMk hξ).prodMk (measurable_pi_iff.2 fun i => ?_)
  have := fun l => (measurable_pi_apply l).comp hu'
  have := fun l => (measurable_pi_apply l).comp hUx
  have := (measurable_pi_apply i).comp hG
  have := fun c => (measurable_pi_apply c).comp hW
  fun_prop

/-! ### Stage 1: `W = G uᵀ + W₀` -/

/-- `W u = G`, `Wᵀ y` and `W U'` of a draw, as the data `(((past, G), ξ), W U')`. -/
def useW (u : Ω' → Fin n → ℝ) (Y : Ω' × (Fin n → ℝ) → Fin n → ℝ)
    (U : (Ω' × (Fin n → ℝ)) × (Fin n → ℝ) → Fin n → ℝ) (p : Ω' × (Fin n × Fin n → ℝ)) :
    ((Ω' × (Fin n → ℝ)) × (Fin n → ℝ)) × (Fin n → ℝ) :=
  let G := rowLin (u p.1) p.2
  let ξ := fun j => ∑ i, p.2 (i, j) * Y (p.1, G) i
  (((p.1, G), ξ), fun i => ∑ j, p.2 (i, j) * U ((p.1, G), ξ) j)

/-- `W a` is `(u·a) (W u)` plus the `W a` of the part `W (I − u uᵀ)` of `W`. -/
lemma rowSum_split (u a : Fin n → ℝ) (W : Fin n × Fin n → ℝ) (i : Fin n) :
    ∑ j, W (i, j) * a j
      = (∑ l, u l * a l) * rowLin u W i + ∑ j, restLin u W (i, j) * a j := by
  simp only [restLin_apply, sub_mul, Finset.sum_sub_distrib, Finset.mul_sum, Finset.sum_mul, rowLin,
    LinearMap.coe_mk, AddHom.coe_mk]
  have hc : ∑ x, ∑ l, u l * a l * (W (i, x) * u x) = ∑ x, ∑ l, u x * (W (i, l) * u l) * a x := by
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun l _ => by ring
  rw [hc]
  ring

omit [MeasurableSpace Ω'] in
lemma useW_eq (p : Ω' × (Fin n × Fin n → ℝ)) :
    useW u Y U p = stepOut u Y U (p.1, rowLin (u p.1) p.2) (restLin (u p.1) p.2) := by
  have hξ : (fun j => ∑ i, p.2 (i, j) * Y (p.1, rowLin (u p.1) p.2) i)
      = fun j => u p.1 j * ∑ i, rowLin (u p.1) p.2 i * Y (p.1, rowLin (u p.1) p.2) i
        + ∑ i, restLin (u p.1) p.2 (i, j) * Y (p.1, rowLin (u p.1) p.2) i :=
    funext fun j => colSum_split _ _ _ j
  unfold useW stepOut
  simp only []
  rw [hξ]
  exact Prod.ext rfl (funext fun i => rowSum_split _ _ _ i)

lemma measurable_rowLin (hu : Measurable u) :
    Measurable fun x : Ω' × (Fin n × Fin n → ℝ) => rowLin (u x.1) x.2 := by
  refine measurable_pi_iff.2 fun i => ?_
  show Measurable fun x : Ω' × (Fin n × Fin n → ℝ) => ∑ j, x.2 (i, j) * u x.1 j
  have hp : Measurable fun x : Ω' × (Fin n × Fin n → ℝ) => u x.1 := hu.comp measurable_fst
  have hW : Measurable fun x : Ω' × (Fin n × Fin n → ℝ) => x.2 := measurable_snd
  have := fun l => (measurable_pi_apply l).comp hp
  have := fun c => (measurable_pi_apply c).comp hW
  fun_prop

lemma measurable_restLin (hu : Measurable u) :
    Measurable fun x : Ω' × (Fin n × Fin n → ℝ) => restLin (u x.1) x.2 := by
  refine measurable_pi_iff.2 fun c => ?_
  simp_rw [restLin_apply]
  have hp : Measurable fun x : Ω' × (Fin n × Fin n → ℝ) => u x.1 := hu.comp measurable_fst
  have hW : Measurable fun x : Ω' × (Fin n × Fin n → ℝ) => x.2 := measurable_snd
  have := fun l => (measurable_pi_apply l).comp hp
  have := fun c => (measurable_pi_apply c).comp hW
  fun_prop

/-- Splitting `W = G uᵀ + W₀` with `W₀ = W (I − u uᵀ)` independent of `G` (`map_row_rest`). -/
lemma law_split (μ : Measure Ω') [IsProbabilityMeasure μ] (hu : Measurable u)
    (hu1 : ∀ ω, ∑ j, u ω j ^ 2 = 1) (hY : Measurable Y) (hU : Measurable U) :
    (μ.prod (stdG (Fin n × Fin n))).map (useW u Y U)
      = ((μ.prod (stdG (Fin n))).prod (stdG (Fin n × Fin n))).map fun x =>
        stepOut u Y U x.1 (restLin (u x.1.1) x.2) := by
  have hpair : Measurable fun x : Ω' × (Fin n × Fin n → ℝ) =>
      ((x.1, rowLin (u x.1) x.2), restLin (u x.1) x.2) :=
    (measurable_fst.prodMk (measurable_rowLin hu)).prodMk (measurable_restLin hu)
  have hF : Measurable (useW u Y U) := by
    have h := (measurable_stepOut hu hY hU).comp hpair
    have e : useW u Y U = fun x => stepOut u Y U (x.1, rowLin (u x.1) x.2) (restLin (u x.1) x.2) :=
      funext useW_eq
    rwa [e]
  have hq : Measurable fun q : Ω' × ((Fin n → ℝ) × (Fin n × Fin n → ℝ)) =>
      restLin (u q.1) q.2.2 := (measurable_restLin hu).comp (measurable_fst.prodMk (measurable_snd.comp measurable_snd))
  have hF' : Measurable fun q : Ω' × ((Fin n → ℝ) × (Fin n × Fin n → ℝ)) =>
      stepOut u Y U (q.1, q.2.1) (restLin (u q.1) q.2.2) :=
    (measurable_stepOut hu hY hU).comp ((measurable_fst.prodMk (measurable_fst.comp measurable_snd)).prodMk hq)
  have main : (μ.prod (stdG (Fin n × Fin n))).map (useW u Y U)
      = (μ.prod ((stdG (Fin n)).prod (stdG (Fin n × Fin n)))).map fun q =>
        stepOut u Y U (q.1, q.2.1) (restLin (u q.1) q.2.2) := by
    refine map_prod_congr μ _ _ hF hF' fun ω => ?_
    have hS : Measurable fun x : (Fin n → ℝ) × (Fin n × Fin n → ℝ) => stepOut u Y U (ω, x.1) x.2 :=
      (measurable_stepOut hu hY hU).comp ((measurable_const.prodMk measurable_fst).prodMk measurable_snd)
    have hD : Measurable fun W : Fin n × Fin n → ℝ => (rowLin (u ω) W, restLin (u ω) W) :=
      (LinearMap.continuous_of_finiteDimensional _).measurable.prodMk
        (LinearMap.continuous_of_finiteDimensional _).measurable
    have hr : Measurable (restLin (u ω)) := (LinearMap.continuous_of_finiteDimensional _).measurable
    have e : (fun W : Fin n × Fin n → ℝ => useW u Y U (ω, W))
        = (fun x : (Fin n → ℝ) × (Fin n × Fin n → ℝ) => stepOut u Y U (ω, x.1) x.2) ∘
          fun W => (rowLin (u ω) W, restLin (u ω) W) := funext fun W => useW_eq (ω, W)
    have hp := Measure.map_prod_map (stdG (Fin n)) (stdG (Fin n × Fin n)) measurable_id hr
    rw [Measure.map_id] at hp
    rw [e, ← Measure.map_map hS hD, map_row_rest _ (hu1 ω), hp, Measure.map_map hS (measurable_id.prodMap hr)]
    rfl
  rw [← Measure.prodAssoc_prod, Measure.map_map hF' MeasurableEquiv.prodAssoc.measurable] at main
  exact main

/-! ### Stage 2: the transposed remainder -/

/-- `g = M ū` (`ū` along `y`) and `Mᵀ` applied to `thirdIn`, as the data `((past, G), g), out)` of `gaussLayerT`. -/
def thirdOut (u : Ω' → Fin n → ℝ) (Y : Ω' × (Fin n → ℝ) → Fin n → ℝ)
    (U : (Ω' × (Fin n → ℝ)) × (Fin n → ℝ) → Fin n → ℝ) (p : Ω' × (Fin n → ℝ))
    (M : Fin n × Fin n → ℝ) : ((Ω' × (Fin n → ℝ)) × (Fin n → ℝ)) × (Fin n → ℝ) :=
  let g := fun i => ∑ j, M (i, j) * unitDir (Y p) j
  ((p, g), fun j => ∑ i, M (i, j) * thirdIn u Y U (p, g) i)

omit [MeasurableSpace Ω'] in
/-- The remainder `W₀` of `W` acts as the transposed Gaussian matrix `Wᵀ` on `ū` and the orthogonal part of `U'`. -/
lemma stepOut_eq (p : Ω' × (Fin n → ℝ)) (W : Fin n × Fin n → ℝ) :
    stepOut u Y U p (restLin (u p.1) W) = recombine u Y U (thirdOut u Y U p (trLin W)) := by
  have hξ : (fun j => u p.1 j * ∑ i, p.2 i * Y p i + ∑ i, restLin (u p.1) W (i, j) * Y p i)
      = lawVec (u p.1) p.2 (Y p) (fun i => ∑ j, trLin W (i, j) * unitDir (Y p) j) :=
    funext fun j => by
      rw [restLin_col]
      rfl
  unfold stepOut recombine thirdOut
  simp only []
  rw [hξ]
  refine Prod.ext rfl (funext fun i => ?_)
  simp only [thirdIn]
  rw [restLin_row]
  rfl

lemma measurable_unitDir_Y (hY : Measurable Y) : Measurable fun p : Ω' × (Fin n → ℝ) => unitDir (Y p) :=
  measurable_pi_iff.2 (measurable_unitDir fun i => (measurable_pi_apply i).comp hY)

lemma measurable_thirdOut (hu : Measurable u) (hY : Measurable Y) (hU : Measurable U) :
    Measurable fun x : (Ω' × (Fin n → ℝ)) × (Fin n × Fin n → ℝ) => thirdOut u Y U x.1 x.2 := by
  have hp : Measurable fun x : (Ω' × (Fin n → ℝ)) × (Fin n × Fin n → ℝ) => x.1 := measurable_fst
  have hM : Measurable fun x : (Ω' × (Fin n → ℝ)) × (Fin n × Fin n → ℝ) => x.2 := measurable_snd
  have hū := (measurable_unitDir_Y hY).comp hp
  have hg : Measurable fun x : (Ω' × (Fin n → ℝ)) × (Fin n × Fin n → ℝ) =>
      fun i => ∑ j, x.2 (i, j) * unitDir (Y x.1) j := by
    refine measurable_pi_iff.2 fun i => ?_
    have := fun l => (measurable_pi_apply l).comp hū
    have := fun c => (measurable_pi_apply c).comp hM
    fun_prop
  have h3 := (measurable_thirdIn hu hY hU).comp (hp.prodMk hg)
  refine (hp.prodMk hg).prodMk (measurable_pi_iff.2 fun j => ?_)
  have := fun l => (measurable_pi_apply l).comp h3
  have := fun c => (measurable_pi_apply c).comp hM
  fun_prop

end Maps

/-! ### `gaussLayerT2` -/

/-- Rank-two conditioning: the third use `W U'` of a Gaussian matrix, with `U'` built from the past, `G = W u` and
    `ξ = Wᵀ y`, is `(u·U') G + lawVec e η v ζ`, i.e. `(u·U') G + (η·v) e + ‖v‖ (ζ − (e·ζ) e)` with
    `v = U' − (u·U') u`, `e = y / |y|`, `η` the Gaussian behind `ξ` and `ζ` fresh. -/
theorem gaussLayerT2 {Ω' : Type*} [MeasurableSpace Ω'] (μ : Measure Ω') [IsProbabilityMeasure μ]
    (u : Ω' → Fin n → ℝ) (hu : Measurable u) (hu1 : ∀ ω, ∑ j, u ω j ^ 2 = 1)
    (Y : Ω' × (Fin n → ℝ) → Fin n → ℝ) (hY : Measurable Y)
    (U : (Ω' × (Fin n → ℝ)) × (Fin n → ℝ) → Fin n → ℝ) (hU : Measurable U) :
    (μ.prod (stdG (Fin n × Fin n))).map (fun p =>
        let G := fun i => ∑ j, p.2 (i, j) * u p.1 j
        let ξ := fun j => ∑ i, p.2 (i, j) * Y (p.1, G) i
        (((p.1, G), ξ), fun i => ∑ j, p.2 (i, j) * U ((p.1, G), ξ) j))
      = (((μ.prod (stdG (Fin n))).prod (stdG (Fin n))).prod (stdG (Fin n))).map (fun q =>
        let ω := q.1.1.1
        let G := q.1.1.2
        let ξ := lawVec (u ω) G (Y (ω, G)) q.1.2
        let U' := U ((ω, G), ξ)
        let v := fun j => U' j - (∑ l, u ω l * U' l) * u ω j
        (((ω, G), ξ), fun i => (∑ l, u ω l * U' l) * G i
          + lawVec (unitDir (Y (ω, G))) q.1.2 v q.2 i)) := by
  obtain ⟨ω₀⟩ := nonempty_of_isProbabilityMeasure μ
  have hn : 0 < n := by
    by_contra h
    have h0 : n = 0 := Nat.eq_zero_of_not_pos h
    subst h0
    simpa using hu1 ω₀
  have hū := measurable_unitDir_Y hY
  have hT := gaussLayerT (μ.prod (stdG (Fin n))) (fun p => unitDir (Y p)) hū
    (fun p => sum_sq_unitDir hn _) (thirdIn u Y U) (measurable_thirdIn hu hY hU)
  have hT' : ((μ.prod (stdG (Fin n))).prod (stdG (Fin n × Fin n))).map (fun x => thirdOut u Y U x.1 x.2)
      = (((μ.prod (stdG (Fin n))).prod (stdG (Fin n))).prod (stdG (Fin n))).map fun q =>
        (q.1, lawVec (unitDir (Y q.1.1)) q.1.2 (thirdIn u Y U q.1) q.2) := hT
  have hS := measurable_thirdOut hu hY hU
  have hR := measurable_recombine hu hY hU
  have hq : Measurable fun q : ((Ω' × (Fin n → ℝ)) × (Fin n → ℝ)) × (Fin n → ℝ) =>
      (q.1, lawVec (unitDir (Y q.1.1)) q.1.2 (thirdIn u Y U q.1) q.2) := by
    refine measurable_fst.prodMk (measurable_lawVec ?_ (measurable_snd.comp measurable_fst) ?_ measurable_snd)
    · exact hū.comp (measurable_fst.comp measurable_fst)
    · exact (measurable_thirdIn hu hY hU).comp measurable_fst
  have htr : Measurable (trLin : (Fin n × Fin n → ℝ) →ₗ[ℝ] _) :=
    (LinearMap.continuous_of_finiteDimensional _).measurable
  have hp := Measure.map_prod_map (μ.prod (stdG (Fin n))) (stdG (Fin n × Fin n)) measurable_id htr
  rw [Measure.map_id, map_trLin] at hp
  have hRS : Measurable fun x : (Ω' × (Fin n → ℝ)) × (Fin n × Fin n → ℝ) =>
      recombine u Y U (thirdOut u Y U x.1 x.2) := hR.comp hS
  have h1 : ((μ.prod (stdG (Fin n))).prod (stdG (Fin n × Fin n))).map (fun x =>
      stepOut u Y U x.1 (restLin (u x.1.1) x.2))
      = (((μ.prod (stdG (Fin n))).prod (stdG (Fin n × Fin n))).map (Prod.map id trLin)).map
        (fun x => recombine u Y U (thirdOut u Y U x.1 x.2)) := by
    rw [Measure.map_map hRS (measurable_id.prodMap htr)]
    congr 1
    funext x
    exact stepOut_eq x.1 x.2
  have h2 : ((μ.prod (stdG (Fin n))).prod (stdG (Fin n × Fin n))).map
      (fun x => recombine u Y U (thirdOut u Y U x.1 x.2))
      = (((μ.prod (stdG (Fin n))).prod (stdG (Fin n × Fin n))).map
        (fun x => thirdOut u Y U x.1 x.2)).map (recombine u Y U) :=
    (Measure.map_map hR hS).symm
  rw [show (fun p : Ω' × (Fin n × Fin n → ℝ) =>
      let G := fun i => ∑ j, p.2 (i, j) * u p.1 j
      let ξ := fun j => ∑ i, p.2 (i, j) * Y (p.1, G) i
      (((p.1, G), ξ), fun i => ∑ j, p.2 (i, j) * U ((p.1, G), ξ) j)) = useW u Y U from rfl,
    law_split μ hu hu1 hY hU, h1, ← hp, h2, hT', Measure.map_map hR hq]
  rfl

end TensorEngine.Soundness
