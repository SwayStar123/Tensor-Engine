import TensorEngine.Proofs.Programs.OuterAS.Copy
import TensorEngine.Proofs.Programs.OuterNG.Setup
import TensorEngine.Proofs.Programs.Univ.Apriori.Newcoord
import TensorEngine.Proofs.Programs.Univ.Backprop.Adjoint

open MeasureTheory
open scoped ContDiff

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS Univ

abbrev ScalarFamily (M d : ℕ) (ι : ℕ → Type) :=
  (n : ℕ) → ι n → (Fin d → ℝ) → (Idx M n → ℝ) → ℝ

/-- Differentiate deterministic scalar arguments, leaving the primitive draw fixed. -/
def scalarPartial {d : ℕ} : List (Fin d) → ((Fin d → ℝ) → ℝ) → (Fin d → ℝ) → ℝ
  | [], f => f
  | a :: l, f => scalarPartial l (pdv f a)

/-- Univ.Tame with polynomial bounds in the external parameters, including their mixed partials. -/
structure ParamTame {M d : ℕ} {ι : ℕ → Type} (m : ℕ → ℝ) (F : ScalarFamily M d ι) : Prop where
  smooth : ∀ n i, ContDiff ℝ ∞ (fun z : (Fin d → ℝ) × (Idx M n → ℝ) => F n i z.1 z.2)
  moments : ∀ (l : List (Fin d)) (R q : ℕ), ∃ (C : ℝ) (D : ℕ), ∀ n i c (ν : Idx M n → Measure ℝ),
    (∀ e, InClass m (ν e)) → ∀ es : List (Idx M n), es.length ≤ R →
      MomLe (prodLaw ν) (spd es (fun W => scalarPartial l (fun u => F n i u W) c)) q
        (C * (1 + ‖c‖) ^ D)

/-- A finite smooth composition keeps the same parameter field and primitive matrices. -/
theorem paramTame_comp {M d j : ℕ} {ι : ℕ → Type} {m : ℕ → ℝ} {f : (Fin j → ℝ) → ℝ}
    (hf : PolySmooth f) (F : Fin j → ScalarFamily M d ι) (h : ∀ a, ParamTame m (F a)) :
    ParamTame m (fun n i c W => f (fun a => F a n i c W)) := by
  sorry

/-- The cardinality in the normalized sum cancels before taking the uniform moment bound. -/
theorem paramTame_average {M d : ℕ} {ι β : ℕ → Type} [∀ n, Fintype (β n)] {m : ℕ → ℝ}
    (F : ScalarFamily M d (fun n => ι n × β n)) (h : ParamTame m F) :
    ParamTame m (fun n i c W => (∑ t, F n (i, t) c W) / Fintype.card (β n)) := by
  sorry

/-- The injective entry count in Univ.newcoord_tame works for any tame input row. -/
theorem paramTame_matvec {M d : ℕ} {m : ℕ → ℝ} (w : Fin M) (tr : Bool)
    (F : ScalarFamily M d Fin) (h : ParamTame m F) :
    ParamTame m (fun n i c W => (∑ j, (if tr then W (w, j, i) else W (w, i, j)) *
      F n j c W) / Real.sqrt n) := by
  sorry

/-- An arbitrary tame cotangent absorbs the transpose Jacobian without a width factor. -/
structure RowRegular {M d : ℕ} (m : ℕ → ℝ) (F : ScalarFamily M d Fin) : Prop where
  values : ParamTame m F
  pull : ∀ A : ScalarFamily M d Fin, ParamTame m A →
    ParamTame m (fun n (e : Idx M n) c W => ∑ i, A n i c W * dir e (F n i c) W)

/-- Changing row labels leaves the bounds uniform. -/
private theorem ParamTame.reindex {M d : ℕ} {ι ι' : ℕ → Type} {m : ℕ → ℝ}
    {F : ScalarFamily M d ι} (h : ParamTame m F) (g : ∀ n, ι' n → ι n) :
    ParamTame m (fun n i c W => F n (g n i) c W) := by
  refine ⟨fun n i => h.smooth n (g n i), fun l R q => ?_⟩
  obtain ⟨C, D, hb⟩ := h.moments l R q
  exact ⟨C, D, fun n i c ν hν es hes => hb n (g n i) c ν hν es hes⟩

/-- Pairing two fields permits any polynomially smooth binary operation. -/
private theorem paramTame_pair {M d : ℕ} {ι : ℕ → Type} {m : ℕ → ℝ}
    {F G : ScalarFamily M d ι} (hF : ParamTame m F) (hG : ParamTame m G)
    {f : (Fin 2 → ℝ) → ℝ} (hf : PolySmooth f) :
    ParamTame m (fun n i c W => f (Fin.cases (F n i c W) (fun _ => G n i c W))) := by
  let H : Fin 2 → ScalarFamily M d ι := Fin.cases F (fun _ => G)
  have hH : ∀ j, ParamTame m (H j) := Fin.cases (motive := fun j => ParamTame m (H j)) hF (fun _ => hG)
  have heq : (fun n i c W => f (fun j => H j n i c W)) =
      fun n i c W => f (Fin.cases (F n i c W) (fun _ => G n i c W)) := by
    funext n i c W
    congr 1
    funext j
    exact Fin.cases rfl (fun _ => rfl) j
  rw [← heq]
  exact paramTame_comp hf H hH

/-- Pointwise products preserve the weighted moment bounds. -/
private theorem ParamTame.mul {M d : ℕ} {ι : ℕ → Type} {m : ℕ → ℝ}
    {F G : ScalarFamily M d ι} (hF : ParamTame m F) (hG : ParamTame m G) :
    ParamTame m (fun n i c W => F n i c W * G n i c W) :=
  paramTame_pair hF hG ((polySmooth_coord (0 : Fin 2)).mul (polySmooth_coord 1))

/-- A field independent of the draw only needs bounds on its scalar jets. -/
private theorem paramTame_fixed {M d : ℕ} {ι : ℕ → Type} {m : ℕ → ℝ}
    (g : ∀ n, ι n → (Fin d → ℝ) → ℝ) (hs : ∀ n i, ContDiff ℝ ∞ (g n i))
    (hb : ∀ l, ∃ (C : ℝ) (D : ℕ), ∀ n i c, |scalarPartial l (g n i) c| ≤ C * (1 + ‖c‖) ^ D) :
    ParamTame (M := M) m (fun n i c _ => g n i c) := by
  refine ⟨fun n i => (hs n i).comp contDiff_fst, fun l R q => ?_⟩
  obtain ⟨C, D, hC⟩ := hb l
  refine ⟨C ^ q, D * q, fun n i c ν hν es _ => ?_⟩
  let a : ℝ := scalarPartial l (g n i) c
  let b : ℝ := |a| ^ q
  letI := isProbabilityMeasure_prodLaw hν
  have hc (v : ℝ) (e : Idx M n) : dir e (fun _ => v) = fun _ => 0 := by
    funext W
    simp [dir]
  have hz (es' : List (Idx M n)) : spd es' (fun _ => 0) = fun _ => 0 := by
    induction es' with
    | nil => rfl
    | cons e es' ih => rw [spd, hc, ih]
  change MomLe (prodLaw ν) (spd es (fun _ => a)) q (C ^ q * (1 + ‖c‖) ^ (D * q))
  have hsmooth : ContDiff ℝ ∞ (fun _ : Idx M n → ℝ => a) := contDiff_const
  refine MomLe.of_le (hsmooth.spd es).continuous (integrable_const b) (fun W => ?_) ?_
  · cases es with
    | nil => exact le_rfl
    | cons e es =>
      rw [spd, hc, hz]
      exact pow_le_pow_left₀ (abs_nonneg _) (by simpa only [abs_zero] using abs_nonneg a) q
  · calc
      (∫ _ : Idx M n → ℝ, b ∂prodLaw ν) = b := by simp
      _ ≤ C ^ q * (1 + ‖c‖) ^ (D * q) := by
        rw [pow_mul, ← mul_pow]
        exact pow_le_pow_left₀ (abs_nonneg _) (hC n i c) q

/-- A nonempty scalar jet vanishes on a constant. -/
private theorem scalarPartial_const_cons {d : ℕ} (x : ℝ) (j : Fin d) (l : List (Fin d)) :
    scalarPartial (j :: l) (fun _ => x) = fun _ => 0 := by
  have hp (x : ℝ) (j : Fin d) : pdv (fun _ => x) j = fun _ => 0 := by
    funext c
    simp [pdv]
  have hz (l : List (Fin d)) : scalarPartial l (fun _ => 0) = fun _ => 0 := by
    induction l with
    | nil => rfl
    | cons j l ih => rw [scalarPartial, hp, ih]
  rw [scalarPartial, hp, hz]

/-- Bounded labels can multiply a field without changing its dependence on the draw. -/
private theorem paramTame_const {M d : ℕ} {ι : ℕ → Type} {m : ℕ → ℝ}
    (v : ∀ n, ι n → ℝ) {C : ℝ} (hC : 0 ≤ C) (hv : ∀ n i, |v n i| ≤ C) :
    ParamTame (M := M) (d := d) m (fun n i _ _ => v n i) := by
  apply paramTame_fixed (fun n i _ => v n i) (fun _ _ => contDiff_const)
  intro l
  refine ⟨C, 0, fun n i c => ?_⟩
  cases l with
  | nil => simpa only [scalarPartial, pow_zero, mul_one] using hv n i
  | cons j l => simpa only [scalarPartial_const_cons, abs_zero, pow_zero, mul_one] using hC

/-- A fixed scale is a smooth function of one input field. -/
private theorem ParamTame.scale {M d : ℕ} {ι : ℕ → Type} {m : ℕ → ℝ}
    {F : ScalarFamily M d ι} (h : ParamTame m F) (s : ℝ) :
    ParamTame m (fun n i c W => s * F n i c W) :=
  paramTame_comp ((polySmooth_const s).mul (polySmooth_coord (0 : Fin 1))) (fun _ => F) (fun _ => h)

/-- Backpropagating a MatMul uses its opposite orientation and one direct entry term. -/
theorem regular_matvec {M d : ℕ} {m : ℕ → ℝ} (w : Fin M) (tr : Bool) (s : ℝ)
    (F : ScalarFamily M d Fin) (h : RowRegular m F) :
    RowRegular m (fun n i c W => s * (∑ j, (if tr then W (w, j, i) else W (w, i, j)) *
      F n j c W) / Real.sqrt n) := by
  classical
  let entry (n : ℕ) (i j : Fin n) : Idx M n := if tr then (w, j, i) else (w, i, j)
  let G : ScalarFamily M d Fin := fun n i c W =>
    s / Real.sqrt n * ∑ j, W (entry n i j) * F n j c W
  have hG : G = (fun n i c W => s * (∑ j, (if tr then W (w, j, i) else W (w, i, j)) *
      F n j c W) / Real.sqrt n) := by
    funext n i c W
    cases tr <;> simp only [G, entry, Bool.false_eq_true, ↓reduceIte, div_eq_mul_inv] <;> ring
  rw [← hG]
  refine ⟨?_, fun A hA => ?_⟩
  · have hmat := (paramTame_matvec w tr F h.values).scale s
    rw [hG]
    simpa only [div_eq_mul_inv, mul_assoc] using hmat
  let T : ScalarFamily M d Fin := fun n j c W =>
    (∑ i, W (entry n i j) * A n i c W) / Real.sqrt n
  have hT : ParamTame m T := by
    cases tr
    · exact paramTame_matvec w true A hA
    · exact paramTame_matvec w false A hA
  let D : ScalarFamily M d (Idx M) := fun n e c W =>
    (if w = e.1 then s else 0) * A n (if tr then e.2.2 else e.2.1) c W *
      F n (if tr then e.2.1 else e.2.2) c W
  have hmask : ParamTame (M := M) (d := d) m
      (fun n (e : Idx M n) _ _ => if w = e.1 then s else 0) :=
    paramTame_const _ (abs_nonneg s) (fun n e => by
      by_cases he : w = e.1 <;> simp [he])
  have hD : ParamTame m D := (hmask.mul (hA.reindex fun _ e => if tr then e.2.2 else e.2.1)).mul
    (h.values.reindex fun _ e => if tr then e.2.1 else e.2.2)
  have hP := (h.pull T hT).scale s
  have hsum := paramTame_pair hD hP ((polySmooth_coord (0 : Fin 2)).add (polySmooth_coord 1))
  suffices heq : (fun n (e : Idx M n) c W => ∑ i, A n i c W * dir e (G n i c) W) =
      (fun n e c W => D n e c W + s * ∑ j, T n j c W * dir e (F n j c) W) by
    rw [heq]
    exact hsum
  funext n e c W
  have hF (j : Fin n) : ContDiff ℝ ∞ (F n j c) := (h.values.smooth n j).comp
    (contDiff_const.prodMk contDiff_id)
  have hterm (i j : Fin n) : ContDiff ℝ ∞ (fun V => V (entry n i j) * F n j c V) :=
    (contDiff_apply ℝ ℝ _).mul (hF j)
  have hprod (i j : Fin n) : dir e (fun V => V (entry n i j) * F n j c V) W =
      (if e = entry n i j then Real.sqrt n * F n j c W else 0) +
        W (entry n i j) * dir e (F n j c) W := by
    rw [dir_mul (contDiff_apply ℝ ℝ _) (hF j), dir_coord]
    by_cases he : e = entry n i j <;> simp [he]
  have hdir (i : Fin n) : dir e (G n i c) W =
      s * (∑ j, if e = entry n i j then F n j c W else 0) +
        s / Real.sqrt n * ∑ j, W (entry n i j) * dir e (F n j c) W := by
    change dir e (fun V => s / Real.sqrt n * ∑ j, V (entry n i j) * F n j c V) W = _
    rw [dir_const_mul _ (ContDiff.sum fun j _ => hterm i j), dir_sum _ (fun j _ => hterm i j) e]
    simp only [hprod, Finset.sum_add_distrib, mul_add]
    congr 1
    rw [Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    have hn : Real.sqrt (n : ℝ) ≠ 0 := (Real.sqrt_pos.2 (Nat.cast_pos.2 (Fin.pos i))).ne'
    by_cases he : e = entry n i j
    · simp only [he, ↓reduceIte]
      field_simp [hn] <;> ring
    · simp [he]
  have hforce : (∑ i, A n i c W * (s * ∑ j, if e = entry n i j then F n j c W else 0)) = D n e c W := by
    change _ = (if w = e.1 then s else 0) * _ * _
    rw [sum_use w tr s (fun i => A n i c W) (fun j => F n j c W) e]
    by_cases he : w = e.1 <;> cases tr <;> simp [he, mul_assoc]
  have htrans : (∑ i, A n i c W * (s / Real.sqrt n * ∑ j, W (entry n i j) * dir e (F n j c) W)) =
      s * ∑ j, T n j c W * dir e (F n j c) W := by
    calc
      _ = ∑ i, ∑ j, A n i c W * (s / Real.sqrt n * (W (entry n i j) * dir e (F n j c) W)) := by
        simp only [Finset.mul_sum]
      _ = ∑ j, ∑ i, A n i c W * (s / Real.sqrt n * (W (entry n i j) * dir e (F n j c) W)) :=
        Finset.sum_comm
      _ = _ := by
        simp only [T, div_eq_mul_inv, Finset.sum_mul, Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => by ring
  simp only [hdir, mul_add, Finset.sum_add_distrib, hforce, htrans]

/-- An external coordinate has bounded first jets and vanishing higher jets. -/
private theorem paramTame_coord {M d : ℕ} {ι : ℕ → Type} {m : ℕ → ℝ} (a : Fin d) :
    ParamTame (M := M) (ι := ι) m (fun _ _ c _ => c a) := by
  apply paramTame_fixed (fun _ _ c => c a) (fun _ _ => contDiff_apply ℝ ℝ a)
  have hp (j : Fin d) : pdv (fun c => c a) j = fun _ => (Pi.single j (1 : ℝ)) a := by
    funext c
    rw [pdv, (hasFDerivAt_apply (𝕜 := ℝ) a c).fderiv] <;> rfl
  intro l
  cases l with
  | nil =>
    refine ⟨1, 1, fun _ _ c => ?_⟩
    simpa only [scalarPartial, one_mul, pow_one, Real.norm_eq_abs] using
      (norm_le_pi_norm c a).trans (le_add_of_nonneg_left zero_le_one)
  | cons j l =>
    cases l with
    | nil =>
      refine ⟨1, 0, fun _ _ c => ?_⟩
      simp only [scalarPartial, hp, pow_zero, mul_one]
      by_cases h : a = j
      · subst j
        simp [Pi.single_apply]
      · simp [Pi.single_apply, h, Ne.symm h]
    | cons b l =>
      refine ⟨0, 0, fun _ _ c => ?_⟩
      rw [scalarPartial, hp, scalarPartial_const_cons]
      simp

/-- The number of summands is fixed independently of width. -/
private theorem paramTame_sum {M d : ℕ} {ι : ℕ → Type} {m : ℕ → ℝ} {J : Type} [Fintype J]
    (F : J → ScalarFamily M d ι) (h : ∀ j, ParamTame m (F j)) :
    ParamTame m (fun n i c W => ∑ j, F j n i c W) := by
  let e := Fintype.equivFin J
  have hs : PolySmooth (fun u : Fin (Fintype.card J) → ℝ => ∑ a, u a) :=
    PolySmooth.sum Finset.univ (fun a _ => polySmooth_coord a)
  have heq : (fun n i c W => ∑ j, F j n i c W) = (fun n i c W => ∑ a, F (e.symm a) n i c W) := by
    funext n i c W
    exact (e.symm.sum_comp (fun j => F j n i c W)).symm
  rw [heq]
  exact paramTame_comp hs (fun a => F (e.symm a)) (fun a => h (e.symm a))

/-- Move the fixed row from the anchor to the differentiated slot. -/
private def fixedSlot {n r : ℕ} (t : Option (Fin r)) :
    (Fin n × (Fin r → Fin n)) ≃ (Option (Fin r) → Fin n) :=
  (Equiv.piOptionEquivProd (β := fun _ : Option (Fin r) => Fin n)).symm.trans
    ((Equiv.swap none t).arrowCongr (Equiv.refl (Fin n)))

/-- The covector can be pulled outside the sum over the remaining slots. -/
private theorem sum_fixedSlot {n r : ℕ} (t : Option (Fin r)) (B : (Option (Fin r) → Fin n) → ℝ)
    (D : Fin n → ℝ) (z : ℝ) :
    let E := (Equiv.piOptionEquivProd (β := fun _ : Option (Fin r) => Fin n)).symm
    (∑ i : Fin n, ∑ β : Fin r → Fin n,
      B (E (i, β)) * D (E (i, β) t)) / z =
      ∑ i : Fin n, ((∑ β : Fin r → Fin n, B (fixedSlot t (i, β))) / z) * D i := by
  dsimp only
  let f (p : Option (Fin r) → Fin n) := B p * D (p t)
  let E := (Equiv.piOptionEquivProd (β := fun _ : Option (Fin r) => Fin n)).symm
  have ht (i : Fin n) (β : Fin r → Fin n) : fixedSlot t (i, β) t = i := by
    change Option.casesOn ((Equiv.swap none t).symm t) i β = i
    have hswap : (Equiv.swap none t).symm t = none := by
      apply (Equiv.swap none t).injective
      rw [Equiv.apply_symm_apply, Equiv.swap_apply_left]
    rw [hswap]
  calc
    _ = (∑ p : Fin n × (Fin r → Fin n), f (E p)) / z :=
      congrArg (· / z) (Fintype.sum_prod_type (fun p => f (E p))).symm
    _ = (∑ p : Fin n × (Fin r → Fin n), f (fixedSlot t p)) / z :=
      congrArg (· / z) ((E.sum_comp f).trans ((fixedSlot t).sum_comp f).symm)
    _ = _ := by
      rw [Fintype.sum_prod_type]
      simp only [f, ht, div_eq_mul_inv, Finset.sum_mul]
      exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun β _ => by ring

/-- Fixing any differentiated slot leaves exactly r free indices [TP4b:eqn:outernonlin]. -/
theorem regular_outer {M d k : ℕ} {m : ℕ → ℝ} (P : ScalarKernels d)
    (hs : PolySmooth (flatKernel P k)) (F : Fin (k + k) → ScalarFamily M d Fin)
    (h : ∀ j, RowRegular m (F j)) :
    RowRegular m (fun n i c W => (∑ β : Fin (P.order k) → Fin n,
      P.kernel c k (fun j => F j n i c W) (fun t j => F j n (β t) c W)) / (n : ℝ) ^ P.order k) := by
  classical
  let r := P.order k
  let J := Option (Fin r) × Fin (k + k)
  let e := Fintype.equivFin (KernelIndex d k r)
  let E (n : ℕ) := (Equiv.piOptionEquivProd (β := fun _ : Option (Fin r) => Fin n)).symm
  let input : KernelIndex d k r → ScalarFamily M d (fun n => Option (Fin r) → Fin n) := fun a => match a with
    | .inl a => fun _ _ c _ => c a
    | .inr a => fun n p c W => F a.2 n (p a.1) c W
  have hinput (a : KernelIndex d k r) : ParamTame m (input a) := by
    cases a with
    | inl a => exact paramTame_coord a
    | inr a => exact (h a.2).values.reindex (fun _ p => p a.1)
  let X : Fin (Fintype.card (KernelIndex d k r)) → ScalarFamily M d (fun n => Option (Fin r) → Fin n) :=
    fun a => input (e.symm a)
  let Y : ScalarFamily M d (fun n => Fin n × (Fin r → Fin n)) :=
    fun n p c W => flatKernel P k (fun a => X a n (E n p) c W)
  have hY : ParamTame m Y := (paramTame_comp hs X (fun a => hinput (e.symm a))).reindex fun n p => E n p
  have hY_eq (n : ℕ) (i : Fin n) (β : Fin r → Fin n) (c : Fin d → ℝ) (W : Idx M n → ℝ) :
      Y n (i, β) c W = P.kernel c k (fun j => F j n i c W) (fun t j => F j n (β t) c W) := by
    simp [Y, flatKernel, X, e, input, E, Equiv.piOptionEquivProd]
  have hcard (n : ℕ) : (Fintype.card (Fin r → Fin n) : ℝ) = (n : ℝ) ^ r := by
    simp only [Fintype.card_fun, Fintype.card_fin, Nat.cast_pow]
  let G : ScalarFamily M d Fin := fun n i c W => (∑ β, Y n (i, β) c W) / (n : ℝ) ^ r
  have hG : G = (fun n i c W => (∑ β : Fin (P.order k) → Fin n,
      P.kernel c k (fun j => F j n i c W) (fun t j => F j n (β t) c W)) / (n : ℝ) ^ P.order k) := by
    funext n i c W
    simp only [G, hY_eq]
  rw [← hG]
  refine ⟨?_, fun A hA => ?_⟩
  · have hy := paramTame_average Y hY
    simpa only [G, hcard] using hy
  let B (a : J) : ScalarFamily M d (fun n => Option (Fin r) → Fin n) := fun n p c W =>
    A n (p none) c W * pdv (flatKernel P k) (e (.inr a)) (fun b => X b n p c W)
  have hB (a : J) : ParamTame m (B a) :=
    (hA.reindex fun _ p => p none).mul (paramTame_comp (hs.pdv (e (.inr a))) X (fun b => hinput (e.symm b)))
  let Q (a : J) : ScalarFamily M d Fin := fun n i c W =>
    (∑ β, B a n (fixedSlot a.1 (i, β)) c W) / (n : ℝ) ^ r
  have hQ (a : J) : ParamTame m (Q a) := by
    have h := paramTame_average (β := fun n => Fin r → Fin n)
      (fun n p c W => B a n (fixedSlot a.1 p) c W) ((hB a).reindex fun _ p => fixedSlot a.1 p)
    simpa only [Q, hcard] using h
  let L (a : J) : ScalarFamily M d (Idx M) := fun n u c W =>
    ∑ i, Q a n i c W * dir u (F a.2 n i c) W
  have hL := paramTame_sum L (fun a => (h a.2).pull (Q a) (hQ a))
  suffices heq : (fun n (u : Idx M n) c W => ∑ i, A n i c W * dir u (G n i c) W) =
      (fun n u c W => ∑ a, L a n u c W) by
    rw [heq]
    exact hL
  funext n u c W
  let z : ℝ := (n : ℝ) ^ r
  let weight (a : J) (p : Option (Fin r) → Fin n) :=
    pdv (flatKernel P k) (e (.inr a)) (fun b => X b n p c W)
  let D (a : J) (i : Fin n) := dir u (F a.2 n i c) W
  have hX (p : Option (Fin r) → Fin n) (a : Fin (Fintype.card (KernelIndex d k r))) :
      ContDiff ℝ ∞ (X a n p c) := ((hinput (e.symm a)).smooth n p).comp
        (contDiff_const.prodMk contDiff_id)
  have hYd (i : Fin n) (β : Fin r → Fin n) : dir u (Y n (i, β) c) W =
      ∑ a : J, weight a (E n (i, β)) * D a (E n (i, β) a.1) := by
    let p := E n (i, β)
    calc
      _ = ∑ a, pdv (flatKernel P k) a (fun b => X b n p c W) * dir u (X a n p c) W :=
        congrFun (dir_comp hs.1 (hX p) u) W
      _ = ∑ a : KernelIndex d k r,
          pdv (flatKernel P k) (e a) (fun b => X b n p c W) * dir u (input a n p c) W := by
        refine Fintype.sum_equiv e.symm _ _ fun a => ?_
        simp only [Equiv.apply_symm_apply, X]
      _ = _ := by
        rw [Fintype.sum_sum_type]
        simp only [input, dir, fderiv_const_apply, ContinuousLinearMap.zero_apply, mul_zero, Finset.sum_const_zero,
          zero_add, weight, D, p]
  have hGd (i : Fin n) : dir u (G n i c) W =
      (∑ β, ∑ a : J, weight a (E n (i, β)) * D a (E n (i, β) a.1)) / z := by
    have hy (β : Fin r → Fin n) : ContDiff ℝ ∞ (Y n (i, β) c) :=
      (hY.smooth n (i, β)).comp (contDiff_const.prodMk contDiff_id)
    have hg : G n i c = fun V => z⁻¹ * ∑ β, Y n (i, β) c V := by
      funext V
      exact div_eq_inv_mul _ _
    rw [hg, dir_const_mul _ (ContDiff.sum fun β _ => hy β), dir_sum _ (fun β _ => hy β) u]
    simp only [hYd, div_eq_inv_mul]
  let term (i : Fin n) (β : Fin r → Fin n) (a : J) := B a n (E n (i, β)) c W * D a (E n (i, β) a.1)
  have hanchor (i : Fin n) (β : Fin r → Fin n) : E n (i, β) none = i := rfl
  change (∑ i, A n i c W * dir u (G n i c) W) = ∑ a : J, ∑ i, Q a n i c W * D a i
  calc
    _ = (∑ i, ∑ β, ∑ a : J, term i β a) / z := by
      simp only [hGd, term, B, weight, hanchor, div_eq_mul_inv, Finset.mul_sum, Finset.sum_mul]
      exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun β _ =>
        Finset.sum_congr rfl fun a _ => by ring
    _ = (∑ a : J, ∑ i, ∑ β, term i β a) / z := by
      congr 1
      calc
        _ = ∑ i, ∑ a : J, ∑ β, term i β a := Finset.sum_congr rfl fun i _ => Finset.sum_comm
        _ = _ := Finset.sum_comm
    _ = _ := by
      rw [Finset.sum_div]
      exact Finset.sum_congr rfl fun a _ => sum_fixedSlot a.1 (fun p => B a n p c W) (D a) z

/-- The encoded rows have uniform jets for each fixed smooth prefix [TP4b:5460-5475]. -/
theorem regular_prefix {M d : ℕ} (P : ScalarProgram M d) (K : ℕ) (hs : SmoothPrefix P K)
    (m : ℕ → ℝ) (j : Fin (K + K)) :
    RowRegular m (fun n i c W => P.rows K c n W i j) := by
  induction K with
  | zero => exact Fin.elim0 j
  | succ K ih =>
    let R (a : Fin (K + K)) : ScalarFamily M d Fin := fun n i c W => P.rows K c n W i a
    have hR (a : Fin (K + K)) : RowRegular m (R a) :=
      ih (fun k hk => hs k (Nat.lt_succ_of_lt hk)) a
    let G (n : ℕ) (c : Fin d → ℝ) (W : Idx M n → ℝ) :=
      Outer.exG P.mat P.tr P.scale P.order (P.kernel c) n K W
    let H : ScalarFamily M d Fin := fun n i c W => Outer.reg P.order (P.kernel c) (G n c W) K i
    have hH : RowRegular m H := by
      have heq : H = (fun n i c W => (∑ β : Fin (P.order K) → Fin n,
          P.kernel c K (fun a => R a n i c W) (fun t a => R a n (β t) c W)) / (n : ℝ) ^ P.order K) := by
        funext n i c W
        exact Outer.reg_of_le P.order (P.kernel c) (G n c W) le_rfl i
      rw [heq]
      exact regular_outer P.toScalarKernels (hs K (Nat.lt_succ_self K)) R hR
    let Z : ScalarFamily M d Fin := fun n i c W =>
      P.scale K * (∑ j, (if P.tr K then W (P.mat K, j, i) else W (P.mat K, i, j)) * H n j c W) / Real.sqrt n
    have hZ : RowRegular m Z := regular_matvec (P.mat K) (P.tr K) (P.scale K) H hH
    have hop (n : ℕ) (i : Fin n) (c : Fin d → ℝ) (W : Idx M n → ℝ) :
        ProgramsAS.opB (P.tr K) (blk W (P.mat K)) (fun j => P.scale K * H n j c W) i = Z n i c W := by
      cases ht : P.tr K <;>
        simp only [ProgramsAS.opB, ht, Bool.false_eq_true, ↓reduceIte, Ops.linear_apply, Ops.linearT_apply, blk,
          Z, div_eq_mul_inv, one_mul, Finset.mul_sum, Finset.sum_mul] <;>
        exact Finset.sum_congr rfl fun j _ => by ring
    have hG (n : ℕ) (c : Fin d → ℝ) (W : Idx M n → ℝ) :
        Outer.exG P.mat P.tr P.scale P.order (P.kernel c) n (K + 1) W =
          fun i => Fin.snoc (α := fun _ => ℝ) (G n c W i) (Z n i c W) := by
      change (fun i => Fin.snoc (α := fun _ => ℝ) (G n c W i)
        (ProgramsAS.opB (P.tr K) (blk W (P.mat K))
          (GenX.xin (Outer.xO P.order (P.kernel c) P.scale) (G n c W) K) i)) = _
      rw [Outer.xin_xO P.scale (G n c W) le_rfl]
      exact funext fun i => congrArg (Fin.snoc (α := fun _ => ℝ) (G n c W i)) (hop n i c W)
    have hreg (n : ℕ) (c : Fin d → ℝ) (W : Idx M n → ℝ) (b : ℕ) (hb : b ≤ K) :
        Outer.reg P.order (P.kernel c) (Outer.exG P.mat P.tr P.scale P.order (P.kernel c) n (K + 1) W) b =
          Outer.reg P.order (P.kernel c) (G n c W) b := by
      rw [hG]
      exact Outer.reg_snoc (G n c W) (fun i => Z n i c W) b hb
    have hrow (n : ℕ) (i : Fin n) (c : Fin d → ℝ) (W : Idx M n → ℝ) :
        P.rows (K + 1) c n W i = Fin.append
          (Fin.snoc (α := fun _ => ℝ) (fun b : Fin K => R (Fin.castAdd K b) n i c W) (Z n i c W))
          (Fin.snoc (α := fun _ => ℝ) (fun b : Fin K => R (Fin.natAdd K b) n i c W) (H n i c W)) := by
      funext b
      refine Fin.addCases (fun a => ?_) (fun a => ?_) b
      · simp only [R, ScalarProgram.rows, Outer.exRows, Outer.row, Fin.append_left, Fin.castLE_rfl, id_eq, hG, G]
      · simp only [R, ScalarProgram.rows, Outer.exRows, Outer.row, Fin.append_right]
        rcases Fin.eq_castSucc_or_eq_last a with ⟨a, rfl⟩ | rfl
        · rw [Fin.snoc_castSucc]
          exact congrFun (hreg n c W a a.isLt.le) i
        · rw [Fin.snoc_last]
          exact congrFun (hreg n c W K le_rfl) i
    simp only [hrow]
    refine Fin.addCases (fun a => ?_) (fun a => ?_) j
    · rcases Fin.eq_castSucc_or_eq_last a with ⟨a, rfl⟩ | rfl
      · simpa only [Fin.append_left, Fin.snoc_castSucc] using hR (Fin.castAdd K a)
      · simpa only [Fin.append_left, Fin.snoc_last] using hZ
    · rcases Fin.eq_castSucc_or_eq_last a with ⟨a, rfl⟩ | rfl
      · simpa only [Fin.append_right, Fin.snoc_castSucc] using hR (Fin.natAdd K a)
      · simpa only [Fin.append_right, Fin.snoc_last] using hH

/-- Holding the external scalars fixed, every nonempty scaled entry derivative gains 1/n [TP4b:5484-5495]. -/
theorem readout_partials {M d K : ℕ} (P : ScalarProgram M d) (hs : SmoothPrefix P K)
    {f : (Fin (K + K) → ℝ) → ℝ} (hf : PolySmooth f) (m : ℕ → ℝ) :
    ParamTame m (fun n (_ : Unit) c W => P.avg f c n W) ∧
    ParamTame m (fun n (e : Idx M n) c W => (n : ℝ) * dir e (P.avg f c n) W) := by
  sorry

/-- Broadcast and average one normalized matrix entry supplied as the initial scalar. -/
def copiedEntry {n : ℕ} (e : Idx 1 n) (B : Idx 1 n → ℝ) : ℝ :=
  (copyProgram 1 0 (0 : Fin 1)).avg (K := 1) copyTest
    (fun _ => (Real.sqrt n)⁻¹ * B e) ((fun _ => Fin.elim0), B)

-- [TP4b:5486,5490] "and any scalar $c$ of the program," and "\EV \left|\partial^\PP c \right|^p = O(n^{-p})".
-- The sign input is ±1/√n, hence tends to zero on every sign path with all moments bounded.
/-- Differentiating through the supplied input gives first absolute derivative moment one. -/
theorem copied_entry_partial {n : ℕ} (hn : 0 < n) (e : Idx 1 n) :
    dir e (copiedEntry e) = (fun _ => 1) ∧
      (∫ B, |dir e (copiedEntry e) B| ∂prodLaw ((rademacherEntries 1).law n)) = 1 := by
  have hcopy : copiedEntry e = (fun B => (Real.sqrt n)⁻¹ * B e) := by
    funext B
    exact (copy_values 1 0 (0 : Fin 1) _).1 n hn _
  have hdir : dir e (copiedEntry e) = fun _ => 1 := by
    rw [hcopy, dir_const_mul _ (contDiff_apply ℝ ℝ e), dir_coord]
    simp [(Real.sqrt_pos.2 (Nat.cast_pos.2 hn)).ne']
  refine ⟨hdir, ?_⟩
  rw [hdir]
  change (∫ _ : Idx 1 n → ℝ, |(1 : ℝ)| ∂iidLaw rademacher 1 n) = 1
  simp

end TensorEngine.Programs.OuterNG
