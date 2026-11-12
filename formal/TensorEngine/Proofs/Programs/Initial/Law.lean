/- The law of the encoding at every width: under iid N(0, 1) matrices, (v_j = μ + A ξ_j, the first M matrices) has
   the law of initial vectors with iid N(μ, A Aᵀ) rows independent of M iid N(0, 1) matrices (`map_encSplit`); for
   A = √S this is `ivLaw` (`ivRow_eq`, `ivLaw_apply`). Measurability of the program with initial vectors
   (`measurable_gvarsV`). -/
import Mathlib.Probability.ProductMeasure
import TensorEngine.Proofs.Limits.PseudoLipschitz
import TensorEngine.Proofs.Programs.Initial.Defs

open MeasureTheory ProbabilityTheory Finset Matrix
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.Programs.IV

open GenX

variable {M d n : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ} (μ : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ)

/-! ### Measurability -/

section Meas

variable {Ω : Type*} [MeasurableSpace Ω]

lemma measurable_append {a b : ℕ} {x : Ω → Fin a → ℝ} {y : Ω → Fin b → ℝ} (hx : Measurable x)
    (hy : Measurable y) : Measurable fun ω => Fin.append (x ω) (y ω) := by
  rw [measurable_pi_iff]
  intro c
  induction c using Fin.addCases with
  | left i =>
    simp only [Fin.append_left]
    exact (measurable_pi_apply i).comp hx
  | right i =>
    simp only [Fin.append_right]
    exact (measurable_pi_apply i).comp hy

lemma momV_eq (V : Fin n → Fin d → ℝ) {a : ℕ} (G : Fin n → Fin a → ℝ) (b : ℕ) :
    momV ψ V G b = if h : b ≤ a then
      (∑ j, ψ b (fun c : Fin b => momV ψ V G c) (Fin.append (V j) fun c => G j (Fin.castLE h c))) / n
    else 0 := by
  rw [momV]

/-- A function pseudo-Lipschitz jointly in (moments, row) is measurable. -/
lemma measurable_of_jointPLV (hψ : JointPLV ψ) (k : ℕ) :
    Measurable fun p : (Fin k → ℝ) × (Fin (d + k) → ℝ) => ψ k p.1 p.2 := by
  obtain ⟨L, p, h⟩ := hψ k
  have happ : Measurable fun q : (Fin k → ℝ) × (Fin (d + k) → ℝ) => Fin.append q.1 q.2 :=
    measurable_append measurable_fst measurable_snd
  convert h.continuous.measurable.comp happ using 1
  funext q
  simp only [Function.comp_apply, Fin.append_left, Fin.append_right]

variable (hψ : ∀ k, Measurable fun p : (Fin k → ℝ) × (Fin (d + k) → ℝ) => ψ k p.1 p.2)
include hψ

lemma measurable_momV {a : ℕ} {V : Ω → Fin n → Fin d → ℝ} {G : Ω → Fin n → Fin a → ℝ} (hV : Measurable V)
    (hG : Measurable G) : ∀ b, Measurable fun ω => momV ψ (V ω) (G ω) b := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
  have e : (fun ω => momV ψ (V ω) (G ω) b) = fun ω => if h : b ≤ a then
      (∑ j, ψ b (fun c : Fin b => momV ψ (V ω) (G ω) c) (Fin.append (V ω j) fun c => G ω j (Fin.castLE h c))) / n
    else 0 := funext fun ω => momV_eq (V ω) (G ω) b
  rw [e]
  by_cases h : b ≤ a
  · simp only [dif_pos h]
    refine (Finset.measurable_sum _ fun j _ => ?_).div_const _
    have hm : Measurable fun ω => fun c : Fin b => momV ψ (V ω) (G ω) c :=
      measurable_pi_iff.2 fun c => ih c c.isLt
    have hr : Measurable fun ω => Fin.append (V ω j) fun c : Fin b => G ω j (Fin.castLE h c) :=
      measurable_append ((measurable_pi_apply j).comp hV)
        (measurable_pi_iff.2 fun c => (measurable_pi_apply _).comp ((measurable_pi_apply j).comp hG))
    exact (hψ b).comp (hm.prodMk hr)
  · simp only [dif_neg h]
    exact measurable_const

variable (hφ : ∀ k, Measurable fun p : (Fin k → ℝ) × (Fin (d + k) → ℝ) => φ k p.1 p.2)
include hφ

lemma measurable_inpV {k : ℕ} {V : Ω → Fin n → Fin d → ℝ} {G : Ω → Fin n → Fin k → ℝ} (hV : Measurable V)
    (hG : Measurable G) : Measurable fun ω => inpV σ φ ψ (V ω) (G ω) := by
  rw [measurable_pi_iff]
  intro j
  have hm : Measurable fun ω => fun b : Fin k => momV ψ (V ω) (G ω) b :=
    measurable_pi_iff.2 fun b => measurable_momV hψ hV hG b
  exact ((hφ k).comp (hm.prodMk (measurable_append ((measurable_pi_apply j).comp hV)
    ((measurable_pi_apply j).comp hG)))).const_mul _

/-- The program with initial vectors is a measurable function of (V, matrices). -/
lemma measurable_gvarsV : ∀ k,
    Measurable fun p : (Fin n → Fin d → ℝ) × (Idx M n → ℝ) => gvarsV mat tr σ φ ψ n p.1 k p.2
  | 0 => measurable_const
  | k + 1 => by
      have ih := measurable_gvarsV k
      have hx := measurable_inpV σ hψ hφ measurable_fst ih
      rw [measurable_pi_iff]
      intro i
      have hlin : Measurable fun p : (Fin n → Fin d → ℝ) × (Idx M n → ℝ) =>
          (if tr k then Ops.linearT (1 / Real.sqrt n) (blk p.2 (mat k))
              (inpV σ φ ψ p.1 (gvarsV mat tr σ φ ψ n p.1 k p.2))
            else Ops.linear (1 / Real.sqrt n) (blk p.2 (mat k))
              (inpV σ φ ψ p.1 (gvarsV mat tr σ φ ψ n p.1 k p.2))) i := by
        by_cases h : tr k = true
        · simp only [h, ite_true, Ops.linearT_apply, blk]
          exact (Finset.measurable_sum (f := fun j (p : (Fin n → Fin d → ℝ) × (Idx M n → ℝ)) =>
            inpV σ φ ψ p.1 (gvarsV mat tr σ φ ψ n p.1 k p.2) j * p.2 (mat k, j, i)) _
            fun j _ => ((measurable_pi_apply j).comp hx).mul
              ((measurable_pi_apply (mat k, j, i)).comp measurable_snd)).mul_const _
        · simp only [h, Bool.false_eq_true, if_false, Ops.linear_apply, blk]
          exact (Finset.measurable_sum (f := fun j (p : (Fin n → Fin d → ℝ) × (Idx M n → ℝ)) =>
            p.2 (mat k, i, j) * inpV σ φ ψ p.1 (gvarsV mat tr σ φ ψ n p.1 k p.2) j) _
            fun j _ => ((measurable_pi_apply (mat k, i, j)).comp measurable_snd).mul
              ((measurable_pi_apply j).comp hx)).mul_const _
      have hfst : Measurable fun p : (Fin n → Fin d → ℝ) × (Idx M n → ℝ) => gvarsV mat tr σ φ ψ n p.1 k p.2 i :=
        (measurable_pi_apply i).comp ih
      exact (Continuous.finSnoc (A := fun _ => ℝ) continuous_fst continuous_snd).measurable.comp
        (hfst.prodMk hlin)

end Meas

/-! ### The law -/

/-- (ξ, first M matrices) as one linear map into ℝ^((n × d) ⊕ Idx M n). -/
def splitLin : (Idx (M + d) n → ℝ) →ₗ[ℝ] ((Fin n × Fin d) ⊕ Idx M n → ℝ) where
  toFun Ws := Sum.elim (fun p => xiOf Ws p.1 p.2) (restr Ws)
  map_add' W W' := by
    funext x
    cases x <;> simp [xiOf, restr, blk, Ops.linear_apply, Finset.sum_add_distrib, add_mul]
  map_smul' c W := by
    funext x
    rcases x with p | q
    · simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Sum.elim_inl, xiOf, Ops.linear_apply, blk, mul_one]
      rw [← Finset.mul_sum]
      ring
    · simp [restr]

lemma natAdd_ne_castAdd (i : Fin d) (w : Fin M) : Fin.natAdd M i ≠ Fin.castAdd d w := by
  intro h
  have := congrArg Fin.val h
  simp only [Fin.val_natAdd, Fin.val_castAdd] at this
  omega

lemma coefOf_splitLin_inl (j : Fin n) (i : Fin d) :
    coefOf (splitLin (M := M) (d := d) (n := n)) (.inl (j, i))
      = fun a => if a.1 = Fin.natAdd M i ∧ a.2.1 = j then 1 / Real.sqrt n else 0 := by
  funext a
  obtain ⟨w, r, l⟩ := a
  simp only [coefOf, splitLin, LinearMap.coe_mk, AddHom.coe_mk, Sum.elim_inl, xiOf, blk, Ops.linear_apply,
    mul_one]
  by_cases h : w = Fin.natAdd M i ∧ r = j
  · obtain ⟨rfl, rfl⟩ := h
    rw [Finset.sum_eq_single l (fun l' _ hl => by simp [Pi.single_apply, hl]) (by simp)]
    simp
  · rw [if_neg h, Finset.sum_eq_zero fun l' _ => ?_, zero_mul]
    rw [Pi.single_apply, if_neg]
    intro he
    simp only [Prod.mk.injEq] at he
    exact h ⟨he.1.symm, he.2.1.symm⟩

lemma coefOf_splitLin_inr (c : Idx M n) :
    coefOf (splitLin (M := M) (d := d) (n := n)) (.inr c)
      = fun a => if a = (Fin.castAdd d c.1, c.2) then 1 else 0 := by
  funext a
  simp only [coefOf, splitLin, LinearMap.coe_mk, AddHom.coe_mk, Sum.elim_inr, restr, Pi.single_apply, eq_comm]

/-- The coefficient vectors of `splitLin` are orthonormal. -/
lemma splitLin_orthonormal (x y : (Fin n × Fin d) ⊕ Idx M n) :
    ∑ a, coefOf (splitLin (M := M) (d := d) (n := n)) x a * coefOf splitLin y a = if x = y then 1 else 0 := by
  rw [← linear_eq_sum]
  rcases x with ⟨j, i⟩ | c <;> rcases y with ⟨j', i'⟩ | c'
  · change xiOf (coefOf splitLin (.inl (j', i'))) j i = _
    rw [coefOf_splitLin_inl]
    simp only [xiOf, Ops.linear_apply, blk, mul_one, Sum.inl.injEq, Prod.mk.injEq]
    by_cases h : j = j' ∧ i = i'
    · obtain ⟨rfl, rfl⟩ := h
      have hn : (n : ℝ) ≠ 0 := by
        have := j.pos
        positivity
      have hs : Real.sqrt n * Real.sqrt n = n := Real.mul_self_sqrt (Nat.cast_nonneg n)
      simp only [and_self, if_true]
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_assoc, div_mul_div_comm, one_mul,
        hs, mul_one_div_cancel hn]
    · rw [if_neg h, Finset.sum_eq_zero fun _ _ => if_neg fun he => h ⟨he.2, (Fin.natAdd_inj M).1 he.1⟩,
        zero_mul]
  · change xiOf (coefOf splitLin (.inr c')) j i = _
    rw [coefOf_splitLin_inr]
    simp only [xiOf, Ops.linear_apply, blk, mul_one, reduceCtorEq, if_false]
    rw [Finset.sum_eq_zero fun l _ => if_neg fun he => natAdd_ne_castAdd i c'.1 (congrArg Prod.fst he), zero_mul]
  · change coefOf splitLin (.inl (j', i')) (Fin.castAdd d c.1, c.2) = _
    rw [coefOf_splitLin_inl]
    simp only [reduceCtorEq, if_false]
    exact if_neg fun he => natAdd_ne_castAdd i' c.1 he.1.symm
  · change coefOf splitLin (.inr c') (Fin.castAdd d c.1, c.2) = _
    rw [coefOf_splitLin_inr]
    simp only [Sum.inr.injEq]
    by_cases h : c = c'
    · subst h
      simp
    · rw [if_neg h, if_neg]
      intro he
      simp only [Prod.mk.injEq] at he
      exact h (Prod.ext (Fin.ext (by simpa using congrArg Fin.val he.1)) he.2)

/-- The split of the coordinates into ((n × d) array, M matrices). -/
def splitE (x : (Fin n × Fin d) ⊕ Idx M n → ℝ) : (Fin n → Fin d → ℝ) × (Idx M n → ℝ) :=
  (fun j i => x (.inl (j, i)), fun c => x (.inr c))

lemma map_splitE :
    (stdG ((Fin n × Fin d) ⊕ Idx M n)).map splitE = (Measure.pi fun _ : Fin n => stdPi d).prod (matsLaw M n) := by
  have h1 := (measurePreserving_sumPiEquivProdPi (fun _ : (Fin n × Fin d) ⊕ Idx M n => gaussianReal 0 1)).map_eq
  have hc : (Measure.pi fun _ : Fin n × Fin d => gaussianReal 0 1).map (MeasurableEquiv.curry (Fin n) (Fin d) ℝ)
      = Measure.pi fun _ : Fin n => stdPi d := by
    have := Measure.infinitePi_map_curry (fun (_ : Fin n) (_ : Fin d) => gaussianReal 0 1)
    simp only [Measure.infinitePi_eq_pi] at this
    exact this
  have e : splitE (M := M) (d := d) (n := n)
      = Prod.map (MeasurableEquiv.curry (Fin n) (Fin d) ℝ) id ∘ MeasurableEquiv.sumPiEquivProdPi _ := rfl
  rw [e, ← Measure.map_map (by fun_prop) (MeasurableEquiv.measurable _), stdG, h1,
    ← Measure.map_prod_map _ _ (MeasurableEquiv.measurable _) measurable_id, hc, Measure.map_id]
  rfl

lemma measurable_mulVec_add : Measurable fun ξ : Fin d → ℝ => μ + A *ᵥ ξ :=
  (continuous_const.add (Continuous.matrix_mulVec continuous_const continuous_id)).measurable

lemma encSplit_eq : (fun Ws : Idx (M + d) n → ℝ => (vOf μ A Ws, restr Ws))
    = Prod.map (fun Ξ : Fin n → Fin d → ℝ => fun j => μ + A *ᵥ Ξ j) id ∘ splitE ∘ splitLin := rfl

lemma measurable_splitE : Measurable (splitE (M := M) (d := d) (n := n)) := by
  unfold splitE
  fun_prop

lemma measurable_encSplit : Measurable fun Ws : Idx (M + d) n → ℝ => (vOf μ A Ws, restr Ws) := by
  rw [encSplit_eq]
  exact ((measurable_pi_iff.2 fun j => (measurable_mulVec_add μ A).comp (measurable_pi_apply j)).prodMap
    measurable_id).comp (measurable_splitE.comp (LinearMap.continuous_of_finiteDimensional _).measurable)

/-- **The law of the encoding.** (v_j = μ + A ξ_j, first M matrices) has iid N(μ, A Aᵀ) rows (as the image of
    N(0, I_d)), independent of M iid N(0, 1) matrices. -/
theorem map_encSplit :
    (matsLaw (M + d) n).map (fun Ws => (vOf μ A Ws, restr Ws))
      = (Measure.pi fun _ : Fin n => (stdPi d).map fun ξ => μ + A *ᵥ ξ).prod (matsLaw M n) := by
  have hL : (matsLaw (M + d) n).map splitLin = stdG ((Fin n × Fin d) ⊕ Idx M n) := by
    rw [← stdG_idx]
    exact map_linear_orthonormal _ splitLin_orthonormal
  have hLm : Measurable (splitLin (M := M) (d := d) (n := n)) :=
    (LinearMap.continuous_of_finiteDimensional _).measurable
  have hf := measurable_mulVec_add μ A
  have hF : Measurable fun Ξ : Fin n → Fin d → ℝ => fun j => μ + A *ᵥ Ξ j :=
    measurable_pi_iff.2 fun j => hf.comp (measurable_pi_apply j)
  rw [encSplit_eq, ← Measure.map_map (hF.prodMap measurable_id) (measurable_splitE.comp hLm),
    ← Measure.map_map measurable_splitE hLm, hL, map_splitE, ← Measure.map_prod_map _ _ hF measurable_id,
    Measure.map_id, Measure.pi_map_pi fun _ => hf.aemeasurable]

/-- N(μ, S) is the image of N(0, I_d) under ξ ↦ μ + √S ξ. -/
lemma ivRow_eq (S : Matrix (Fin d) (Fin d) ℝ) :
    ivRow μ S = (stdPi d).map fun ξ => μ + CFC.sqrt S *ᵥ ξ := by
  rw [ivRow, multivariateGaussian, ← map_pi_eq_stdGaussian, Measure.map_map (by fun_prop) (by fun_prop),
    Measure.map_map (by fun_prop) (by fun_prop)]
  rfl

/-- **Initial vectors from the encoding.** For every measurable event B of (initial vectors, matrices), its
    probability under `ivLaw` is that of its preimage under the encoding with A = √S. -/
theorem ivLaw_apply (S : Matrix (Fin d) (Fin d) ℝ) {B : Set ((Fin n → Fin d → ℝ) × (Idx M n → ℝ))}
    (hB : MeasurableSet B) :
    ivLaw M n μ S B = matsLaw (M + d) n ((fun Ws => (vOf μ (CFC.sqrt S) Ws, restr Ws)) ⁻¹' B) := by
  rw [ivLaw, funext fun _ => ivRow_eq μ S, ← map_encSplit, Measure.map_apply (measurable_encSplit _ _) hB]

end TensorEngine.Programs.IV
