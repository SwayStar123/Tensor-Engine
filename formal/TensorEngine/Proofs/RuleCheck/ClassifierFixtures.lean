/- Regression fixtures for the statement classifier in `tools/lean_decl_deps.lean`. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.MeasureTheory.Measure.Typeclasses.Probability
import TensorEngine.Rules.Claims.AddForward
import TensorEngine.Rules.Gains
import TensorEngine.Proofs.TrainedDeep.ModelBasic

namespace TensorEngine.Rules

theorem classifier_ruleM_data_only (_ : RuleM Nat) : True := trivial

theorem classifier_claim_data_only (_ : Claim) : True := trivial

theorem classifier_claim_constant_only : Claims.ADD_FORWARD = Claims.ADD_FORWARD := rfl

def EffectiveCountRuns : Prop := ∀ size how dilutedBy, ∃ result, (effectiveCount size how dilutedBy).run {} = result

theorem classifier_effectiveCount_via_predicate (h : EffectiveCountRuns) : EffectiveCountRuns := h

theorem classifier_pure_model_function : prune [] = [] := rfl

theorem classifier_exponent_literal_only : PreNorm.width (-1) = PreNorm.width (-1) := rfl

theorem classifier_exponent_algebra_only (e : Exp) : e.max e = e.max e := rfl

theorem classifier_value_type_only (_ : ChangeVal) : True := trivial

theorem classifier_literal_table : PreNorm.vals.length = 10 := rfl

theorem classifier_applies_literal_table : PreNorm.vals.length = 10 := classifier_literal_table

structure ClassifierBundle : Prop where
  holds : PreNorm.vals.length = 10

theorem classifier_reads_bundle (b : ClassifierBundle) : PreNorm.vals.length = 10 := b.holds

/-! Via-use credit through a definition: each `_holds` applies a shared step and a definition (a hypothesis bundle)
    whose value applies an own-area lemma; only `classifier_lemma_used` has a user. The two definitions' proofs have
    different types: Lean shares auxiliary proofs of equal type. -/

theorem classifier_lemma_used : PreNorm.vals.length = 10 := rfl

theorem classifier_lemma_unused : PreNorm.vals.length = 10 := rfl

def classifier_build_used : { n : Nat // n = PreNorm.vals.length } := ⟨10, classifier_lemma_used.symm⟩

def classifier_build_unused : { n : Nat // PreNorm.vals.length = n } := ⟨10, classifier_lemma_unused⟩

theorem classifier_step {p : Nat → Prop} (b : Subtype p) : p b.1 := b.2

theorem classifier_holds_used : classifier_build_used.1 = PreNorm.vals.length :=
  classifier_step classifier_build_used

theorem classifier_holds_unused : PreNorm.vals.length = classifier_build_unused.1 :=
  classifier_step classifier_build_unused

theorem classifier_uses_step : (⟨PreNorm.vals.length, rfl⟩ : { n : Nat // n = PreNorm.vals.length }).1 =
    PreNorm.vals.length := classifier_step (p := (· = PreNorm.vals.length)) ⟨_, rfl⟩

theorem classifier_uses_lemma : PreNorm.vals.length = 10 ∧ True := ⟨classifier_lemma_used, trivial⟩

/-! Statement shapes (`hypothesis` / `conclusion` lines): what a statement assumes of its inputs, and what it
    concludes. -/

theorem shape_total (N ξ : ℝ) : N ^ ξ = N ^ ξ := rfl

theorem shape_base_bound (N ξ : ℝ) (_ : 0 < N) : N ^ ξ = N ^ ξ := rfl

theorem shape_exponent_bound (N ξ : ℝ) (_ : 0 < N) (_ : ξ ≤ 0) : N ^ ξ = N ^ ξ := rfl

theorem shape_named (N ξ : ℝ) : ∀ (hp_a : 0 ≤ N), N = N ∧ ∀ (hd_b : 1 ≤ ξ), ξ = ξ → ξ = ξ :=
  fun _ => ⟨rfl, fun _ _ => rfl⟩

theorem shape_base_upper_bound (N ξ : ℝ) (_ : N ≤ 1) : N ^ ξ = N ^ ξ := rfl

theorem shape_base_elsewhere (N ξ : ℝ) (_ : 0 < N) : N ^ ξ * N = N ^ ξ * N := rfl

def ShapeGuarded : Prop := (∀ x : ℝ, x = x) ∧ ∀ N ξ : ℝ, 1 ≤ N → 0 ≤ ξ → N ^ ξ = N ^ ξ

theorem shape_guarded_holds : ShapeGuarded := ⟨fun _ => rfl, fun _ _ _ _ => rfl⟩

theorem shape_index (n : ℕ) (i : Fin n) : i = i := rfl                         -- a statement per index

structure ShapeBundle where
  size : ℕ
  positive : 0 < size

def shapeWitness : ShapeBundle := ⟨1, Nat.one_pos⟩

theorem shape_bundle (b : ShapeBundle) : b.size = b.size := rfl

structure ShapeNested where
  inner : ShapeBundle

theorem shape_nested (b : ShapeNested) : b.inner.size = b.inner.size := rfl

theorem shape_bundle_proved : shapeWitness.size = shapeWitness.size := rfl

theorem shape_subtype (x : { n : Nat // 0 < n }) : x.1 = x.1 := rfl

theorem shape_nnreal (x : NNReal) : x = x := rfl

theorem shape_interval (N : Set.Ioi (0 : ℝ)) : N = N := rfl

theorem shape_invertible (x : ℝ) [Invertible x] : x * ⅟x = 1 := mul_invOf_self x

theorem shape_fintype (ι : Type) [Fintype ι] (f : ι → ℝ) : ∑ i, f i = ∑ i, f i := rfl

theorem shape_base_in_domain (N ξ : ℝ) (_ : 0 < N) (x : Fin (Nat.floor N) → ℝ) : N ^ ξ = N ^ ξ ∧ x = x :=
  ⟨rfl, rfl⟩

theorem shape_restricted_equation (f : ℝ → ℝ) : (Set.Ioi (0 : ℝ)).restrict f = (Set.Ioi 0).restrict f := rfl

theorem shape_propositional_equation : (∀ N : ℝ, 1 ≤ N → N = N) = True := eq_true fun _ _ => rfl

theorem shape_inequality (N ξ : ℝ) : N ^ ξ ≤ N ^ ξ := le_refl _

theorem shape_equivalence (x y : ℝ) : x = y ↔ y = x := eq_comm

theorem shape_list_real (l : List ℝ) : l = l := rfl

theorem shape_matrix (m : Matrix (Fin 2) (Fin 2) ℝ) : m = m := rfl

theorem shape_units (u : ℝˣ) : u = u := rfl                                   -- u ≠ 0

theorem shape_invertible_explicit (x : ℝ) (_ : Invertible x) : x = x := rfl

theorem shape_invertible_sum (x y : ℝ) [Invertible (x + y)] : (x + y) * ⅟(x + y) = 1 := mul_invOf_self _

theorem shape_nnreal_list (l : List NNReal) : l = l := rfl

theorem shape_nnreal_matrix (m : Matrix (Fin 2) (Fin 2) NNReal) : m = m := rfl

theorem shape_hidden_equivalence : (∀ N : ℝ, 1 ≤ N → N = N) ↔ True := ⟨fun _ => trivial, fun _ _ _ => rfl⟩

theorem shape_base_not_first (p x : ℝ) (_ : 0 < x) : x ^ p = x ^ p := rfl     -- x is not the scale

theorem shape_index_function (n : ℕ) (f : Fin n → ℝ) : f = f := rfl

theorem shape_hidden_inequality (ξ : ℝ) : (∀ N : ℝ, N ^ ξ ≤ N ^ ξ + 1) ↔ True :=
  ⟨fun _ => trivial, fun _ _ => by linarith⟩

theorem shape_hidden_existence : (∃ c : ℝ, ∀ N : ℝ, 1 ≤ N → c = c) ↔ True :=
  ⟨fun _ => trivial, fun _ => ⟨0, fun _ _ => rfl⟩⟩

theorem shape_hidden_units : (∀ u : ℝˣ, (u : ℝ) = u) ↔ True := ⟨fun _ => trivial, fun _ _ => rfl⟩

theorem shape_predicate_equation (ξ : ℝ) : (fun N : ℝ => N ^ ξ ≤ N ^ ξ + 1) = fun _ => True :=
  funext fun _ => propext ⟨fun _ => trivial, fun _ => by linarith⟩

theorem shape_set_equation (ξ : ℝ) : {N : ℝ | N ^ ξ ≤ N ^ ξ + 1} = Set.univ :=
  Set.eq_univ_of_forall fun N => (by linarith : N ^ ξ ≤ N ^ ξ + 1)

class ShapeInv (x : ℝ) where
  inv : { y : ℝ // y * x = 1 }

theorem shape_subtype_class (x : ℝ) [h : ShapeInv x] : h.inv.1 = h.inv.1 := rfl

class ShapeHasProof (x : ℝ) : Type where
  positive : 0 < x

class ShapeParent (x : ℝ) extends ShapeHasProof x

theorem shape_parent_class (x : ℝ) [ShapeParent x] : x = x := rfl

theorem shape_type_variable_binder (ι : Type) (i : ι) : i = i := rfl           -- a statement per element

theorem shape_unused_index (n : ℕ) (i : Fin n) : (n : ℝ) / n = 1 :=          -- only assumes 0 < n
  div_self (Nat.cast_ne_zero.mpr i.pos.ne')

theorem shape_unused_element (ι : Type) (_ : ι) : (1 : ℝ) = 1 := rfl          -- only assumes ι nonempty

theorem shape_base_in_conjunct (p : ℝ) : p = p ∧ ∀ x : ℝ, 0 < x → x ^ p = x ^ p := ⟨rfl, fun _ _ => rfl⟩

class ShapeNullary where
  size : ℕ
  positive : 0 < size

theorem shape_nullary_class [ShapeNullary] : (1 : ℝ) = 1 := rfl            -- a class with a proof, no argument

class ShapeBig (ι : Type) where
  size : ℕ
  large : 100 < size

theorem shape_class_on_type (ι : Type) [ShapeBig ι] : ι = ι := rfl         -- a project class on a type

theorem shape_index_conjunct (n : ℕ) (i : Fin n) : (n : ℝ) / n = 1 ∧ i = i :=
  ⟨div_self (Nat.cast_ne_zero.mpr i.pos.ne'), rfl⟩                        -- one conjunct never uses i

theorem shape_hidden_index (n : ℕ) : (∀ _ : Fin n, (n : ℝ) / n = 1) ↔ True :=
  ⟨fun _ => trivial, fun _ i => div_self (Nat.cast_ne_zero.mpr i.pos.ne')⟩

theorem shape_units_function_equation : (fun u : ℝˣ => (u : ℝ) * u⁻¹) = fun _ => 1 :=
  funext fun u => by simp

def ShapePredicate := ℝ → Prop

theorem shape_alias_equation :
    ((fun N => 1 ≤ N → N = N) : ShapePredicate) = fun _ => True :=
  funext fun _ => propext ⟨fun _ => trivial, fun _ _ => rfl⟩

theorem shape_existence : ∃ x : ℝ, x = x := ⟨0, rfl⟩

theorem shape_unused_succ_index (n : ℕ) (_ : Fin (n + 1)) : (1 : ℝ) = 1 := rfl     -- `Nonempty`: restricts nothing

theorem shape_unused_local_instance (ι : Type) [Inhabited ι] (_ : ι) : (1 : ℝ) = 1 := rfl   -- inhabited by a binder

theorem shape_measure {Ω : Type} [MeasurableSpace Ω] (_ : MeasureTheory.Measure Ω) : (1 : ℝ) = 1 := rfl

theorem shape_measure_nnreal [MeasurableSpace NNReal] (_ : MeasureTheory.Measure NNReal) : (1 : ℝ) = 1 := rfl

theorem shape_measure_nnreal_function {Ω : Type} [MeasurableSpace Ω] (_ : NNReal → MeasureTheory.Measure Ω) :
    (1 : ℝ) = 1 := rfl

theorem shape_measure_proof_function {Ω : Type} [MeasurableSpace Ω] (n : ℕ) (_ : 0 < n → MeasureTheory.Measure Ω) :
    (1 : ℝ) = 1 := rfl

def FuelRoot0 : Prop := (1 : ℝ) = 1
def FuelRoot1 : Prop := FuelRoot0
def FuelRoot2 : Prop := FuelRoot1
def FuelRoot3 : Prop := FuelRoot2
def FuelRoot4 : Prop := FuelRoot3
def FuelRoot5 : Prop := FuelRoot4
def FuelRoot6 : Prop := FuelRoot5
def FuelRoot7 : Prop := FuelRoot6
def FuelRoot8 : Prop := FuelRoot7
def FuelRoot9 : Prop := FuelRoot8

theorem fuel_exhausting_root : FuelRoot9 := rfl     -- more unfoldings than the walker's fuel

end TensorEngine.Rules
