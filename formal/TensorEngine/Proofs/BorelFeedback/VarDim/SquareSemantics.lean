import TensorEngine.Proofs.BorelFeedback.VarDim.ActiveWindow
import TensorEngine.Proofs.BorelFeedback.Seeds

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward

variable {M L K k : ℕ} (P : BorelFeedback.Program M L)

/-- Interpret the old scalar/G syntax on one width class. -/
def squareInstance : Program Unit M L where
  toProgram := P
  source := fun _ => ()
  target := fun _ => ()
  momentClass := fun _ => ()

lemma square_mat : (squareInstance P).mat = P.mat := rfl
lemma square_tr : (squareInstance P).tr = P.tr := rfl
lemma square_time : (squareInstance P).time = P.time := rfl
lemma square_scalar (j : Fin L) : (squareInstance P).scalar j = P.scalar j := rfl
lemma square_momentClass (j : Fin L) : (squareInstance P).momentClass j = () := rfl

/-- Positive square width as a one-class profile. -/
def squareProfile (n : {n : ℕ // 0 < n}) : PosProfile Unit := ⟨fun _ => n.val, fun _ => n.property⟩

/-- The actual VarDim padded width of a square profile. -/
lemma square_width (n : {n : ℕ // 0 < n}) : Width (squareProfile n) = n.val := by
  simp [Width, squareProfile, outerWidth, Finset.univ_unique]

/-- Transport a square draw to its unit-profile type. -/
def squareDraw (n : {n : ℕ // 0 < n}) (W : Idx M n.val → ℝ) : Draw M (squareProfile n) :=
  fun i => W (i.1, Fin.cast (square_width n) i.2.1, Fin.cast (square_width n) i.2.2)

/-- Transport executed or innovation arrays to the unit-profile type. -/
def squareRows (n : {n : ℕ // 0 < n}) (E : Fin n.val → Row k) : Fin (Width (squareProfile n)) → Row k :=
  fun i => E (Fin.cast (square_width n) i)

/-- Translate the square policy's width-independent event to the profile-indexed draw space. -/
def squarePolicy (q : StagePolicy L) (n : PosProfile Unit) : Set (Draw M n) :=
  (squareInstance P).run .source n K ⁻¹' (q.event P)

/-- With one class, masking the row is the identity. -/
lemma square_mask {j : ℕ} (u : Row j) : (squareInstance P).mask () u = u := by
  funext i
  simp only [Program.mask, Subsingleton.elim ((squareInstance P).outputClass i) (), ite_true]

/-- The minimum active width is the same as the padded width for one class. -/
lemma square_minDim (n : PosProfile Unit) : minDim n.1 = Width n := by
  simp [minDim, Width, outerWidth, Finset.univ_unique]

lemma square_gate (j : ℕ) (x : Row j) (t : Row L) :
    (squareInstance P).gate j x t = P.input j x t := by
  change P.input j ((squareInstance P).mask () x) t = P.input j x t
  rw [square_mask]

lemma square_population_block (μ : Measure (Row k)) (θ : Row L) :
    (squareInstance P).momentBlock μ θ (fun _ => none) = P.popScalars μ θ := by
  simp only [Program.momentBlock, BorelFeedback.Program.popScalars, square_time, square_scalar,
    square_momentClass, square_mask]
  congr 1
  funext t j
  by_cases hj : P.time j = k
  · simp only [dite_eq_left hj]
    cases he : P.scalar j <;> simp only [he] <;> rfl
  · simp only [dite_eq_right hj]

lemma square_population (k : ℕ) : (squareInstance P).pop unitScales k = P.pop k := by
  induction k with
  | zero =>
    simp [Program.pop, Program.popWith, BorelFeedback.Program.pop, square_population_block]
  | succ k ih =>
    have ih' : (squareInstance P).popWith unitScales (fun _ => none) k = P.pop k := ih
    simp only [Program.pop, Program.popWith]
    rw [ih']
    simp only [BorelFeedback.Program.pop, square_gate, square_population_block,
      square_tr, square_mat, unitScales]

lemma square_freeze (a : ℕ) : (squareInstance P).freeze unitScales a = P.freeze a := by
  funext x
  simp only [Program.freeze, BorelFeedback.Program.freeze, square_population, square_gate]

lemma square_pivot (k : ℕ) : (squareInstance P).pivot unitScales k = P.pivot k := by
  unfold Program.pivot BorelFeedback.Program.pivot
  rw [show (squareInstance P).freeze unitScales = P.freeze from funext (square_freeze P)]
  rw [square_population]
  rfl

lemma square_coef (k : ℕ) : (squareInstance P).coef unitScales k = P.coef k := by
  unfold Program.coef BorelFeedback.Program.coef
  rw [show (squareInstance P).freeze unitScales = P.freeze from funext (square_freeze P)]
  rw [square_population]
  rfl

lemma square_keep (k : ℕ) :
    (squareInstance P).keep unitScales k (cls P.mat P.tr k) = P.same k := by
  unfold Program.keep BorelFeedback.Program.same
  rw [show (squareInstance P).freeze unitScales = P.freeze from funext (square_freeze P)]
  rw [square_population]
  rfl

lemma square_keep_opp (k : ℕ) :
    (squareInstance P).keep unitScales k (oppClass P.mat P.tr k) = P.opposite k := by
  unfold Program.keep BorelFeedback.Program.opposite
  rw [show (squareInstance P).freeze unitScales = P.freeze from funext (square_freeze P)]
  rw [square_population]
  rfl

lemma square_inputAt (a : ℕ) (u : Row k) (t : Row L) :
    (if h : a ≤ k then (squareInstance P).gate a (GenX.restrRow h u) t else 0) =
      P.inputAt a u t := by
  unfold BorelFeedback.Program.inputAt
  split_ifs <;> simp only [square_gate]

lemma square_inputAt' (a : ℕ) (u : Row k) (t : Row L) :
    (if h : a ≤ k then P.input a (GenX.restrRow h u) t else 0) = P.inputAt a u t := rfl

lemma square_classTest (f : Row k × Row L → ℝ) : (squareInstance P).classTest () f = f := by
  funext x
  simp only [Program.classTest,square_mask]

lemma square_pos (k : ℕ) : (squareInstance P).pos unitScales k = P.pos k := by
  simp only [Program.pos, BorelFeedback.Program.pos, square_pivot]

lemma square_deadAt (dead : Set ℕ) (k : ℕ) :
    (squareInstance P).deadAt unitScales dead k = P.deadAt dead k := by
  ext j
  simp [Program.deadAt, BorelFeedback.Program.deadAt, BorelFeedback.Program.zeros, square_pivot]

/-- The finite coordinate types are transported along the retained-set equalities. -/
lemma square_embed (dead : Set ℕ) (b : Coefficients L) (t : Row L)
    (x : Row (Fintype.card ↑(P.pos k))) (z : Row (Fintype.card ↑(P.deadAt dead k))) :
    (squareInstance P).embed unitScales dead b k t
      (cast (by rw [square_pos]) x) (cast (by rw [square_deadAt]) z) = P.embed dead b k t x z := by
  unfold Program.embed
  simp only [square_mat, square_tr, square_keep P]
  have h (S T : Finset (Fin k)) (hS : P.pos k = S) (hT : P.deadAt dead k = T) :
      (fun j => if j ∈ S then picked S (cast (congrArg (fun J : Finset (Fin k) => Row (Fintype.card ↑J)) hS) x) j
        else if j ∈ T then picked T (cast (congrArg (fun J : Finset (Fin k) => Row (Fintype.card ↑J)) hT) z) j
        else ∑ a ∈ P.same j, b j t a * picked S (cast (congrArg (fun J : Finset (Fin k) => Row (Fintype.card ↑J)) hS) x) a) =
        P.embed dead b k t x z := by
    subst S
    subst T
    rfl
  exact h _ _ (square_pos P k).symm (square_deadAt P dead k).symm

lemma square_surrogate (dead : Set ℕ) (x : Row (Fintype.card ↑(P.pos k))) :
    (squareInstance P).surrogate unitScales dead k (cast (by rw [square_pos]) x) =
      cast (by rw [square_deadAt]) (P.surrogate dead k x) := by
  unfold Program.surrogate
  simp only [square_mat,square_tr,square_keep P, square_coef P]
  have h (S T : Finset (Fin k)) (hS : P.pos k = S) (hT : P.deadAt dead k = T) :
      (LinearMap.toContinuousLinearMap (Matrix.toLin' (Matrix.of (fun i j =>
        let a := ((Fintype.equivFin ↑S).symm j).val.val
        let m := ((Fintype.equivFin ↑T).symm i).val.val
        if a ∈ P.same m then P.coef m a else 0)))) (cast (congrArg (fun J : Finset (Fin k) => Row (Fintype.card ↑J)) hS) x) =
        cast (congrArg (fun J : Finset (Fin k) => Row (Fintype.card ↑J)) hT) (P.surrogate dead k x) := by
    subst S
    subst T
    rfl
  exact h _ _ (square_pos P k).symm (square_deadAt P dead k).symm

lemma square_integrands (D : (j : ℕ) → (Row j × Row L → ℝ) → Prop) :
    (squareInstance P).integrands D K ↔ P.integrands K D := by
  simp only [Program.integrands, BorelFeedback.Program.integrands, square_gate, square_scalar, square_time,
    square_momentClass, square_classTest]
  unfold BorelFeedback.Program.inputTest
  constructor <;> rintro ⟨hG,hM⟩ <;> refine ⟨hG,?_⟩ <;> intro j
  · specialize hM j
    cases he : P.scalar j <;> simpa only [he] using hM
  · specialize hM j
    cases he : P.scalar j <;> simpa only [he] using hM

private lemma measurable_rowCast {a b : ℕ} (h : a = b) :
    Measurable (cast (congrArg Row h) : Row a → Row b) := by
  subst b
  exact measurable_id

private lemma square_pos_card (k : ℕ) :
    Fintype.card ↑(P.pos k) = Fintype.card ↑((squareInstance P).pos unitScales k) :=
  congrArg (fun J : Finset (Fin k) => Fintype.card ↑J) (square_pos P k).symm

private lemma square_dead_card (dead : Set ℕ) (k : ℕ) :
    Fintype.card ↑(P.deadAt dead k) = Fintype.card ↑((squareInstance P).deadAt unitScales dead k) :=
  congrArg (fun J : Finset (Fin k) => Fintype.card ↑J) (square_deadAt P dead k).symm

lemma square_reducedLaw_map (k : ℕ) :
    (P.reducedLaw k).map (cast (congrArg Row (square_pos_card P k))) =
      (squareInstance P).reducedLaw unitScales k := by
  unfold BorelFeedback.Program.reducedLaw Program.reducedLaw
  rw [square_population, Measure.map_map (measurable_rowCast (square_pos_card P k))
    (measurable_pi_iff.2 fun _ => measurable_pi_apply _)]
  congr 1
  have hf (S : Finset (Fin k)) (hS : P.pos k = S) :
      cast (congrArg (fun J : Finset (Fin k) => Row (Fintype.card ↑J)) hS) ∘ pick (P.pos k) = pick S := by
    subst S
    rfl
  exact hf _ (square_pos P k).symm

/-- An exact-span hypothesis transported between aligned finite coordinate types. -/
private def uniformSpan {d e : ℕ} (μ : Measure (Row d)) (θ : Row L)
    (F : Row d → Row e → Row L → Prop) : Prop :=
  ∃ r > (0 : ℝ), ∃ N : Set (Row d), MeasurableSet N ∧ μ N = 0 ∧
    ∀ u ∉ N, ∀ v t, ‖t-θ‖ ≤ r → F u v t

private lemma uniformSpan_cast {d d' e e' : ℕ} (ed : d = d') (ee : e = e')
    {μ : Measure (Row d)} {μ' : Measure (Row d')} (hμ : μ.map (cast (congrArg Row ed)) = μ')
    {θ : Row L} {F : Row d → Row e → Row L → Prop} {F' : Row d' → Row e' → Row L → Prop}
    (h : ∀ u v t, F' (cast (congrArg Row ed) u) (cast (congrArg Row ee) v) t ↔ F u v t) :
    uniformSpan μ' θ F' ↔ uniformSpan μ θ F := by
  subst d'
  subst e'
  change μ.map id = μ' at hμ
  rw [Measure.map_id] at hμ
  subst μ'
  suffices he : F' = F by rw [he]
  funext u v t
  exact propext (h u v t)

/-- A common null exception for a neighbourhood transports through the retained reindexing. -/
lemma square_uniform {A : Set (Row k × Row L)} {b : Coefficients L}
    (h : ∃ r > (0 : ℝ), ∃ N : Set _, MeasurableSet N ∧ P.reducedLaw k N = 0 ∧
      ∀ u ∉ N, ∀ t, ‖t-(P.pop k).θ‖ ≤ r → (P.embed ∅ b k t u 0,t) ∈ A) :
    ∃ r > (0 : ℝ), ∃ N : Set _, MeasurableSet N ∧ (squareInstance P).reducedLaw unitScales k N = 0 ∧
      ∀ u ∉ N, ∀ t, ‖t-((squareInstance P).pop unitScales k).θ‖ ≤ r →
        ((squareInstance P).mask () ((squareInstance P).embed unitScales ∅ b k t u 0),t) ∈ A := by
  let Q := squareInstance P
  have he := uniformSpan_cast (square_pos_card P k) (square_dead_card P ∅ k)
    (square_reducedLaw_map P k) (θ := (P.pop k).θ)
    (F := fun u z t => (P.embed ∅ b k t u z,t) ∈ A)
    (F' := fun u z t => (Q.mask () (Q.embed unitScales ∅ b k t u z),t) ∈ A)
    (fun u z t => by simp only [Q,square_mask,square_embed])
  obtain ⟨r,hr,N,hm,hn,hN⟩ := h
  have h0 (z : Row (Fintype.card ↑(P.deadAt ∅ k))) : z = 0 := by
    funext j
    have hh := ((Fintype.equivFin ↑(P.deadAt ∅ k)).symm j).property
    simp [BorelFeedback.Program.deadAt] at hh
  obtain ⟨s,hs,S,hS,hS₀,hg⟩ := he.2 ⟨r,hr,N,hm,hn,
    fun u hu z t ht => by rw [h0 z]; exact hN _ hu _ ht⟩
  rw [square_population]
  exact ⟨s,hs,S,hS,hS₀,fun u hu => hg u hu 0⟩

lemma square_exact (dead : Set ℕ) (b : Coefficients L) :
    (squareInstance P).exact unitScales dead b k ↔ P.exact dead b k := by
  have hc : ClassScales (squareInstance P) unitScales := ⟨1,fun _ => one_ne_zero,rfl⟩
  simp only [Program.exact, hc, true_and, square_population]
  apply uniformSpan_cast (square_pos_card P k) (square_dead_card P dead k) (square_reducedLaw_map P k)
    (θ := (P.pop k).θ)
  intro u v t
  simp only [square_embed,square_gate,square_mat,square_tr,square_keep,square_inputAt']

/-- Transport a joint oscillation package along coordinate reindexing. -/
private lemma h2b_cast {d d' e e' : ℕ} (ed : d = d') (ee : e = e')
    {μ : Measure (Row d)} {μ' : Measure (Row d')} (hμ : μ.map (cast (congrArg Row ed)) = μ')
    {θ : Row L} {A : Row d →L[ℝ] Row e} {A' : Row d' →L[ℝ] Row e'}
    (hA : ∀ u, A' (cast (congrArg Row ed) u) = cast (congrArg Row ee) (A u))
    {F : (Row d × Row e) × Row L → ℝ} {F' : (Row d' × Row e') × Row L → ℝ}
    (h : ∀ u v t, F' ((cast (congrArg Row ed) u, cast (congrArg Row ee) v), t) = F ((u,v),t)) :
    H2b μ' A' θ F' ↔ H2b μ A θ F := by
  subst d'
  subst e'
  change μ.map id = μ' at hμ
  rw [Measure.map_id] at hμ
  subst μ'
  have eA : A' = A := ContinuousLinearMap.ext hA
  have eF : F' = F := funext fun p => h p.1.1 p.1.2 p.2
  rw [eA,eF]

lemma square_deadOsc (dead : Set ℕ) (b : Coefficients L) (f : Row k × Row L → ℝ) :
    (squareInstance P).osc unitScales dead b f ↔ Measurable f ∧ P.deadOsc dead b f := by
  simp only [Program.osc, BorelFeedback.Program.deadOsc, square_population]
  refine and_congr_right fun _ => h2b_cast (square_pos_card P k) (square_dead_card P dead k)
    (square_reducedLaw_map P k) (square_surrogate P dead) ?_
  intro u v t
  rw [square_embed]

private lemma square_embed_univ (b : Coefficients L) (t : Row L)
    (u : Row (Fintype.card ↑(P.pos k))) (v : Row (Fintype.card ↑(P.deadAt Set.univ k))) :
    P.embed Set.univ b k t u v = P.merge k u v := by
  funext j
  by_cases hj : j ∈ P.pos k
  · simp [BorelFeedback.Program.embed, BorelFeedback.Program.merge, hj]
  · have hq : 0 ≤ P.pivot j := integral_nonneg (fun _ => sq_nonneg _)
    have h₀ : P.pivot j = 0 := le_antisymm (le_of_not_gt fun hp => hj (by simp [BorelFeedback.Program.pos,hp])) hq
    simp [BorelFeedback.Program.embed, BorelFeedback.Program.merge, BorelFeedback.Program.deadAt,
      BorelFeedback.Program.zeros, hj, h₀]

lemma square_osc (f : Row k × Row L → ℝ) (h : Measurable f) :
    (squareInstance P).zeroOsc unitScales f ↔ P.osc f := by
  rw [Program.zeroOsc, show (fun j (_ : Row L) => (squareInstance P).coef unitScales j) =
    (fun j (_ : Row L) => P.coef j) from funext fun j => funext fun _ => square_coef P j]
  rw [square_deadOsc P, and_iff_right h]
  simp only [BorelFeedback.Program.deadOsc, BorelFeedback.Program.osc, square_embed_univ]

/-- The legacy standing hypothesis has extra global frozen-growth fields. -/
lemma square_scalarRegular (h : Standing P K) : (squareInstance P).scalarRegular unitScales K := by
  refine ⟨h.time, fun j => ?_⟩
  simp only [square_scalar,square_time,square_population]
  have hj := h.scalar j
  generalize P.scalar j = instr at hj ⊢
  cases instr with
  | map Φ => exact hj
  | moment ψ => trivial

lemma square_classScales : ClassScales (squareInstance P) unitScales :=
  ⟨1, fun _ => one_ne_zero, rfl⟩

lemma square_constant (h : Standing P K) :
    ConstantHyp (squareInstance P) unitScales K ↔ BorelFeedback.ConstantHyp P K := by
  have hi :
      (squareInstance P).integrands (fun k => H1 ((squareInstance P).pop unitScales k).law
        ((squareInstance P).pop unitScales k).θ) K ↔
      P.integrands K (fun k => H1 (P.pop k).law (P.pop k).θ) := by
    simp only [square_population]
    exact square_integrands P _
  constructor
  · rintro ⟨_, _, hI, hX⟩
    refine ⟨h, hi.1 hI, fun k hk hz => ?_⟩
    simpa only [square_pivot, square_population, square_gate, square_mat, square_tr, square_keep, square_coef,
      square_inputAt' ] using hX k hk (by rwa [square_pivot])
  · intro hh
    refine ⟨square_classScales P, square_scalarRegular P h, hi.2 hh.integrands, fun k hk hz => ?_⟩
    simpa only [square_population, square_gate, square_mat, square_tr, square_keep, square_coef,
      square_inputAt' ] using hh.exact k hk (by rwa [square_pivot] at hz)

private lemma square_measurable_inputTest (h : Standing P K) (j : ℕ) (hj : j < K) :
    Measurable (P.inputTest j) := by
  apply (h.input j hj).comp
  exact measurable_fst.prodMk (measurable_pi_iff.2 fun a => (measurable_pi_apply a.val).comp measurable_snd)

private lemma square_measurable_momentTest {j : Fin L} {ψ : Row (P.time j) × Row j.val → ℝ}
    (hm : Measurable ψ) : Measurable (momentTest j ψ) :=
  hm.comp (measurable_fst.prodMk (measurable_pi_iff.2 fun a =>
    (measurable_pi_apply (Fin.castLT a (a.isLt.trans j.isLt))).comp measurable_snd))

private lemma square_integrands_iff_of_measurable (h : Standing P K)
    (D D' : (j : ℕ) → (Row j × Row L → ℝ) → Prop)
    (H : ∀ j g, Measurable g → (D j g ↔ D' j g)) :
    P.integrands K D ↔ P.integrands K D' := by
  have hl (j : ℕ) (hj : j < K) := H j (P.inputTest j) (square_measurable_inputTest P h j hj)
  have hr (j : Fin L) : (match P.scalar j with
      | .map _ => True
      | .moment ψ => D (P.time j) (momentTest j ψ)) ↔
    (match P.scalar j with
      | .map _ => True
      | .moment ψ => D' (P.time j) (momentTest j ψ)) := by
    have hh := h.scalar j
    generalize P.scalar j = instr at hh ⊢
    cases instr with
    | map Φ => rfl
    | moment ψ => exact H (P.time j) _ (square_measurable_momentTest P hh.1)
  exact and_congr (forall₂_congr hl) (forall_congr' hr)

lemma square_hybrid (h : Standing P K) (dead : Set ℕ) (b : Coefficients L) :
    (ExactCore (squareInstance P) unitScales K dead b ∧
      (squareInstance P).integrands (fun _ => (squareInstance P).osc unitScales dead b) K) ↔
      BorelFeedback.HybridHyp P K dead b := by
  have hi :=
    (square_integrands (K := K) P (fun _ => (squareInstance P).osc unitScales dead b)).trans
      (square_integrands_iff_of_measurable P h _ _ fun j g hg =>
        (square_deadOsc P dead b g).trans (and_iff_right hg))
  constructor
  · rintro ⟨he,hI⟩
    refine ⟨h,he.causal,he.borel,?_,he.noReuse,?_,hi.1 hI⟩
    · intro j hj
      simpa only [square_pivot] using he.zeros j hj
    · intro j hj hz hn
      exact (square_exact P dead b).1 (he.exact j hj (by rwa [square_pivot]) hn)
  · intro he
    refine ⟨⟨square_scalarRegular P h,he.causal,he.borel,?_,he.noReuse,?_⟩,hi.2 he.integrands⟩
    · intro j hj
      simpa only [square_pivot] using he.zero j hj
    · intro j hj hz hn
      exact (square_exact P dead b).2 (he.exact j hj (by rwa [square_pivot] at hz) hn)

lemma square_valid (h : Standing P K) (q : StagePolicy L) :
    Valid (squareInstance P) unitScales q K ↔ q.Valid P K := by
  cases q with
  | hybrid dead b => exact square_hybrid P h dead b
  | restricted =>
    have hi :=
      (square_integrands (K := K) P (fun _ => (squareInstance P).zeroOsc unitScales)).trans
        (square_integrands_iff_of_measurable P h _ _ fun _ => square_osc P)
    change ((squareInstance P).scalarRegular unitScales K ∧ _) ↔ Standing P K ∧ _
    exact and_congr (iff_of_true (square_scalarRegular P h) h) hi

end TensorEngine.BorelFeedback.VarDim
