import TensorEngine.Proofs.BorelFeedback.Program

open Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded)
open TensorEngine.Rate (FastRate)

variable {M L K : ℕ} {P : Program M L}

/-- The positive and selected zero slots determined by the reference pivot sequence. -/
def positiveSlots (pivot : ℕ → ℝ) (k : ℕ) : Finset (Fin k) :=
  univ.filter fun j => 0 < pivot j.val

def zeroSlots (pivot : ℕ → ℝ) (dead : Set ℕ) (k : ℕ) : Finset (Fin k) :=
  univ.filter fun j => pivot j.val = 0 ∧ j.val ∈ dead

/-- The genuine positive innovation coordinates in a row prefix. -/
def Program.pos (P : Program M L) := positiveSlots P.pivot

/-- Coordinate restriction, in the fixed enumeration of the selected coordinate set. -/
def pick {k : ℕ} (S : Finset (Fin k)) (u : Row k) : Row (Fintype.card ↑S) :=
  fun i => u ((Fintype.equivFin ↑S).symm i).val

/-- Read a selected coordinate, or zero outside the chosen set. -/
def picked {k : ℕ} (S : Finset (Fin k)) (v : Row (Fintype.card ↑S)) (j : ℕ) : ℝ :=
  if h : j < k then
    if hS : (⟨j,h⟩ : Fin k) ∈ S then v (Fintype.equivFin ↑S ⟨⟨j,h⟩,hS⟩) else 0
  else 0

/-- The marginal law on genuine innovations. -/
def Program.reducedLaw (P : Program M L) (k : ℕ) :=
  (P.pop k).law.map (pick (P.pos k))

/-- A coefficient for each zero instruction; the program's input projection provides its parameter prefix. -/
abbrev Coefficients (L : ℕ) := ℕ → Row L → ℕ → ℝ

/-- A coefficient family only reads the scalars available at its own instruction. -/
def Program.Causal (P : Program M L) (c : Coefficients L) (K : ℕ) : Prop :=
  ∀ k < K, ∀ t t' : Row L, (∀ j : Fin L, P.time j ≤ k → t j = t' j) → c k t = c k t'

/-- A static set of dead zero instructions, restricted to the current prefix. -/
def Program.deadAt (P : Program M L) := zeroSlots P.pivot

/-- Insert free slots verbatim and use the retained regressors on every remaining slot. -/
def rebuildRow {k : ℕ} (S T : Finset (Fin k)) (keep : ℕ → Finset ℕ) (a : ℕ → ℕ → ℝ)
    (u : Row (Fintype.card ↑S)) (v : Row (Fintype.card ↑T)) : Row k :=
  fun i =>
    if i ∈ S then picked S u i
    else if i ∈ T then picked T v i
    else ∑ j ∈ keep i, a i j * picked S u j

/-- Linear map from retained coordinates to the selected singular coordinates. -/
def regressionMap {k : ℕ} (S T : Finset (Fin k)) (keep : ℕ → Finset ℕ) (coef : ℕ → ℕ → ℝ) :
    Row (Fintype.card ↑S) →L[ℝ] Row (Fintype.card ↑T) :=
  LinearMap.toContinuousLinearMap (Matrix.toLin' (Matrix.of fun i j =>
    let m := ((Fintype.equivFin ↑T).symm i).val.val
    let a := ((Fintype.equivFin ↑S).symm j).val.val
    if a ∈ keep m then coef m a else 0))

/-- The square reconstruction uses the full-width retained bases. -/
def Program.embed (P : Program M L) (dead : Set ℕ) (c : Coefficients L) (k : ℕ) (t : Row L) :=
  rebuildRow (P.pos k) (P.deadAt dead k) P.same (fun i => c i t)

/-- The frozen population reconstruction, with no free zero coordinates. -/
def Program.frozenEmbed (P : Program M L) (k : ℕ) (u : Row (Fintype.card ↑(P.pos k))) : Row k :=
  P.embed ∅ (fun j _ => P.coef j) k 0 u 0

/-- The population linear surrogate restricted to an arbitrary collection of zero coordinates. -/
def Program.surrogate (P : Program M L) (dead : Set ℕ) (k : ℕ) :=
  regressionMap (P.pos k) (P.deadAt dead k) P.same P.coef

/-- A terminal full-vector observable composed with the exact reconstruction. -/
def Program.comp (P : Program M L) (c : Coefficients L) {k : ℕ} (F : Row k × Row L → ℝ) :
    Row (Fintype.card ↑(P.pos k)) × Row L → ℝ :=
  fun x => F (P.embed ∅ c k x.2 x.1 0, x.2)

/-- Lift a scalar moment to a test on a full scalar prefix. -/
def momentTest {k : ℕ} (j : Fin L) (ψ : Row k × Row j.val → ℝ) : Row k × Row L → ℝ :=
  fun x => ψ (x.1, prior j x.2)

/-- Lift a G-input to a full-vector test; unavailable parameters are ignored by construction. -/
def Program.inputTest (P : Program M L) (k : ℕ) : Row k × Row L → ℝ :=
  fun x => P.input k x.1 x.2

/-- Oscillation after composing exact coordinates, treating all specified dead coordinates as variables. -/
def Program.deadOsc (P : Program M L) (dead : Set ℕ) (c : Coefficients L) {k : ℕ}
    (F : Row k × Row L → ℝ) : Prop :=
  H2b (P.reducedLaw k) (P.surrogate dead k) (P.pop k).θ
    (fun x => F (P.embed dead c k x.2 x.1.1 x.1.2, x.2))

/-- Reorder a row into its positive and singular parts for (H2)(b). -/
def Program.merge (P : Program M L) (k : ℕ) (u : Row (Fintype.card ↑(P.pos k)))
    (v : Row (Fintype.card ↑(P.deadAt Set.univ k))) : Row k :=
  fun j => if j ∈ P.pos k then picked (P.pos k) u j.val else picked (P.deadAt Set.univ k) v j.val

/-- (H2)(b) in all zero coordinates, with the frozen zero-coordinate surrogate. -/
def Program.osc (P : Program M L) {k : ℕ} (F : Row k × Row L → ℝ) : Prop :=
  H2b (P.reducedLaw k) (P.surrogate Set.univ k) (P.pop k).θ
    (fun x => F (P.merge k x.1.1 x.1.2, x.2))

/-- Common null set and a common parameter neighborhood of a retained-span identity. -/
def Program.exact (P : Program M L) (dead : Set ℕ) (c : Coefficients L) (k : ℕ) : Prop :=
  ∃ r > 0, ∃ N : Set _, MeasurableSet N ∧ P.reducedLaw k N = 0 ∧
    ∀ u ∉ N, ∀ v t, ‖t - (P.pop k).θ‖ ≤ r →
      let w := P.embed dead c k t u v
      P.input k w t = ∑ a ∈ P.same k, c k t a * P.inputAt a w t

/-- All G-inputs and scalar-moment integrands obey the specified prefix observable condition. -/
def Program.integrands (P : Program M L) (K : ℕ) (C : (k : ℕ) → (Row k × Row L → ℝ) → Prop) : Prop :=
  (∀ k < K, C k (P.inputTest k)) ∧ ∀ j, match P.scalar j with
    | .map _ => True
    | .moment ψ => C (P.time j) (momentTest j ψ)

/-- Uniform exactness with frozen coefficients on the full population law. -/
structure ConstantHyp (P : Program M L) (K : ℕ) : Prop where
  standing : Standing P K
  integrands : P.integrands K fun k F => H1 (P.pop k).law (P.pop k).θ F
  exact : ∀ k < K, P.pivot k = 0 →
    ∃ r > 0, ∃ N : Set (Row k), MeasurableSet N ∧ (P.pop k).law N = 0 ∧
      ∀ u ∉ N, ∀ t, ‖t - (P.pop k).θ‖ ≤ r →
        P.input k u t = ∑ a ∈ P.same k, P.coef k a * P.inputAt a u t

/-- Hybrid hypotheses: a dead matrix cannot be reused in either orientation. -/
structure HybridHyp (P : Program M L) (K : ℕ) (dead : Set ℕ) (c : Coefficients L) : Prop where
  standing : Standing P K
  causal : P.Causal c K
  borel : ∀ k < K, ∀ a, Measurable fun t => c k t a
  zero : ∀ k ∈ dead, k < K ∧ P.pivot k = 0
  noReuse : ∀ k ∈ dead, ∀ j < K, k < j → P.mat k ≠ P.mat j
  exact : ∀ k < K, P.pivot k = 0 → k ∉ dead → P.exact dead c k
  integrands : P.integrands K (fun _ F => P.deadOsc dead c F)

/-- With no dead coordinates, joint oscillation is exactly composed parameter control. -/
lemma deadOsc_empty_iff (P : Program M L) (c : Coefficients L) {k : ℕ} (F : Row k × Row L → ℝ) :
    P.deadOsc ∅ c F ↔ H1 (P.reducedLaw k) (P.pop k).θ (P.comp c F) := by
  have hdead : P.deadAt (∅ : Set ℕ) k = ∅ := by simp [Program.deadAt, zeroSlots]
  have hcard : Fintype.card ↑(P.deadAt (∅ : Set ℕ) k) = 0 := by simp [hdead]
  letI : Subsingleton (Row (Fintype.card ↑(P.deadAt (∅ : Set ℕ) k))) := by
    rw [hcard]
    infer_instance
  have hzero (u : Row (Fintype.card ↑(P.pos k))) : P.surrogate ∅ k u = 0 :=
    Subsingleton.elim _ _
  constructor
  · rintro ⟨r₀, C, p, N, D, h⟩
    refine ⟨⟨h.measurable.comp ((measurable_fst.prodMk measurable_const).prodMk measurable_snd),
      r₀, h.envelope.positive, C, p, ?_⟩, r₀, D, h.envelope, N, h.nullMeas, h.null, ?_⟩
    · intro u t ht
      simpa only [Program.comp, norm_zero, add_zero] using h.growth u 0 t ht
    · intro r hr hrr u hu t ht
      have hw := h.osc r hr hrr u hu 0 t (by simpa only [hzero, sub_zero, norm_zero] using hr.le) ht
      simpa only [hzero, Program.comp] using hw
  · rintro ⟨⟨hFm, r₀, h₀, C, p, hb⟩, r₁, D, he, N, hNm, hN, ho⟩
    have he' : Envelope (P.reducedLaw k) (min r₀ r₁) D := by
      obtain ⟨A, q, hA⟩ := he.bound
      exact ⟨lt_min h₀ he.positive, ⟨A, q, fun r hr hrr => hA r hr (hrr.trans (min_le_right _ _))⟩,
        fun r hr hrr => he.integrable r hr (hrr.trans (min_le_right _ _)), he.vanishes⟩
    have hEq (x : (Row (Fintype.card ↑(P.pos k)) × Row (Fintype.card ↑(P.deadAt (∅ : Set ℕ) k))) × Row L) :
        F (P.embed ∅ c k x.2 x.1.1 x.1.2, x.2) = P.comp c F (x.1.1, x.2) := by
      rw [show x.1.2 = 0 from Subsingleton.elim _ _]
      rfl
    have hMe : Measurable (fun x : (Row (Fintype.card ↑(P.pos k)) ×
        Row (Fintype.card ↑(P.deadAt (∅ : Set ℕ) k))) × Row L => P.comp c F (x.1.1, x.2)) :=
      hFm.comp ((measurable_fst.comp measurable_fst).prodMk measurable_snd)
    refine ⟨min r₀ r₁, C, p, N, D, ⟨?_, he', hNm, hN, ?_, ?_⟩⟩
    · exact (funext hEq).symm ▸ hMe
    · intro u v t ht
      rw [show v = 0 from Subsingleton.elim _ _]
      simpa only [norm_zero, add_zero, Program.comp] using hb u t (ht.trans (min_le_left _ _))
    · intro r hr hrr u hu v t _ ht
      rw [show v = 0 from Subsingleton.elim _ _, hzero]
      exact ho r hr (hrr.trans (min_le_right _ _)) u hu t ht

/-- Same-orientation actual input vectors read from an executed prefix. -/
def Program.inSpan (P : Program M L) {n k : ℕ} (G : Fin n → Row k) (j : ℕ) : Prop :=
  ∃ b : ℕ → ℝ, GenX.xin P.X G j = ∑ a ∈ P.same j, b a • GenX.xin P.X G a

/-- Prefix rank event on rows (each zero input belongs to the span of earlier retained inputs). -/
def Program.rankEvent (P : Program M L) {n k : ℕ} : Set (Fin n → Row k) :=
  {G | rowRank P.X P.pivot P.same G}

/-- Matrix-law bad-event rate for a statistic of the executed G-prefix. -/
def Program.badRate (P : Program M L) (k : ℕ) (B : ∀ n, Set (Fin n → Row k)) : Prop :=
  FastRate fun n => matsLaw M n (P.run n k ⁻¹' B n)

/-- On a prefix event, deviations of a test from its frozen mean are superpolynomially rare. -/
def TestRate (P : Program M L) {k : ℕ} (R : ∀ n, Set (Fin n → Row k))
    (F : Row k × Row L → ℝ) : Prop :=
  ∀ ε > 0, P.badRate k fun n => R n ∩ {G | ε ≤ |P.stat F G - P.center F|}

/-- On a prefix event, the full vector of computed scalars converges at every order. -/
def ScalarRate (P : Program M L) {k : ℕ} (R : ∀ n, Set (Fin n → Row k)) : Prop :=
  ∀ ε > 0, P.badRate k fun n => R n ∩ {G | ε ≤ ‖P.evalScalars G - (P.pop k).θ‖}

end TensorEngine.BorelFeedback
