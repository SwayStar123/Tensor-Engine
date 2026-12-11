-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Model
import Mathlib.Analysis.InnerProductSpace.PiL2

open MeasureTheory ProbabilityTheory Finset
open scoped InnerProductSpace Matrix

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- The ambient Euclidean coordinate space, including disjoint class blocks. -/
abbrev Vec (I : Type) [Fintype I] := EuclideanSpace ℝ I

/-- Query order and source normalization, independently of how queries are chosen. -/
structure Queries (M : Type) where
  key : ℕ → M
  tr : ℕ → Bool
  width : M → ℕ

namespace Queries

variable {M I : Type} [DecidableEq M] [Fintype I] [DecidableEq I] (Q : Queries M)

/-- Earlier queries to the same matrix in the specified relative orientation. -/
def prev (t : ℕ) (opposite : Bool) : Finset ℕ :=
  (range t).filter fun s => Q.key s = Q.key t ∧ (Q.tr s != Q.tr t) = opposite

/-- Matrix of the current query, using its literal transpose when requested. -/
def orient (A : M → Matrix I I ℝ) (t : ℕ) : Matrix I I ℝ :=
  if Q.tr t then (A (Q.key t)).transpose else A (Q.key t)

/-- Apply a matrix in Euclidean coordinates. -/
def mv (A : Matrix I I ℝ) (x : Vec I) : Vec I := WithLp.toLp 2 (A *ᵥ x.ofLp)

/-- Projection represented by an orthonormal family with zero placeholders. -/
def project (S : Finset ℕ) (u : ℕ → Vec I) (x : Vec I) : Vec I :=
  ∑ s ∈ S, ⟪u s, x⟫_ℝ • u s

/-- Gram–Schmidt prefix with zero rather than a reciprocal pivot at a dependent query. -/
def units (h : ℕ → Vec I) : ℕ → List (Vec I)
  | 0 => []
  | t+1 =>
    let prior : List (Vec I) := units h t
    let atSlot (s : ℕ) : Vec I := prior[s]?.getD 0
    let v := h t - project (Q.prev t false) atSlot (h t)
    prior ++ [‖v‖⁻¹ • v]

/-- The unit (or zero) direction at a query. -/
def unit (h : ℕ → Vec I) (t : ℕ) : Vec I := (Q.units h (t+1)).getLastD 0

/-- The Gram–Schmidt list has one (possibly zero) direction per observed query. -/
theorem units_length (h : ℕ → Vec I) (t : ℕ) : (Q.units h t).length = t := by
  induction t with
  | zero => rfl
  | succ t ih => simp [units,ih]

/-- Earlier directions do not change as new queries are appended. -/
theorem units_getD (h : ℕ → Vec I) (t s : ℕ) (hs : s < t) :
    (Q.units h t)[s]?.getD 0 = Q.unit h s := by
  induction t with
  | zero => omega
  | succ t ih =>
    rcases lt_or_eq_of_le (Nat.le_of_lt_succ hs) with hst | rfl
    · rw [units, List.getElem?_append_left (by simpa only [Q.units_length] using hst)]
      exact ih hst
    · unfold unit
      rw [units, List.getLastD_concat, List.getElem?_append_right (by simp [Q.units_length])]
      simp [Q.units_length]

/-- The direction at a query is the normalized residual of its input. -/
theorem unit_eq_normalize (h : ℕ → Vec I) (t : ℕ) :
    let v := h t - project (Q.prev t false) (Q.unit h) (h t)
    Q.unit h t = ‖v‖⁻¹ • v := by
  have hv : (h t - project (Q.prev t false) (fun s => (Q.units h t)[s]?.getD 0) (h t)) =
      h t - project (Q.prev t false) (Q.unit h) (h t) := by
    congr 1
    unfold project
    refine Finset.sum_congr rfl fun s hs => ?_
    have hst : s < t := Finset.mem_range.mp (Finset.mem_filter.mp hs).1
    simp only [Q.units_getD h t s hst]
  unfold unit
  rw [units, List.getLastD_concat]
  exact congrArg (fun v => ‖v‖⁻¹ • v) hv

/-- The normalized direction and earlier same-orientation components reconstruct the input. -/
theorem input_split (h : ℕ → Vec I) (t : ℕ) :
    h t = project (Q.prev t false) (Q.unit h) (h t) +
      ‖h t - project (Q.prev t false) (Q.unit h) (h t)‖ • Q.unit h t := by
  let v := h t - project (Q.prev t false) (Q.unit h) (h t)
  have he : ‖v‖ • Q.unit h t = v := by
    rw [Q.unit_eq_normalize]
    change ‖v‖ • (‖v‖⁻¹ • v) = v
    by_cases hv : v = 0
    · simp [hv]
    · rw [smul_smul, mul_inv_cancel₀ (norm_ne_zero_iff.mpr hv), one_smul]
  change h t = project (Q.prev t false) (Q.unit h) (h t) + ‖v‖ • Q.unit h t
  rw [he]
  unfold v
  abel

/-- A nonzero Gram–Schmidt direction has unit norm. -/
theorem norm_unit_of_ne_zero (h : ℕ → Vec I) (t : ℕ) (h0 : Q.unit h t ≠ 0) :
    ‖Q.unit h t‖ = 1 := by
  let v := h t - project (Q.prev t false) (Q.unit h) (h t)
  have hne : v ≠ 0 := by
    intro hv
    apply h0
    rw [Q.unit_eq_normalize]
    change ‖v‖⁻¹ • v = 0
    simp [hv]
  rw [Q.unit_eq_normalize]
  change ‖‖v‖⁻¹ • v‖ = 1
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (by positivity),
    inv_mul_cancel₀ (norm_ne_zero_iff.mpr hne)]

/-- Same-orientation membership expressed without Boolean polarity. -/
theorem mem_prev_same {s t : ℕ} : s ∈ Q.prev t false ↔
    s < t ∧ Q.key s = Q.key t ∧ Q.tr s = Q.tr t := by
  simp [prev]

/-- Distinct Gram–Schmidt directions in one orientation class are orthogonal. -/
theorem unit_inner_zero (h : ℕ → Vec I) (t s : ℕ) (hs : s ∈ Q.prev t false) :
    ⟪Q.unit h s, Q.unit h t⟫_ℝ = 0 := by
  induction t using Nat.strong_induction_on generalizing s with
  | _ t ih =>
    by_cases hu : Q.unit h s = 0
    · simp [hu]
    let u := Q.unit h
    obtain ⟨hst,hsk,hso⟩ := Q.mem_prev_same.mp hs
    have hperp (r : ℕ) (hr : r ∈ Q.prev t false) (hne : r ≠ s) : ⟪u s, u r⟫_ℝ = 0 := by
      obtain ⟨hrt,hrk,hro⟩ := Q.mem_prev_same.mp hr
      rcases lt_or_gt_of_ne hne with hrs | hsr
      · rw [real_inner_comm]
        exact ih s hst r (Q.mem_prev_same.mpr ⟨hrs,hrk.trans hsk.symm,hro.trans hso.symm⟩)
      · exact ih r hrt s (Q.mem_prev_same.mpr ⟨hsr,hsk.trans hrk.symm,hso.trans hro.symm⟩)
    have hp : ⟪u s, project (Q.prev t false) u (h t)⟫_ℝ = ⟪u s, h t⟫_ℝ := by
      unfold project
      simp_rw [inner_sum, real_inner_smul_right]
      rw [Finset.sum_eq_single s]
      · rw [real_inner_self_eq_norm_sq, Q.norm_unit_of_ne_zero h s hu]
        simp
      · intro r hr hne
        rw [hperp r hr hne, mul_zero]
      · exact fun h => (h hs).elim
    change ⟪u s, Q.unit h t⟫_ℝ = 0
    rw [Q.unit_eq_normalize]
    change ⟪u s, ‖h t-project (Q.prev t false) u (h t)‖⁻¹ •
      (h t-project (Q.prev t false) u (h t))⟫_ℝ = 0
    rw [real_inner_smul_right, inner_sub_right, hp, sub_self, mul_zero]

/-- The normalized innovation length. -/
def diag (h : ℕ → Vec I) (t : ℕ) : ℝ :=
  ‖h t - project (Q.prev t false) (Q.unit h) (h t)‖ / Real.sqrt (Q.width (Q.key t))

/-- The source-normalized projection coefficient. -/
def coeff (h : ℕ → Vec I) (t s : ℕ) : ℝ :=
  ⟪Q.unit h s, h t⟫_ℝ / Real.sqrt (Q.width (Q.key t))

/-- Complete the projected Gaussian innovation with independent auxiliary noise. -/
def innovation (A : M → Matrix I I ℝ) (h ξ : ℕ → Vec I) (t : ℕ) : Vec I :=
  if Q.unit h t = 0 then ξ t else
    let x := Real.sqrt (Q.width (Q.key t)) • mv (Q.orient A t) (Q.unit h t)
    x - project (Q.prev t true) (Q.unit h) x + project (Q.prev t true) (Q.unit h) (ξ t)

/-- The unobserved Frobenius projector after t queries. -/
def residual (h : ℕ → Vec I) (t : ℕ) (m : M) (A : Matrix I I ℝ) : Matrix I I ℝ :=
  let U := (range t).filter fun s => Q.key s = m ∧ Q.tr s = false
  let V := (range t).filter fun s => Q.key s = m ∧ Q.tr s = true
  let compl := fun S : Finset ℕ => (1 : Matrix I I ℝ) -
    ∑ s ∈ S, Matrix.of fun i j => (Q.unit h s).ofLp i * (Q.unit h s).ofLp j
  compl V * A * compl U

/-- The two sides of the inverse-free Bolthausen identity (2.1). -/
def InverseEq (A : M → Matrix I I ℝ) (h ξ : ℕ → Vec I) (t : ℕ) : Prop :=
    let u := Q.unit h
    let G := Q.innovation A h ξ
    let a := Q.coeff h
    let diagLen := Q.diag h t
    mv (Q.orient A t) (h t) =
      (∑ r ∈ Q.prev t false, a t r • G r) + diagLen • G t +
      ∑ s ∈ Q.prev t true,
        (⟪G s, h t⟫_ℝ / Real.sqrt (Q.width (Q.key t)) -
          ∑ r ∈ Q.prev s true, a t r * ⟪u r, G s⟫_ℝ) • u s -
      ∑ s ∈ Q.prev t true,
        ((∑ r ∈ (Q.prev t false).filter (s < ·), a t r * ⟪u s, G r⟫_ℝ) +
          diagLen * ⟪u s, G t⟫_ℝ) • u s

/-- Pointwise inverse-free identity (2.1); zero padding does not change it. -/
theorem inverse_free (A : M → Matrix I I ℝ) (h ξ : ℕ → Vec I) (t : ℕ)
    (hn : 0 < Q.width (Q.key t)) : Q.InverseEq A h ξ t := by
  sorry

end Queries

namespace Program

variable {C : Type} [Fintype C] [DecidableEq C] (P : Program C) (n : C → ℕ)

/-- The ambient index for padded rectangular vectors. -/
abbrev Coord := Σ c : C, Fin (n c)

/-- The matrix query schedule of the shipped Spec. -/
def queries : Queries (Fin P.spec.M) := ⟨P.spec.mat, P.spec.tr, n ∘ P.spec.source⟩

/-- Extend a vector by zero outside its width class. -/
def embed (c : C) (x : Fin (n c) → ℝ) : Vec (Coord n) :=
  WithLp.toLp 2 fun i => if h : i.1 = c then x (h ▸ i.2) else 0

/-- Pad rectangular matrices by zero, retaining original source fan-in. -/
def weights (W : WIdx P.spec n → ℝ) (m : Fin P.spec.M) : Matrix (Coord n) (Coord n) ℝ :=
  Matrix.of fun i j =>
    if hi : i.1 = P.spec.target m then
      if hj : j.1 = P.spec.source m then factor P.spec n m * W ⟨m, hi ▸ i.2, hj ▸ j.2⟩ else 0
    else 0

/-- The actual scaled input, extended by zero. -/
def inputs (W : WIdx P.spec n → ℝ) (t : ℕ) : Vec (Coord n) :=
  embed n (P.spec.inputClass t) (fun i => input P.spec n (execute P.spec n W t) i)

/-- The actual output, extended by zero. -/
def outputs (W : WIdx P.spec n → ℝ) (t : ℕ) : Vec (Coord n) :=
  Queries.mv ((P.queries n).orient (P.weights n W) t) (P.inputs n W t)

/-- A scalar sum supported on one width class reduces to that class's coordinate sum. -/
private theorem sum_width_class (c : C) (f : Fin (n c) → ℝ) :
    (∑ i : Coord n, if h : i.1 = c then f (h ▸ i.2) else 0) = ∑ i, f i := by
  rw [Fintype.sum_sigma, Finset.sum_eq_single c]
  · simp
  · intro b _ hb
    simp [hb]
  · simp

/-- Rectangular matrix action commutes with zero padding to the disjoint class blocks. -/
private theorem mv_width_block (s d : C) (A : Fin (n d) → Fin (n s) → ℝ)
    (x : Fin (n s) → ℝ) (σ : ℝ) :
    Queries.mv (Matrix.of fun i j : Coord n =>
      if hi : i.1 = d then if hj : j.1 = s then σ*A (hi ▸ i.2) (hj ▸ j.2) else 0 else 0)
      (embed n s x) = embed n d (fun i => σ * ∑ j, A i j * x j) := by
  apply WithLp.ofLp_injective 2
  funext i
  simp only [Queries.mv, WithLp.ofLp_toLp, Matrix.mulVec_apply_eq_sum, Matrix.of_apply, embed]
  by_cases hi : i.1 = d
  · simp only [dite_eq_left hi, Finset.mul_sum]
    calc
      _ = ∑ j : Coord n, if hj : j.1 = s then σ*(A (hi ▸ i.2) (hj ▸ j.2)*x (hj ▸ j.2)) else 0 := by
        refine Finset.sum_congr rfl fun j _ => ?_
        by_cases hj : j.1 = s <;> simp [hj, mul_assoc]
      _ = _ := sum_width_class n s (fun j => σ*(A (hi ▸ i.2) j*x j))
  · simp [hi]

/-- The padded matrix query agrees with the repository's actual execution. -/
theorem output_execute (W : WIdx P.spec n → ℝ) (t : ℕ) :
    P.outputs n W t = embed n (P.spec.outputClass t) (fun i => execute P.spec n W (t+1) (Fin.last t) i) := by
  let m := P.spec.mat t
  let σ := factor P.spec n m
  let x := fun i : ℕ => input P.spec n (execute P.spec n W t) i
  let y := fun i : ℕ => execute P.spec n W (t+1) (Fin.last t) i
  change P.outputs n W t = embed n (P.spec.outputClass t) (fun i => y i)
  cases ht : P.spec.tr t
  · have hi : P.spec.inputClass t = P.spec.source m := by simp [Spec.inputClass,ht,m]
    have ho : P.spec.outputClass t = P.spec.target m := by simp [Spec.outputClass,ht,m]
    have hI : P.inputs n W t = embed n (P.spec.source m) (fun i => x i) :=
      congrArg (fun c => embed n c (fun i => x i)) hi
    have hO : embed n (P.spec.outputClass t) (fun i => y i) =
        embed n (P.spec.target m) (fun i => y i) :=
      congrArg (fun c => embed n c (fun i => y i)) ho
    unfold outputs
    rw [hI,hO]
    have he : (P.queries n).orient (P.weights n W) t = P.weights n W m := by
      simp [Queries.orient,queries,ht,m]
    rw [he]
    calc
      _ = embed n (P.spec.target m) (fun i => σ*∑ j, matrix P.spec W m i j*x j) := by
        exact mv_width_block n (P.spec.source m) (P.spec.target m) (matrix P.spec W m) (fun i => x i) σ
      _ = _ := by
        apply congrArg (embed n (P.spec.target m))
        funext i
        unfold y
        rw [execute,Fin.snoc_last]
        simp only [next,ht,Bool.false_eq_true,if_false]
        rw [Programs.eg_of_lt _ i]
        simp [Ops.linear_apply,σ,m,x,mul_comm]
  · have hi : P.spec.inputClass t = P.spec.target m := by simp [Spec.inputClass,ht,m]
    have ho : P.spec.outputClass t = P.spec.source m := by simp [Spec.outputClass,ht,m]
    have hI : P.inputs n W t = embed n (P.spec.target m) (fun i => x i) :=
      congrArg (fun c => embed n c (fun i => x i)) hi
    have hO : embed n (P.spec.outputClass t) (fun i => y i) =
        embed n (P.spec.source m) (fun i => y i) :=
      congrArg (fun c => embed n c (fun i => y i)) ho
    unfold outputs
    rw [hI,hO]
    have he : (P.queries n).orient (P.weights n W) t = (P.weights n W m).transpose := by
      simp [Queries.orient,queries,ht,m]
    rw [he]
    have hA : (P.weights n W m).transpose = Matrix.of (fun i j : Coord n =>
        if hi : i.1 = P.spec.source m then
          if hj : j.1 = P.spec.target m then σ*matrix P.spec W m (hj ▸ j.2) (hi ▸ i.2)
          else 0 else 0) := by
      funext i j
      change P.weights n W m j i = _
      by_cases hi : i.1 = P.spec.source m <;>
        by_cases hj : j.1 = P.spec.target m <;> simp [weights,hi,hj,σ,matrix]
    rw [hA]
    calc
      _ = embed n (P.spec.source m) (fun i => σ*∑ j, matrix P.spec W m j i*x j) :=
        mv_width_block n (P.spec.target m) (P.spec.source m) (fun i j => matrix P.spec W m j i)
          (fun i => x i) σ
      _ = _ := by
        apply congrArg (embed n (P.spec.source m))
        funext i
        unfold y
        rw [execute,Fin.snoc_last]
        simp only [next,ht,if_true]
        rw [Programs.eg_of_lt _ i]
        simp [Ops.linearT_apply,σ,m,x,mul_comm]

/-- First t outputs and fresh auxiliary vectors, in the enlarged observation filtration. -/
def observations (W : WIdx P.spec n → ℝ) (ξ : ℕ → Vec (Coord n)) (t : ℕ) :
    Fin t → Vec (Coord n) × Vec (Coord n) :=
  fun i => (P.outputs n W i, ξ i)

/-- The canonical product space of the shipped weights and the auxiliary output rows. -/
abbrev Sample := (WIdx P.spec n → ℝ) × (Fin P.T → Coord n → ℝ)

/-- Standard Gaussians before output-class masking. -/
def sampleLaw : Measure (P.Sample n) :=
  (law P.spec n).prod (Measure.pi fun _ : Fin P.T => Measure.pi fun _ : Coord n => gaussianReal 0 1)

/-- Extra Gaussian rows on the query's output class. -/
def noise (x : P.Sample n) (t : ℕ) : Vec (Coord n) :=
  if ht : t < P.T then embed n (P.spec.outputClass t) (fun i => x.2 ⟨t, ht⟩ ⟨_, i⟩) else 0

/-- Innovation in the enlarged execution. -/
def G (x : P.Sample n) (t : ℕ) : Vec (Coord n) :=
  (P.queries n).innovation (P.weights n x.1) (P.inputs n x.1) (P.noise n x) t

/-- Joint law (⋆ₜ) of observations and residuals before and after replacing the weights. -/
def ResidualEq (t : ℕ) : Prop :=
  let μ := (P.sampleLaw n).prod (law P.spec n)
  let O := fun x : P.Sample n × (WIdx P.spec n → ℝ) =>
    P.observations n x.1.1 (P.noise n x.1) t
  let residual := fun (x : P.Sample n) W m =>
    (P.queries n).residual (P.inputs n x.1) t m (P.weights n W m)
  μ.map (fun x => (O x, residual x.1 x.1.1)) =
    μ.map (fun x => (O x, residual x.1 x.2))

/-- The empty transcript leaves both independent copies unobserved. -/
theorem residual_zero : P.ResidualEq n 0 := by
  let μ := (P.sampleLaw n).prod (law P.spec n)
  let F (W : WIdx P.spec n → ℝ) :
      (Fin 0 → Vec (Coord n) × Vec (Coord n)) ×
        (Fin P.spec.M → Matrix (Coord n) (Coord n) ℝ) :=
    (Fin.elim0, P.weights n W)
  have hw : Measurable (fun W => P.weights n W) := by
    refine Measurable.of_eval fun m => Measurable.of_eval fun i => Measurable.of_eval fun j => ?_
    simp only [weights, Matrix.of_apply]
    split_ifs
    all_goals fun_prop
  have hF : Measurable F := measurable_const.prodMk hw
  have hfirst : (P.sampleLaw n).map Prod.fst = law P.spec n := by
    unfold sampleLaw
    exact measurePreserving_fst.map_eq
  have hleft : μ.map (Prod.fst ∘ Prod.fst) = law P.spec n := by
    rw [← Measure.map_map measurable_fst measurable_fst, measurePreserving_fst.map_eq, hfirst]
  have hright : μ.map Prod.snd = law P.spec n := by
    letI : IsProbabilityMeasure (P.sampleLaw n) := by unfold sampleLaw; infer_instance
    exact measurePreserving_snd.map_eq
  unfold ResidualEq
  have h₁ : (fun x : P.Sample n × (WIdx P.spec n → ℝ) =>
      (P.observations n x.1.1 (P.noise n x.1) 0,
        fun m => (P.queries n).residual (P.inputs n x.1.1) 0 m (P.weights n x.1.1 m))) =
        F ∘ (fun x => x.1.1) := by
    funext x
    apply Prod.ext (Subsingleton.elim _ _)
    simp [F, Queries.residual]
  have h₂ : (fun x : P.Sample n × (WIdx P.spec n → ℝ) =>
      (P.observations n x.1.1 (P.noise n x.1) 0,
        fun m => (P.queries n).residual (P.inputs n x.1.1) 0 m (P.weights n x.2 m))) =
        F ∘ Prod.snd := by
    funext x
    apply Prod.ext (Subsingleton.elim _ _)
    simp [F, Queries.residual]
  dsimp only
  rw [h₁, h₂]
  change μ.map (F ∘ (Prod.fst ∘ Prod.fst)) = μ.map (F ∘ Prod.snd)
  rw [← Measure.map_map hF (measurable_fst.comp measurable_fst),
    ← Measure.map_map hF measurable_snd, hleft, hright]

/-- Conditioning induction step: the new observed and unobserved components are Frobenius-orthogonal. -/
theorem residual_step (p q : ℕ) (hp : P.Valid p q) (hn : ∀ c, 0 < n c) (t : ℕ) (ht : t < P.T)
    (hprev : P.ResidualEq n t) : P.ResidualEq n (t+1) := by
  sorry

/-- Conditioning induction (⋆ₜ), simultaneously for every underlying rectangular matrix. -/
theorem residual_law (p q : ℕ) (hp : P.Valid p q) (hn : ∀ c, 0 < n c) (t : ℕ) (ht : t ≤ P.T) :
    P.ResidualEq n t := by
  induction t with
  | zero => exact P.residual_zero n
  | succ t ih =>
    have ht' : t < P.T := Nat.lt_of_succ_le ht
    exact P.residual_step n p q hp hn t ht' (ih ht'.le)

/-- Innovations are Borel functions of the enlarged transcript, so the innovation filtration is smaller. -/
theorem innovation_observed (p q : ℕ) (hp : P.Valid p q) (t : Fin P.T) :
    ∃ f : (Fin (t.val+1) → Vec (Coord n) × Vec (Coord n)) → Vec (Coord n),
      Measurable f ∧ ∀ x, P.G n x t = f (P.observations n x.1 (P.noise n x) (t.val+1)) := by
  sorry

/-- The exact Gaussian innovations are independent of the entire observed prefix. -/
theorem innovation_law (p q : ℕ) (hp : P.Valid p q) (hn : ∀ c, 0 < n c)
    (hr : ∀ t ≤ P.T, P.ResidualEq n t)
    (t : Fin P.T) :
    let c := P.spec.outputClass t
    let g := fun x : P.Sample n => fun i : Fin (n c) => (P.G n x t).ofLp ⟨c, i⟩
    Measurable g ∧ (P.sampleLaw n).map g = (Measure.pi fun _ : Fin (n c) => gaussianReal 0 1) ∧
      IndepFun g (fun x => P.observations n x.1 (P.noise n x) t) (P.sampleLaw n) := by
  sorry

end Program
end TensorEngine.VardimReal.BetaStar
