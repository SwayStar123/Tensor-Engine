import TensorEngine.Proofs.TopKLimit.MoeFrozenGaussianClt.Core
import TensorEngine.Proofs.Programs.Initial.Law

open MeasureTheory Filter Topology
noncomputable section
namespace TensorEngine.TopKLimit.B6
open Programs

abbrev Key (T B N : ℕ) := Hist (T+1) B N × Fin (T+1) × Fin B × Fin N
abbrev Col (N : ℕ) := ∀ n, MoeW N n → Vec n

def mean {N} (x : Col N) (n) (w : MoeW N n) := (∑ i, x n w i) / n

/-- Scalar-only primitives: e.g. a gate evaluated on a vector of *logits*, not 1/D on a
free denominator (the latter would be singular at zero). -/
def ScalarSmooth {k} (f : Vec k → ℝ) : Prop :=
  Differentiable ℝ f ∧ ∀ s, ∃ δ > 0, ∃ L : ℝ, ∀ x ∈ Metric.ball s δ, ∀ y ∈ Metric.ball s δ, ‖fderiv ℝ f x - fderiv ℝ f y‖ ≤ L * ‖x-y‖

/-- P420 Astra §2, regularity of tape expressions [M]. Composition uses polynomial
growth of the inner row and its derivative, obtained by anchoring at row zero on the scalar ball. -/
lemma regular_map {f : Slot} (hf : Regular f) {g dg : ℝ → ℝ} (hg : C11W g dg) :
    Regular (fun k s z => g (f k s z)) := by
  sorry

/-- P420 Astra §2, product and sum rule [S]. Polynomial envelopes absorb the two values
and derivatives on the same local scalar ball; this is also the backward-product rule. -/
lemma regular_arithmetic {f g : Slot} (hf : Regular f) (hg : Regular g) :
    Regular (fun k s z => f k s z * g k s z) ∧ Regular (fun k s z => f k s z + g k s z) := by
  sorry

/-- P420 Astra §2, scalar localization [S]. A scalar function of stored moments,
broadcast to every row, needs *no* global polynomial growth in those moments. -/
lemma regular_scalar (f : (k : ℕ) → Vec k → ℝ) (hf : ∀ k, ScalarSmooth (f k)) :
    Regular (fun k s _ => f k s) := by
  sorry

/-- Syntax by denotation; in particular a statistic instruction can only use *averages*
as scalar arguments. Each matrix constructor refers to a named matrix of the common draw. -/
inductive Writable (N : ℕ) : Col N → Prop where
  | const (a : ℝ) : Writable N (fun _ _ _ => a)
  | input (l : Fin 2) : Writable N (fun _ w i => wU w i l)
  | router (e : Fin N) : Writable N (fun _ w => wQ w e)
  | readout : Writable N (fun _ w => wv w)
  | scaleMap {g dg : ℝ → ℝ} (hg : C11W g dg) {x} (hx : Writable N x) :
      Writable N (fun n w i => g (x n w i))
  | add {x y} (hx : Writable N x) (hy : Writable N y) :
      Writable N (fun n w i => x n w i + y n w i)
  | mul {x y} (hx : Writable N x) (hy : Writable N y) :
      Writable N (fun n w i => x n w i * y n w i)
  | stat {k} (f : Vec k → ℝ) (hf : ScalarSmooth f) {x : Fin k → Col N}
      (hx : ∀ a, Writable N (x a)) :
      Writable N (fun n w _ => f (fun a => mean (x a) n w))
  | query (second tr : Bool) (e : Fin N) {x} (hx : Writable N x) :
      Writable N (fun n w =>
        let A := if second then wW2 w e else wW w e
        (if tr then Ops.linearT else Ops.linear) (1 / Real.sqrt n) A (x n w))

/-- Compilability of a trained state. Square weights only occur by their action in
either orientation; demanding writable *entries* would not justify a NETSOR encoding. -/
def Represents {N} (θ : ∀ n, MoeW N n → MoeW N n) : Prop :=
  (∀ l, Writable N (fun n w i => wU (θ n w) i l)) ∧
  (∀ e, Writable N (fun n w => wQ (θ n w) e)) ∧
  Writable N (fun n w => wv (θ n w)) ∧
  ∀ (second tr : Bool) (e : Fin N) (x : Col N), Writable N x →
      Writable N (fun n w =>
        let A := if second then wW2 (θ n w) e else wW (θ n w) e
        (if tr then Ops.linearT else Ops.linear) (1 / Real.sqrt n) A (x n w))

/-- Astra §2, common initialization [S]. The untrained state has writable seed
columns and Gaussian matrix actions directly by the constructors. -/
lemma init_represents (N) : Represents (N := N) (fun _ w => w) := by
  sorry

/-- Astra §2, scalar regularity [M]. Both gate and gate-gradient prefactors are locally
C¹,¹ as functions of logits; outside S (including S empty) no reciprocal is needed. -/
lemma gate_regular {N} {φ dφ ddφ : ℝ → ℝ} (h : C11W φ dφ) (h' : C11W dφ ddφ)
    (hp : ∀ z, 0 < φ z) (S : Finset (Fin N)) (e : Fin N) (grad : Bool) :
    ScalarSmooth (fun x : Vec N => if e ∈ S then
      (if grad then dφ (x e) else φ (x e)) / ∑ j ∈ S, φ (x j) else 0) := by
  sorry

/-- Astra §2 last display [S]. Acting with a sum of normalized outer products uses
only row columns and empirical inner products. Transposition exchanges d and h. -/
lemma outer_action {n B : ℕ} (d h : Fin B → Vec n) (x : Vec n) (c : Fin B → ℝ) (tr : Bool) :
    (if tr then Ops.linearT else Ops.linear) 1
        (fun i j => (∑ b, c b * d b i * h b j) / n) x =
      fun i => ∑ b, c b * (if tr then h b i else d b i) *
        ((∑ j, (if tr then d b j else h b j) * x j) / n) := by
  sorry

variable {N B T : ℕ} {act dact ddact φ dφ ddφ : ℝ → ℝ} {dl ddl : Fin B → ℝ → ℝ}

/-- The factor vectors in the two normalized SGD updates, prior to summing over tokens.
The loss derivative is already included in δ2 and in the W2 output-side factor. -/
def gradFactors {N n} (act dact φ : ℝ → ℝ) (S : Finset (Fin N)) (x : Fin 2 → ℝ)
    (dl : ℝ → ℝ) (w : MoeW N n) (second : Bool) (e : Fin N) : Vec n × Vec n :=
  let c := 1 / (n:ℝ)
  let χ := dl (moeOut act φ c S w x)
  if second then
    (fun i => χ * moeGate act φ c S w x e * wv w i, fun j => act (moeH2 act w x e j))
  else
    (moeDelta2 act dact φ c S w x χ e, moeH act w x)

/-- Astra §2, forward/backward columns [M]. Both gradient factors are writable:
gate_regular on averages only, pointwise forward activation and derivative, same W2 transpose. -/
lemma factors_writable (hs : MoeSmooth act dact ddact φ dφ ddφ) {l l' : ℝ → ℝ}
    (hl : C11W l l') {θ : ∀ n, MoeW N n → MoeW N n} (hw : Represents θ)
    (S : Finset (Fin N)) (x : Fin 2 → ℝ) (second : Bool) (e : Fin N) :
    Writable N (fun n w => (gradFactors act dact φ S x l (θ n w) second e).1) ∧
    Writable N (fun n w => (gradFactors act dact φ S x l (θ n w) second e).2) := by
  sorry

/-- Astra §2, vector SGD update [M]. The rescaled U, Q and v increments are finite sums
of products of writable columns. In δh use the *trained* transpose action from Represents. -/
lemma vector_step (hs : MoeSmooth act dact ddact φ dφ ddφ) (hl : ∀ b, C11W (dl b) (ddl b))
    (η : ℝ) (xs : Fin B → Fin 2 → ℝ) (S : Fin B → Finset (Fin N))
    {θ : ∀ n, MoeW N n → MoeW N n} (hw : Represents θ) :
    let θnew := fun (n : ℕ) w => moeSgdStep act dact φ dφ (1/(n:ℝ)) η dl xs S (θ n w)
    (∀ l, Writable N (fun n w i => wU (θnew n w) i l)) ∧
    (∀ e, Writable N (fun n w => wQ (θnew n w) e)) ∧ Writable N (fun n w => wv (θnew n w)) := by
  sorry

/-- Astra §2, trained-network bridge [M]. Substitute the held-gate forward/backward
columns into moeBatchGrad; outer_action absorbs η n/(n√n) and the query's 1/√n. -/
lemma step_represents (hs : MoeSmooth act dact ddact φ dφ ddφ) (hl : ∀ b, C11W (dl b) (ddl b))
    (η : ℝ) (xs : Fin B → Fin 2 → ℝ) (S : Fin B → Finset (Fin N))
    {θ : ∀ n, MoeW N n → MoeW N n} (hw : Represents θ) :
    Represents (fun n w => moeSgdStep act dact φ dφ (1/(n:ℝ)) η dl xs S (θ n w)) := by
  sorry

/-- Astra §2, output test [S]. The logit is a single empirical product (no routing
test). Induct separately with step_represents, retaining the common free variable w. -/
lemma logit_columns (hs : MoeSmooth act dact ddact φ dφ ddφ) (hl : ∀ b, C11W (dl b) (ddl b))
    (η : ℝ) (xs : Fin B → Fin 2 → ℝ) :
    ∃ x : Key T B N → Col N, (∀ a, Writable N (x a)) ∧ ∀ i n w,
      mean (x i) n w = frozenLogit act dact φ dφ η dl xs w i := by
  sorry

/-- Fixed ordering for physical labels: W_e,W2_e then the dummy matrices for U,Q,v. -/
abbrev MatCount (N : ℕ) := (N+N) + (2+N+1)

def unpack {N n} (w : Idx (MatCount N) n → ℝ) : MoeW N n :=
  let v := IV.xiOf (M := N+N) (d := 2+N+1) w
  let A := IV.restr (M := N+N) (d := 2+N+1) w
  (fun i l => v i ⟨l, by omega⟩,
   fun e i => v i ⟨2 + (e : ℕ), by omega⟩,
   fun e => blk A (Fin.castAdd N e),
   fun e => blk A (Fin.natAdd N e),
   fun i => v i (Fin.last (2+N)))

/-- Astra §2, law of the concatenation [M]. Reindex IV.map_encSplit with identity
row covariance into U,Q,W,W2,v; at n=0 all the columns and matrices are empty. -/
lemma unpack_law (N n : ℕ) : (matsLaw (MatCount N) n).map unpack = moeLaw N n := by
  sorry

/-- Transfer a draw by relabeling its matrix count; no independent copy is introduced. -/
def packDraw (p : Tape) {N} (h : p.M = MatCount N) (n) (w : p.Draw n) : MoeW N n :=
  unpack (fun a => w (Fin.cast h.symm a.1, a.2))

/-- Use a common physical indexing even when two compiled tapes have different lengths. -/
structure Physical (N : ℕ) extends Tape where
  labels : M = MatCount N

def Physical.draw (p : Physical N) {n : ℕ} (w : Idx (MatCount N) n → ℝ) : p.toTape.Draw n :=
  fun a => w (Fin.cast p.labels a.1, a.2)

def Physical.row (p : Physical N) (n : ℕ) (w : Idx (MatCount N) n → ℝ) (i : Fin n) : Vec p.K :=
  GenX.gvarsT p.mat p.tr (GenX.xM (fun _ => 1) p.φ p.ψ) n p.K (p.draw w) i

/-- Embedding the useful slots preserves both kinds of register. No equality in law in
this invariant: the two computations read precisely the same unreindexed physical draw. -/
def Preserves (p q : Physical N) (ι : Fin p.K → Fin q.K) : Prop :=
  ∀ n w j, q.toTape.live n (q.draw w) (ι j) = p.toTape.live n (p.draw w) j ∧
    ∀ i, q.row n w i (ι j) = p.row n w i j

/-- Coordinate selection is contractive in the row and scalar sup norms. -/
private def selectCLM {k a : ℕ} (e : Fin a → Fin k) : Vec k →L[ℝ] Vec a :=
  ContinuousLinearMap.pi fun i => ContinuousLinearMap.proj (e i)

private lemma norm_selectCLM {k a : ℕ} (e : Fin a → Fin k) (v : Vec k) :
    ‖selectCLM e v‖ ≤ ‖v‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg v)).2 fun i => norm_le_pi_norm v (e i)

/-- Pulling a primitive back by separate scalar and row selections preserves its bounds. -/
private lemma regular_select {f : Slot} (hf : Regular f) {k a : ℕ}
    (e : Fin a → Fin k) (s : Vec k) :
    let F := fun x : Vec k × Vec k => f a (fun c => x.1 (e c)) (fun c => x.2 (e c))
    ∃ δ > 0, ∃ C : ℝ, ∃ p : ℕ,
      ∀ x y : Vec k × Vec k, ‖x.1 - s‖ < δ → ‖y.1 - s‖ < δ →
      DifferentiableAt ℝ F x ∧
      ‖fderiv ℝ F x - fderiv ℝ F y‖ ≤ C * (1 + ‖x.2‖ + ‖y.2‖)^p * ‖x - y‖ := by
  let L := selectCLM e
  let P := L.prodMap L
  let g := Function.uncurry (f a)
  change ∃ δ > 0, ∃ C : ℝ, ∃ p : ℕ,
    ∀ x y : Vec k × Vec k, ‖x.1 - s‖ < δ → ‖y.1 - s‖ < δ →
    DifferentiableAt ℝ (g ∘ P) x ∧
    ‖fderiv ℝ (g ∘ P) x - fderiv ℝ (g ∘ P) y‖ ≤ C * (1 + ‖x.2‖ + ‖y.2‖)^p * ‖x-y‖
  have hP (v : Vec k × Vec k) : ‖P v‖ ≤ ‖v‖ :=
    max_le_max (norm_selectCLM e v.1) (norm_selectCLM e v.2)
  have hPn : ‖P‖ ≤ 1 :=
    ContinuousLinearMap.opNorm_le_bound _ zero_le_one fun v => by simpa using hP v
  obtain ⟨δ, hδ, C, d, h⟩ := hf a (L s)
  refine ⟨δ, hδ, max C 0, d, fun x y hx hy => ?_⟩
  have hs (v : Vec k × Vec k) (hv : ‖v.1 - s‖ < δ) : ‖(P v).1 - L s‖ < δ := by
    change ‖L v.1 - L s‖ < δ
    rw [← map_sub]
    exact (norm_selectCLM e _).trans_lt hv
  obtain ⟨hdx, hxy⟩ := h (P x) (P y) (hs x hx) (hs y hy)
  have hdy := (h (P y) (P y) (hs y hy) (hs y hy)).1
  refine ⟨hdx.comp x P.differentiableAt, ?_⟩
  rw [fderiv_comp x hdx P.differentiableAt, fderiv_comp y hdy P.differentiableAt,
    P.fderiv, P.fderiv, ← ContinuousLinearMap.sub_comp]
  calc
    _ ≤ ‖fderiv ℝ g (P x) - fderiv ℝ g (P y)‖ * ‖P‖ :=
      ContinuousLinearMap.opNorm_comp_le _ _
    _ ≤ ‖fderiv ℝ g (P x) - fderiv ℝ g (P y)‖ := by
      simpa using mul_le_mul_of_nonneg_left hPn (norm_nonneg _)
    _ ≤ C * (1 + ‖(P x).2‖ + ‖(P y).2‖)^d * ‖P x - P y‖ := hxy
    _ ≤ max C 0 * (1 + ‖x.2‖ + ‖y.2‖)^d * ‖x-y‖ := by
      rw [← map_sub]
      gcongr
      · exact le_max_left _ _
      · exact norm_selectCLM e x.2
      · exact norm_selectCLM e y.2
      · exact hP (x-y)

section Join
variable {m : ℕ} (p : Fin m → Physical N)

private abbrev joinArity := ∑ a, (p a).K

private abbrev joinIndex (a : Fin m) (j : Fin (p a).K) : Fin (joinArity p) :=
  finSigmaFinEquiv ⟨a, j⟩

private lemma joinIndex_lt (a : Fin m) {b j : Fin (p a).K} (h : b < j) :
    joinIndex p a b < joinIndex p a j := by
  change (joinIndex p a b : ℕ) < (joinIndex p a j : ℕ)
  change (b : ℕ) < (j : ℕ) at h
  simpa only [finSigmaFinEquiv_apply, Nat.add_lt_add_iff_left] using h

/-- Select the earlier registers of this block from the global prefix. -/
private def joinPrefix (a : Fin m) (j : Fin (p a).K) (c : Fin (j : ℕ)) :
    Fin (joinIndex p a j : ℕ) :=
  ⟨joinIndex p a ⟨c, c.isLt.trans j.isLt⟩, joinIndex_lt p a c.isLt⟩

private abbrev joinBlock := (a : Fin m) × Fin (p a).K

private def joinLookup (k : Fin (joinArity p)) : joinBlock p :=
  finSigmaFinEquiv.symm k

private lemma joinLookup_at (a : Fin m) (j : Fin (p a).K) :
    joinLookup p ⟨joinIndex p a j, (joinIndex p a j).isLt⟩ = ⟨a, j⟩ :=
  finSigmaFinEquiv.symm_apply_apply _

private def joinSlotEval (f : Fin m → Slot) {k : ℕ} (aj : joinBlock p)
    (h : (joinIndex p aj.1 aj.2 : ℕ) = k) (s z : Vec k) : ℝ :=
  let e (c : Fin (aj.2 : ℕ)) := Fin.cast h (joinPrefix p aj.1 aj.2 c)
  f aj.1 aj.2 (fun c => s (e c)) (fun c => z (e c))

private def joinSlot (f : Fin m → Slot) : Slot := fun k s z =>
  if h : k < joinArity p then
    joinSlotEval p f (joinLookup p ⟨k, h⟩)
      (congrArg Fin.val (finSigmaFinEquiv.apply_symm_apply ⟨k, h⟩)) s z
  else 0

private lemma regular_joinSlot (f : Fin m → Slot) (hf : ∀ a, Regular (f a)) :
    Regular (joinSlot p f) := by
  intro k s
  by_cases hk : k < joinArity p
  · simp only [joinSlot, dite_eq_left hk, joinSlotEval, Function.uncurry_def]
    exact regular_select (hf _) _ s
  · simp only [joinSlot, dite_eq_right hk, Function.uncurry_def]
    refine ⟨1, zero_lt_one, 0, 0, fun x y _ _ => ?_⟩
    simp

private lemma joinSlot_at (f : Fin m → Slot) (a : Fin m) (j : Fin (p a).K)
    (s z : Vec (joinIndex p a j : ℕ)) :
    joinSlot p f (joinIndex p a j) s z =
      f a j (fun c => s (joinPrefix p a j c)) (fun c => z (joinPrefix p a j c)) := by
  rw [joinSlot, dite_eq_left (joinIndex p a j).isLt]
  have eval (aj : joinBlock p) (h : (joinIndex p aj.1 aj.2 : ℕ) = (joinIndex p a j : ℕ))
      (ha : aj = ⟨a, j⟩) :
      joinSlotEval p f aj h s z =
        f a j (fun c => s (joinPrefix p a j c)) (fun c => z (joinPrefix p a j c)) := by
    subst aj
    rfl
  exact eval _ _ (joinLookup_at p a j)

/-- Concatenate the blocks, with zero instructions past the last block. -/
private def joined : Physical N where
  M := MatCount N
  K := joinArity p
  labels := rfl
  mat k := if h : k < joinArity p then
      let aj := joinLookup p ⟨k, h⟩
      Fin.cast (p aj.1).labels ((p aj.1).mat aj.2)
    else ⟨0, by
      change 0 < (N+N) + (2+N+1)
      omega⟩
  tr k := if h : k < joinArity p then
      let aj := joinLookup p ⟨k, h⟩
      (p aj.1).tr aj.2
    else false
  φ := joinSlot p fun a => (p a).φ
  ψ := joinSlot p fun a => (p a).ψ
  regφ := regular_joinSlot p _ fun a => (p a).regφ
  regψ := regular_joinSlot p _ fun a => (p a).regψ

private lemma joined_mat (a : Fin m) (j : Fin (p a).K) :
    (joined p).mat (joinIndex p a j) = Fin.cast (p a).labels ((p a).mat j) := by
  simp only [joined, dite_eq_left (joinIndex p a j).isLt]
  exact congrArg (fun aj : joinBlock p => Fin.cast (p aj.1).labels ((p aj.1).mat aj.2))
    (joinLookup_at p a j)

private lemma joined_tr (a : Fin m) (j : Fin (p a).K) :
    (joined p).tr (joinIndex p a j) = (p a).tr j := by
  simp only [joined, dite_eq_left (joinIndex p a j).isLt]
  exact congrArg (fun aj : joinBlock p => (p aj.1).tr aj.2) (joinLookup_at p a j)

/-- A row register is the matrix action at its own stage, read at the final horizon. -/
private lemma physical_row_eq (q : Physical N) (n : ℕ) (w : Idx (MatCount N) n → ℝ)
    (j : Fin q.K) (i : Fin n) :
    let x := GenX.xin (GenX.xM (fun _ => 1) q.φ q.ψ) (q.row n w) j
    let W := blk (q.draw w) (q.mat j)
    q.row n w i j =
      (if q.tr j then Ops.linearT (1 / Real.sqrt n) W x else Ops.linear (1 / Real.sqrt n) W x) i := by
  let X : GenX.InMap := GenX.xM (fun _ => 1) q.φ q.ψ
  have hj : (j : ℕ) + 1 ≤ q.K := j.isLt
  have hrow := congrFun (congrFun (GenX.gvarsT_restrictD q.mat q.tr X hj (q.draw w)) i)
    (Fin.last (j : ℕ))
  change q.row n w i j = _ at hrow
  rw [hrow]
  simp only [GenX.gvarsT, Fin.snoc_last]
  rw [← GenX.xin_gvarsT_stage q.mat q.tr X le_rfl j.isLt.le (q.draw w)]
  rfl

private lemma joined_preserves (a : Fin m) : Preserves (p a) (joined p) (joinIndex p a) := by
  intro n w
  have wf : WellFounded (fun b j : Fin (p a).K => b < j) :=
    (measure (fun j : Fin (p a).K => j.val)).wf
  intro j
  induction j using wf.induction with
  | h j ih =>
    let q := joined p
    let r := p a
    let t : Fin q.K := joinIndex p a j
    have ht : (t : ℕ) ≤ q.K := t.isLt.le
    have hj : (j : ℕ) ≤ r.K := j.isLt.le
    have hm : (fun c : Fin (j : ℕ) =>
        GenX.momF q.ψ (q.row n w) (joinPrefix p a j c)) =
        fun c : Fin (j : ℕ) => GenX.momF r.ψ (r.row n w) c := by
      funext c
      exact (ih ⟨c, c.isLt.trans j.isLt⟩ c.isLt).1
    have hg (i : Fin n) :
        (fun c : Fin (j : ℕ) => q.row n w i (Fin.castLE t.isLt.le (joinPrefix p a j c))) =
          fun c : Fin (j : ℕ) => r.row n w i (Fin.castLE j.isLt.le c) := by
      funext c
      exact (ih ⟨c, c.isLt.trans j.isLt⟩ c.isLt).2 i
    constructor
    · change GenX.momF q.ψ (q.row n w) t = GenX.momF r.ψ (r.row n w) j
      rw [GenX.momF_eq q.ψ (q.row n w) t, GenX.momF_eq r.ψ (r.row n w) j,
        dite_eq_left ht, dite_eq_left hj]
      congr 1
      refine Finset.sum_congr rfl fun i _ => ?_
      change joinSlot p (fun a => (p a).ψ) t _ _ = _
      rw [joinSlot_at, hm, hg i]
    · have hx : GenX.xin (GenX.xM (fun _ => 1) q.φ q.ψ) (q.row n w) t =
          GenX.xin (GenX.xM (fun _ => 1) r.φ r.ψ) (r.row n w) j := by
        funext i
        rw [GenX.xin_xM (fun _ => 1) q.φ q.ψ (q.row n w) ht i,
          GenX.xin_xM (fun _ => 1) r.φ r.ψ (r.row n w) hj i]
        change 1 * joinSlot p (fun a => (p a).φ) t _ _ = _
        rw [joinSlot_at, hm, hg i]
      intro i
      change q.row n w i t = r.row n w i j
      rw [physical_row_eq q n w t i, physical_row_eq r n w j i]
      have htr : q.tr t = r.tr j := joined_tr p a j
      have hW : blk (q.draw w) (q.mat t) = blk (r.draw w) (r.mat j) := by
        have hmat : q.mat t = Fin.cast r.labels (r.mat j) := joined_mat p a j
        rw [hmat]
        rfl
      rw [htr, hW, hx]

end Join

/-- Astra §2, concatenate queries [M]. Reindex each subprogram to read just its earlier
local slots, never shifting a matrix label. gvarsT and momF induction gives Preserves. -/
lemma join_tapes {I : Type} [Fintype I] (p : I → Physical N) :
    ∃ (q : Physical N) (ι : (a : I) → Fin (p a).K → Fin q.K), ∀ a, Preserves (p a) q (ι a) := by
  let e := Fintype.equivFin I
  let r : Fin (Fintype.card I) → Physical N := fun a => p (e.symm a)
  have transport (u v q : Physical N) (h : u = v) (ι : Fin u.K → Fin q.K)
      (hp : Preserves u q ι) :
      Preserves v q (fun j => ι (Fin.cast (congrArg (fun t => t.K) h.symm) j)) := by
    subst v
    exact hp
  have h (a : I) : r (e a) = p a := congrArg p (e.symm_apply_apply a)
  exact ⟨joined r, fun a j => joinIndex r (e a) (Fin.cast (congrArg (fun t => t.K) (h a).symm) j),
    fun a => transport _ _ _ (h a) _ (joined_preserves r (e a))⟩

/-- Astra §2, compile one expression [M]. The strengthened induction returns a regular
row decoder as well as a mean slot: combine child tapes by join_tapes, then append the node. -/
lemma lower_one (x : Col N) (hx : Writable N x) :
    ∃ (p : Physical N) (j : Fin p.K) (decode : Slot), Regular decode ∧
      (∀ n w i, decode p.K (p.toTape.live n (p.draw w)) (p.row n w i) = x n (unpack w) i) ∧
      ∀ n w, p.toTape.live n (p.draw w) j = mean x n (unpack w) := by
  sorry

/-- Astra §2, postorder lowering [S]. Apply lower_one to each logit column, then join_tapes.
Read the recorded mean slots; the base slots in lower_one are IV.gvarsT_enc_init. -/
lemma lower_columns {I : Type} [Fintype I] (x : I → Col N) (hx : ∀ i, Writable N (x i)) :
    ∃ (p : Tape) (out : I → Fin p.K) (h : p.M = MatCount N),
      ∀ n w i, p.live n w (out i) = mean (x i) n (packDraw p h n w) := by
  sorry

/-- Astra §2, finite transcript compiler [S]. Postorder all expression trees, reserving
moment slots for averages and the same physical labels for every query on every branch. -/
lemma compile_columns {I : Type} [Fintype I] (x : I → Col N) (hx : ∀ i, Writable N (x i)) :
    ∃ (p : Tape) (out : I → Fin p.K) (pack : ∀ n, p.Draw n → MoeW N n),
      (∀ n, Measurable (pack n)) ∧ (∀ n, (p.law n).map (pack n) = moeLaw N n) ∧
      ∀ n w i, p.live n w (out i) = mean (x i) n (pack n w) := by
  sorry

/-- Astra §2 eq. (7), output projection [M]. Select the named moments, push through
the init-law equality, and take a square PSD factor on I even if the readout is rectangular. -/
lemma project_field {I : Type} [Fintype I] (p : Tape) (out : I → Fin p.K)
    (pack : ∀ n, p.Draw n → MoeW N n) (hm : ∀ n, Measurable (pack n))
    (hp : ∀ n, (p.law n).map (pack n) = moeLaw N n)
    (F : ∀ n, MoeW N n → I → ℝ) (hF : ∀ n, Measurable (F n))
    (he : ∀ n w i, p.live n w (out i) = F n (pack n w) i)
    {R} (hc : InLawTo p.law (p.fine p.live) (gaussLaw R)) :
    ∃ S : I → I → ℝ, InLawTo (fun n => moeLaw N n)
      (fun n w i => Real.sqrt n * (F n w i - p.star (out i))) (gaussLaw S) := by
  sorry

/-- Astra §2, measurability [S]. Frozen selections are constants; all primitives are
Borel, including Lean's totalized division on an empty set. -/
lemma measurable_field (hs : MoeSmooth act dact ddact φ dφ ddφ) (hl : ∀ b, C11W (dl b) (ddl b))
    (η : ℝ) (xs : Fin B → Fin 2 → ℝ) (n : ℕ) :
    Measurable (fun (w : MoeW N n) (i : Key T B N) => frozenLogit act dact φ dφ η dl xs w i) := by
  sorry
end TensorEngine.TopKLimit.B6
