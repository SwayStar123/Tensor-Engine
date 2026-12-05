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

/-- Astra §2, concatenate queries [M]. Reindex each subprogram to read just its earlier
local slots, never shifting a matrix label. gvarsT and momF induction gives Preserves. -/
lemma join_tapes {I : Type} [Fintype I] (p : I → Physical N) :
    ∃ (q : Physical N) (ι : (a : I) → Fin (p a).K → Fin q.K), ∀ a, Preserves (p a) q (ι a) := by
  sorry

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
