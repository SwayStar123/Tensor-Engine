import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Measure.Prod
import Mathlib.Data.List.Induction
import Mathlib.Algebra.Group.Hom.Instances
import TensorEngine.Core.InitActions

/-! Two evaluations, before and after the same simultaneous flip. A is the additive
group of real tensors (pad layouts into a common space). The fixed layout supplies
additive maps for gathers, scatters, zero padding, Cat, sums and means; a biadditive
map for the sum of products at the bound coordinates. This is real arithmetic on
the defined domain, not a rule for multiplying infinities or an IEEE exactness claim.
A condition selects two complementary projections. Arbitrary functions include
the non-linear reductions; draws are coupled and moving buffers are opaque. -/

namespace TensorEngine.Core.InitActions
open Scalar
open TensorEngine.Core.Interval (Parity)

variable {A : Type} [AddCommGroup A]

abbrev Pair (A : Type) := Bool → A
abbrev Tape (A : Type) := Array (Pair A)

def val (v : Tape A) (i : Nat) : Pair A := v[i]?.getD 0

def Holds (p : Parity) (x : Pair A) : Prop :=
  match p with
  | .zero => x false = 0 ∧ x true = 0
  | .even => x true = x false
  | .odd => x true = -x false
  | .unknown => True

def Valid (r : Row) (v : Tape A) := ∀ i, Holds (get r i) (val v i)

/-- A sum of images, one fixed additive map for each edge in order. -/
inductive Images (v : Tape A) : List Nat → Pair A → Prop
  | nil : Images v [] 0
  | cons {a i y} (f : A →+ A) (rest : Images v a y) :
    Images v (i :: a) (fun b => f (val v i b) + y b)

/-- Operational extension of the scalar program, one step at a time. State
    reads are drawn from the actual previous step in Prefix, not free ports. -/
def Runs (ports : Tape A) (s : Nat → Pair A) (v : Tape A) (x : Pair A) : Kernel → Prop
  | .port i => x = val ports i
  | .state => x = s v.size
  | .zero => x = 0
  | .linear a => Images v a x
  | .product i j => ∃ f : A →+ A →+ A, x = fun b => f (val v i b) (val v j b)
  | .select c i j => ∃ f g : A → A →+ A,
      x = fun b => f (val v c b) (val v i b) + g (val v c b) (val v j b)
  | .function a => ∃ f : List A → A, x = fun b => f (a.map fun j => val v j b)
  | .opaque => True

inductive Eval (ports : Tape A) (s : Nat → Pair A) : List Node → Tape A → Prop
  | nil : Eval ports s [] #[]
  | push {ns v x n} (before : Eval ports s ns v) (run : Runs ports s v x (kernel n)) :
    Eval ports s (ns ++ [n]) (v.push x)

/-- Every legal nonempty prefix, in traversal order (also for reverse scans).
    Allowing any of the loop nexts, and restarts, overapproximates nested bodies. -/
inductive Prefix (ports : Row) (ns : List Node) : Tape A → Prop
  | first {ins v} (h : Valid ports ins) (e : Eval ins 0 ns v) : Prefix ports ns v
  | more {ins s v w} (before : Prefix ports ns v)
      (step : ∀ i, s i = 0 ∨ ∃ j ∈ nexts ns, s i = val v j)
      (h : Valid ports ins) (e : Eval ins s ns w) : Prefix ports ns w

variable {p q : Parity} {x y : Pair A}

theorem Holds.add (h : Holds p x) (k : Holds q y) (f g : A →+ A) :
    Holds (p.add q) (fun b => f (x b) + g (y b)) := by
  cases p <;> cases q <;> simp_all [Holds, Parity.add, add_comm]

theorem Holds.mul (h : Holds p x) (k : Holds q y) (f : A →+ A →+ A) :
    Holds (p.mul q) (fun b => f (x b) (y b)) := by
  cases p <;> cases q <;> simp_all [Holds, Parity.mul]

theorem Holds.fixed (h : Holds p x) (e : p.isEven) : x true = x false := by
  cases p <;> simp_all [Holds, Parity.isEven]

theorem transfer_sound {ports r : Row} {ins v : Tape A} {s : Nat → Pair A} {k : Kernel}
    (inputs : Valid ports ins) (state : ∀ i, Holds p (s i)) (prior : Valid r v)
    (run : Runs ins s v x k) : Holds (transfer ports p r k) x := by
  cases k <;> simp only [Runs, transfer] at *
  case port i => exact run.symm ▸ inputs i
  case state => exact run.symm ▸ state _
  case zero => simp [run, Holds]
  case linear a =>
    induction run with
    | nil => simp [Holds]
    | @cons a i y f _ ih => exact (prior i).add ih f (AddMonoidHom.id A)
  case product i j =>
    obtain ⟨f,rfl⟩ := run
    exact (prior i).mul (prior j) f
  case select c i j =>
    obtain ⟨f,g,rfl⟩ := run
    split
    · rename_i e
      simpa only [Holds, (prior c).fixed e] using
        (prior i).add (prior j) (f (val v c false)) (g (val v c false))
    · trivial
  case function a =>
    obtain ⟨f,rfl⟩ := run
    unfold Parity.map
    split
    · rename_i e
      simp only [List.all_eq_true, List.mem_map, forall_exists_index, and_imp] at e
      exact congrArg f (List.map_congr_left fun j hj => (prior j).fixed (e _ j hj rfl))
    · trivial
  case «opaque» => trivial

theorem scan_sound {ports : Row} {ins v : Tape A} {s : Nat → Pair A} {ns}
    (inputs : Valid ports ins) (state : ∀ i, Holds p (s i)) (e : Eval ins s ns v) :
    (scan ports p ns).size = v.size ∧ Valid (scan ports p ns) v := by
  induction e with
  | nil => simp [Valid, scan, get, Holds]
  | @push ns v x n _ run ih =>
    obtain ⟨size, prior⟩ := ih
    have push : scan ports p (ns ++ [n]) =
        (scan ports p ns).push (transfer ports p (scan ports p ns) (kernel n)) := by
      simp [scan]
    rw [push]
    refine ⟨by simp [size], fun i => ?_⟩
    unfold get val
    rw [Array.getElem?_push, Array.getElem?_push, size]
    split
    · exact transfer_sound inputs state prior run
    · exact prior i

theorem invariant_post (ports : Row) (ns : List Node) {j : Nat} (hj : j ∈ nexts ns) :
    (get (scan ports (invariant ports ns) ns) j).add (invariant ports ns) = invariant ports ns := by
  have post : ∀ p, keeps ports ns p → (get (scan ports p ns) j).add p = p :=
    fun p h => eq_of_beq (List.all_eq_true.mp h j hj)
  unfold invariant
  split_ifs with a b c
  · exact post _ a
  · exact post _ b
  · exact post _ c
  · cases get (scan ports .unknown ns) j <;> rfl

theorem prefix_sound {ports : Row} {v : Tape A} {ns} (run : Prefix ports ns v) :
    Valid (scan ports (invariant ports ns) ns) v := by
  have initial : Holds (invariant ports ns) (0 : Pair A) := by
    cases invariant ports ns <;> simp [Holds]
  induction run with
  | first h e => exact (scan_sound h (fun _ => initial) e).2
  | more _ step h e ih =>
    refine (scan_sound h (fun i => ?_) e).2
    rcases step i with z | ⟨j,hj,z⟩
    · rw [z]
      exact initial
    rw [z]
    have widen : ∀ (p q : Parity) {x : Pair A}, p.add q = q → Holds p x → Holds q x := by
      intro p q x eq h
      cases p <;> cases q <;> simp_all [Holds, Parity.add]
    exact widen _ _ (invariant_post ports ns hj) (ih j)

/-- Each emitted output, including the last node of a shared DAG. -/
theorem action_sound {ports : Row} {v : Tape A} {ns} (run : Prefix ports ns v) :
    Holds (action ports ns) (val v (ns.length - 1)) :=
  prefix_sound run _

theorem sites_ordered (l : Layout) (ns : List Node) :
    (sites l ns).Pairwise (fun a b => a.index < b.index) := by
  have h : (ns.zipIdx.map Prod.snd).Pairwise (· < ·) := by
    rw [List.zipIdx_map_snd]
    exact List.pairwise_lt_range' 1
  exact ((List.pairwise_map.mp h).filter _).map _ (fun _ _ lt => lt)

theorem sites_exact {l : Layout} {ns : List Node} {s : Site} :
    s ∈ sites l ns ↔ ∃ n, ns[s.index]? = some n ∧ isSum n ∧ s = site l s.index n := by
  simp only [sites, List.mem_map, List.mem_filter, List.mem_zipIdx_iff_getElem?]
  constructor
  · rintro ⟨⟨n,i⟩,⟨h,k⟩,rfl⟩
    exact ⟨n,h,k,rfl⟩
  · rintro ⟨n,h,k,e⟩
    exact ⟨(n,s.index),⟨h,k⟩,e.symm⟩

theorem ein_axes (l : Layout) (i a : Nat) (args : List Nat) :
    a ∈ (site l i ⟨.ein,args⟩).axes ↔
      ((∃ j ∈ args, a ∈ indices l j) ∧ a ∉ indices l i) ∧ l.growing[a]?.getD false := by
  simp [site, bound]

theorem red_axes (l : Layout) (i a : Nat) (args axes : List Nat) (how : String)
    (b c d : Bool) (g : Nat) (h : how = "sum" ∨ how = "mean") :
    a ∈ (site l i ⟨.red how axes b c g d,args⟩).axes ↔
      a ∈ axes ∧ l.growing[a]?.getD false := by
  rcases h with rfl | rfl <;> simp [site, bound]

/-- Feed ancestry tracks the actual port, not that its values are unchanged. -/
inductive Origin (ns : List Node) : Nat → Source → Prop
  | input {i k r a} : ns[i]? = some ⟨.input k r,a⟩ → Origin ns i (.port k)
  | weight {i k r a} : ns[i]? = some ⟨.param k r,a⟩ → Origin ns i (.weight i)
  | via {i j k op} : ns[i]? = some ⟨op,[j]⟩ → (op = .patch ∨ op = .copy ∨ op = .radix) →
      Origin ns j (.port k) → Origin ns i (.port k)
  | other {i} : Origin ns i .other

theorem origins (ns tail : List Node) :
    (sources ns).size = ns.length ∧
    ∀ i y, (sources ns)[i]? = some y → Origin (ns ++ tail) i y := by
  induction ns using List.reverseRecOn generalizing tail with
  | nil => simp [sources]
  | append_singleton pre n ih =>
    have push : sources (pre ++ [n]) = (sources pre).push (source (sources pre) n) := by
      simp [sources]
    obtain ⟨size, old⟩ := ih (n :: tail)
    rw [push, List.append_assoc, List.singleton_append]
    refine ⟨by simp [size], fun i y e => ?_⟩
    rw [Array.getElem?_push, size] at e
    split at e
    · rename_i eq
      subst i
      have here : (pre ++ n :: tail)[pre.length]? = some n := by simp
      obtain ⟨op,a⟩ := n
      simp only [Option.some.injEq, source] at e
      subst y
      split
      · exact .input here
      · rw [size]
        exact .weight here
      all_goals first
        | exact Origin.other
        | (split
           · exact Origin.via here (by simp) (old _ _ (by assumption))
           · exact Origin.other)
    · exact old _ _ e

def Side (l : Layout) (f : Feed) (w : Nat) : Prop :=
  let read := (if f.transposed then l.outputs else l.inputs)[w]?.getD []
  let free := (if f.transposed then l.inputs else l.outputs)[w]?.getD []
  read ≠ [] ∧ (∀ a ∈ read, a ∉ indices l f.index) ∧ (∀ a ∈ free, a ∈ indices l f.index)

theorem orient_sound {l : Layout} {i w k : Nat} {f : Feed} (e : orient l i w k = some f) :
    f.index = i ∧ f.port = k ∧ Side l f w := by
  unfold orient at e
  dsimp only at e
  split at e
  · rename_i h
    cases e
    simpa [Side, and_assoc] using h
  split at e
  · rename_i h
    cases e
    simpa [Side, and_assoc] using h
  contradiction

def Fed (l : Layout) (ns : List Node) (s : Site) (f : Feed) : Prop :=
  f.index = s.index ∧ ∃ w v,
    (s.args = [w,v] ∨ s.args = [v,w]) ∧ (∃ i, Origin ns w (.weight i) ∧ Side l f i) ∧ Origin ns v (.port f.port)

theorem candidate_sound {l : Layout} {ns : List Node} {s : Site} {f : Feed}
    (e : candidate l (sources ns) s = some f) : Fed l ns s f := by
  have src : ∀ i y, (sources ns)[i]? = some y → Origin ns i y := by
    simpa using (origins ns []).2
  unfold candidate at e
  split at e <;> try contradiction
  split at e <;> try contradiction
  all_goals
    obtain ⟨idx,port,side⟩ := orient_sound e
    refine ⟨idx, ?_⟩
    rw [port]
    rename_i args _ _ w k u v
    have hu := src _ _ u
    have hv := src _ _ v
    first
      | (exact ⟨_,_, Or.inl args, ⟨_,hu,side⟩, hv⟩)
      | (exact ⟨_,_, Or.inr args, ⟨_,hv,side⟩, hu⟩)

/-- The only sum is the actual matrix application; opposite history, not
    simply a tied name, triggers the two-growing-sides Z-dot obligation. -/
theorem update_sound {l : Layout} {ns : List Node} {h : History} {both : Bool} {u : Update}
    (e : update l ns h both = some u) :
    (∃ s, sites l ns = [s] ∧ Fed l ns s u.feed) ∧
    u.opposite = h.has (!u.feed.transposed) ∧ u.zdot = (both && u.opposite) := by
  unfold update at e
  dsimp only at e
  split at e <;> try contradiction
  rename_i s eq
  cases hc : candidate l (sources ns) s with
  | none => simp [hc] at e
  | some f =>
    simp [hc] at e
    subst u
    exact ⟨⟨s,eq,candidate_sound hc⟩,rfl,rfl⟩

theorem expose_sound {ports : Row} {v : Tape A} {ns} (run : Prefix ports ns v)
    (wide reuse weight : Bool) :
    Holds (expose wide reuse weight (action ports ns)) (val v (ns.length - 1)) := by
  unfold expose
  split
  · trivial
  · exact action_sound run

open MeasureTheory

/-- One coordinate of a sum at a fixed output entry. Index by the actual
    instruction and all bound labels so repeated equal dimensions stay distinct. -/
abbrev Terms (Ω : Type) := Nat → (Nat → Nat) → Ω → ℝ

/-- The optional stated premise on an axis. A *single* global parity of
    the operand does not supply these pair-dependent symmetries. -/
def Apart {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) (x : Terms Ω) (i a : Nat) : Prop :=
  ∀ c d : Nat → Nat, c a ≠ d a → Integrable (fun z => x i c z * x i d z) μ ∧
    ∃ t : Ω → Ω, Measurable t ∧ μ.map t = μ ∧
      (∀ z, x i c (t z) = -x i c z) ∧ (∀ z, x i d (t z) = x i d z)

/-- The only conditional CLT reading allowed for a recorded axis: vanishing
    cross moments, not attainment, a Gaussian approximation, or independence. -/
theorem sum_sound {Ω : Type} [MeasurableSpace Ω] {μ : Measure Ω} {x : Terms Ω}
    {l : Layout} {ns : List Node} {s : Site} {a : Nat}
    (record : s ∈ sites l ns) (axis : a ∈ s.axes) (law : Apart μ x s.index a) :
    (∃ n, ns[s.index]? = some n ∧ isSum n ∧ a ∈ bound l s.index n ∧ l.growing[a]?.getD false) ∧
    ∀ c d : Nat → Nat, c a ≠ d a → (∫ z, x s.index c z * x s.index d z ∂μ) = 0 := by
  constructor
  · obtain ⟨n,h,k,e⟩ := sites_exact.mp record
    rw [e] at axis
    exact ⟨n,h,k,List.mem_filter.mp axis⟩
  intro c d diff
  obtain ⟨integrable,t,ht,fixed,left,right⟩ := law c d diff
  have move := integral_map (f := fun z => x s.index c z * x s.index d z)
      ht.aemeasurable (by rw [fixed]; exact integrable.aestronglyMeasurable)
  simp only [fixed, left, right, neg_mul, integral_neg] at move
  exact CharZero.eq_neg_self_iff.mp move

/-- Limit only. The other families have law μ and symmetry t. The fresh
    innovations have symmetric law ν, independent of them (product); G is
    the fixed factor of the deterministic limiting Gram for the WHOLE family.
    Thus the leaf action holds jointly in distribution, not just marginally. -/
theorem ownLeaf_sound {X : Type} [MeasurableSpace X] [MeasurableSpace A]
    (μ : Measure X) (ν : Measure A) [SFinite μ] [SFinite ν]
    (t : X → X) (G : A →+ A)
    (ht : Measurable t) (hG : Measurable G) (hn : Measurable (fun z : A => -z))
    (other : μ.map t = μ) (symm : ν.map (fun z => -z) = ν) (same : Bool) :
    let flip := fun z : A => if same then -z else z
    (∀ z, Holds (ownLeaf true same) (fun b => if b then G (flip z) else G z)) ∧
    (μ.prod ν).map (Prod.map t (G ∘ flip)) = (μ.prod ν).map (Prod.map id G) := by
  intro flip
  have inv : ν.map flip = ν := by
    cases same
    · exact Measure.map_id
    · exact symm
  have hf : Measurable flip := by
    cases same
    · exact measurable_id
    · exact hn
  refine ⟨fun z => ?_, ?_⟩
  · cases same <;> simp [ownLeaf, Holds, flip]
  · rw [← Measure.map_prod_map μ ν ht (hG.comp hf),
        ← Measure.map_prod_map μ ν measurable_id hG, other, Measure.map_id,
        ← Measure.map_map hG hf, inv]

#print axioms action_sound
#print axioms expose_sound
#print axioms ownLeaf_sound
#print axioms sum_sound
#print axioms sites_exact
#print axioms sites_ordered
#print axioms ein_axes
#print axioms red_axes
#print axioms update_sound
end TensorEngine.Core.InitActions
