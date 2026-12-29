/- The backward route across the LP's feasible set (O34 piece 3c: `Core/NetsorLimit.lean`'s `bwdRoute`, `bwdLift`;
   `Core/Chain.lean`'s `Solved.relabelled`). The logits' gain is the product of its base constants' factors
   (`Prog.logit_atoms`), so a point `y` of the LP moves it by `n` to the change of the gain form (`gainForm`); a certified
   `ub` on that form keeps it at most 1 at every feasible point, where the lift holds (`ub_lift`). A report drops
   `bwdPremise` only at reads whose every source is a claim's reading at a marked op's backward edge, the route's bound
   certified in the strict solve with its pins among the read's (`report_relabel_sound`), and keeps every other premise
   (`relabelled_spec`, `named_relabelled`) and credit condition (`relabel_credit`). -/
import TensorEngine.Proofs.Core.Cert
import TensorEngine.Proofs.Core.NetsorGain

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Rate TensorEngine.Solver TensorEngine.Core.Cert

variable {p : Prog}

/-! ### The logits' gain form -/

/-- `Expr.facK` is the product of `Expr.atoms`' factors. -/
theorem Expr.facK_atoms (e : ℕ → ℝ) {tg : ℕ → ℝ} {ta : ℕ → List ℕ} (h : ∀ j, tg j = ((ta j).map e).prod) :
    ∀ x : Expr, x.facK e tg = ((x.atoms ta).map e).prod
  | .g j => h j
  | .v _ | .c _ | .add _ _ | .seed | .lit _ | .mom _ | .map .. => by simp [Expr.facK, Expr.atoms]
  | .act _ x => by simpa [Expr.facK, Expr.atoms] using Expr.facK_atoms e h x
  | .vjp _ dy _ => by simpa [Expr.facK, Expr.atoms] using Expr.facK_atoms e h dy
  | .mul a b => by
    simp only [Expr.facK, Expr.atoms, List.map_append, List.prod_append, Expr.facK_atoms e h a, Expr.facK_atoms e h b]

/-- `Prog.gainK` is the product of `Prog.gainAtoms`' factors. -/
theorem Prog.gainK_atoms (p : Prog) (e : ℕ → ℝ) (j : ℕ) : p.gainK e j = ((p.gainAtoms j).map e).prod := by
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    have hg : ∀ i, (if _ : i < j then p.gainK e i else 1) =
        ((if _ : i < j then p.gainAtoms i else []).map e).prod := fun i => by
      split
      · exact ih i ‹_›
      · rfl
    rw [Prog.gainK, Prog.gainAtoms]
    cases p.instrs[j]? with
    | none => rfl
    | some ins =>
      rw [List.map_cons, List.prod_cons]
      exact congrArg (_ * ·) (Expr.facK_atoms e hg _)

/-- **The logits' gain is its base constants' product** (`Prog.logitAtoms`): the factor `bwdLimitOps_lift_bounded`
    bounds. -/
theorem Prog.logit_atoms (p : Prog) (e : ℕ → ℝ) :
    e p.scale * p.readout.facK e (p.gainK e) = (p.logitAtoms.map e).prod := by
  rw [Prog.logitAtoms, List.map_cons, List.prod_cons, Expr.facK_atoms e (p.gainK_atoms e)]

theorem prod_rpow {b : ℝ} (hb : 0 < b) (d : ℕ → ℝ) :
    ∀ l : List ℕ, (l.map fun q => b ^ d q).prod = b ^ (l.map d).sum
  | [] => by simp
  | q :: l => by rw [List.map_cons, List.prod_cons, prod_rpow hb d l, List.map_cons, List.sum_cons, Real.rpow_add hb]

/-- Base constant `q`'s gauge form (`gaugeForm` of its parameter; empty where it has none). -/
def gaugeOf (c : Cert) (p : Prog) (q : ℕ) : Form := ((p.params[q]?).bind (gaugeForm c)).getD []

theorem evalR_flatMap {α : Type} (g : α → Form) (y : ℕ → ℝ) :
    ∀ l : List α, evalR (l.flatMap g) y = (l.map fun a => evalR (g a) y).sum
  | [] => rfl
  | a :: l => by rw [List.flatMap_cons, evalR_append, evalR_flatMap g y l, List.map_cons, List.sum_cons]

/-- The extra slot collects exactly the indices outside the parameter table. -/
def multiplicity (n q : ℕ) (l : List ℕ) : ℕ :=
  (l.map fun k => if min k n = q then 1 else 0).sum

theorem Expr.circuit_weight (n q : ℕ) {tg : ℕ → Expr} {ta : ℕ → List ℕ}
    (h : ∀ j, Counts.weight n q (tg j) = multiplicity n q (ta j)) (x : Expr) :
    Counts.weight n q (x.circuit tg) = multiplicity n q (x.atoms ta) := by
  induction x with
  | g j => exact h j
  | act _ _ ih | vjp _ _ _ ih _ => exact ih
  | mul l r il ir =>
    change Counts.weight n q (l.circuit tg) + Counts.weight n q (r.circuit tg) =
      multiplicity n q (l.atoms ta ++ r.atoms ta)
    rw [il, ir]
    simp [multiplicity]
  | c i => simp [Expr.circuit, Expr.fold, Expr.atoms, Counts.weight, multiplicity]
  | _ => rfl

/-- The reverse count agrees at every index with the tree specification, including
    repeated edges and reuse of a preceding matrix input. -/
theorem Prog.multiplicities_eq (p : Prog) (q : ℕ) :
    p.multiplicities q = multiplicity p.params.length q p.logitAtoms := by
  let n := p.params.length
  have hw : ∀ j : ℕ, Counts.weight n q ((p.scan .seed circuitTest)[j]?.getD .seed) =
      multiplicity n q (p.gainAtoms j) := by
    intro j
    induction j using Nat.strong_induction_on with
    | _ j ih =>
      rw [Prog.gainAtoms]
      cases hi : p.instrs[j]? with
      | none =>
        have hlen : (p.scan .seed circuitTest).size ≤ j := by
          simpa [Prog.scan, scan_size] using List.getElem?_eq_none_iff.mp hi
        rw [Array.getElem?_eq_none hlen]
        rfl
      | some ins =>
        rw [p.scan_eq .seed circuitTest hi]
        simp only [circuitTest, Counts.weight]
        have h := Expr.circuit_weight n q
          (tg := fun k => if k < j then (p.scan .seed circuitTest)[k]?.getD .seed else .seed)
          (ta := fun k => if _ : k < j then p.gainAtoms k else [])
          (fun k => by
            by_cases hk : k < j
            · simpa only [hk, ↓reduceIte, ↓reduceDIte] using ih k hk
            · simp only [hk, ↓reduceIte, ↓reduceDIte]
              rfl) ins.input
        rw [h]
        rfl
  rw [Prog.multiplicities, Counts.total_eq]
  simp only [Prog.logitCircuit, Prog.circuits, Counts.weight]
  rw [Expr.circuit_weight _ _ hw]
  rfl

theorem indexedGauge_eq (c : Cert) : indexedGauge c = gaugeForm c := by
  unfold indexedGauge indexedGaugeTable gaugeForm
  simp only [buckets_get, Option.getD_some, List.find?_filter]
  congr 1
  · funext q
    congr 1
    funext g
    by_cases h : g.param = some q <;> simp [h]
  · funext k t
    rw [varOf]
    have he : ∀ (v : Array (String × String)) (p : String × String → Bool), v.findIdx? p = v.toList.findIdx? p := by
      intro v p
      rw [← List.findIdx?_toArray, Array.toArray_toList]
    rw [he, List.findIdx?_eq_fst_find?_zipIdx]
    congr 2
    funext v
    rcases v with ⟨⟨a, b⟩, i⟩
    by_cases hb : b = t <;> by_cases ha : a = k <;> simp [hb, ha]

theorem weighted_eval (m : ℕ) (g : Option Form) (y : ℕ → ℝ) :
    evalR ((weighted m g).getD []) y = (m : ℝ) * evalR (g.getD []) y := by
  cases g <;> by_cases h : m = 0 <;> simp [weighted, h, evalR_scale, evalR_nil]

theorem multiplicity_sum (n : ℕ) (f : ℕ → ℝ) (hf : ∀ k, n ≤ k → f k = 0) (l : List ℕ) :
    ((List.range (n+1)).map fun q => (multiplicity n q l : ℝ) * f q).sum = (l.map f).sum := by
  rw [← List.sum_toFinset _ (List.nodup_range)]
  induction l with
  | nil => simp [multiplicity]
  | cons i l ih =>
    have hi : f (min i n) = f i := by
      by_cases h : i ≤ n
      · rw [min_eq_left h]
      · rw [min_eq_right (by omega), hf _ le_rfl, hf _ (by omega)]
    have hm : min i n ∈ (List.range (n+1)).toFinset := by simp
    simp only [multiplicity, List.map_cons, List.sum_cons, Nat.cast_add, add_mul, Finset.sum_add_distrib] at ih ⊢
    rw [ih]
    simp [ite_mul, hi, hm]

/-- The gain form is the sum of the logits' base constants' gauge forms. -/
theorem gainForm_eval {c : Cert} {f : Form} (h : gainForm c p = some f) (y : ℕ → ℝ) :
    evalR f y = (p.atInit.logitAtoms.map fun q => evalR (gaugeOf c p q) y).sum := by
  unfold gainForm at h
  simp only [indexedGauge_eq, List.getElem?_toArray] at h
  split at h
  · obtain rfl := Option.some.inj h
    rw [evalR_flatMap, List.map_map]
    simp only [Function.comp_def, weighted_eval, Prog.multiplicities_eq, Prog.atInit_params]
    exact multiplicity_sum _ (fun q => evalR (gaugeOf c p q) y)
      (fun q hq => by simp [gaugeOf, List.getElem?_eq_none hq, evalR_nil]) _
  · contradiction

-- A linear-size graph with exponentially many paths and no repeated siblings.
#guard
  let e := (List.range 64).foldl (fun x _ => Expr.mul (.mul (.lit 2) x) (.mul (.lit 3) x)) (.v 0)
  let p : Prog := {vecs := ["v"]}
  let a := e.init p.zeroVec
  e.within 0 1 false && e.vjpFree && e.reluAll (fun _ => false) && !e.plain &&
    !e.fixed && e.homog 0 && e.path (fun _ => true) && (p.support 0 a).ae && decide (a = e)

-- Repeated use of a preceding factor doubles its coefficient, not the size of the form.
#guard
  let p : Prog :=
    { params := ["v", "W"]
      instrs := (List.range 80).map fun i => ⟨i, false, 1, if i = 0 then .c 0 else .mul (.g (i-1)) (.g (i-1)), false⟩
      readout := .g 79 }
  let count := p.multiplicities
  count 0 == 2^79 + 1 && count 1 == 2^80 - 1 && count 2 == 0

-- Each gate shares a deep argument; every prefix is a program row.
#guard
  let x := (List.range 128).foldl (fun x _ => Expr.mul (.lit 2) x) (.v 0)
  let chain := (List.range 128).foldl (fun (t : Expr × List Row) _ =>
    let d := Expr.vjp .relu t.1 x
    (d, ⟨"", true, d⟩ :: t.2)) (.seed, [])
  let p : Prog := {vecs := ["v"], rows := chain.2, readout := x}
  p.wf && p.atInit.kinkFree && !({p with zvecs := ["v"]} : Prog).atInit.kinkFree

-- Overlapping unequal factors share structural numbers; the last product is a square.
#guard
  let t := Expr.v 0
  let f := (List.range 128).foldl (fun s _ => (s.2, Expr.mul s.2 s.1)) (t, .mul t t)
  let sq := Expr.mul f.2 f.2
  !(Expr.mul f.2 f.1).sqLike && sq.sqLike && (Expr.mom 0).nonneg [.moment sq]

-- Prefixes used by many different matrix instructions share the same settled
-- subexpressions, including their contribution to the readout's exponent.
#guard
  let z := Expr.mul (.c 0) (.v 0)
  let pair := (List.range 128).foldl (fun (t : Expr × List Instr) i =>
    (Expr.mul z t.1, ⟨i,false,1,t.1,false⟩ :: t.2)) (z,[])
  let p : Prog :=
    { vecs := ["v"], params := ["v","W"], mats := List.replicate 128 "W"
      instrs := pair.2.reverse, forward := 128
      readout := (List.range 128).foldl (fun x i => .mul x (.g i)) (.lit 1) }
  p.scaleTable.all id && p.forwardWhy [true] == "" && p.multiplicities 0 == 8257

-- Comparing a chain with every one of its shorter prefixes needs only the
-- structural numbers of the prefixes, not every pair of descendants.
#guard
  let layers := (List.range 128).foldl (fun (t : Expr × List Expr) _ =>
    (.act .tanh t.1, t.1 :: t.2)) (.v 0, [])
  let e := layers.2.foldl (fun s a => Expr.add s (.mul layers.1 a)) (.lit 0)
  !e.sqLike && (Expr.mul e e).sqLike

-- The cost of a singleton query is independent of the number of available slots.
#guard (Expr.g 0).gauss 0 0 1000000000

-- Every row uses the same long sum of distinct Gaussian leaves. A sum is not
-- a single homogeneous gate. The singleton at the same bound remains eligible.
#guard
  let n := 128
  let x := (List.range (n-1)).foldl (fun x i => Expr.add x (.g (i+1))) (.g 0)
  let gate := fun i y => Expr.vjp .relu (.mul (.c i) .seed) y
  let p : Prog :=
    { params := List.replicate n "W", forward := n
      rows := (List.range n).map fun i => ⟨toString i, true, gate i x⟩ }
  x.gauss n 0 n && p.rows.all (fun r => !p.homRow r.expr) && p.homRow (gate 0 (.g 0))

-- Distinct gradient rows share a nonhomogeneous Gaussian gate argument and
-- the preceding transposed stages. The tie needs only a chain, not homogeneity.
#guard
  let n := 128
  let x := (List.range (n-1)).foldl (fun x i => Expr.add x (.g (i+1))) (.g 0)
  let fwd := (List.range n).map fun i => Instr.mk i false 0 (.mul (.c 0) (.v 0)) false
  let bwd := (List.range n).map fun i =>
    let d := if i = 0 then Expr.mul (.c 0) .seed else .g (n+i-1)
    Instr.mk (n-1-i) true 0 (.vjp .relu d x) false
  let p : Prog :=
    { params := ["s"], vecs := ["v"], instrs := fwd ++ bwd, forward := n
      rows := (List.range n).map fun i => ⟨toString i, true, .g (n+i)⟩ }
  let rows := p.tiedRows
  let c : TensorEngine.Core.Cert.Cert :=
    { graph := [], ops := [], vars := #[], axis := "width", calls := #[], whys := []
      assume := [], stated := [], decided := []
      lp := {names := [], rows := [], baseRowCount := 0, pins := [], point := [], steps := []} }
  let op : String → TensorEngine.Core.Cert.GOp := fun t =>
    { ins := [], encs := [], out := t, stream := none, param := some t, factor := none, budget := []
      unit := false, mapped := false, split := false, zero := false, prog := none, draw := true
      unknown := false, psum := false, odd := [], carry := [], blocks := [], regroup := [], sums := []
      joint := [], addends := false, joins := false, overlap := {}, loss := false, sends := []
      csum := false, osum := false, live := true, ignored := false, cut := [], fields := [] }
  let tied := tieCheck c rows.read true
  let names := (List.range n).map toString
  let columns : Prog :=
    { params := "s" :: names, vecs := names
      rows := (List.range n).map fun i =>
        ⟨toString i, true, .vjp .relu (.mul (.c 0) .seed) (.mul (.c (i+1)) (.v i))⟩ }
  let eligible := columns.gradMarkedTable.read
  names.all (fun t => tied (op t) && eligible (op t)) &&
    !tied (op "absent") && !p.chainTable[2*n-1]?.getD false

-- Different Gaussian roots sharing every earlier prefix are checked together.
-- The two last addends overlap without being the same subtree.
#guard
  let n := 128
  let xs := (List.range n).foldl (fun (t : Expr × List Instr) i =>
    let x := if i = 0 then Expr.g 0 else .add t.1 (.g i)
    let d := if i = 0 then Expr.mul (.c 0) .seed else .g (n+i-1)
    (x, ⟨n-1-i, true, 0, .vjp .relu d x, false⟩ :: t.2)) (.seed, [])
  let p : Prog :=
    { params := ["s"], vecs := ["v"], forward := n
      instrs := (List.range n).map (fun i => ⟨i,false,0,.mul (.c 0) (.v 0),false⟩) ++ xs.2.reverse }
  let table := p.spineTable
  (List.range n).all (fun i => table[n+i]?.getD false) &&
    !(Expr.add (.add (.g 0) (.g 1)) (.add (.g 2) (.g 0))).gauss 0 0 n

-- Distinct rejected product gates with shared prefixes, and composite
-- Gaussian arguments whose two large interleaved index families are shared.
#guard
  let n := 128
  let sum := fun j => (List.range (n-1)).foldl (fun x i => Expr.add x (.g (j+i+1))) (.g j)
  let a := sum n
  let b := sum (2*n)
  let pairs := (List.range n).foldl (fun (t : Expr × List Expr) i =>
    let s := t.1.add (.g (i+1))
    (s, Expr.vjp .relu (.mul (.c 0) .seed) (.mul (.g 0) s) :: t.2)) (.g 0, [])
  let fwd := (List.range (4*n)).map fun i => Instr.mk i false 0 (.mul (.c 0) (.v 0)) false
  let bwd := (List.range n).map fun i =>
    let d := if i = 0 then Expr.mul (.c 0) .seed else .g (4*n+i-1)
    Instr.mk (n-1-i) true 0 (.vjp .relu d (.add a (.add b (.g (3*n+i))))) false
  let p : Prog :=
    { params := ["s"], vecs := ["v"], forward := 4*n, instrs := fwd ++ bwd
      rows := (List.range n).map fun i => ⟨toString i, true, .g (4*n+i)⟩ }
  let eligible := p.homRowFast
  let ties := p.tiedRows
  pairs.2.all (fun e => !eligible e) && (List.range n).all (fun i => ties.read (toString i)) &&
    !(Expr.add a a).gauss 0 0 (4*n)

-- The feedback can also enter the readout directly, with no later square matrix.
#guard
  let x := Expr.mul (.c 0) (.v 0)
  let p : Prog :=
    { vecs := ["v"], params := ["v"], instrs := [.moment (.mul x x)], forward := 1
      readout := .mul x (.map (.rsqrt 1 (by decide)) (.mom 0)) }
  p.unshared && p.atInit.kinkFree && p.liftRefusal == gaugeRefusal true

-- A chain table remembers the preceding transposed stage and rejects a bad reference.
#guard
  let p : Prog :=
    { params := ["s"], vecs := ["v"]
      instrs := [⟨0,true,0,.mul (.c 0) .seed,false⟩,
                 ⟨1,true,0,.vjp .relu (.g 0) (.mul (.c 0) (.v 0)),false⟩,
                 ⟨2,true,0,.g 3,false⟩] }
  p.chainTable == #[true,true,false]

/-- `sameForm` forms agree at every point. -/
theorem sameForm_eval {f g : Form} (h : sameForm f g = true) (y : ℕ → ℝ) : evalR f y = evalR g y := by
  have hc := evalR_clean (f ++ g.map fun e => (e.1, -e.2)) y
  rw [List.isEmpty_iff.mp h, evalR_nil, evalR_append, evalR_neg] at hc
  linarith

/-! ### The lift across the feasible set -/

/-- Base constant `q`'s factor at the LP point `y` and width `n` (from 1 on), `n` to the change of its gauge form
    (`gaugeOf`) from `x*`: the program at x* with these factors is the engine's network at `y` (`compile_sound`). -/
def gaugeGain (c : Cert) (p : Prog) (y : ℕ → ℝ) (n q : ℕ) : ℝ :=
  ((max n 1 : ℕ) : ℝ) ^ (evalR (gaugeOf c p q) y - evalR (gaugeOf c p q) (solved c))

/-- **The backward lift across the feasible set.** If the checker passes a `ub` line (`ubVerdict`) whose form is the
    logits' gain form (`gainForm`, `sameForm`: `bwdRoute`'s choice), then at every point `y` of the LP's feasible set
    (its masked rows and the disjunctions its proofs split on, the bound's pins fixed; a point meeting the recipe is one,
    `masked_holds`, `splits_disjOk`) the move `gaugeGain` keeps the logits' gain at most 1, so each op `limitOps` marks
    backward has its backward row's lift (`bwdLimitOps_lift_bounded`) under every abc rescaling with that move. -/
theorem ub_lift {c : Cert} (hc : compile c = .ok p) {j : ℕ} {why : ℕ → Option Rejection}
    (hub : ubVerdict c (splitsOf c (replays c)) (errors c) (unmet c) why j = none) {f form : Form} {proof : Proof}
    (hg : gainForm c p = some f) (hj : c.ubs[j]? = some (form, proof)) (hf : sameForm form f = true)
    {i : ℕ} (hi : (limitOps c .backward)[i]? = some true) (μ : Model) (hμ : μ.Proved c)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s)
    {y : ℕ → ℝ} (hy : Feasible (masked c.lp.rows (errors c)) y) (hd : DisjOk (splitsOf c (replays c)) y)
    (hpins : ∀ k ∈ c.ubPins (splitsOf c (replays c)) j, y k = solved c k)
    {κ' η' τ : ℕ → ℕ → ℝ} (hcl : BwdClass μ κ' η' τ (gaugeGain c p y)) :
    ∃ g t, c.ops[i]? = some g ∧ g.ins = [t] ∧ BwdLift (I := I) p μ κ' η' τ (gaugeGain c p y) t := by
  obtain ⟨-, -, -, form', hform', hb⟩ := ubVerdict_none_bound c _ _ _ hub
  obtain rfl : form' = form := by simpa [hj] using hform'.symm
  have hle := hb y hy hd hpins
  refine bwdLimitOps_lift_bounded hc hi μ hμ hκ hI hcl 1 fun n => ?_
  have hb1 : (1 : ℝ) ≤ ((max n 1 : ℕ) : ℝ) := by exact_mod_cast le_max_right n 1
  refine (Prog.logit_atoms p.atInit _).trans_le ?_
  show (p.atInit.logitAtoms.map fun q => ((max n 1 : ℕ) : ℝ) ^
    (evalR (gaugeOf c p q) y - evalR (gaugeOf c p q) (solved c))).prod ≤ 1
  rw [prod_rpow (by linarith) _ p.atInit.logitAtoms]
  refine Real.rpow_le_one_of_one_le_of_nonpos hb1 ?_
  have hsub := Multiset.sum_map_sub (m := (p.atInit.logitAtoms : Multiset ℕ)) (f := fun q => evalR (gaugeOf c p q) y)
    (g := fun q => evalR (gaugeOf c p q) (solved c))
  simp only [Multiset.map_coe, Multiset.sum_coe] at hsub
  rw [hsub, ← gainForm_eval hg, ← gainForm_eval hg, ← sameForm_eval hf, ← sameForm_eval hf]
  exact sub_nonpos.mpr hle

/-! ### The route -/

/-- What a route claims (`bwdRoute`): the certificate compiles, the route's bound is a `ub` line on the logits' gain
    form, and it marks only ops `limitOps` marks backward. -/
def _root_.TensorEngine.Core.Cert.Lift.Sound (l : Lift) (c : Cert) : Prop :=
  ∀ j mask, l.route = some (j, mask) → ∃ p f form proof, compile c = .ok p ∧ gainForm c p = some f ∧
    c.ubs[j]? = some (form, proof) ∧ sameForm form f = true ∧
    ∀ op, mask.getD op false = true → (limitOps c .backward)[op]? = some true

theorem bwdRoute_spec {c : Cert} {j : ℕ} {mask : List Bool} (h : bwdRoute c p = some (j, mask)) :
    ∃ f form proof, gainForm c p = some f ∧ c.ubs[j]? = some (form, proof) ∧ sameForm form f = true ∧
      mask = p.limitOps c .backward := by
  unfold bwdRoute at h
  split at h
  · cases hg : gainForm c p with
    | none => simp [hg] at h
    | some f =>
      simp only [hg, Option.bind_some, Option.map_eq_some_iff, Prod.mk.injEq] at h
      obtain ⟨j', hj, rfl, rfl⟩ := h
      obtain ⟨hlt, hp, -⟩ := List.findIdx?_eq_some_iff_getElem.mp hj
      exact ⟨f, _, _, rfl, List.getElem?_eq_getElem hlt, hp, rfl⟩
  · cases h

/-- The routes `bwdRoute` gives are sound: `bwdLift` with its marks in place of none (slice C's switch). -/
theorem bwdRoute_sound {c : Cert} (hc : compile c = .ok p) (why : String) :
    Lift.Sound { route := bwdRoute c p, why } c := by
  intro j mask h
  obtain ⟨f, form, proof, hf, hj, hs, rfl⟩ := bwdRoute_spec h
  refine ⟨p, f, form, proof, hc, hf, hj, hs, fun op hop => ?_⟩
  simp only [limitOps, hc]
  rw [List.getD_eq_getElem?_getD] at hop
  cases ho : (p.limitOps c .backward)[op]? <;> simp_all

/-- `bwdLift`'s route is sound: `bwdRoute`'s bound, no op marked. -/
theorem bwdLift_sound (c : Cert) : (bwdLift c (compile c)).Sound c := by
  intro j mask h
  cases hc : compile c with
  | error e =>
    rw [hc] at h
    cases h
  | ok p =>
    rw [hc] at h
    change (bwdRoute c p).map (fun v => (v.1, ([] : List Bool))) = some (j, mask) at h
    simp only [Option.map_eq_some_iff, Prod.mk.injEq] at h
    obtain ⟨⟨j', m⟩, hr, rfl, rfl⟩ := h
    obtain ⟨f, form, proof, hf, hj, hs, -⟩ := bwdRoute_spec hr
    exact ⟨p, f, form, proof, rfl, hf, hj, hs, fun op hop => by simp at hop⟩

/-- The chain's routes are sound on the certificates they sit beside (`prepare`): its forward mask and attained updates
    change neither `compile`, `gainForm`, the `ub` lines nor `limitOps`. -/
theorem prepare_sound (c : Cert) : (Cert.prepare c).2.Sound (Cert.prepare c).1 := bwdLift_sound c

end TensorEngine.Core.Netsor

namespace TensorEngine.Core.Cert

open TensorEngine.Programs TensorEngine.Rate TensorEngine.Solver TensorEngine.Core.Netsor

/-! ### The relabelled report -/

/-- A lifted source is a claim's `bwdPremise` at the backward edge of an op the mask marks. -/
theorem lifted_site {marked : List Bool} {src : Source} (h : src.lifted marked = true) :
    src.premise = bwdPremise ∧ src.claim.isSome ∧ ∃ op, src.site = some (op, .backward) ∧
      marked.getD op false = true := by
  unfold Source.lifted at h
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨⟨hp, hc⟩, hs⟩ := h
  refine ⟨hp, hc, ?_⟩
  split at hs
  · exact ⟨_, ‹_›, hs⟩
  · cases hs

/-- `Solved.route` is the lift's route, its bound certified in the strict check. -/
theorem Solved.route_ok {s : Solved} {j : ℕ} {mask : List Bool} (h : s.route = .ok (j, mask)) :
    s.lift.route = some (j, mask) ∧ s.cert.whatIf = [] ∧ s.ubs[j]? = some none := by
  unfold Solved.route at h
  cases hr : s.lift.route with
  | none => simp [hr] at h
  | some route =>
    obtain ⟨j', mask'⟩ := route
    simp only [hr] at h
    cases hu : s.ubs[j']? with
    | none => simp [hu] at h
    | some v =>
      cases v with
      | some w => simp [hu] at h
      | none =>
        by_cases hw : s.cert.whatIf.isEmpty = true
        · simp only [hu, hw, ↓reduceIte, Except.ok.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, rfl⟩ := h
          exact ⟨rfl, List.isEmpty_iff.mp hw, hu⟩
        · simp [hu, hw] at h

/-- An op `Solved.liftMask` marks is the route's, in the strict check, its bound certified in the solve with its pins
    among `pins`. -/
theorem liftMask_spec {s : Solved} {pins : List ℕ} {op : ℕ} (h : (s.liftMask pins).getD op false = true) :
    ∃ j mask, s.lift.route = some (j, mask) ∧ s.cert.whatIf = [] ∧ s.ubs[j]? = some none ∧
      (∀ k ∈ s.cert.ubPins s.splits j, k ∈ pins) ∧ mask.getD op false = true := by
  unfold Solved.liftMask at h
  cases hr : s.route with
  | error e => simp [hr] at h
  | ok route =>
    obtain ⟨j, mask⟩ := route
    obtain ⟨hl, hw, hu⟩ := Solved.route_ok hr
    simp only [hr] at h
    by_cases hc : (s.cert.ubPins s.splits j).all pins.contains = true
    · simp only [hc, ↓reduceIte] at h
      simp only [List.all_eq_true, List.contains_iff_mem] at hc
      exact ⟨j, mask, hl, hw, hu, hc, h⟩
    · simp [hc] at h

/-- A bound `settle` reports certified has the verdict `ub_lift` reads. -/
theorem settle_ub {prior : List Solved} {c : Cert} {l : Lift} {j : ℕ} (h : (settle prior c l).ubs[j]? = some none) :
    ubVerdict c (splitsOf c (replays c)) (errors c) (unmet c) (pinWhy prior c) j = none := by
  simp only [settle, List.getElem?_map] at h
  by_cases hj : j < c.ubs.length
  · rw [List.getElem?_range hj] at h
    simpa using h
  · rw [List.getElem?_eq_none (by simpa using hj)] at h
    cases h

/-- **A dropped `bwdPremise` is lifted (gate b).** If a read of a solve settled with a sound route (the chain's pairs:
    `prepare_sound`) `lifts` at the mask `Solved.liftMask` gives it (so `relabel` drops `bwdPremise`), then every source
    of `bwdPremise` is a claim's reading at the backward edge of an op whose lift (`BwdLift`) holds at every point of the
    LP's feasible set agreeing with the read's pins (`ub_lift`: the route's bound is certified in the strict solve, its
    pins among the read's). The lift holds only at points where the masked rows hold, the marked backward rows
    included: it does not show they hold (`end_to_end`'s open bridge). -/
theorem report_relabel_sound {prior : List Solved} {c : Cert} {l : Lift} (hl : l.Sound c)
    {pins : List ℕ} {ps : List Source} (h : Source.lifts ((settle prior c l).liftMask pins) ps = true) :
    ∃ p, compile c = .ok p ∧ ∀ src ∈ ps, src.premise = bwdPremise → src.claim.isSome ∧
      ∃ op, src.site = some (op, .backward) ∧
      ∀ μ : Model, μ.Proved c → (∀ q < p.params.length, μ.κ q ≠ 0) → ∀ {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ},
        RateIdeal I s → ∀ y : ℕ → ℝ, Feasible (masked c.lp.rows (errors c)) y → DisjOk (splitsOf c (replays c)) y →
        (∀ k ∈ pins, y k = solved c k) → ∀ {κ' η' τ : ℕ → ℕ → ℝ}, BwdClass μ κ' η' τ (gaugeGain c p y) →
          ∃ g t, c.ops[op]? = some g ∧ g.ins = [t] ∧ BwdLift (I := I) p μ κ' η' τ (gaugeGain c p y) t := by
  obtain ⟨⟨s0, hs0, hp0⟩, hall⟩ := (lifts_iff _ _).1 h
  obtain ⟨-, -, _, -, hm0⟩ := lifted_site (hall s0 hs0 hp0)
  obtain ⟨j, mask, hr, -, hu, hpins, -⟩ := liftMask_spec (s := settle prior c l) hm0
  obtain ⟨p, f, form, proof, hc, hf, hj, hs, hmask⟩ := hl j mask hr
  refine ⟨p, hc, fun src hsrc hp => ?_⟩
  obtain ⟨-, hcl, op, hso, hm⟩ := lifted_site (hall src hsrc hp)
  obtain ⟨j', mask', hr', -, -, -, hm'⟩ := liftMask_spec (s := settle prior c l) hm
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj (hr.symm.trans hr'))
  exact ⟨hcl, op, hso, fun μ hμ hκ I s hI y hy hd hpy κ' η' τ hB =>
    ub_lift hc (settle_ub hu) hf hj hs (hmask op hm') μ hμ hκ hI hy hd (fun k hk => hpy k (hpins k hk)) hB⟩

/-- **What a report prints (gate a).** A read's reported premises (`Solved.relabelled`) are its own but `bwdPremise`;
    `bwdPremise` unless the read `lifts`; `limitPremise` and the route's bound's premises where it does. Its claims are
    its own, and the bound's where it lifts. -/
theorem relabelled_spec (s : Solved) (gain : Read) (pins : List ℕ) (r : Read) :
    (∀ q, q ∈ (s.relabelled gain pins r).2.1 ↔
      (q ∈ r.2.1.map (·.premise) ∧ (q ≠ bwdPremise ∨ Source.lifts (s.liftMask pins) r.2.1 = false)) ∨
      ((q = limitPremise ∨ q ∈ gain.2.1.map (·.premise)) ∧ Source.lifts (s.liftMask pins) r.2.1 = true)) ∧
    (∀ cl ∈ r.1, cl ∈ (s.relabelled gain pins r).1) ∧
    (Source.lifts (s.liftMask pins) r.2.1 = true → ∀ cl ∈ gain.1, cl ∈ (s.relabelled gain pins r).1) := by
  refine ⟨fun q => ?_, fun cl hcl => ?_, fun hl cl hcl => ?_⟩
  · simp only [Solved.relabelled, relabel_iff, List.mem_cons]
  · simp only [Solved.relabelled]
    split <;> simp [hcl]
  · simp [Solved.relabelled, hl, hcl]

/-- A member premise the solve names (`Named`) is reported with every step, relabelled: as itself unless it is
    `bwdPremise` at a read that lifts (`named_reported`, pre-relabel). -/
theorem named_relabelled {prior : List Solved} {c : Cert} {l : Lift} {name : String} (h : Named c (replays c) name)
    (gain : Read) (k : ℕ) :
    let s := settle prior c l
    let r := readsOf c (replays c) (solvePremises c (replays c)) k
    name ∈ (s.relabelled gain (pinReads c s.splits k) r).2.1 ∨
      name = bwdPremise ∧ Source.lifts (s.liftMask (pinReads c s.splits k)) r.2.1 = true := by
  intro s r
  have hm := named_reported h k
  rw [(relabelled_spec s gain _ r).1]
  by_cases hn : name = bwdPremise
  · cases hl : Source.lifts (s.liftMask (pinReads c s.splits k)) r.2.1
    · exact Or.inl (Or.inl ⟨hm, Or.inr rfl⟩)
    · exact Or.inr ⟨hn, rfl⟩
  · exact Or.inl (Or.inl ⟨hm, Or.inl hn⟩)

/-- A credit row conditional on `bwdPremise` is of a claim the table rests on it (`Generated/Credit.lean`,
    `Generated/Rests.lean`). -/
theorem credit_bwdPremise : ∀ cr ∈ Generated.credits, bwdPremise ∈ cr.conditions →
    (cr.claim, bwdPremise) ∈ Generated.rests := by
  decide +kernel

/-- The one claim the table rests on `bwdPremise`: `Source.lifted` accepts only its readings, so the row tie is owed for
    it alone (a new pairing fails this build until its tie is proved). -/
theorem rests_bwdPremise : ∀ e ∈ Generated.rests, e.2 = bwdPremise → e.1 = "linear_backward_random" := by
  decide +kernel

/-- **Credit conditions survive the relabelling (gate c).** Each condition of a credit row that a read rests on is
    reported, but `bwdPremise`, of a claim the table rests on it, at a read that lifts (`report_relabel_sound`). -/
theorem relabel_credit (s : Solved) (gain : Read) (pins : List ℕ) (r : Read) {cr : Generated.Credit}
    (hcr : cr ∈ Generated.credits) {cond : String} (hc : cond ∈ cr.conditions) (hr : cond ∈ r.2.1.map (·.premise)) :
    cond ∈ (s.relabelled gain pins r).2.1 ∨ cond = bwdPremise ∧ (cr.claim, bwdPremise) ∈ Generated.rests ∧
      Source.lifts (s.liftMask pins) r.2.1 = true := by
  rw [(relabelled_spec s gain pins r).1]
  by_cases hn : cond = bwdPremise
  · cases hl : Source.lifts (s.liftMask pins) r.2.1
    · exact Or.inl (Or.inl ⟨hr, Or.inr rfl⟩)
    · exact Or.inr ⟨hn, credit_bwdPremise cr hcr (hn ▸ hc), rfl⟩
  · exact Or.inl (Or.inl ⟨hr, Or.inl hn⟩)

end TensorEngine.Core.Cert
